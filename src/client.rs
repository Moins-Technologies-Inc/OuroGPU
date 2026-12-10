//! `GpuClient` for app relaunch-at-idle glue, owner-handover re-reporting (R75-4, R77-2),
//! sysfs-vs-D-Bus start reconciliation (acceptance 11), and IPC failure handling (acceptance 12).

use crate::dbus_iface::{
    GPU_BUS_NAME, GPU1_IFACE, GPU1_PATH, GPU1_TARGET, Gpu1Snapshot, parse_decision_changed_msg,
    parse_gpu1_props,
};
use crate::error::GpuError;
use crate::handoff::handoff_path;
use crate::launch_env::build_launch_env;
use crate::metrics::{GpuCounters, GpuMetricsSnapshot};
use crate::types::{Decision, DecisionReason, GpuChoice, IntegratedVendor, ProcessState};
use ouro_ipc::{Bus, CallOpts, Event, IpcError, Match, SubOpts, Subscription, Target};
use ouro_render::config::{RenderConfig, SwitchVisiblePolicy};
use ouro_runtime::RelaunchError;
use std::collections::{BTreeSet, HashMap};
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const DBUS_TARGET: Target<'static> = Target {
    dest: "org.freedesktop.DBus",
    path: "/org/freedesktop/DBus",
    iface: "org.freedesktop.DBus",
    what: "gpu",
};

/// Configuration for creating a [`GpuClient`].
#[derive(Clone, Debug)]
pub struct GpuClientConfig {
    /// Application name used for `$XDG_RUNTIME_DIR/ouro/<app>.handoff` and logging.
    pub app_name: String,
    /// GPU this process started on.
    pub current_gpu: GpuChoice,
    /// Decision generation this process started with (0 when started without a decision file).
    pub start_generation: u64,
    /// Whether this process decided from sysfs only because no decision file existed at start.
    pub started_from_sysfs: bool,
    /// Whether this process is pinned by a foreign environment override variable.
    pub pinned: bool,
    /// Detected integrated GPU vendor (used when `render.gpu.icd_select.integrated = "auto"`).
    pub integrated_vendor: Option<IntegratedVendor>,
    /// Active `render.*` configuration section.
    pub render_config: RenderConfig,
    /// Runtime directory (`$XDG_RUNTIME_DIR`) for `$XDG_RUNTIME_DIR/ouro/<app>.handoff`.
    pub runtime_dir: PathBuf,
}

/// Pending relaunch request returned by [`GpuClient::pending_relaunch`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelaunchRequest {
    /// Target GPU to relaunch onto.
    pub target_gpu: GpuChoice,
    /// Decision generation triggering this relaunch.
    pub generation: u64,
    /// Reason for the decision change.
    pub reason: DecisionReason,
    /// Path where the app should save its `ouro-ui` hand-off state before calling `relaunch()`.
    pub handoff_path: PathBuf,
    /// Launcher environment variables (`VK_LOADER_DRIVERS_SELECT`, `OURO_GPU_LAUNCH`) to pass.
    pub env_vars: Vec<(String, String)>,
}

impl RelaunchRequest {
    /// Target GPU for this relaunch.
    #[must_use]
    pub const fn target_gpu(&self) -> GpuChoice {
        self.target_gpu
    }

    /// Decision generation for this relaunch.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Hand-off file path (`$XDG_RUNTIME_DIR/ouro/<app>.handoff`).
    #[must_use]
    pub fn handoff_path(&self) -> &Path {
        &self.handoff_path
    }

    /// Launcher environment variable pairs to pass to `ouro_runtime::relaunch`.
    #[must_use]
    pub fn env_vars(&self) -> &[(String, String)] {
        &self.env_vars
    }
}

/// Client handle held by each Ouro GUI process to follow `tech.moins.Ouro.Gpu1` (`CORE-002` §1).
pub struct GpuClient {
    bus: Bus,
    config: GpuClientConfig,
    name_sub: Subscription,
    signal_sub: Subscription,
    current_gpu: GpuChoice,
    last_owner: Option<String>,
    last_decision: Option<Decision>,
    latest_report: (GpuChoice, ProcessState, String),
    pending_target: Option<(GpuChoice, u64, DecisionReason)>,
    deferred_since: Option<Instant>,
    deferred_reported: bool,
    reconciled_generations: BTreeSet<u64>,
    relaunch_failures: HashMap<u64, u8>,
    resend_attempts: u64,
    warned_timeout: bool,
    warned_malformed: bool,
    warned_denied: bool,
    counters: Arc<GpuCounters>,
}

impl GpuClient {
    /// Create a [`GpuClient`], subscribing to `tech.moins.Ouro.Gpu` owner changes via
    /// [`Bus::watch_name`] and to `tech.moins.Ouro.Gpu1.DecisionChanged` signals.
    ///
    /// Uses `NO_AUTO_START` on every call and never activates `tech.moins.Ouro.Gpu`.
    pub fn new(bus: Bus, config: GpuClientConfig) -> Result<Self, GpuError> {
        let name_sub = bus.watch_name(GPU_BUS_NAME)?;
        let signal_sub = bus.subscribe(
            Match::signal()
                .sender(GPU_BUS_NAME)
                .path(GPU1_PATH)
                .interface(GPU1_IFACE)
                .member("DecisionChanged"),
            SubOpts {
                queue_capacity: None,
                what: "gpu",
            },
        )?;

        let initial_state = if config.pinned {
            ProcessState::Pinned
        } else {
            ProcessState::Ready
        };
        let counters = Arc::new(GpuCounters::default());
        if config.pinned {
            counters.inc_pinned();
        }

        let current_gpu = config.current_gpu;
        let mut reconciled_generations = BTreeSet::new();
        if !config.started_from_sysfs {
            reconciled_generations.insert(config.start_generation);
        }
        let mut client = Self {
            bus,
            config,
            name_sub,
            signal_sub,
            current_gpu,
            last_owner: None,
            last_decision: None,
            latest_report: (current_gpu, initial_state, String::new()),
            pending_target: None,
            deferred_since: None,
            deferred_reported: false,
            reconciled_generations,
            relaunch_failures: HashMap::new(),
            resend_attempts: 0,
            warned_timeout: false,
            warned_malformed: false,
            warned_denied: false,
            counters,
        };

        // Drain initial NameOwner snapshot from watch_name without counting it as a handover re-send.
        for ev in client.name_sub.try_iter() {
            if let Event::NameOwner { owner, .. } = ev {
                client.last_owner = owner.map(|s| s.into_string());
            }
        }

        Ok(client)
    }

    /// Current GPU this client process is running on.
    #[must_use]
    pub const fn current_gpu(&self) -> GpuChoice {
        self.current_gpu
    }

    /// Most recent validated [`Decision`] received from the session-bus owner, if any.
    #[must_use]
    pub const fn last_decision(&self) -> Option<&Decision> {
        self.last_decision.as_ref()
    }

    /// Number of owner-handover `Report` re-sends attempted by this client.
    #[must_use]
    pub const fn resend_attempts(&self) -> u64 {
        self.resend_attempts
    }

    /// Snapshot of `CORE-002` §7 performance counters recorded by this client.
    #[must_use]
    pub fn metrics(&self) -> GpuMetricsSnapshot {
        self.counters.snapshot()
    }

    /// Read all properties of `tech.moins.Ouro.Gpu1` (`NO_AUTO_START`) without updating local state.
    pub fn read_remote_snapshot(&self) -> Result<Gpu1Snapshot, GpuError> {
        let props = self.bus.get_all(&GPU1_TARGET)?;
        parse_gpu1_props(&props)
    }

    /// Read the active `Decision` from `tech.moins.Ouro.Gpu1` (`NO_AUTO_START`) and reconcile
    /// against `current_gpu` (relaunching at most once per generation, acceptance 11).
    ///
    /// Returns `Ok(None)` if no owner currently owns `tech.moins.Ouro.Gpu`.
    pub fn read_remote_decision(&mut self) -> Result<Option<Decision>, GpuError> {
        let props = match self.bus.get_all(&GPU1_TARGET) {
            Ok(p) => p,
            Err(IpcError::ServiceUnknown { .. }) => return Ok(None),
            Err(IpcError::Timeout { what }) => {
                if !self.warned_timeout {
                    self.warned_timeout = true;
                    tracing::warn!(
                        app = %self.config.app_name,
                        "timed out reading Gpu1 properties; keeping current GPU"
                    );
                }
                return Err(GpuError::from(IpcError::Timeout { what }));
            }
            Err(err) => {
                if matches!(err, IpcError::BadReply { .. }) && !self.warned_malformed {
                    self.warned_malformed = true;
                    tracing::warn!(
                        app = %self.config.app_name,
                        "malformed Gpu1 reply; keeping last good decision"
                    );
                }
                return Err(GpuError::from(err));
            }
        };

        let snap = match parse_gpu1_props(&props) {
            Ok(s) => s,
            Err(err) => {
                if !self.warned_malformed {
                    self.warned_malformed = true;
                    tracing::warn!(
                        app = %self.config.app_name,
                        error = %err,
                        "malformed Gpu1 property values; keeping last good decision"
                    );
                }
                return Err(err);
            }
        };

        let dec = snap.decision;
        self.apply_remote_decision(dec.gpu, dec.generation, dec.reason, Some(dec.clone()));
        Ok(Some(dec))
    }

    /// Send `tech.moins.Ouro.Gpu1.Report(gpu, state, detail)` (`NO_AUTO_START`, never auto-retried,
    /// E15) and record `(gpu, state, detail)` as the latest report for future owner handovers.
    pub fn send_report(
        &mut self,
        gpu: GpuChoice,
        state: ProcessState,
        detail: &str,
    ) -> Result<(), GpuError> {
        self.latest_report = (gpu, state, detail.to_owned());
        self.call_report(gpu, state, detail)
    }

    fn call_report(
        &mut self,
        gpu: GpuChoice,
        state: ProcessState,
        detail: &str,
    ) -> Result<(), GpuError> {
        let res = self.bus.call::<(&str, &str, &str), ()>(
            &GPU1_TARGET,
            "Report",
            &(gpu.as_str(), state.as_str(), detail),
            CallOpts::DEFAULT,
        );
        match res {
            Ok(()) => Ok(()),
            Err(err) => {
                match &err {
                    IpcError::Denied { .. } if !self.warned_denied => {
                        self.warned_denied = true;
                        tracing::warn!(
                            app = %self.config.app_name,
                            "Gpu1.Report denied by owner; not retrying"
                        );
                    }
                    IpcError::Timeout { .. } if !self.warned_timeout => {
                        self.warned_timeout = true;
                        tracing::warn!(
                            app = %self.config.app_name,
                            "Gpu1.Report timed out; keeping current GPU"
                        );
                    }
                    _ => {}
                }
                Err(GpuError::from(err))
            }
        }
    }

    /// Non-blocking drain of `watch_name` and `DecisionChanged` subscriptions.
    ///
    /// - On a new non-empty unique owner of `tech.moins.Ouro.Gpu`: re-sends the latest `Report`
    ///   **exactly once** (no timer retry on fail/timeout per E15, R77-2) and re-reads remote
    ///   `Decision`/`Generation`.
    /// - On `Event::Reconnected` / `Event::Resync`: re-reads remote `Decision`/`Generation` without
    ///   scheduling a relaunch unless the decision actually changed.
    /// - On `DecisionChanged(gpu, generation, reason)`: updates target decision.
    pub fn poll_events(&mut self, _now: Instant) {
        let mut need_reread = false;
        let mut new_owner_appeared = false;
        let mut saw_reconnect_or_resync = false;

        let name_events: Vec<Event> = self.name_sub.try_iter().collect();
        for ev in name_events {
            match ev {
                Event::NameOwner { owner, .. } => {
                    let next_owner = owner.map(|s| s.into_string()).filter(|s| !s.is_empty());
                    if let Some(ref unique) = next_owner
                        && self.last_owner.as_deref() != Some(unique.as_str())
                    {
                        self.last_owner = next_owner;
                        new_owner_appeared = true;
                        need_reread = true;
                    } else if next_owner.is_none() {
                        self.last_owner = None;
                    }
                }
                Event::Reconnected | Event::Resync { .. } => {
                    need_reread = true;
                    saw_reconnect_or_resync = true;
                }
                _ => {}
            }
        }

        let sig_events: Vec<Event> = self.signal_sub.try_iter().collect();
        for ev in sig_events {
            match ev {
                Event::Signal(msg) => match parse_decision_changed_msg(&msg) {
                    Ok(sig) => {
                        self.apply_remote_decision(sig.gpu, sig.generation, sig.reason, None);
                    }
                    Err(err) => {
                        if !self.warned_malformed {
                            self.warned_malformed = true;
                            tracing::warn!(
                                app = %self.config.app_name,
                                error = %err,
                                "ignored malformed DecisionChanged signal"
                            );
                        }
                    }
                },
                Event::Reconnected | Event::Resync { .. } => {
                    need_reread = true;
                    saw_reconnect_or_resync = true;
                }
                _ => {}
            }
        }

        if saw_reconnect_or_resync && !new_owner_appeared {
            match self.bus.call::<(&str,), String>(
                &DBUS_TARGET,
                "GetNameOwner",
                &(GPU_BUS_NAME,),
                CallOpts::DEFAULT,
            ) {
                Ok(unique) if !unique.is_empty() => {
                    self.last_owner = Some(unique);
                    new_owner_appeared = true;
                }
                _ => {
                    self.last_owner = None;
                }
            }
        }

        if new_owner_appeared {
            self.resend_attempts = self.resend_attempts.saturating_add(1);
            let (gpu, state, detail) = self.latest_report.clone();
            // R77-2 / E15: attempt exactly once per owner change; never retry on a timer.
            if let Err(err) = self.call_report(gpu, state, &detail) {
                tracing::debug!(
                    app = %self.config.app_name,
                    error = %err,
                    "handover Report re-send did not complete; not retrying on timer (E15)"
                );
            }
        }

        if need_reread && let Err(err) = self.read_remote_decision() {
            tracing::debug!(
                app = %self.config.app_name,
                error = %err,
                "remote Gpu1 decision re-read did not complete; keeping current GPU"
            );
        }
    }

    /// Return a [`RelaunchRequest`] when the process should relaunch onto a new GPU.
    ///
    /// - Pinned processes always return `None`.
    /// - When `is_idle` is `true`, returns `Some(RelaunchRequest)`.
    /// - When `is_idle` is `false` (visible surface): records deferral, reports `Deferred` once,
    ///   and returns `None` under `SwitchVisiblePolicy::Defer`; under
    ///   `SwitchVisiblePolicy::Relaunch`, returns `Some(RelaunchRequest)` once
    ///   `render.switch_defer_max_s` has elapsed.
    pub fn pending_relaunch(&mut self, is_idle: bool, now: Instant) -> Option<RelaunchRequest> {
        if self.config.pinned {
            return None;
        }
        let (target_gpu, generation, reason) = self.pending_target?;
        if target_gpu == self.current_gpu {
            self.pending_target = None;
            self.deferred_since = None;
            self.deferred_reported = false;
            return None;
        }

        if !is_idle {
            let since = *self.deferred_since.get_or_insert(now);
            if !self.deferred_reported {
                self.deferred_reported = true;
                self.counters.inc_deferred();
                if let Err(err) =
                    self.send_report(self.current_gpu, ProcessState::Deferred, "visible")
                {
                    tracing::debug!(
                        app = %self.config.app_name,
                        error = %err,
                        "Deferred status Report did not complete"
                    );
                }
            }
            match *self.config.render_config.switch_visible() {
                SwitchVisiblePolicy::Defer => return None,
                SwitchVisiblePolicy::Relaunch => {
                    let max_s = u64::from(*self.config.render_config.switch_defer_max_s());
                    let elapsed = now.saturating_duration_since(since);
                    if elapsed < Duration::from_secs(max_s) {
                        return None;
                    }
                    tracing::warn!(
                        app = %self.config.app_name,
                        pid = std::process::id(),
                        deferred_s = elapsed.as_secs(),
                        "process deferred longer than switch_defer_max_s; forcing relaunch"
                    );
                }
            }
        }

        let hpath = handoff_path(&self.config.runtime_dir, &self.config.app_name).ok()?;
        let raw_env = build_launch_env(
            target_gpu,
            generation,
            self.config.integrated_vendor,
            &self.config.render_config,
            false,
        );
        let env_vars: Vec<(String, String)> = raw_env
            .into_iter()
            .map(|(k, v)| {
                (
                    k.to_string_lossy().into_owned(),
                    v.to_string_lossy().into_owned(),
                )
            })
            .collect();

        Some(RelaunchRequest {
            target_gpu,
            generation,
            reason,
            handoff_path: hpath,
            env_vars,
        })
    }

    /// Execute self-relaunch via [`ouro_runtime::relaunch`] (`execve` of `/proc/self/exe` with
    /// deleted-binary `exit_for_restart`, CORE-002 §1).
    ///
    /// On `execve` failure, tracks retries up to `render.gpu.retry.relaunch`, then reports `Failed`
    /// and clears the pending relaunch so the process stays on its current GPU until next start.
    pub fn relaunch(&mut self, req: RelaunchRequest) -> Result<Infallible, GpuError> {
        let start = Instant::now();
        let pairs: Vec<(&str, &str)> = req
            .env_vars
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        self.reconciled_generations.insert(req.generation);

        let _span = ouro_runtime::perf_span!("gpu.relaunch", path = "execve").entered();
        match ouro_runtime::relaunch(&pairs) {
            Ok(never) => match never {},
            Err(err) => {
                self.record_relaunch_failure(&req, start.elapsed(), &err);
                Err(GpuError::from(err))
            }
        }
    }

    /// Testable variant of [`GpuClient::relaunch`] accepting an injectable relaunch closure.
    pub fn relaunch_with<F>(&mut self, req: RelaunchRequest, exec_fn: F) -> Result<(), GpuError>
    where
        F: FnOnce(&[(&str, &str)]) -> Result<(), RelaunchError>,
    {
        let start = Instant::now();
        let pairs: Vec<(&str, &str)> = req
            .env_vars
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        self.reconciled_generations.insert(req.generation);

        let _span = ouro_runtime::perf_span!("gpu.relaunch", path = "execve").entered();
        match exec_fn(&pairs) {
            Ok(()) => {
                let switch_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
                tracing::info!(
                    from_gpu = self.current_gpu.as_str(),
                    to_gpu = req.target_gpu.as_str(),
                    generation = req.generation,
                    switch_ms,
                    path = "execve",
                    app = %self.config.app_name,
                    pid = std::process::id(),
                    "process relaunched onto target GPU"
                );
                self.current_gpu = req.target_gpu;
                self.pending_target = None;
                self.deferred_since = None;
                self.deferred_reported = false;
                Ok(())
            }
            Err(err) => {
                self.record_relaunch_failure(&req, start.elapsed(), &err);
                Err(GpuError::from(err))
            }
        }
    }

    fn record_relaunch_failure(
        &mut self,
        req: &RelaunchRequest,
        elapsed: Duration,
        err: &RelaunchError,
    ) {
        let count = self.relaunch_failures.entry(req.generation).or_insert(0);
        *count = count.saturating_add(1);
        let max_retries = *self.config.render_config.gpu().retry().relaunch();
        let switch_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);

        if *count > max_retries {
            tracing::error!(
                from_gpu = self.current_gpu.as_str(),
                to_gpu = req.target_gpu.as_str(),
                reason = req.reason.as_str(),
                error = %err,
                app = %self.config.app_name,
                pid = std::process::id(),
                switch_ms,
                "relaunch retries exhausted; reporting Failed and staying on current GPU"
            );
            self.pending_target = None;
            self.deferred_since = None;
            self.deferred_reported = false;
            if let Err(report_err) =
                self.send_report(req.target_gpu, ProcessState::Failed, "relaunch failed")
            {
                tracing::debug!(
                    app = %self.config.app_name,
                    error = %report_err,
                    "Failed status Report after relaunch exhaustion did not complete"
                );
            }
        } else {
            tracing::warn!(
                gpu = req.target_gpu.as_str(),
                app = %self.config.app_name,
                pid = std::process::id(),
                attempt = *count,
                max_retries,
                error = %err,
                "relaunch failed; will retry at next idle point"
            );
        }
    }

    fn apply_remote_decision(
        &mut self,
        gpu: GpuChoice,
        generation: u64,
        reason: DecisionReason,
        full: Option<Decision>,
    ) {
        if let Some(dec) = full {
            self.last_decision = Some(dec);
        } else if let Some(ref mut existing) = self.last_decision {
            existing.gpu = gpu;
            existing.generation = generation;
            existing.reason = reason;
        } else {
            self.last_decision = Some(Decision {
                gpu,
                generation,
                reason,
                plan: None,
                plan_raw: String::new(),
                source: None,
                auto_switch: true,
                unusable: BTreeSet::new(),
            });
        }

        if self.config.pinned {
            return;
        }
        if gpu == self.current_gpu {
            self.pending_target = None;
            self.deferred_since = None;
            self.deferred_reported = false;
            return;
        }
        if self.reconciled_generations.contains(&generation) {
            return;
        }
        self.pending_target = Some((gpu, generation, reason));
    }
}
