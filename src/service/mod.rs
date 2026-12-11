//! Session-bus queued owner (`tech.moins.Ouro.Gpu`) and `ouro_runtime::Exec` event loop
//! (`CORE-002` §1, R14, R75-4, R77-2).

mod owner_loop;

use crate::dbus_iface::{
    GPU_BUS_NAME, GPU1_PATH, GPU1_VERSION, Gpu1Iface, OwnerSharedState, PersistRequest,
    persist_decision_file_blocking,
};
use crate::decision_file::read_decision_file;
use crate::error::GpuError;
use crate::metrics::{GpuCounters, GpuMetricsSnapshot};
use crate::policy::Policy;
use crate::report::{ProcessRecord, ProcessTable, ReportRateLimiter};
use crate::types::{Decision, GpuChoice, ProcessState};
use ouro_ipc::{Bus, CallOpts, NameMode, NameState};
use ouro_render::config::RenderConfig;
use ouro_runtime::Job;
use ouro_system::power::{PlanSource, PowerEvent};
use owner_loop::{
    OwnerLoopInit, OwnerLoopState, apply_owner_activation_locked, run_owner_loop,
    subscribe_peer_disconnects,
};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{mpsc, oneshot};

const PERSIST_QUEUE_CAP: NonZeroUsize = NonZeroUsize::MIN.saturating_add(63);

/// Configuration for starting a [`GpuService`] queued owner instance.
#[derive(Clone, Debug)]
pub struct GpuServiceConfig {
    /// Human-readable application name reported in `Gpu1.Processes` for the owner itself.
    pub app_name: String,
    /// Active `render.*` configuration section.
    pub render_config: RenderConfig,
    /// Whether this host is detected as switchable (dual GPU + system battery + RTD3 gate).
    pub switchable: bool,
    /// Initial AC mains online state.
    pub initial_on_ac: bool,
    /// Path to the atomic mode-0600 runtime decision file (`$XDG_RUNTIME_DIR/ouro/gpu-decision`).
    pub decision_file_path: PathBuf,
    /// Override expected caller UID for `Report` (default `None` uses `rustix::process::getuid()`).
    pub expected_uid: Option<u32>,
    /// GPU this owner process itself is currently rendering on.
    pub self_gpu: GpuChoice,
    /// Lifecycle state reported by this owner process itself.
    pub self_state: ProcessState,
}

pub(super) enum ControlMsg {
    UpdateConfig(RenderConfig),
    Shutdown(oneshot::Sender<()>),
}

/// Running `tech.moins.Ouro.Gpu` queued-ownership service wired onto `ouro_runtime::Exec`.
///
/// Creates zero extra threads and zero timers while idle: debounce uses `Exec::timer` only when a
/// switch is pending inside the debounce window.
pub struct GpuService {
    shared: Arc<Mutex<OwnerSharedState>>,
    publishing: Arc<AtomicBool>,
    name_state: Arc<Mutex<NameState>>,
    counters: Arc<GpuCounters>,
    control_tx: mpsc::UnboundedSender<ControlMsg>,
    task: Option<Job<()>>,
}

impl GpuService {
    /// Request queued ownership of `tech.moins.Ouro.Gpu` (`NameMode::Queued`) and start the
    /// event-driven owner loop on the shared `ouro_runtime::Exec`.
    pub fn start(
        bus: Bus,
        plan_source: Arc<dyn PlanSource>,
        power_events: mpsc::UnboundedReceiver<PowerEvent>,
        config: GpuServiceConfig,
    ) -> Result<Self, GpuError> {
        let exec = ouro_runtime::exec().map_err(|err| {
            GpuError::invalid_argument(format!("ouro-runtime executor unavailable: {err}"))
        })?;

        let initial_reading = match plan_source.current() {
            Ok(reading) => Some(reading),
            Err(err) => {
                tracing::debug!(error = %err, "initial power plan reading unavailable");
                None
            }
        };
        let policy = Policy::new(
            config.render_config.clone(),
            config.switchable,
            config.initial_on_ac,
            initial_reading,
        );

        let expected_uid = config
            .expected_uid
            .unwrap_or_else(|| rustix::process::getuid().as_raw());
        let counters = Arc::new(GpuCounters::default());
        let publishing = Arc::new(AtomicBool::new(false));
        let persist_path = config.decision_file_path.clone();
        let persist_queue = exec.serial(
            "gpu.persist",
            PERSIST_QUEUE_CAP,
            persist_path,
            |decision_file_path, batch: &mut ouro_runtime::Batch<'_, PersistRequest>| {
                let mut latest: Option<Decision> = None;
                let mut waiters = Vec::with_capacity(batch.len());
                for req in batch.drain() {
                    latest = Some(req.decision);
                    if let Some(tx) = req.done {
                        waiters.push(tx);
                    }
                }
                if let Some(dec) = latest {
                    persist_decision_file_blocking(decision_file_path, &dec);
                }
                for tx in waiters {
                    if tx.send(()).is_err() {
                        tracing::debug!("gpu decision persist waiter dropped");
                    }
                }
            },
        );
        let shared = Arc::new(Mutex::new(OwnerSharedState {
            policy,
            processes: ProcessTable::default(),
            rate_limiter: ReportRateLimiter::default(),
            expected_uid,
            decision_file_path: config.decision_file_path.clone(),
            persist_queue,
            counters: Arc::clone(&counters),
            publishing: Arc::clone(&publishing),
        }));

        // Export `Gpu1` BEFORE requesting the queued name so the instant `dbus-daemon` transfers
        // `tech.moins.Ouro.Gpu` to a queued process, incoming client `Report` re-sends (R75-4)
        // never race `ObjectServer::at`. Signal emission and decision-file publication remain
        // strictly gated on `publishing == true` (set only on `NameEvent::Acquired`).
        let iface = Gpu1Iface {
            state: Arc::clone(&shared),
            exec: exec.clone(),
        };
        let active_served = Some(bus.serve(GPU1_PATH, iface, GPU1_VERSION)?);
        let active_conn = Some(bus.with(CallOpts::DEFAULT, |c| async move { Ok(c) })?);

        // Watch only `tech.moins.Ouro.Gpu` while queued so unrelated session-bus peer churn causes
        // zero wakeups (F7); bus-wide `NameOwnerChanged` peer tracking is enabled only while owner.
        let owner_watch = bus.watch_name(GPU_BUS_NAME)?;
        let guard = bus.own_name(GPU_BUS_NAME, NameMode::Queued)?;
        let initial_name_state = guard.state();
        let name_state = Arc::new(Mutex::new(initial_name_state));

        let (initial_peer_sub, initial_outcome) = if initial_name_state == NameState::Owner {
            let reading = match plan_source.current() {
                Ok(r) => Some(r),
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "failed to read current power plan during initial owner activation"
                    );
                    None
                }
            };
            let file = match read_decision_file(&config.decision_file_path) {
                Ok(f) => f,
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "failed to read gpu-decision file during initial owner activation"
                    );
                    None
                }
            };
            let (outcome, dec) = {
                let mut st = shared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                apply_owner_activation_locked(
                    &bus,
                    &mut st,
                    reading,
                    file,
                    &config.app_name,
                    config.self_gpu,
                    config.self_state,
                )
            };
            persist_decision_file_blocking(&config.decision_file_path, &dec);
            let peer_sub = subscribe_peer_disconnects(&bus)?;
            (Some(peer_sub), Some(outcome))
        } else {
            (None, None)
        };

        let (control_tx, control_rx) = mpsc::unbounded_channel();
        let shared_loop = Arc::clone(&shared);
        let publishing_loop = Arc::clone(&publishing);
        let name_state_loop = Arc::clone(&name_state);
        let exec_loop = exec.clone();

        let task = exec.async_spawn("gpu.owner", async move {
            let state = OwnerLoopState::new(OwnerLoopInit {
                exec: exec_loop,
                bus,
                guard,
                owner_watch,
                initial_peer_sub,
                plan_source,
                power_events,
                control_rx,
                shared: shared_loop,
                publishing: publishing_loop,
                name_state: name_state_loop,
                app_name: config.app_name,
                self_gpu: config.self_gpu,
                self_state: config.self_state,
                active_served,
                active_conn,
            });
            run_owner_loop(state, initial_outcome).await;
        });

        Ok(Self {
            shared,
            publishing,
            name_state,
            counters,
            control_tx,
            task: Some(task),
        })
    }

    /// Current D-Bus queued name ownership state (`Owner`, `InQueue`, or `Lost`).
    #[must_use]
    pub fn name_state(&self) -> NameState {
        *self
            .name_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether this instance is currently the active `tech.moins.Ouro.Gpu` decision owner.
    #[must_use]
    pub fn is_owner(&self) -> bool {
        self.publishing.load(Ordering::Acquire)
    }

    /// Snapshot of the current active [`Decision`].
    #[must_use]
    pub fn current_decision(&self) -> Decision {
        let st = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.policy.current().clone()
    }

    /// Snapshot of the tracked `Gpu1.Processes` table.
    #[must_use]
    pub fn processes(&self) -> Vec<ProcessRecord> {
        let st = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.processes.records()
    }

    /// Snapshot of `CORE-002` §7 performance counters.
    #[must_use]
    pub fn metrics(&self) -> GpuMetricsSnapshot {
        self.counters.snapshot()
    }

    /// Push a hot-reloaded [`RenderConfig`] into the running policy loop.
    pub fn update_config(&self, config: RenderConfig) {
        if self
            .control_tx
            .send(ControlMsg::UpdateConfig(config))
            .is_err()
        {
            tracing::debug!("GpuService control channel closed before config update");
        }
    }

    /// Gracefully stop the owner task, unexport `Gpu1`, and release `tech.moins.Ouro.Gpu`.
    pub fn stop(mut self) {
        let (done_tx, done_rx) = oneshot::channel();
        if self.control_tx.send(ControlMsg::Shutdown(done_tx)).is_ok()
            && let Ok(exec) = ouro_runtime::exec()
            && !ouro_runtime::on_async_worker()
            && let Err(err) = exec.run(
                async move {
                    if done_rx.await.is_err() {
                        tracing::debug!("GpuService shutdown waiter closed early");
                    }
                },
                Duration::from_secs(2),
            )
        {
            tracing::debug!(error = %err, "GpuService shutdown wait ended early");
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

impl Drop for GpuService {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            let (done_tx, _done_rx) = oneshot::channel();
            if self.control_tx.send(ControlMsg::Shutdown(done_tx)).is_err() {
                tracing::debug!("GpuService already stopped before drop");
            }
            task.abort();
        }
    }
}
