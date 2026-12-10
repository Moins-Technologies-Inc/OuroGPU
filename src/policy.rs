//! Pure synchronous GPU selection policy state machine (`CORE-002` acceptance 2, R18, R77-2).

use crate::decision_file::DecisionFile;
use crate::types::{Decision, DecisionReason, GpuChoice, ProcessState};
use ouro_render::config::{AdapterPreference, RenderConfig};
use ouro_system::power::{PlanReading, PowerPlan};
use std::collections::BTreeSet;
use std::time::{Duration, Instant};

/// Output returned by [`Policy`] state transitions.
///
/// ```
/// use ouro_gpu::PolicyOutput;
///
/// assert_eq!(PolicyOutput::Unchanged, PolicyOutput::Unchanged);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolicyOutput {
    /// The active decision changed and must be published.
    Changed(Decision),
    /// A desired change arrived inside the debounce window; caller should schedule a timer
    /// for `deadline` and invoke [`Policy::on_debounce_elapsed`].
    Pending {
        /// Earliest instant when the debounced change may take effect.
        deadline: Instant,
    },
    /// No decision change occurred.
    Unchanged,
}

/// Pure, synchronous GPU selection state machine (`CORE-002`).
///
/// Creates no threads and no timers; callers feed events and schedule debounce deadlines
/// through `ouro_runtime::Exec::timer`.
///
/// ```
/// use ouro_gpu::{GpuChoice, Policy};
/// use ouro_render::config::RenderConfig;
/// use ouro_system::power::{PlanReading, PlanSourceKind, PowerPlan};
///
/// let reading = PlanReading {
///     plan: Some(PowerPlan::PowerSaver),
///     raw: "low-power".into(),
///     source: PlanSourceKind::PlatformProfile,
/// };
/// let policy = Policy::new(RenderConfig::default(), true, false, Some(reading));
/// assert_eq!(policy.current().gpu, GpuChoice::Integrated);
/// ```
#[derive(Clone, Debug)]
pub struct Policy {
    config: RenderConfig,
    switchable: bool,
    on_ac: bool,
    plan: Option<PlanReading>,
    last_known_plan: Option<PowerPlan>,
    unusable: BTreeSet<GpuChoice>,
    current: Decision,
    warned_unknown_raw: BTreeSet<String>,
    last_change_at: Option<Instant>,
    pending_deadline: Option<Instant>,
}

impl Policy {
    /// Create a new [`Policy`] with an empty unusable set.
    #[must_use]
    pub fn new(
        config: RenderConfig,
        switchable: bool,
        on_ac: bool,
        plan: Option<PlanReading>,
    ) -> Self {
        Self::with_unusable(config, switchable, on_ac, plan, BTreeSet::new())
    }

    /// Create a new [`Policy`] with an initial unusable GPU set (for handover adoption or tests).
    #[must_use]
    pub fn with_unusable(
        config: RenderConfig,
        switchable: bool,
        on_ac: bool,
        plan: Option<PlanReading>,
        unusable: BTreeSet<GpuChoice>,
    ) -> Self {
        let initial_gpu = adapter_to_gpu(*config.adapter());
        let (gpu, reason) = compute_target(
            &config,
            switchable,
            on_ac,
            plan.as_ref(),
            initial_gpu,
            &unusable,
        );
        let auto_switch = *config.auto_switch() && switchable;
        let current = Decision {
            gpu,
            generation: 0,
            reason,
            plan: plan.as_ref().and_then(|r| r.plan),
            plan_raw: plan.as_ref().map(|r| r.raw.to_string()).unwrap_or_default(),
            source: plan.as_ref().map(|r| r.source),
            auto_switch,
            unusable: unusable.clone(),
        };

        let mut warned_unknown_raw = BTreeSet::new();
        if let Some(ref reading) = plan
            && reading.plan.is_none()
            && !reading.raw.is_empty()
        {
            let raw = reading.raw.to_string();
            tracing::warn!(
                plan.raw = %raw,
                source = ?reading.source,
                "unknown or custom power plan; keeping current GPU decision"
            );
            warned_unknown_raw.insert(raw);
        }

        let last_known_plan = plan.as_ref().and_then(|r| r.plan);
        Self {
            config,
            switchable,
            on_ac,
            plan,
            last_known_plan,
            unusable,
            current,
            warned_unknown_raw,
            last_change_at: None,
            pending_deadline: None,
        }
    }

    /// Current active [`Decision`].
    #[must_use]
    pub const fn current(&self) -> &Decision {
        &self.current
    }

    /// Configured `render.gpu.retry.other_gpu` retry bound.
    #[must_use]
    pub fn other_gpu_retries(&self) -> u8 {
        *self.config.gpu().retry().other_gpu()
    }

    /// Configured `render.gpu.retry.relaunch` retry bound.
    #[must_use]
    pub fn relaunch_retries(&self) -> u8 {
        *self.config.gpu().retry().relaunch()
    }

    /// Whether a warning has already been emitted for the given unknown/custom raw plan value.
    #[must_use]
    pub fn has_warned_unknown_raw(&self, raw: &str) -> bool {
        self.warned_unknown_raw.contains(raw)
    }

    /// Number of distinct unknown/custom raw plan values warned about so far.
    #[must_use]
    pub fn warned_unknown_raw_count(&self) -> usize {
        self.warned_unknown_raw.len()
    }

    /// Pending debounce deadline, if a switch is currently deferred inside the debounce window.
    #[must_use]
    pub(crate) const fn pending_deadline(&self) -> Option<Instant> {
        self.pending_deadline
    }

    /// Adopt `Unusable` and `Generation` from a persisted [`DecisionFile`] after owner handover
    /// (`R77-2`).
    ///
    /// `Unusable` is adopted only while the active plan reading (`Plan`, `PlanRaw`) matches the
    /// file; if the plan has changed, `Unusable` is cleared. When the computed GPU differs from
    /// `file.decision`, `generation` is incremented by 1 so clients do not treat the new decision
    /// as already reconciled.
    pub fn adopt_decision_file(&mut self, file: &DecisionFile) {
        let current_plan = self.plan.as_ref().and_then(|r| r.plan);
        let current_raw = self.plan.as_ref().map(|r| r.raw.as_ref()).unwrap_or("");
        let adopted = file.adopt_unusable_for_plan(current_plan, current_raw);

        if current_plan.is_none() {
            self.last_known_plan = file.plan;
        }
        self.unusable = adopted;
        self.current.unusable = self.unusable.clone();

        let base_gen = self.current.generation.max(file.generation);
        // Preserve any active debounce window rather than bypassing it on handover.
        if self.pending_deadline.is_some() {
            self.current.generation = base_gen;
            return;
        }

        let (gpu, reason) = compute_target(
            &self.config,
            self.switchable,
            self.on_ac,
            self.plan.as_ref(),
            file.decision,
            &self.unusable,
        );
        self.current.generation = if gpu != file.decision {
            base_gen.saturating_add(1)
        } else {
            base_gen
        };
        self.current.gpu = gpu;
        self.current.reason = reason;
    }

    /// Handle a new [`PlanReading`] from `CORE-012e` (`R18`, `R77-2`).
    pub fn on_plan_reading(&mut self, reading: PlanReading, now: Instant) -> PolicyOutput {
        if reading.plan.is_none() {
            let raw = reading.raw.to_string();
            if !raw.is_empty() && self.warned_unknown_raw.insert(raw.clone()) {
                tracing::warn!(
                    plan.raw = %raw,
                    source = ?reading.source,
                    "unknown or custom power plan; keeping current GPU decision"
                );
            }
            self.plan = Some(reading);
            self.sync_plan_metadata();
            return PolicyOutput::Unchanged;
        }

        // A real plan change clears any previously marked unusable GPUs (R77-2).
        if reading.plan != self.last_known_plan {
            self.unusable.clear();
        }
        self.last_known_plan = reading.plan;
        self.plan = Some(reading);
        self.sync_plan_metadata();
        self.evaluate(now, true)
    }

    /// Handle an AC / battery state transition.
    pub fn on_ac_changed(&mut self, on_ac: bool, now: Instant) -> PolicyOutput {
        self.on_ac = on_ac;
        self.evaluate(now, true)
    }

    /// Handle a hot-reloaded [`RenderConfig`].
    pub fn on_config_changed(&mut self, config: RenderConfig, now: Instant) -> PolicyOutput {
        self.config = config;
        self.current.auto_switch = *self.config.auto_switch() && self.switchable;
        self.evaluate(now, false)
    }

    /// Handle a client `Report(gpu, state, detail)` state update (`R77-2`).
    ///
    /// `ProcessState::Failed` marks `gpu` unusable until the next plan change and immediately
    /// switches to the other GPU if available. Later `Ready`, `Pinned`, or `Deferred` reports
    /// never clear the unusable mark.
    pub fn report_process_state(
        &mut self,
        gpu: GpuChoice,
        state: ProcessState,
        now: Instant,
    ) -> PolicyOutput {
        if state != ProcessState::Failed {
            return PolicyOutput::Unchanged;
        }
        let inserted = self.unusable.insert(gpu);
        if inserted {
            tracing::warn!(
                gpu = gpu.as_str(),
                "GPU marked unusable until next plan change"
            );
        }
        self.current.unusable = self.unusable.clone();
        self.evaluate(now, false)
    }

    /// Evaluate any pending debounced switch once `now` reaches the scheduled deadline.
    pub fn on_debounce_elapsed(&mut self, now: Instant) -> PolicyOutput {
        let Some(deadline) = self.pending_deadline else {
            return PolicyOutput::Unchanged;
        };
        if now < deadline {
            return PolicyOutput::Unchanged;
        }
        self.pending_deadline = None;
        self.evaluate(now, false)
    }

    fn sync_plan_metadata(&mut self) {
        self.current.plan = self.plan.as_ref().and_then(|r| r.plan);
        self.current.plan_raw = self
            .plan
            .as_ref()
            .map(|r| r.raw.to_string())
            .unwrap_or_default();
        self.current.source = self.plan.as_ref().map(|r| r.source);
        self.current.unusable = self.unusable.clone();
    }

    fn evaluate(&mut self, now: Instant, apply_debounce: bool) -> PolicyOutput {
        let (target_gpu, target_reason) = compute_target(
            &self.config,
            self.switchable,
            self.on_ac,
            self.plan.as_ref(),
            self.current.gpu,
            &self.unusable,
        );
        let _span = ouro_runtime::perf_span!(
            "gpu.decide",
            plan = %self.current.plan_raw,
            reason = target_reason.as_str()
        )
        .entered();

        if target_gpu == self.current.gpu && target_reason == self.current.reason {
            self.pending_deadline = None;
            return PolicyOutput::Unchanged;
        }

        if target_gpu == self.current.gpu {
            self.current.reason = target_reason;
            self.current.unusable = self.unusable.clone();
            self.pending_deadline = None;
            return PolicyOutput::Unchanged;
        }

        let debounce = Duration::from_millis(u64::from(*self.config.switch_debounce_ms()));
        if apply_debounce
            && !debounce.is_zero()
            && let Some(last) = self.last_change_at
            && now.saturating_duration_since(last) < debounce
        {
            let deadline = last + debounce;
            self.pending_deadline = Some(deadline);
            tracing::debug!(
                debounce_ms = *self.config.switch_debounce_ms(),
                "deferring GPU switch until debounce window elapses"
            );
            return PolicyOutput::Pending { deadline };
        }

        let from_gpu = self.current.gpu;
        self.current.gpu = target_gpu;
        self.current.reason = target_reason;
        self.current.generation = self.current.generation.saturating_add(1);
        self.current.auto_switch = *self.config.auto_switch() && self.switchable;
        self.current.unusable = self.unusable.clone();
        self.last_change_at = Some(now);
        self.pending_deadline = None;

        tracing::info!(
            from_gpu = from_gpu.as_str(),
            to_gpu = target_gpu.as_str(),
            reason = target_reason.as_str(),
            generation = self.current.generation,
            plan.raw = %self.current.plan_raw,
            "GPU decision changed"
        );

        PolicyOutput::Changed(self.current.clone())
    }
}

/// Pure decision function mapping `(config, switchable, on_ac, plan, current_gpu, unusable)` to
/// `(GpuChoice, DecisionReason)`.
///
/// Guarantees owner-handover determinism: identical inputs always produce the identical decision.
#[must_use]
pub fn compute_target(
    config: &RenderConfig,
    switchable: bool,
    on_ac: bool,
    plan: Option<&PlanReading>,
    current_gpu: GpuChoice,
    unusable: &BTreeSet<GpuChoice>,
) -> (GpuChoice, DecisionReason) {
    let (preferred, reason) = if !*config.auto_switch() || !switchable {
        (adapter_to_gpu(*config.adapter()), DecisionReason::Config)
    } else if on_ac && !*config.auto_switch_on_ac() {
        (GpuChoice::Discrete, DecisionReason::Ac)
    } else {
        match plan {
            Some(reading) => match reading.plan {
                Some(PowerPlan::Performance) => (
                    GpuChoice::from(*config.adapter_by_plan().performance()),
                    DecisionReason::Plan,
                ),
                Some(PowerPlan::Balanced) => (
                    GpuChoice::from(*config.adapter_by_plan().balanced()),
                    DecisionReason::Plan,
                ),
                Some(PowerPlan::PowerSaver) => (
                    GpuChoice::from(*config.adapter_by_plan().power_saver()),
                    DecisionReason::Plan,
                ),
                None => (current_gpu, DecisionReason::Plan),
            },
            None => {
                let fallback = if on_ac {
                    GpuChoice::Discrete
                } else {
                    adapter_to_gpu(*config.adapter())
                };
                (fallback, DecisionReason::Fallback)
            }
        }
    };

    if unusable.contains(&preferred) {
        let alternate = preferred.other();
        if !unusable.contains(&alternate) {
            return (alternate, DecisionReason::Unusable);
        }
        tracing::error!(
            from_gpu = current_gpu.as_str(),
            to_gpu = preferred.as_str(),
            reason = DecisionReason::Unusable.as_str(),
            "both GPUs marked unusable"
        );
        return (preferred, DecisionReason::Unusable);
    }

    (preferred, reason)
}

const fn adapter_to_gpu(adapter: AdapterPreference) -> GpuChoice {
    match adapter {
        AdapterPreference::Discrete | AdapterPreference::Auto => GpuChoice::Discrete,
        AdapterPreference::Integrated => GpuChoice::Integrated,
    }
}
