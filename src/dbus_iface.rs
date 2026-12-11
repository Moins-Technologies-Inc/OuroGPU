//! `tech.moins.Ouro.Gpu1` D-Bus interface, wire encoding/decoding, and property parsing
//! (`CORE-002` §1, R3-5, R75-4, R77-2).

use crate::decision_file::{DecisionFile, write_decision_file};
use crate::error::GpuError;
use crate::metrics::GpuCounters;
use crate::policy::{Policy, PolicyOutput};
use crate::report::{
    ProcessRecord, ProcessTable, ReportRateLimiter, read_proc_comm, validate_report_args,
};
use crate::types::{
    Decision, DecisionReason, GpuChoice, ProcessState, parse_power_plan, power_plan_as_str,
};
use ouro_ipc::{Props, Target, Version};
use ouro_system::power::PlanSourceKind;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::oneshot;
use zbus::object_server::SignalEmitter;

/// Session-bus well-known name owned with `NameMode::Queued` (`CORE-002`, `INTERFACES.md`).
pub const GPU_BUS_NAME: &str = "tech.moins.Ouro.Gpu";

/// D-Bus object path where `tech.moins.Ouro.Gpu1` is served.
pub const GPU1_PATH: &str = "/tech/moins/Ouro/Gpu";

/// D-Bus interface name for shared GPU decision publication and client reporting.
pub const GPU1_IFACE: &str = "tech.moins.Ouro.Gpu1";

/// Declared `tech.moins.Ouro.Meta1` version for `tech.moins.Ouro.Gpu1`.
pub const GPU1_VERSION: Version = Version::new(1, 0, &[]);

/// Standard [`ouro_ipc::Target`] addressing `tech.moins.Ouro.Gpu1` on the session bus.
pub(crate) const GPU1_TARGET: Target<'static> = Target {
    dest: GPU_BUS_NAME,
    path: GPU1_PATH,
    iface: GPU1_IFACE,
    what: "gpu",
};

/// Complete snapshot read from `tech.moins.Ouro.Gpu1` properties.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Gpu1Snapshot {
    /// Active GPU selection decision and metadata.
    pub decision: Decision,
    /// Per-process GPU and lifecycle states (`Gpu1.Processes`).
    pub processes: Vec<ProcessRecord>,
}

/// Decoded payload of a `tech.moins.Ouro.Gpu1.DecisionChanged(s, t, s)` signal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecisionChangedEvent {
    pub(crate) gpu: GpuChoice,
    pub(crate) generation: u64,
    pub(crate) reason: DecisionReason,
}

/// Request sent to the serialized `gpu.persist` blocking queue (`R21`).
pub(crate) struct PersistRequest {
    pub(crate) decision: Decision,
    pub(crate) done: Option<oneshot::Sender<()>>,
}

/// Handle returned by [`OwnerSharedState::enqueue_persist`] so callers can await durability
/// after releasing `Mutex<OwnerSharedState>` without blocking `ouro-async`.
pub(crate) enum PersistTicket {
    Queued(oneshot::Receiver<()>),
    Fallback { path: PathBuf, decision: Decision },
}

impl PersistTicket {
    pub(crate) async fn wait(self, exec: &ouro_runtime::Exec) {
        match self {
            Self::Queued(rx) => {
                if rx.await.is_err() {
                    tracing::debug!("gpu decision persist waiter closed before completion");
                }
            }
            Self::Fallback { path, decision } => {
                if let Err(err) = exec
                    .blocking("gpu.persist", move || {
                        persist_decision_file_blocking(&path, &decision);
                    })
                    .await
                {
                    tracing::warn!(error = %err, "fallback decision file persist task failed");
                }
            }
        }
    }
}

/// Blocking atomic write of `gpu-decision` (must run off `ouro-async`).
pub(crate) fn persist_decision_file_blocking(path: &Path, dec: &Decision) {
    let _span = ouro_runtime::perf_span!("gpu.publish").entered();
    let file = DecisionFile {
        decision: dec.gpu,
        generation: dec.generation,
        reason: dec.reason,
        plan: dec.plan,
        plan_raw: dec.plan_raw.clone(),
        unusable: dec.unusable.clone(),
    };
    if let Err(err) = write_decision_file(path, &file) {
        tracing::error!(
            from_gpu = dec.gpu.as_str(),
            to_gpu = dec.gpu.as_str(),
            reason = dec.reason.as_str(),
            error = %err,
            "failed to persist gpu-decision file"
        );
    }
}

/// Shared mutable state between the exported [`Gpu1Iface`] and the [`crate::GpuService`] loop.
pub(crate) struct OwnerSharedState {
    pub(crate) policy: Policy,
    pub(crate) processes: ProcessTable,
    pub(crate) rate_limiter: ReportRateLimiter,
    pub(crate) expected_uid: u32,
    pub(crate) decision_file_path: PathBuf,
    pub(crate) persist_queue: ouro_runtime::Serial<PersistRequest>,
    pub(crate) counters: Arc<GpuCounters>,
    pub(crate) publishing: Arc<AtomicBool>,
}

impl OwnerSharedState {
    pub(crate) fn enqueue_persist(&self, dec: Decision) -> PersistTicket {
        let (tx, rx) = oneshot::channel();
        match self.persist_queue.try_send(PersistRequest {
            decision: dec,
            done: Some(tx),
        }) {
            Ok(()) => PersistTicket::Queued(rx),
            Err(ouro_runtime::SendError::Full(req) | ouro_runtime::SendError::Gone(req)) => {
                PersistTicket::Fallback {
                    path: self.decision_file_path.clone(),
                    decision: req.decision,
                }
            }
        }
    }
}

/// Exported `tech.moins.Ouro.Gpu1` D-Bus object.
pub(crate) struct Gpu1Iface {
    pub(crate) state: Arc<Mutex<OwnerSharedState>>,
    pub(crate) exec: ouro_runtime::Exec,
}

#[zbus::interface(name = "tech.moins.Ouro.Gpu1")]
impl Gpu1Iface {
    #[zbus(property)]
    fn decision(&self) -> String {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.policy.current().gpu.as_str().to_owned()
    }

    #[zbus(property)]
    fn generation(&self) -> u64 {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.policy.current().generation
    }

    #[zbus(property)]
    fn reason(&self) -> String {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.policy.current().reason.as_str().to_owned()
    }

    #[zbus(property)]
    fn plan(&self) -> String {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.policy
            .current()
            .plan
            .map(power_plan_as_str)
            .unwrap_or("")
            .to_owned()
    }

    #[zbus(property)]
    fn plan_raw(&self) -> String {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.policy.current().plan_raw.clone()
    }

    #[zbus(property)]
    fn source(&self) -> String {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.policy
            .current()
            .source
            .map(plan_source_kind_as_str)
            .unwrap_or("")
            .to_owned()
    }

    #[zbus(property)]
    fn auto_switch(&self) -> bool {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.policy.current().auto_switch
    }

    #[zbus(property)]
    fn unusable(&self) -> Vec<String> {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.policy
            .current()
            .unusable
            .iter()
            .map(|g| g.as_str().to_owned())
            .collect()
    }

    #[zbus(property)]
    fn processes(&self) -> Vec<(u32, String, String, String)> {
        let st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.processes.as_dbus_rows()
    }

    async fn report(
        &self,
        gpu: &str,
        state: &str,
        detail: &str,
        #[zbus(connection)] conn: &zbus::Connection,
        #[zbus(header)] hdr: zbus::message::Header<'_>,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        let peer = match ouro_ipc::caller_async(conn, &hdr).await {
            Ok(p) => p,
            Err(_) => {
                let st = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.counters.inc_report_rejected();
                return Err(zbus::fdo::Error::AccessDenied(
                    "caller credentials unavailable".to_owned(),
                ));
            }
        };

        let now = Instant::now();
        let pid = peer.pid.unwrap_or(0);
        let app = if pid == 0 {
            peer.unique_name.clone()
        } else {
            let fallback = peer.unique_name.clone();
            self.exec
                .blocking("gpu.proc_comm", move || read_proc_comm(pid, &fallback))
                .await
                .unwrap_or_else(|_| peer.unique_name.clone())
        };

        let changed_decision = {
            let mut st = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);

            if peer.uid != st.expected_uid {
                st.counters.inc_report_rejected();
                if st.rate_limiter.mark_abuse_warned(&peer.unique_name) {
                    tracing::warn!(
                        caller = %peer.unique_name,
                        uid = peer.uid,
                        expected_uid = st.expected_uid,
                        "rejected Report from foreign uid"
                    );
                }
                return Err(zbus::fdo::Error::AccessDenied(
                    "Report requires session owner uid".to_owned(),
                ));
            }

            if !st.rate_limiter.check_and_record(&peer.unique_name, now) {
                st.counters.inc_report_rejected();
                if st.rate_limiter.mark_abuse_warned(&peer.unique_name) {
                    tracing::warn!(
                        caller = %peer.unique_name,
                        "rejected Report exceeding 4 calls/s rate limit"
                    );
                }
                return Err(zbus::fdo::Error::LimitsExceeded(
                    "Report rate limit exceeded (4 calls/s)".to_owned(),
                ));
            }

            let req = match validate_report_args(gpu, state, detail) {
                Ok(r) => r,
                Err(msg) => {
                    st.counters.inc_report_rejected();
                    if st.rate_limiter.mark_abuse_warned(&peer.unique_name) {
                        tracing::warn!(
                            caller = %peer.unique_name,
                            reason = %msg,
                            "rejected invalid Report arguments"
                        );
                    }
                    return Err(zbus::fdo::Error::InvalidArgs(msg));
                }
            };

            if req.state == ProcessState::Pinned {
                st.counters.inc_pinned();
            }

            let record = ProcessRecord {
                pid,
                app: app.clone(),
                gpu: req.gpu,
                state: req.state,
            };

            if !st.publishing.load(Ordering::Acquire) {
                st.processes
                    .upsert_without_counting(peer.unique_name.clone(), record);
                return Ok(());
            }

            let current_gen = st.policy.current().generation;
            let count_failure = st
                .processes
                .upsert(peer.unique_name.clone(), record, current_gen);

            if count_failure {
                match st.policy.report_process_state(req.gpu, req.state, now) {
                    PolicyOutput::Changed(dec) => {
                        let ticket = st.enqueue_persist(dec.clone());
                        st.counters.inc_switches();
                        Some((dec, ticket))
                    }
                    PolicyOutput::Pending { .. } | PolicyOutput::Unchanged => None,
                }
            } else {
                None
            }
        };

        if let Some((dec, ticket)) = changed_decision {
            ticket.wait(&self.exec).await;
            if let Err(err) = Self::emit_decision_changed(
                &emitter,
                dec.gpu.as_str(),
                dec.generation,
                dec.reason.as_str(),
            )
            .await
            {
                tracing::error!(
                    to_gpu = dec.gpu.as_str(),
                    generation = dec.generation,
                    reason = dec.reason.as_str(),
                    error = %err,
                    "failed to emit DecisionChanged after Report(Failed)"
                );
            }
        }

        Ok(())
    }

    #[zbus(signal, name = "DecisionChanged")]
    pub(crate) async fn emit_decision_changed(
        emitter: &SignalEmitter<'_>,
        gpu: &str,
        generation: u64,
        reason: &str,
    ) -> zbus::Result<()>;
}

pub(crate) const fn plan_source_kind_as_str(kind: PlanSourceKind) -> &'static str {
    match kind {
        PlanSourceKind::PowerProfilesDaemon => "ppd",
        PlanSourceKind::PlatformProfile => "platform_profile",
        PlanSourceKind::UPowerAc => "upower_ac",
    }
}

pub(crate) fn parse_plan_source_kind(raw: &str) -> Result<Option<PlanSourceKind>, GpuError> {
    match raw {
        "" => Ok(None),
        "ppd" => Ok(Some(PlanSourceKind::PowerProfilesDaemon)),
        "platform_profile" => Ok(Some(PlanSourceKind::PlatformProfile)),
        "upower_ac" => Ok(Some(PlanSourceKind::UPowerAc)),
        other => Err(GpuError::invalid_argument(format!(
            "unknown plan source: {other:?}"
        ))),
    }
}

/// Parse `Properties.GetAll("tech.moins.Ouro.Gpu1")` into a validated [`Gpu1Snapshot`].
pub(crate) fn parse_gpu1_props(props: &Props) -> Result<Gpu1Snapshot, GpuError> {
    let dec_str = get_string_prop(props, "Decision")?;
    let gpu = dec_str.parse::<GpuChoice>()?;

    let generation = get_u64_prop(props, "Generation")?;
    let reason = get_string_prop(props, "Reason")?.parse::<DecisionReason>()?;

    let plan_str = get_optional_string_prop(props, "Plan").unwrap_or_default();
    let plan = parse_power_plan(&plan_str)?;
    let plan_raw = get_optional_string_prop(props, "PlanRaw").unwrap_or_default();

    let source_str = get_optional_string_prop(props, "Source").unwrap_or_default();
    let source = parse_plan_source_kind(&source_str)?;

    let auto_switch = get_optional_bool_prop(props, "AutoSwitch").unwrap_or(false);

    let mut unusable = BTreeSet::new();
    if let Some(val) = props.get("Unusable") {
        let items: Vec<String> = Vec::<String>::try_from(val.clone()).map_err(|err| {
            GpuError::invalid_argument(format!("malformed Unusable property: {err}"))
        })?;
        for item in items {
            unusable.insert(item.parse::<GpuChoice>()?);
        }
    }

    let mut processes = Vec::new();
    if let Some(val) = props.get("Processes") {
        let rows: Vec<(u32, String, String, String)> =
            Vec::<(u32, String, String, String)>::try_from(val.clone()).map_err(|err| {
                GpuError::invalid_argument(format!("malformed Processes property: {err}"))
            })?;
        for (pid, app, p_gpu, p_state) in rows {
            processes.push(ProcessRecord {
                pid,
                app,
                gpu: p_gpu.parse::<GpuChoice>()?,
                state: p_state.parse::<ProcessState>()?,
            });
        }
    }

    Ok(Gpu1Snapshot {
        decision: Decision {
            gpu,
            generation,
            reason,
            plan,
            plan_raw,
            source,
            auto_switch,
            unusable,
        },
        processes,
    })
}

/// Parse a `DecisionChanged(s, t, s)` D-Bus signal message strictly.
pub(crate) fn parse_decision_changed_msg(
    msg: &zbus::message::Message,
) -> Result<DecisionChangedEvent, GpuError> {
    let (gpu_str, generation, reason_str): (String, u64, String) =
        msg.body().deserialize().map_err(|err| {
            GpuError::invalid_argument(format!("malformed DecisionChanged signal body: {err}"))
        })?;
    let gpu = gpu_str.parse::<GpuChoice>()?;
    let reason = reason_str.parse::<DecisionReason>()?;
    Ok(DecisionChangedEvent {
        gpu,
        generation,
        reason,
    })
}

fn get_string_prop(props: &Props, key: &str) -> Result<String, GpuError> {
    let val = props
        .get(key)
        .ok_or_else(|| GpuError::invalid_argument(format!("missing Gpu1 property {key:?}")))?;
    String::try_from(val.clone())
        .map_err(|err| GpuError::invalid_argument(format!("malformed {key} property: {err}")))
}

fn get_u64_prop(props: &Props, key: &str) -> Result<u64, GpuError> {
    let val = props
        .get(key)
        .ok_or_else(|| GpuError::invalid_argument(format!("missing Gpu1 property {key:?}")))?;
    u64::try_from(val)
        .map_err(|err| GpuError::invalid_argument(format!("malformed {key} property: {err}")))
}

fn get_optional_string_prop(props: &Props, key: &str) -> Option<String> {
    props
        .get(key)
        .and_then(|v| String::try_from(v.clone()).ok())
}

fn get_optional_bool_prop(props: &Props, key: &str) -> Option<bool> {
    props.get(key).and_then(|v| bool::try_from(v).ok())
}
