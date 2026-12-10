//! Session-bus queued owner (`tech.moins.Ouro.Gpu`) and `ouro_runtime::Exec` event loop
//! (`CORE-002` §1, R14, R75-4, R77-2).

use crate::dbus_iface::{GPU_BUS_NAME, GPU1_PATH, GPU1_VERSION, Gpu1Iface, OwnerSharedState};
use crate::decision_file::read_decision_file;
use crate::error::GpuError;
use crate::metrics::{GpuCounters, GpuMetricsSnapshot};
use crate::policy::{Policy, PolicyOutput};
use crate::report::{ProcessRecord, ProcessTable, ReportRateLimiter};
use crate::types::{Decision, GpuChoice, ProcessState};
use futures_core::Stream;
use ouro_ipc::{
    Bus, CallOpts, Event, Match, NameEvent, NameGuard, NameMode, NameState, Served, SubOpts,
};
use ouro_render::config::RenderConfig;
use ouro_runtime::{Job, Timer};
use ouro_system::power::{PlanSource, PowerEvent};
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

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

enum ControlMsg {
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

        let initial_reading = plan_source.current().ok();
        let mut policy = Policy::new(
            config.render_config.clone(),
            config.switchable,
            config.initial_on_ac,
            initial_reading,
        );
        if let Ok(Some(file)) = read_decision_file(&config.decision_file_path) {
            policy.adopt_decision_file(&file);
        }

        let expected_uid = config
            .expected_uid
            .unwrap_or_else(|| rustix::process::getuid().as_raw());
        let counters = Arc::new(GpuCounters::default());
        let publishing = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(Mutex::new(OwnerSharedState {
            policy,
            processes: ProcessTable::default(),
            rate_limiter: ReportRateLimiter::default(),
            expected_uid,
            decision_file_path: config.decision_file_path.clone(),
            counters: Arc::clone(&counters),
            publishing: Arc::clone(&publishing),
        }));

        // Export `Gpu1` BEFORE requesting the queued name so the instant `dbus-daemon` transfers
        // `tech.moins.Ouro.Gpu` to a queued process, incoming client `Report` re-sends (R75-4)
        // never race `ObjectServer::at`. Signal emission and decision-file publication remain
        // strictly gated on `publishing == true` (set only on `NameEvent::Acquired`).
        let iface = Gpu1Iface {
            state: Arc::clone(&shared),
        };
        let active_served = Some(bus.serve(GPU1_PATH, iface, GPU1_VERSION)?);
        let active_conn = Some(bus.with(CallOpts::DEFAULT, |c| async move { Ok(c) })?);

        let guard = bus.own_name(GPU_BUS_NAME, NameMode::Queued)?;
        let initial_name_state = guard.state();
        let name_state = Arc::new(Mutex::new(initial_name_state));

        let peer_sub = bus.subscribe(
            Match::signal()
                .sender("org.freedesktop.DBus")
                .path("/org/freedesktop/DBus")
                .interface("org.freedesktop.DBus")
                .member("NameOwnerChanged"),
            SubOpts {
                queue_capacity: None,
                what: "gpu",
            },
        )?;

        if initial_name_state == NameState::Owner {
            activate_owner_state(
                &bus,
                &shared,
                &plan_source,
                &config.app_name,
                config.self_gpu,
                config.self_state,
            );
        }

        let (control_tx, control_rx) = mpsc::unbounded_channel();
        let shared_loop = Arc::clone(&shared);
        let publishing_loop = Arc::clone(&publishing);
        let name_state_loop = Arc::clone(&name_state);
        let exec_loop = exec.clone();

        let task = exec.async_spawn("gpu.owner", async move {
            run_owner_loop(OwnerLoopArgs {
                exec: exec_loop,
                bus,
                guard,
                peer_sub,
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
            })
            .await;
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

struct OwnerLoopArgs {
    exec: ouro_runtime::Exec,
    bus: Bus,
    guard: NameGuard,
    peer_sub: ouro_ipc::Subscription,
    plan_source: Arc<dyn PlanSource>,
    power_events: mpsc::UnboundedReceiver<PowerEvent>,
    control_rx: mpsc::UnboundedReceiver<ControlMsg>,
    shared: Arc<Mutex<OwnerSharedState>>,
    publishing: Arc<AtomicBool>,
    name_state: Arc<Mutex<NameState>>,
    app_name: String,
    self_gpu: GpuChoice,
    self_state: ProcessState,
    active_served: Option<Served>,
    active_conn: Option<zbus::Connection>,
}

fn activate_owner_state(
    bus: &Bus,
    shared: &Arc<Mutex<OwnerSharedState>>,
    plan_source: &Arc<dyn PlanSource>,
    app_name: &str,
    self_gpu: GpuChoice,
    self_state: ProcessState,
) {
    let reading = plan_source.current().ok();
    let unique = bus
        .unique_name()
        .unwrap_or_else(|| format!(":self.{}", std::process::id()));

    let mut st = shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(r) = reading {
        let _ = st.policy.on_plan_reading(r, Instant::now());
    }
    if let Ok(Some(file)) = read_decision_file(&st.decision_file_path) {
        st.policy.adopt_decision_file(&file);
    }
    let gen_val = st.policy.current().generation;
    let _ = st.processes.upsert(
        unique,
        ProcessRecord {
            pid: std::process::id(),
            app: app_name.to_owned(),
            gpu: self_gpu,
            state: self_state,
        },
        gen_val,
    );
    let dec = st.policy.current().clone();
    st.persist_decision_file(&dec);
    st.publishing.store(true, Ordering::Release);
    tracing::info!(
        gpu = dec.gpu.as_str(),
        generation = dec.generation,
        reason = dec.reason.as_str(),
        "GPU decision owner elected"
    );
}

async fn emit_decision_changed(conn: &zbus::Connection, dec: &Decision) {
    let server = conn.object_server();
    match server.interface::<_, Gpu1Iface>(GPU1_PATH).await {
        Ok(iface_ref) => {
            let emitter = iface_ref.signal_emitter();
            if let Err(err) = Gpu1Iface::emit_decision_changed(
                emitter,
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
                    "failed to emit DecisionChanged signal"
                );
            }
        }
        Err(err) => {
            tracing::debug!(error = %err, "Gpu1 interface not exported; skipped signal");
        }
    }
}

async fn next_stream_item<S: Stream + Unpin>(stream: &mut S) -> Option<S::Item> {
    std::future::poll_fn(|cx| Pin::new(&mut *stream).poll_next(cx)).await
}

async fn next_optional_msg(
    stream: &mut Option<zbus::MessageStream>,
) -> Option<Option<zbus::Result<zbus::Message>>> {
    match stream.as_mut() {
        Some(s) => Some(next_stream_item(s).await),
        None => std::future::pending().await,
    }
}

async fn run_owner_loop(mut args: OwnerLoopArgs) {
    let (debounce_tx, mut debounce_rx) = mpsc::unbounded_channel::<()>();
    let mut debounce_timer: Option<Timer> = None;
    let mut peer_stream = args.peer_sub.into_stream();
    // Monitor connection lifecycle (zero wakeups when idle; wakes immediately on disconnect/EOF
    // so `NameEvent::Lost` on connection drop stops publishing at once).
    let mut conn_stream: Option<zbus::MessageStream> =
        args.active_conn.as_ref().map(zbus::MessageStream::from);

    sync_name_guard_events(
        &args.bus,
        &args.guard,
        &args.shared,
        &args.publishing,
        &args.name_state,
        &args.plan_source,
        &args.app_name,
        args.self_gpu,
        args.self_state,
        &mut args.active_served,
        &mut args.active_conn,
        &mut conn_stream,
        &mut debounce_timer,
    );

    loop {
        tokio::select! {
            biased;

            Some(ctrl) = args.control_rx.recv() => {
                match ctrl {
                    ControlMsg::UpdateConfig(cfg) => {
                        let out = {
                            let mut st = args.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            st.policy.on_config_changed(cfg, Instant::now())
                        };
                        handle_policy_output(
                            out,
                            &args.exec,
                            &args.shared,
                            &args.publishing,
                            args.active_conn.as_ref(),
                            &debounce_tx,
                            &mut debounce_timer,
                        ).await;
                    }
                    ControlMsg::Shutdown(done) => {
                        args.publishing.store(false, Ordering::Release);
                        debounce_timer.take();
                        drop(conn_stream.take());
                        drop(args.active_served.take());
                        drop(args.active_conn.take());
                        drop(args.guard);
                        if done.send(()).is_err() {
                            tracing::debug!("GpuService shutdown caller dropped waiter");
                        }
                        return;
                    }
                }
            }

            Some(conn_item) = next_optional_msg(&mut conn_stream) => {
                match conn_item {
                    None | Some(Err(_)) => {
                        // Bus connection closed -> ownership lost immediately.
                        deactivate_owner(
                            &args.shared,
                            &args.publishing,
                            &args.name_state,
                            &mut args.active_served,
                            &mut args.active_conn,
                            &mut conn_stream,
                            &mut debounce_timer,
                        );
                    }
                    Some(Ok(_)) => {
                        sync_name_guard_events(
                            &args.bus,
                            &args.guard,
                            &args.shared,
                            &args.publishing,
                            &args.name_state,
                            &args.plan_source,
                            &args.app_name,
                            args.self_gpu,
                            args.self_state,
                            &mut args.active_served,
                            &mut args.active_conn,
                            &mut conn_stream,
                            &mut debounce_timer,
                        );
                    }
                }
            }

            Some(ev) = next_stream_item(&mut peer_stream) => {
                match ev {
                    Event::Signal(msg) => {
                        if let Ok((name, old_owner, new_owner)) =
                            msg.body().deserialize::<(String, String, String)>()
                        {
                            if name == GPU_BUS_NAME {
                                sync_name_guard_events(
                                    &args.bus,
                                    &args.guard,
                                    &args.shared,
                                    &args.publishing,
                                    &args.name_state,
                                    &args.plan_source,
                                    &args.app_name,
                                    args.self_gpu,
                                    args.self_state,
                                    &mut args.active_served,
                                    &mut args.active_conn,
                                    &mut conn_stream,
                                    &mut debounce_timer,
                                );
                                let my_unique = args.bus.unique_name();
                                if my_unique.as_deref() == Some(new_owner.as_str())
                                    && !args.publishing.load(Ordering::Acquire)
                                {
                                    activate_owner_state(
                                        &args.bus,
                                        &args.shared,
                                        &args.plan_source,
                                        &args.app_name,
                                        args.self_gpu,
                                        args.self_state,
                                    );
                                    *args
                                        .name_state
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner) =
                                        NameState::Owner;
                                } else if my_unique.as_deref() == Some(old_owner.as_str())
                                    && new_owner != old_owner
                                {
                                    deactivate_owner(
                                        &args.shared,
                                        &args.publishing,
                                        &args.name_state,
                                        &mut args.active_served,
                                        &mut args.active_conn,
                                        &mut conn_stream,
                                        &mut debounce_timer,
                                    );
                                }
                            } else if name.starts_with(':') && new_owner.is_empty() && !old_owner.is_empty() {
                                let mut st = args.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                                st.processes.remove(&old_owner);
                                st.rate_limiter.remove(&old_owner);
                            }
                        }
                    }
                    Event::Reconnected => {
                        deactivate_owner(
                            &args.shared,
                            &args.publishing,
                            &args.name_state,
                            &mut args.active_served,
                            &mut args.active_conn,
                            &mut conn_stream,
                            &mut debounce_timer,
                        );
                    }
                    _ => {
                        sync_name_guard_events(
                            &args.bus,
                            &args.guard,
                            &args.shared,
                            &args.publishing,
                            &args.name_state,
                            &args.plan_source,
                            &args.app_name,
                            args.self_gpu,
                            args.self_state,
                            &mut args.active_served,
                            &mut args.active_conn,
                            &mut conn_stream,
                            &mut debounce_timer,
                        );
                    }
                }
            }

            Some(power_ev) = args.power_events.recv() => {
                if args.guard.state() == NameState::Lost && args.publishing.load(Ordering::Acquire) {
                    deactivate_owner(
                        &args.shared,
                        &args.publishing,
                        &args.name_state,
                        &mut args.active_served,
                        &mut args.active_conn,
                        &mut conn_stream,
                        &mut debounce_timer,
                    );
                }
                let out = match power_ev {
                    PowerEvent::Plan(reading) => {
                        let mut st = args.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        st.policy.on_plan_reading(reading, Instant::now())
                    }
                    PowerEvent::OnBattery(on_battery) => {
                        let mut st = args.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        st.policy.on_ac_changed(!on_battery, Instant::now())
                    }
                    PowerEvent::PrepareForSleep(false) => {
                        if let Ok(reading) = args.plan_source.current() {
                            let mut st = args.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            st.policy.on_plan_reading(reading, Instant::now())
                        } else {
                            PolicyOutput::Unchanged
                        }
                    }
                    _ => PolicyOutput::Unchanged,
                };
                handle_policy_output(
                    out,
                    &args.exec,
                    &args.shared,
                    &args.publishing,
                    args.active_conn.as_ref(),
                    &debounce_tx,
                    &mut debounce_timer,
                ).await;
            }

            Some(()) = debounce_rx.recv() => {
                debounce_timer = None;
                let out = {
                    let mut st = args.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.policy.on_debounce_elapsed(Instant::now())
                };
                handle_policy_output(
                    out,
                    &args.exec,
                    &args.shared,
                    &args.publishing,
                    args.active_conn.as_ref(),
                    &debounce_tx,
                    &mut debounce_timer,
                ).await;
            }

            else => {
                deactivate_owner(
                    &args.shared,
                    &args.publishing,
                    &args.name_state,
                    &mut args.active_served,
                    &mut args.active_conn,
                    &mut conn_stream,
                    &mut debounce_timer,
                );
                return;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sync_name_guard_events(
    bus: &Bus,
    guard: &NameGuard,
    shared: &Arc<Mutex<OwnerSharedState>>,
    publishing: &Arc<AtomicBool>,
    name_state: &Arc<Mutex<NameState>>,
    plan_source: &Arc<dyn PlanSource>,
    app_name: &str,
    self_gpu: GpuChoice,
    self_state: ProcessState,
    active_served: &mut Option<Served>,
    active_conn: &mut Option<zbus::Connection>,
    conn_stream: &mut Option<zbus::MessageStream>,
    debounce_timer: &mut Option<Timer>,
) {
    let mut saw_acquired = false;
    let mut saw_lost = false;
    for ev in guard.events().try_iter() {
        if let Event::Name(ne) = ev {
            match ne {
                NameEvent::Acquired => saw_acquired = true,
                NameEvent::Lost => saw_lost = true,
            }
        }
    }
    let current = guard.state();
    *name_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = current;

    if saw_lost || current == NameState::Lost {
        deactivate_owner(
            shared,
            publishing,
            name_state,
            active_served,
            active_conn,
            conn_stream,
            debounce_timer,
        );
    } else if (saw_acquired || current == NameState::Owner) && !publishing.load(Ordering::Acquire) {
        activate_owner_state(bus, shared, plan_source, app_name, self_gpu, self_state);
        *name_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = NameState::Owner;
    }
}

fn deactivate_owner(
    shared: &Arc<Mutex<OwnerSharedState>>,
    publishing: &Arc<AtomicBool>,
    name_state: &Arc<Mutex<NameState>>,
    active_served: &mut Option<Served>,
    active_conn: &mut Option<zbus::Connection>,
    conn_stream: &mut Option<zbus::MessageStream>,
    debounce_timer: &mut Option<Timer>,
) {
    let was_publishing = publishing.swap(false, Ordering::AcqRel);
    *name_state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = NameState::Lost;
    debounce_timer.take();
    *conn_stream = None;
    drop(active_served.take());
    drop(active_conn.take());
    if was_publishing {
        let mut st = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.processes.clear();
        tracing::debug!("lost GPU decision ownership; stopped publishing");
    }
}

async fn handle_policy_output(
    out: PolicyOutput,
    exec: &ouro_runtime::Exec,
    shared: &Arc<Mutex<OwnerSharedState>>,
    publishing: &Arc<AtomicBool>,
    active_conn: Option<&zbus::Connection>,
    debounce_tx: &mpsc::UnboundedSender<()>,
    debounce_timer: &mut Option<Timer>,
) {
    if !publishing.load(Ordering::Acquire) {
        return;
    }
    match out {
        PolicyOutput::Changed(dec) => {
            debounce_timer.take();
            {
                let st = shared
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                st.persist_decision_file(&dec);
                st.counters.inc_switches();
            }
            if let Some(conn) = active_conn {
                emit_decision_changed(conn, &dec).await;
            }
        }
        PolicyOutput::Pending { deadline } => {
            let delay = deadline.saturating_duration_since(Instant::now());
            let tx = debounce_tx.clone();
            *debounce_timer = Some(exec.timer("gpu.debounce", delay, move || {
                if tx.send(()).is_err() {
                    tracing::debug!("debounce channel closed before timer fired");
                }
            }));
        }
        PolicyOutput::Unchanged => {}
    }
}
