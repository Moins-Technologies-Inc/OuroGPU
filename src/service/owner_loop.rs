//! Event-driven owner loop for [`super::GpuService`].

use super::ControlMsg;
use crate::dbus_iface::{GPU_BUS_NAME, GPU1_PATH, GPU1_VERSION, Gpu1Iface, OwnerSharedState};
use crate::decision_file::{DecisionFile, read_decision_file};
use crate::error::GpuError;
use crate::policy::PolicyOutput;
use crate::report::ProcessRecord;
use crate::types::{Decision, GpuChoice, ProcessState};
use futures_core::Stream;
use ouro_ipc::{
    Bus, CallOpts, Event, Match, NameEvent, NameGuard, NameMode, NameState, Served, SubOpts,
    Subscription,
};
use ouro_runtime::Timer;
use ouro_system::power::{PlanReading, PlanSource, PowerEvent};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc;

type EventStream = Pin<Box<dyn Stream<Item = Event> + Send>>;

pub(super) struct ActivationOutcome {
    pub(super) emit_changed: Option<Decision>,
    pub(super) pending_deadline: Option<Instant>,
}

pub(super) fn subscribe_peer_disconnects(bus: &Bus) -> Result<Subscription, GpuError> {
    Ok(bus.subscribe(
        Match::signal()
            .sender("org.freedesktop.DBus")
            .path("/org/freedesktop/DBus")
            .interface("org.freedesktop.DBus")
            .member("NameOwnerChanged"),
        SubOpts {
            queue_capacity: None,
            what: "gpu",
        },
    )?)
}

pub(super) fn apply_owner_activation_locked(
    bus: &Bus,
    st: &mut OwnerSharedState,
    reading: Option<PlanReading>,
    file: Option<DecisionFile>,
    app_name: &str,
    self_gpu: GpuChoice,
    self_state: ProcessState,
) -> (ActivationOutcome, Decision) {
    let unique = bus
        .unique_name()
        .unwrap_or_else(|| format!(":self.{}", std::process::id()));
    let now = Instant::now();
    let file_decision = file.as_ref().map(|f| f.decision);

    if let Some(ref persisted) = file {
        st.policy.adopt_decision_file(persisted);
    }

    let mut emit_changed: Option<Decision> = None;
    let mut pending_deadline: Option<Instant> = st.policy.pending_deadline();

    if let Some(r) = reading {
        match st.policy.on_plan_reading(r, now) {
            PolicyOutput::Changed(dec) => {
                emit_changed = Some(dec);
                pending_deadline = None;
            }
            PolicyOutput::Pending { deadline } => {
                pending_deadline = Some(deadline);
            }
            PolicyOutput::Unchanged => {}
        }
    }

    // Replay any `Report(Failed)` calls that arrived while queued (`!publishing`).
    let pending_failures = st.processes.failed_entries();
    for (peer_unique, failed_gpu) in pending_failures {
        let current_gen = st.policy.current().generation;
        if st.processes.mark_failure_counted(&peer_unique, current_gen)
            && let PolicyOutput::Changed(dec) =
                st.policy
                    .report_process_state(failed_gpu, ProcessState::Failed, now)
        {
            emit_changed = Some(dec);
            pending_deadline = None;
        }
    }

    if emit_changed.is_none()
        && file_decision.is_some_and(|prev_gpu| prev_gpu != st.policy.current().gpu)
    {
        emit_changed = Some(st.policy.current().clone());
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
    if emit_changed.is_some() {
        st.counters.inc_switches();
    }
    st.publishing.store(true, Ordering::Release);
    tracing::info!(
        gpu = dec.gpu.as_str(),
        generation = dec.generation,
        reason = dec.reason.as_str(),
        "GPU decision owner elected"
    );

    (
        ActivationOutcome {
            emit_changed,
            pending_deadline,
        },
        dec,
    )
}

pub(super) struct OwnerLoopState {
    exec: ouro_runtime::Exec,
    bus: Bus,
    guard: Option<NameGuard>,
    owner_watch: EventStream,
    peer_stream: Option<EventStream>,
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
    conn_stream: Option<zbus::MessageStream>,
    debounce_tx: mpsc::UnboundedSender<()>,
    debounce_rx: mpsc::UnboundedReceiver<()>,
    debounce_timer: Option<Timer>,
}

pub(super) struct OwnerLoopInit {
    pub(super) exec: ouro_runtime::Exec,
    pub(super) bus: Bus,
    pub(super) guard: NameGuard,
    pub(super) owner_watch: Subscription,
    pub(super) initial_peer_sub: Option<Subscription>,
    pub(super) plan_source: Arc<dyn PlanSource>,
    pub(super) power_events: mpsc::UnboundedReceiver<PowerEvent>,
    pub(super) control_rx: mpsc::UnboundedReceiver<ControlMsg>,
    pub(super) shared: Arc<Mutex<OwnerSharedState>>,
    pub(super) publishing: Arc<AtomicBool>,
    pub(super) name_state: Arc<Mutex<NameState>>,
    pub(super) app_name: String,
    pub(super) self_gpu: GpuChoice,
    pub(super) self_state: ProcessState,
    pub(super) active_served: Option<Served>,
    pub(super) active_conn: Option<zbus::Connection>,
}

impl OwnerLoopState {
    pub(super) fn new(init: OwnerLoopInit) -> Self {
        let (debounce_tx, debounce_rx) = mpsc::unbounded_channel();
        let is_owner = init.publishing.load(Ordering::Acquire);
        let conn_stream = if is_owner {
            init.active_conn.as_ref().map(zbus::MessageStream::from)
        } else {
            None
        };
        let peer_stream = init
            .initial_peer_sub
            .map(|sub| Box::pin(sub.into_stream()) as EventStream);
        Self {
            exec: init.exec,
            bus: init.bus,
            guard: Some(init.guard),
            owner_watch: Box::pin(init.owner_watch.into_stream()),
            peer_stream,
            plan_source: init.plan_source,
            power_events: init.power_events,
            control_rx: init.control_rx,
            shared: init.shared,
            publishing: init.publishing,
            name_state: init.name_state,
            app_name: init.app_name,
            self_gpu: init.self_gpu,
            self_state: init.self_state,
            active_served: init.active_served,
            active_conn: init.active_conn,
            conn_stream,
            debounce_tx,
            debounce_rx,
            debounce_timer: None,
        }
    }

    fn set_name_state(&self, next: NameState) {
        *self
            .name_state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = next;
    }

    fn arm_debounce(&mut self, deadline: Instant) {
        let delay = deadline.saturating_duration_since(Instant::now());
        let tx = self.debounce_tx.clone();
        self.debounce_timer = Some(self.exec.timer("gpu.debounce", delay, move || {
            if tx.send(()).is_err() {
                tracing::debug!("debounce channel closed before timer fired");
            }
        }));
    }

    async fn apply_activation_outcome(&mut self, outcome: ActivationOutcome) {
        if let Some(dec) = outcome.emit_changed {
            self.debounce_timer.take();
            if let Some(conn) = self.active_conn.as_ref() {
                emit_decision_changed(conn, &dec).await;
            }
        }
        if let Some(deadline) = outcome.pending_deadline {
            self.arm_debounce(deadline);
        }
    }

    async fn activate_owner(&mut self) {
        if self.publishing.load(Ordering::Acquire) {
            return;
        }
        let plan_source = Arc::clone(&self.plan_source);
        let reading = match self
            .exec
            .blocking("gpu.plan_read", move || plan_source.current())
            .await
        {
            Ok(Ok(r)) => Some(r),
            Ok(Err(err)) => {
                tracing::warn!(
                    error = %err,
                    "failed to read current power plan during owner activation"
                );
                None
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "plan read blocking task failed during owner activation"
                );
                None
            }
        };

        let decision_path = {
            let st = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.decision_file_path.clone()
        };
        let file = match self
            .exec
            .blocking("gpu.decision_read", move || {
                read_decision_file(&decision_path)
            })
            .await
        {
            Ok(Ok(f)) => f,
            Ok(Err(err)) => {
                tracing::warn!(
                    error = %err,
                    "failed to read gpu-decision file during owner activation"
                );
                None
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "decision file read blocking task failed during owner activation"
                );
                None
            }
        };

        if self.publishing.load(Ordering::Acquire)
            || self
                .guard
                .as_ref()
                .is_some_and(|g| g.state() == NameState::Lost)
        {
            return;
        }

        let (outcome, persist_ticket) = {
            let mut st = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let (outcome, dec) = apply_owner_activation_locked(
                &self.bus,
                &mut st,
                reading,
                file,
                &self.app_name,
                self.self_gpu,
                self.self_state,
            );
            let ticket = st.enqueue_persist(dec);
            (outcome, ticket)
        };

        persist_ticket.wait(&self.exec).await;
        self.set_name_state(NameState::Owner);
        if self.conn_stream.is_none() {
            self.conn_stream = self.active_conn.as_ref().map(zbus::MessageStream::from);
        }
        if self.peer_stream.is_none() {
            let bus = self.bus.clone();
            if let Ok(Ok(sub)) = self
                .exec
                .blocking("gpu.peer_sub", move || subscribe_peer_disconnects(&bus))
                .await
            {
                self.peer_stream = Some(Box::pin(sub.into_stream()));
            }
        }
        self.apply_activation_outcome(outcome).await;
    }

    fn deactivate_owner(&mut self) {
        let was_publishing = self.publishing.swap(false, Ordering::AcqRel);
        self.set_name_state(NameState::Lost);
        self.debounce_timer.take();
        self.conn_stream = None;
        self.peer_stream = None;
        drop(self.active_served.take());
        drop(self.active_conn.take());
        if was_publishing {
            let mut st = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.processes.clear();
            tracing::debug!("lost GPU decision ownership; stopped publishing");
        }
    }

    async fn sync_name_guard_events(&mut self) {
        let mut events = Vec::new();
        if let Some(ref guard) = self.guard {
            events.extend(guard.events().try_iter());
        }

        let mut saw_reconnected = false;
        for ev in events {
            match ev {
                Event::Name(NameEvent::Lost) => self.deactivate_owner(),
                Event::Name(NameEvent::Acquired) => self.activate_owner().await,
                Event::Reconnected => saw_reconnected = true,
                _ => {}
            }
        }

        if saw_reconnected {
            self.recover_after_reconnect().await;
            return;
        }

        let Some(current) = self.guard.as_ref().map(NameGuard::state) else {
            return;
        };
        self.set_name_state(current);
        match current {
            NameState::Lost => {
                if self.publishing.load(Ordering::Acquire) {
                    self.deactivate_owner();
                }
            }
            NameState::Owner => {
                if !self.publishing.load(Ordering::Acquire) {
                    self.activate_owner().await;
                }
            }
            NameState::InQueue => {}
        }
    }

    async fn recover_after_reconnect(&mut self) {
        self.deactivate_owner();
        let old_guard = self.guard.take();
        let bus = self.bus.clone();
        let shared = Arc::clone(&self.shared);
        let iface_exec = self.exec.clone();

        let rebound = self
            .exec
            .blocking("gpu.reconnect", move || -> Result<_, GpuError> {
                drop(old_guard);
                let iface = Gpu1Iface {
                    state: shared,
                    exec: iface_exec,
                };
                let served = bus.serve(GPU1_PATH, iface, GPU1_VERSION)?;
                let conn = bus.with(CallOpts::DEFAULT, |c| async move { Ok(c) })?;
                let guard = bus.own_name(GPU_BUS_NAME, NameMode::Queued)?;
                let peer_sub = if guard.state() == NameState::Owner {
                    Some(subscribe_peer_disconnects(&bus)?)
                } else {
                    None
                };
                Ok((served, conn, guard, peer_sub))
            })
            .await;

        match rebound {
            Ok(Ok((served, conn, guard, peer_sub))) => {
                let state_now = guard.state();
                self.active_served = Some(served);
                self.active_conn = Some(conn);
                self.guard = Some(guard);
                self.set_name_state(state_now);
                if state_now == NameState::Owner {
                    self.conn_stream = self.active_conn.as_ref().map(zbus::MessageStream::from);
                    self.peer_stream =
                        peer_sub.map(|sub| Box::pin(sub.into_stream()) as EventStream);
                    self.activate_owner().await;
                }
            }
            Ok(Err(err)) => {
                tracing::warn!(error = %err, "failed to re-acquire Gpu1 ownership after reconnect");
            }
            Err(err) => {
                tracing::warn!(error = %err, "reconnect recovery blocking task failed");
            }
        }
    }

    async fn handle_policy_output(&mut self, out: PolicyOutput) {
        if !self.publishing.load(Ordering::Acquire) {
            return;
        }
        match out {
            PolicyOutput::Changed(dec) => {
                self.debounce_timer.take();
                let ticket = {
                    let st = self
                        .shared
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let ticket = st.enqueue_persist(dec.clone());
                    st.counters.inc_switches();
                    ticket
                };
                ticket.wait(&self.exec).await;
                if let Some(conn) = self.active_conn.as_ref() {
                    emit_decision_changed(conn, &dec).await;
                }
            }
            PolicyOutput::Pending { deadline } => {
                self.arm_debounce(deadline);
            }
            PolicyOutput::Unchanged => {}
        }
    }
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

async fn next_optional_event(stream: &mut Option<EventStream>) -> Option<Event> {
    match stream.as_mut() {
        Some(s) => next_stream_item(s).await,
        None => std::future::pending().await,
    }
}

pub(super) async fn run_owner_loop(
    mut state: OwnerLoopState,
    initial_outcome: Option<ActivationOutcome>,
) {
    if let Some(outcome) = initial_outcome {
        state.apply_activation_outcome(outcome).await;
    }
    state.sync_name_guard_events().await;

    loop {
        tokio::select! {
            biased;

            Some(ctrl) = state.control_rx.recv() => {
                match ctrl {
                    ControlMsg::UpdateConfig(cfg) => {
                        let out = {
                            let mut st = state.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            st.policy.on_config_changed(cfg, Instant::now())
                        };
                        state.handle_policy_output(out).await;
                    }
                    ControlMsg::Shutdown(done) => {
                        state.publishing.store(false, Ordering::Release);
                        state.debounce_timer.take();
                        drop(state.conn_stream.take());
                        drop(state.peer_stream.take());
                        drop(state.active_served.take());
                        drop(state.active_conn.take());
                        drop(state.guard.take());
                        if done.send(()).is_err() {
                            tracing::debug!("GpuService shutdown caller dropped waiter");
                        }
                        return;
                    }
                }
            }

            Some(conn_item) = next_optional_msg(&mut state.conn_stream) => {
                match conn_item {
                    None | Some(Err(_)) => state.deactivate_owner(),
                    Some(Ok(_)) => state.sync_name_guard_events().await,
                }
            }

            Some(ev) = next_stream_item(&mut state.owner_watch) => {
                match ev {
                    Event::NameOwner { owner, .. } => {
                        state.sync_name_guard_events().await;
                        let my_unique = state.bus.unique_name();
                        let next_owner = owner.map(|s| s.into_string()).filter(|s| !s.is_empty());
                        if my_unique.is_some()
                            && my_unique == next_owner
                            && !state.publishing.load(Ordering::Acquire)
                        {
                            state.activate_owner().await;
                        } else if state.publishing.load(Ordering::Acquire)
                            && my_unique != next_owner
                        {
                            state.deactivate_owner();
                        }
                    }
                    Event::Reconnected => {
                        state.recover_after_reconnect().await;
                    }
                    _ => {
                        state.sync_name_guard_events().await;
                    }
                }
            }

            Some(ev) = next_optional_event(&mut state.peer_stream) => {
                if let Event::Signal(msg) = ev
                    && let Ok((name, old_owner, new_owner)) =
                        msg.body().deserialize::<(String, String, String)>()
                    && name.starts_with(':')
                    && new_owner.is_empty()
                    && !old_owner.is_empty()
                {
                    let mut st = state.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.processes.remove(&old_owner);
                    st.rate_limiter.remove(&old_owner);
                }
            }

            Some(power_ev) = state.power_events.recv() => {
                if state.guard.as_ref().is_some_and(|g| g.state() == NameState::Lost)
                    && state.publishing.load(Ordering::Acquire)
                {
                    state.deactivate_owner();
                }
                let out = match power_ev {
                    PowerEvent::Plan(reading) => {
                        let mut st = state.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        st.policy.on_plan_reading(reading, Instant::now())
                    }
                    PowerEvent::OnBattery(on_battery) => {
                        let mut st = state.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        st.policy.on_ac_changed(!on_battery, Instant::now())
                    }
                    PowerEvent::PrepareForSleep(false) => {
                        let plan_source = Arc::clone(&state.plan_source);
                        match state
                            .exec
                            .blocking("gpu.plan_read", move || plan_source.current())
                            .await
                        {
                            Ok(Ok(reading)) => {
                                let mut st = state
                                    .shared
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                st.policy.on_plan_reading(reading, Instant::now())
                            }
                            Ok(Err(err)) => {
                                tracing::warn!(
                                    error = %err,
                                    "failed to re-read power plan after PrepareForSleep(false)"
                                );
                                PolicyOutput::Unchanged
                            }
                            Err(err) => {
                                tracing::warn!(
                                    error = %err,
                                    "power plan read blocking task failed after PrepareForSleep(false)"
                                );
                                PolicyOutput::Unchanged
                            }
                        }
                    }
                    _ => PolicyOutput::Unchanged,
                };
                state.handle_policy_output(out).await;
            }

            Some(()) = state.debounce_rx.recv() => {
                state.debounce_timer = None;
                let out = {
                    let mut st = state.shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    st.policy.on_debounce_elapsed(Instant::now())
                };
                state.handle_policy_output(out).await;
            }

            else => {
                state.deactivate_owner();
                return;
            }
        }
    }
}
