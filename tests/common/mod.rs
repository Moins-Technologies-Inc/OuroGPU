#![allow(dead_code)]

use ouro_config::{ConfigDirs, OpenOptions, Registry, Store};
use ouro_ipc::{Bus, BusKind, IpcConfig};
use ouro_render::config::{RenderConfig, SwitchVisiblePolicy};
use ouro_system::power::{PlanReading, PlanSource, PlanSourceKind, PowerEvent, PowerPlan};
use ouro_system::{AbsentReason, SystemError};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tempfile::TempDir;
use tokio::sync::mpsc;

/// Hermetic `PlanSource` test double (used until `OuroTest#8` merges).
#[derive(Clone, Debug)]
pub struct FakePlanSource {
    state: Arc<RwLock<FakePlanState>>,
    tx: mpsc::UnboundedSender<PowerEvent>,
}

#[derive(Debug)]
struct FakePlanState {
    reading: Option<PlanReading>,
    source: Option<PlanSourceKind>,
    has_battery: bool,
}

impl FakePlanSource {
    pub fn new(
        initial_plan: Option<PowerPlan>,
        raw: &str,
        source: Option<PlanSourceKind>,
        has_battery: bool,
    ) -> (Self, mpsc::UnboundedReceiver<PowerEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let reading = source.map(|src| PlanReading {
            plan: initial_plan,
            raw: raw.into(),
            source: src,
        });
        let this = Self {
            state: Arc::new(RwLock::new(FakePlanState {
                reading,
                source,
                has_battery,
            })),
            tx,
        };
        (this, rx)
    }

    pub fn set_plan(&self, plan: Option<PowerPlan>, raw: &str) {
        let reading = {
            let mut guard = self
                .state
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let src = guard.source.unwrap_or(PlanSourceKind::PlatformProfile);
            let r = PlanReading {
                plan,
                raw: raw.into(),
                source: src,
            };
            guard.reading = Some(r.clone());
            r
        };
        drop(self.tx.send(PowerEvent::Plan(reading)));
    }

    pub fn set_on_battery(&self, on_battery: bool) {
        drop(self.tx.send(PowerEvent::OnBattery(on_battery)));
    }

    pub fn emit_resume(&self, new_plan: Option<PowerPlan>, raw: &str) {
        self.set_reading_silently(new_plan, raw);
        drop(self.tx.send(PowerEvent::PrepareForSleep(false)));
    }

    pub fn set_reading_silently(&self, new_plan: Option<PowerPlan>, raw: &str) {
        let mut guard = self
            .state
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let src = guard.source.unwrap_or(PlanSourceKind::PlatformProfile);
        guard.reading = Some(PlanReading {
            plan: new_plan,
            raw: raw.into(),
            source: src,
        });
    }
}

/// `PlanSource` test double that performs a real synchronous `ouro_ipc::Bus::name_has_owner`
/// call inside `current()`, mirroring production `PowerBackend::current()` (R10).
#[derive(Clone)]
pub struct BusUsingPlanSource {
    inner: FakePlanSource,
    bus: Bus,
    reentrant_errors: Arc<AtomicUsize>,
    async_worker_calls: Arc<AtomicUsize>,
}

impl BusUsingPlanSource {
    pub fn new(
        bus: Bus,
        initial_plan: Option<PowerPlan>,
        raw: &str,
        source: Option<PlanSourceKind>,
        has_battery: bool,
    ) -> (Self, mpsc::UnboundedReceiver<PowerEvent>) {
        let (inner, rx) = FakePlanSource::new(initial_plan, raw, source, has_battery);
        (
            Self {
                inner,
                bus,
                reentrant_errors: Arc::new(AtomicUsize::new(0)),
                async_worker_calls: Arc::new(AtomicUsize::new(0)),
            },
            rx,
        )
    }

    pub fn set_reading_silently(&self, new_plan: Option<PowerPlan>, raw: &str) {
        self.inner.set_reading_silently(new_plan, raw);
    }

    pub fn emit_resume(&self, new_plan: Option<PowerPlan>, raw: &str) {
        self.inner.emit_resume(new_plan, raw);
    }

    pub fn reentrant_errors(&self) -> usize {
        self.reentrant_errors.load(Ordering::Acquire)
    }

    pub fn async_worker_calls(&self) -> usize {
        self.async_worker_calls.load(Ordering::Acquire)
    }
}

impl PlanSource for BusUsingPlanSource {
    fn current(&self) -> Result<PlanReading, SystemError> {
        if ouro_runtime::on_async_worker() {
            self.async_worker_calls.fetch_add(1, Ordering::AcqRel);
        }
        if let Err(err) = self.bus.name_has_owner("org.freedesktop.DBus") {
            if matches!(err, ouro_ipc::IpcError::Reentrant { .. }) {
                self.reentrant_errors.fetch_add(1, Ordering::AcqRel);
            }
            return Err(SystemError::Absent {
                what: "bus_using_plan_source",
                reason: AbsentReason::NoDevice,
            });
        }
        self.inner.current()
    }

    fn active_source(&self) -> Option<PlanSourceKind> {
        self.inner.active_source()
    }

    fn has_system_battery(&self) -> Result<bool, SystemError> {
        self.inner.has_system_battery()
    }
}

impl PlanSource for FakePlanSource {
    fn current(&self) -> Result<PlanReading, SystemError> {
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.reading.clone().ok_or(SystemError::Absent {
            what: "fake_plan_source",
            reason: AbsentReason::NoDevice,
        })
    }

    fn active_source(&self) -> Option<PlanSourceKind> {
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.source
    }

    fn has_system_battery(&self) -> Result<bool, SystemError> {
        let guard = self
            .state
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(guard.has_battery)
    }
}

pub fn fast_ipc_config(method_timeout_ms: u32) -> IpcConfig {
    let mut cfg = IpcConfig::default();
    cfg.set_method_timeout_ms(method_timeout_ms);
    cfg
}

pub fn connect_test_bus(address: &str, method_timeout_ms: u32) -> Bus {
    let ex = ouro_test::exec();
    let cfg = fast_ipc_config(method_timeout_ms);
    Bus::connect(ex, BusKind::Address(address.to_owned()), &cfg)
        .expect("connect Bus to private TestBus")
}

pub fn switchable_render_config(
    debounce_ms: u32,
    switch_visible: SwitchVisiblePolicy,
    defer_max_s: u32,
) -> RenderConfig {
    switchable_render_config_with_retry(debounce_ms, switch_visible, defer_max_s, 1)
}

pub fn switchable_render_config_with_retry(
    debounce_ms: u32,
    switch_visible: SwitchVisiblePolicy,
    defer_max_s: u32,
    relaunch_retries: u8,
) -> RenderConfig {
    let tmp = TempDir::new().expect("tempdir for RenderConfig");
    let registry = Registry::builder()
        .with::<RenderConfig>()
        .build()
        .expect("RenderConfig registry");
    let visible_str = match switch_visible {
        SwitchVisiblePolicy::Defer => "defer",
        SwitchVisiblePolicy::Relaunch => "relaunch",
    };
    let mut dirs = ConfigDirs::under(tmp.path());
    dirs.env.push((
        "OURO_CONFIG__RENDER__AUTO_SWITCH".to_owned(),
        "true".to_owned(),
    ));
    dirs.env.push((
        "OURO_CONFIG__RENDER__AUTO_SWITCH_ON_AC".to_owned(),
        "false".to_owned(),
    ));
    dirs.env.push((
        "OURO_CONFIG__RENDER__SWITCH_DEBOUNCE_MS".to_owned(),
        debounce_ms.to_string(),
    ));
    dirs.env.push((
        "OURO_CONFIG__RENDER__SWITCH_VISIBLE".to_owned(),
        visible_str.to_owned(),
    ));
    dirs.env.push((
        "OURO_CONFIG__RENDER__SWITCH_DEFER_MAX_S".to_owned(),
        defer_max_s.to_string(),
    ));
    dirs.env.push((
        "OURO_CONFIG__RENDER__GPU__RETRY__RELAUNCH".to_owned(),
        relaunch_retries.to_string(),
    ));
    let opts = OpenOptions::user(ouro_config::app_name!("ouro-gpu-test"), dirs);
    let (store, _warnings) = Store::open(&opts, &registry).expect("open RenderConfig store");
    (*store.get::<RenderConfig>().expect("get RenderConfig")).clone()
}

pub fn wait_until(timeout: Duration, mut pred: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    pred()
}
