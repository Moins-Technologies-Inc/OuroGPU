//! Zero-wakeup idle probe and `CORE-010` single-runtime tests (`CORE-002` acceptance 1 & 12).

mod common;

use common::{FakePlanSource, connect_test_bus, switchable_render_config, wait_until};
use ouro_gpu::{GpuChoice, GpuClient, GpuClientConfig, GpuService, GpuServiceConfig, ProcessState};
use ouro_render::config::SwitchVisiblePolicy;
use ouro_system::power::{PlanSourceKind, PowerPlan};
use ouro_test::dbus::TestBus;
use ouro_test::idle::{DriverAllowList, IdleProbeOptions, idle_probe_with_options};
use std::sync::Arc;
use std::time::Duration;

/// Acceptance 1 & 12 / CORE-010 R22: zero wakeups while idle and no second tokio runtime.
#[test]
fn idle_service_and_client_have_near_zero_wakeups_and_no_second_runtime() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let (plan_src, rx) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );
    let service = GpuService::start(
        connect_test_bus(&test_bus.address, 1500),
        Arc::new(plan_src),
        rx,
        GpuServiceConfig {
            app_name: "idle-owner".to_owned(),
            render_config: switchable_render_config(1500, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path.clone(),
            expected_uid: None,
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start service");
    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));

    let _client = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "idle-client".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: false,
            integrated_vendor: None,
            render_config: switchable_render_config(1500, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
            decision_file_path: decision_path,
        },
    )
    .expect("create client");

    // Check CORE-010 "no second runtime": no unregistered `tokio-runtime-w` threads exist in
    // `/proc/self/task/*/comm` (only `ouro-*` runtime threads and the test runner thread).
    let task_dir = std::fs::read_dir("/proc/self/task").expect("read /proc/self/task");
    let mut comms = Vec::new();
    for entry in task_dir.flatten() {
        if let Ok(comm) = std::fs::read_to_string(entry.path().join("comm")) {
            comms.push(comm.trim().to_owned());
        }
    }
    assert!(
        !comms.iter().any(|c| c.starts_with("tokio-runtime")),
        "found unauthorized second tokio runtime thread: {comms:?}"
    );
    assert!(
        !ouro_test::exec().threads().is_empty(),
        "ouro-runtime shared executor must be active"
    );

    // Idle wakeup probe: after settling, a 1-second idle window should have <= 2 wakeups/s
    // (ideally 0 on `ouro-async`; allow tiny test-harness noise from the test thread itself).
    let report = idle_probe_with_options(
        std::process::id(),
        Duration::from_secs(1),
        &DriverAllowList::default(),
        IdleProbeOptions {
            settle: Duration::from_millis(300),
            window_restarts: 1,
        },
    )
    .expect("idle_probe");

    let ouro_async_wakeups: u64 = report
        .threads
        .iter()
        .filter(|t| t.comm == "ouro-async")
        .map(|t| t.total)
        .sum();
    assert!(
        ouro_async_wakeups <= 2,
        "ouro-async had {ouro_async_wakeups} wakeups during 1s idle window (threads: {:?})",
        report.threads
    );

    service.stop();
}
