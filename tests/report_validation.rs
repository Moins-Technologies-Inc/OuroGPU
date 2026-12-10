//! `tech.moins.Ouro.Gpu1.Report` validation, uid, and rate-limit tests (`CORE-002` acceptance 2).

mod common;

use common::{FakePlanSource, connect_test_bus, switchable_render_config, wait_until};
use ouro_gpu::{
    DecisionReason, GPU_BUS_NAME, GPU1_IFACE, GPU1_PATH, GpuChoice, GpuClient, GpuClientConfig,
    GpuService, GpuServiceConfig, ProcessState, REPORT_MAX_DETAIL_BYTES,
};
use ouro_ipc::{CallOpts, IpcError, Target};
use ouro_render::config::SwitchVisiblePolicy;
use ouro_system::power::{PlanSourceKind, PowerPlan};
use ouro_test::dbus::TestBus;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn report_rejects_wrong_uid_with_access_denied() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let (plan_src, rx) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );
    let current_uid = rustix::process::getuid().as_raw();
    let owner_bus = connect_test_bus(&test_bus.address, 1500);
    let service = GpuService::start(
        owner_bus,
        Arc::new(plan_src),
        rx,
        GpuServiceConfig {
            app_name: "owner-app".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path,
            expected_uid: Some(current_uid.wrapping_add(1)),
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start GpuService");

    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));

    let caller_bus = connect_test_bus(&test_bus.address, 1500);
    let target = Target {
        dest: GPU_BUS_NAME,
        path: GPU1_PATH,
        iface: GPU1_IFACE,
        what: "gpu",
    };
    let err = caller_bus
        .call::<(&str, &str, &str), ()>(
            &target,
            "Report",
            &("discrete", "Ready", ""),
            CallOpts::DEFAULT,
        )
        .expect_err("wrong uid must be rejected");
    assert!(
        matches!(err, IpcError::Denied { .. }),
        "expected IpcError::Denied, got {err:?}"
    );
    assert!(service.metrics().report_rejected >= 1);

    service.stop();
}

#[test]
fn report_rate_limit_rejects_fifth_call_within_one_second() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let (plan_src, rx) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );
    let owner_bus = connect_test_bus(&test_bus.address, 1500);
    let service = GpuService::start(
        owner_bus,
        Arc::new(plan_src),
        rx,
        GpuServiceConfig {
            app_name: "owner-app".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path,
            expected_uid: None,
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start GpuService");

    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));

    let caller_bus = connect_test_bus(&test_bus.address, 1500);
    let target = Target {
        dest: GPU_BUS_NAME,
        path: GPU1_PATH,
        iface: GPU1_IFACE,
        what: "gpu",
    };

    for i in 0..4 {
        caller_bus
            .call::<(&str, &str, &str), ()>(
                &target,
                "Report",
                &("discrete", "Ready", ""),
                CallOpts::DEFAULT,
            )
            .unwrap_or_else(|e| panic!("call {i} within 4/s limit should succeed: {e:?}"));
    }

    let fifth = caller_bus
        .call::<(&str, &str, &str), ()>(
            &target,
            "Report",
            &("discrete", "Ready", ""),
            CallOpts::DEFAULT,
        )
        .expect_err("5th call in 1 second must return LimitsExceeded");
    assert!(
        matches!(fifth, IpcError::Limits { .. }),
        "expected IpcError::Limits, got {fifth:?}"
    );

    service.stop();
}

#[test]
fn report_rejects_oversized_detail_and_invalid_enums_with_invalid_args() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let (plan_src, rx) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );
    let owner_bus = connect_test_bus(&test_bus.address, 1500);
    let service = GpuService::start(
        owner_bus,
        Arc::new(plan_src),
        rx,
        GpuServiceConfig {
            app_name: "owner-app".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path,
            expected_uid: None,
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start GpuService");

    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));

    let target = Target {
        dest: GPU_BUS_NAME,
        path: GPU1_PATH,
        iface: GPU1_IFACE,
        what: "gpu",
    };

    // Use separate client buses so rate limit is not hit across the 3 invalid cases.
    let too_long = "x".repeat(REPORT_MAX_DETAIL_BYTES + 1);
    let bus1 = connect_test_bus(&test_bus.address, 1500);
    let err_len = bus1
        .call::<(&str, &str, &str), ()>(
            &target,
            "Report",
            &("discrete", "Ready", too_long.as_str()),
            CallOpts::DEFAULT,
        )
        .expect_err("257-byte detail must fail");
    assert!(
        matches!(err_len, IpcError::Remote { ref name, .. } if name == "org.freedesktop.DBus.Error.InvalidArgs"),
        "expected InvalidArgs for 257-byte detail, got {err_len:?}"
    );

    let bus2 = connect_test_bus(&test_bus.address, 1500);
    let err_gpu = bus2
        .call::<(&str, &str, &str), ()>(
            &target,
            "Report",
            &("quantum", "Ready", ""),
            CallOpts::DEFAULT,
        )
        .expect_err("invalid gpu must fail");
    assert!(
        matches!(err_gpu, IpcError::Remote { ref name, .. } if name == "org.freedesktop.DBus.Error.InvalidArgs"),
        "expected InvalidArgs for bad gpu, got {err_gpu:?}"
    );

    let bus3 = connect_test_bus(&test_bus.address, 1500);
    let err_state = bus3
        .call::<(&str, &str, &str), ()>(
            &target,
            "Report",
            &("discrete", "Exploded", ""),
            CallOpts::DEFAULT,
        )
        .expect_err("invalid state must fail");
    assert!(
        matches!(err_state, IpcError::Remote { ref name, .. } if name == "org.freedesktop.DBus.Error.InvalidArgs"),
        "expected InvalidArgs for bad state, got {err_state:?}"
    );

    service.stop();
}

#[test]
fn report_failed_marks_gpu_unusable_once_per_generation_and_ready_never_clears_it() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let (plan_src, rx) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );
    let owner_bus = connect_test_bus(&test_bus.address, 1500);
    let service = GpuService::start(
        owner_bus,
        Arc::new(plan_src),
        rx,
        GpuServiceConfig {
            app_name: "owner-app".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path.clone(),
            expected_uid: None,
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start GpuService");

    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));
    assert_eq!(service.current_decision().gpu, GpuChoice::Discrete);

    let client_bus = connect_test_bus(&test_bus.address, 1500);
    let mut client = GpuClient::new(
        client_bus,
        GpuClientConfig {
            app_name: "app-a".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: false,
            integrated_vendor: None,
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
            decision_file_path: decision_path,
        },
    )
    .expect("create GpuClient");

    client
        .send_report(GpuChoice::Discrete, ProcessState::Failed, "no adapter")
        .expect("send Failed report");

    assert!(wait_until(Duration::from_secs(2), || {
        service.current_decision().gpu == GpuChoice::Integrated
    }));
    let dec = service.current_decision();
    assert_eq!(dec.reason, DecisionReason::Unusable);
    assert!(dec.unusable.contains(&GpuChoice::Discrete));

    // A later Ready report for Discrete must NOT clear the unusable mark (R77-2).
    client
        .send_report(GpuChoice::Discrete, ProcessState::Ready, "")
        .expect("send Ready report");
    client.poll_events(Instant::now());
    std::thread::sleep(Duration::from_millis(80));
    assert_eq!(service.current_decision().gpu, GpuChoice::Integrated);
    assert!(
        service
            .current_decision()
            .unusable
            .contains(&GpuChoice::Discrete)
    );

    service.stop();
}
