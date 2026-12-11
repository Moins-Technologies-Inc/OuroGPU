//! `GpuClient` relaunch-at-idle, defer/relaunch policy, reconciliation, and hand-off tests (`CORE-002` acceptance 11).

mod common;

use common::{
    FakePlanSource, connect_test_bus, switchable_render_config,
    switchable_render_config_with_retry, wait_until,
};
use ouro_gpu::{
    GpuChoice, GpuClient, GpuClientConfig, GpuService, GpuServiceConfig, IntegratedVendor,
    ProcessState, cleanup_stale_handoff, handoff_path,
};
use ouro_render::config::SwitchVisiblePolicy;
use ouro_runtime::RelaunchError;
use ouro_runtime::child_env::LAUNCH_MARKER;
use ouro_runtime::error::Trace;
use ouro_system::power::{PlanSourceKind, PowerPlan};
use ouro_test::dbus::TestBus;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn decision_changed_schedules_relaunch_at_idle_and_respects_defer_policy() {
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
        Arc::new(plan_src.clone()),
        rx,
        GpuServiceConfig {
            app_name: "owner".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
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

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "control-center".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: false,
            integrated_vendor: Some(IntegratedVendor::Intel),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
        },
    )
    .expect("create client");

    plan_src.set_plan(Some(PowerPlan::PowerSaver), "low-power");
    assert!(wait_until(Duration::from_secs(2), || {
        client.poll_events(Instant::now());
        client
            .last_decision()
            .is_some_and(|d| d.gpu == GpuChoice::Integrated)
    }));

    // Busy (visible surface) under Defer -> returns None and marks deferred.
    let now = Instant::now();
    assert!(client.pending_relaunch(false, now).is_none());
    assert!(client.metrics().deferred >= 1);

    // Idle -> returns RelaunchRequest with expected env vars and handoff path.
    let req = client
        .pending_relaunch(true, now)
        .expect("idle client must get RelaunchRequest");
    assert_eq!(req.target_gpu(), GpuChoice::Integrated);
    assert_eq!(
        req.handoff_path(),
        handoff_path(dir.path(), "control-center").expect("handoff path")
    );

    let mut captured_env: Vec<(String, String)> = Vec::new();
    client
        .relaunch_with(req, |vars| {
            captured_env = vars
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            Ok(())
        })
        .expect("fake relaunch succeeds");

    assert!(
        captured_env
            .iter()
            .any(|(k, v)| k == "VK_LOADER_DRIVERS_SELECT" && v == "intel_icd*")
    );
    assert!(captured_env.iter().any(|(k, _)| k == LAUNCH_MARKER));

    service.stop();
}

#[test]
fn switch_visible_relaunch_forces_relaunch_after_defer_max_s() {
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
        Arc::new(plan_src.clone()),
        rx,
        GpuServiceConfig {
            app_name: "owner".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Relaunch, 10),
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

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "visible-app".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: false,
            integrated_vendor: Some(IntegratedVendor::Intel),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Relaunch, 10),
            runtime_dir: dir.path().to_path_buf(),
        },
    )
    .expect("create client");

    plan_src.set_plan(Some(PowerPlan::PowerSaver), "low-power");
    assert!(wait_until(Duration::from_secs(2), || {
        client.poll_events(Instant::now());
        client
            .last_decision()
            .is_some_and(|d| d.gpu == GpuChoice::Integrated)
    }));

    let t0 = Instant::now();
    assert!(client.pending_relaunch(false, t0).is_none());
    assert!(
        client
            .pending_relaunch(false, t0 + Duration::from_secs(5))
            .is_none()
    );
    let forced = client
        .pending_relaunch(false, t0 + Duration::from_secs(10))
        .expect("relaunch must be forced after switch_defer_max_s");
    assert_eq!(forced.target_gpu(), GpuChoice::Integrated);

    service.stop();
}

#[test]
fn pinned_client_never_relaunches() {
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
        Arc::new(plan_src.clone()),
        rx,
        GpuServiceConfig {
            app_name: "owner".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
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

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "pinned-app".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: true,
            integrated_vendor: Some(IntegratedVendor::Intel),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
        },
    )
    .expect("create client");

    plan_src.set_plan(Some(PowerPlan::PowerSaver), "low-power");
    assert!(wait_until(Duration::from_secs(2), || {
        client.poll_events(Instant::now());
        client
            .last_decision()
            .is_some_and(|d| d.gpu == GpuChoice::Integrated)
    }));

    assert!(client.pending_relaunch(true, Instant::now()).is_none());
    service.stop();
}

#[test]
fn sysfs_start_reconciliation_relaunches_at_most_once_per_generation() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let (plan_src, rx) = FakePlanSource::new(
        Some(PowerPlan::PowerSaver),
        "low-power",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );
    let service = GpuService::start(
        connect_test_bus(&test_bus.address, 1500),
        Arc::new(plan_src),
        rx,
        GpuServiceConfig {
            app_name: "owner".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path.clone(),
            expected_uid: None,
            self_gpu: GpuChoice::Integrated,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start service");
    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));

    // Case A: sysfs decided Discrete, D-Bus owner says Integrated -> relaunches once for generation 0.
    let mut mismatch = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "mismatch-app".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: true,
            pinned: false,
            integrated_vendor: Some(IntegratedVendor::Intel),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
        },
    )
    .expect("create mismatch client");
    mismatch.read_remote_decision().expect("reconcile");
    let req = mismatch
        .pending_relaunch(true, Instant::now())
        .expect("mismatch must schedule one relaunch");
    assert_eq!(req.target_gpu(), GpuChoice::Integrated);
    mismatch
        .relaunch_with(req, |_| Ok(()))
        .expect("fake relaunch");
    // Re-reading the same generation must NOT schedule a second relaunch.
    mismatch.read_remote_decision().expect("re-read");
    assert!(mismatch.pending_relaunch(true, Instant::now()).is_none());

    // Case B: sysfs decided Integrated, D-Bus owner says Integrated -> 0 relaunches.
    let mut equal = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "equal-app".to_owned(),
            current_gpu: GpuChoice::Integrated,
            start_generation: 0,
            started_from_sysfs: true,
            pinned: false,
            integrated_vendor: Some(IntegratedVendor::Intel),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
        },
    )
    .expect("create equal client");
    equal.read_remote_decision().expect("reconcile equal");
    assert!(equal.pending_relaunch(true, Instant::now()).is_none());

    service.stop();
}

#[test]
fn relaunch_retries_up_to_config_limit_then_reports_failed() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let cfg = switchable_render_config_with_retry(0, SwitchVisiblePolicy::Defer, 600, 1);

    let (plan_src, rx) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );
    let service = GpuService::start(
        connect_test_bus(&test_bus.address, 1500),
        Arc::new(plan_src.clone()),
        rx,
        GpuServiceConfig {
            app_name: "owner".to_owned(),
            render_config: cfg.clone(),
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

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "retry-app".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: false,
            integrated_vendor: Some(IntegratedVendor::Intel),
            render_config: cfg,
            runtime_dir: dir.path().to_path_buf(),
        },
    )
    .expect("create client");

    plan_src.set_plan(Some(PowerPlan::PowerSaver), "low-power");
    assert!(wait_until(Duration::from_secs(2), || {
        client.poll_events(Instant::now());
        client
            .last_decision()
            .is_some_and(|d| d.gpu == GpuChoice::Integrated)
    }));

    // Attempt 1 fails -> still pending for 1 retry.
    let req1 = client
        .pending_relaunch(true, Instant::now())
        .expect("attempt 1");
    let err1 = client.relaunch_with(req1, |_| {
        Err(RelaunchError::Exec {
            source: std::io::Error::from(std::io::ErrorKind::NotFound),
            trace: Trace::capture(),
        })
    });
    assert!(err1.is_err());

    // Attempt 2 (retry 1) fails -> retries exhausted, reports Failed, clears pending.
    let req2 = client
        .pending_relaunch(true, Instant::now())
        .expect("retry 1 should be pending");
    let err2 = client.relaunch_with(req2, |_| {
        Err(RelaunchError::Exec {
            source: std::io::Error::from(std::io::ErrorKind::NotFound),
            trace: Trace::capture(),
        })
    });
    assert!(err2.is_err());
    assert!(
        client.pending_relaunch(true, Instant::now()).is_none(),
        "pending relaunch must clear after retry exhaustion"
    );

    service.stop();
}

#[test]
fn stale_handoff_file_is_deleted_and_current_is_kept() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = handoff_path(dir.path(), "control-center").expect("handoff path");
    std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");

    std::fs::write(&path, "generation=2\npage=power\n").expect("write stale");
    assert!(cleanup_stale_handoff(&path, 3).expect("cleanup stale"));
    assert!(!path.exists(), "stale handoff file must be deleted");

    std::fs::write(&path, "generation=3\npage=power\n").expect("write current");
    assert!(!cleanup_stale_handoff(&path, 3).expect("keep current"));
    assert!(
        path.exists(),
        "current generation handoff file must be kept"
    );
}

#[test]
fn non_sysfs_client_does_not_relaunch_for_start_generation_but_relaunches_for_next() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    // Seed decision file at (Discrete, generation 5).
    ouro_gpu::write_decision_file(
        &decision_path,
        &ouro_gpu::DecisionFile {
            decision: GpuChoice::Discrete,
            generation: 5,
            reason: ouro_gpu::DecisionReason::Plan,
            plan: Some(PowerPlan::Performance),
            plan_raw: "performance".to_owned(),
            unusable: std::collections::BTreeSet::new(),
        },
    )
    .expect("seed decision file gen 5");

    let (plan_src, rx) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );
    let service = GpuService::start(
        connect_test_bus(&test_bus.address, 1500),
        Arc::new(plan_src.clone()),
        rx,
        GpuServiceConfig {
            app_name: "owner-gen5".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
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
    assert_eq!(service.current_decision().generation, 5);
    assert_eq!(service.current_decision().gpu, GpuChoice::Discrete);

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "fallback-app".to_owned(),
            current_gpu: GpuChoice::Integrated,
            start_generation: 5,
            started_from_sysfs: false,
            pinned: false,
            integrated_vendor: Some(IntegratedVendor::Intel),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
        },
    )
    .expect("create client");

    // Remote decision (Discrete, generation 5) matches start_generation -> must NOT relaunch.
    let d5 = client
        .read_remote_decision()
        .expect("read gen 5")
        .expect("some decision");
    assert_eq!(d5.gpu, GpuChoice::Discrete);
    assert_eq!(d5.generation, 5);
    assert!(
        client.pending_relaunch(true, Instant::now()).is_none(),
        "non-sysfs client must NOT relaunch for its own start_generation=5"
    );

    // Advance service to generation 6 (Integrated) and then generation 7 (Discrete), or test
    // generation 6 via a client on Discrete with start_generation=5.
    let mut client_gen6 = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "fallback-app-gen6".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 5,
            started_from_sysfs: false,
            pinned: false,
            integrated_vendor: Some(IntegratedVendor::Intel),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
        },
    )
    .expect("create client_gen6");

    // Switch to PowerSaver -> generation 6 (Integrated).
    plan_src.set_plan(Some(PowerPlan::PowerSaver), "low-power");
    assert!(wait_until(Duration::from_secs(2), || {
        client_gen6.poll_events(Instant::now());
        client_gen6
            .last_decision()
            .is_some_and(|d| d.gpu == GpuChoice::Integrated && d.generation == 6)
    }));
    let req6 = client_gen6
        .pending_relaunch(true, Instant::now())
        .expect("generation 6 must schedule relaunch");
    assert_eq!(req6.target_gpu(), GpuChoice::Integrated);
    assert_eq!(req6.generation(), 6);

    // Switch back to Performance -> generation 7 (Discrete) schedules relaunch on `client`.
    plan_src.set_plan(Some(PowerPlan::Performance), "performance");
    assert!(wait_until(Duration::from_secs(2), || {
        client.poll_events(Instant::now());
        client
            .last_decision()
            .is_some_and(|d| d.gpu == GpuChoice::Discrete && d.generation == 7)
    }));
    let req7 = client
        .pending_relaunch(true, Instant::now())
        .expect("generation 7 must schedule relaunch");
    assert_eq!(req7.target_gpu(), GpuChoice::Discrete);
    assert_eq!(req7.generation(), 7);

    service.stop();
}

#[test]
fn cleanup_stale_handoff_rejects_symlink_fifo_and_oversized_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let ouro_dir = dir.path().join("ouro");
    std::fs::create_dir_all(&ouro_dir).expect("mkdir ouro");

    // 1. Absolute symlink -> must fail and leave both target and symlink untouched.
    let real_target = ouro_dir.join("real-target.handoff");
    std::fs::write(&real_target, "generation=1\n").expect("write target");
    let link_path = ouro_dir.join("symlink.handoff");
    std::os::unix::fs::symlink(&real_target, &link_path).expect("create symlink");
    let sym_res = cleanup_stale_handoff(&link_path, 5);
    assert!(
        sym_res.is_err(),
        "symlink handoff must be rejected, got {sym_res:?}"
    );
    assert!(real_target.exists(), "symlink target must not be deleted");

    // 1b. Same-directory relative symlink -> exercises NOFOLLOW / RESOLVE_NO_SYMLINKS
    // independently of RESOLVE_BENEATH.
    let rel_link_path = ouro_dir.join("rel-symlink.handoff");
    std::os::unix::fs::symlink("real-target.handoff", &rel_link_path)
        .expect("create relative symlink");
    let rel_sym_res = cleanup_stale_handoff(&rel_link_path, 5);
    assert!(
        rel_sym_res.is_err(),
        "relative symlink handoff must be rejected, got {rel_sym_res:?}"
    );
    assert!(
        real_target.exists(),
        "relative symlink target must not be deleted"
    );

    // 2. FIFO -> must fail immediately without blocking.
    let fifo_path = ouro_dir.join("fifo.handoff");
    let status = std::process::Command::new("/usr/bin/mkfifo")
        .arg(&fifo_path)
        .status()
        .expect("run mkfifo");
    assert!(status.success(), "mkfifo failed");
    let (tx, rx) = std::sync::mpsc::channel();
    let fifo_clone = fifo_path.clone();
    std::thread::spawn(move || {
        drop(tx.send(cleanup_stale_handoff(&fifo_clone, 5)));
    });
    let fifo_res = rx
        .recv_timeout(Duration::from_millis(500))
        .expect("cleanup_stale_handoff must not block on a FIFO");
    assert!(
        fifo_res.is_err(),
        "FIFO handoff must be rejected, got {fifo_res:?}"
    );
    assert!(fifo_path.exists(), "FIFO must not be unlinked");

    // 3. Oversized (>4096 bytes) file -> must fail and not unlink.
    let big_path = ouro_dir.join("big.handoff");
    let mut big_content = String::from("generation=1\n");
    big_content.push_str(&"x".repeat(5000));
    std::fs::write(&big_path, big_content).expect("write oversized handoff");
    let big_res = cleanup_stale_handoff(&big_path, 5);
    assert!(
        big_res.is_err(),
        "oversized (>4096 byte) handoff must be rejected, got {big_res:?}"
    );
    assert!(big_path.exists(), "oversized file must not be unlinked");
}
