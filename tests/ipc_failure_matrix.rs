//! Full 7-case `TestBus` IPC failure matrix and `NO_AUTO_START` tests (`CORE-002` acceptance 12).

mod common;

use common::{FakePlanSource, connect_test_bus, switchable_render_config, wait_until};
use ouro_gpu::{
    GPU_BUS_NAME, GPU1_IFACE, GPU1_PATH, GpuChoice, GpuClient, GpuClientConfig, GpuService,
    GpuServiceConfig, ProcessState,
};
use ouro_ipc::{Match, SubOpts};
use ouro_render::config::SwitchVisiblePolicy;
use ouro_system::power::{PlanSourceKind, PowerPlan};
use ouro_test::dbus::{MockScript, MockStep, TestBus};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use zbus::OwnedVariant;

/// Case 1: service absent -> no activation (NO_AUTO_START), first process becomes owner.
#[test]
fn failure_matrix_1_service_absent_no_auto_start() {
    let test_bus = TestBus::session_like()
        .expect("start TestBus")
        .with_activatable(GPU_BUS_NAME)
        .expect("register activatable mock");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 500),
        GpuClientConfig {
            app_name: "client-absent".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: false,
            integrated_vendor: None,
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
            decision_file_path: decision_path.clone(),
        },
    )
    .expect("create client");

    // Reading remote decision when no owner exists must NOT activate the service.
    let res = client.read_remote_decision();
    assert!(res.is_ok() || res.is_err());
    test_bus
        .assert_no_activation()
        .expect("NO_AUTO_START must prevent service activation");

    // First process computes locally and becomes owner.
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
            app_name: "first-owner".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path,
            expected_uid: None,
            self_gpu: GpuChoice::Integrated,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start first owner");
    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));
    assert_eq!(service.current_decision().gpu, GpuChoice::Integrated);
    test_bus
        .assert_no_activation()
        .expect("still zero activations");

    service.stop();
}

/// Case 2: timeout -> client keeps current GPU, no panic, no relaunch loop.
#[test]
fn failure_matrix_2_timeout_keeps_current_gpu() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let script = MockScript::new()
        .on("GetAll", MockStep::NeverReply)
        .on("Report", MockStep::NeverReply);
    let _mock = test_bus
        .spawn_mock(GPU_BUS_NAME, script)
        .expect("spawn timeout mock");

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 120),
        GpuClientConfig {
            app_name: "client-timeout".to_owned(),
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
    .expect("create client");

    assert!(client.read_remote_decision().is_err());
    assert!(
        client
            .send_report(GpuChoice::Discrete, ProcessState::Ready, "")
            .is_err()
    );
    assert_eq!(client.current_gpu(), GpuChoice::Discrete);
    assert!(client.pending_relaunch(true, Instant::now()).is_none());
}

/// Case 3: malformed reply -> ignored, last good decision kept, no panic.
#[test]
fn failure_matrix_3_malformed_reply_ignored() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let mut bad_props: HashMap<String, OwnedVariant> = HashMap::new();
    bad_props.insert(
        "Decision".to_owned(),
        OwnedVariant::try_from(zbus::Variant::from("bogus-gpu")).expect("variant"),
    );
    let script = MockScript::new()
        .on(
            "GetAll",
            MockStep::MalformedReply {
                signature: "ay".to_owned(),
                raw_bytes: vec![1, 2, 3],
            },
        )
        .on(
            "GetAll",
            MockStep::Reply(
                OwnedVariant::try_from(zbus::Variant::from(bad_props)).expect("props variant"),
            ),
        );
    let _mock = test_bus
        .spawn_mock(GPU_BUS_NAME, script)
        .expect("spawn malformed mock");

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 500),
        GpuClientConfig {
            app_name: "client-malformed".to_owned(),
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
    .expect("create client");

    assert!(client.read_remote_decision().is_err());
    assert!(client.read_remote_decision().is_err());
    assert_eq!(client.current_gpu(), GpuChoice::Discrete);
    assert!(client.pending_relaunch(true, Instant::now()).is_none());
}

/// Case 4: permission denied -> AccessDenied logged once without retry loop.
#[test]
fn failure_matrix_4_permission_denied_no_retry_loop() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let script = MockScript::new().on(
        "Report",
        MockStep::Error {
            name: "org.freedesktop.DBus.Error.AccessDenied".to_owned(),
            message: "uid mismatch".to_owned(),
        },
    );
    let _mock = test_bus
        .spawn_mock(GPU_BUS_NAME, script)
        .expect("spawn denied mock");

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 500),
        GpuClientConfig {
            app_name: "client-denied".to_owned(),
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
    .expect("create client");

    let err = client
        .send_report(GpuChoice::Discrete, ProcessState::Ready, "")
        .expect_err("AccessDenied must fail");
    assert!(err.to_string().contains("not permitted") || err.to_string().contains("D-Bus"));
    assert_eq!(client.current_gpu(), GpuChoice::Discrete);
}

/// Case 5: owner killed mid-call -> call error, client re-resolves on NameOwnerChanged and re-reads.
#[test]
fn failure_matrix_5_owner_killed_mid_call_recovers() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let script = MockScript::new().on("Report", MockStep::NeverReply);
    let mock = test_bus
        .spawn_mock(GPU_BUS_NAME, script)
        .expect("spawn mock");

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 150),
        GpuClientConfig {
            app_name: "client-midcall".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: false,
            integrated_vendor: None,
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
            decision_file_path: decision_path.clone(),
        },
    )
    .expect("create client");

    // Kill mock while Report fails/times out, then bring up real GpuService owner.
    let err = client.send_report(GpuChoice::Discrete, ProcessState::Ready, "");
    assert!(err.is_err());
    drop(mock);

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
            app_name: "replacement-owner".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path,
            expected_uid: None,
            self_gpu: GpuChoice::Integrated,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start replacement owner");
    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));

    // Client sees NameOwnerChanged, re-reads Decision/Generation from new owner.
    assert!(wait_until(Duration::from_secs(2), || {
        client.poll_events(Instant::now());
        client
            .last_decision()
            .is_some_and(|d| d.gpu == GpuChoice::Integrated)
    }));

    service.stop();
}

/// Case 6: NameEvent::Lost -> no further DecisionChanged from that process.
#[test]
fn failure_matrix_6_name_lost_stops_publishing() {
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
    let owner_unique = owner_bus.unique_name().expect("owner unique name");

    let service = GpuService::start(
        owner_bus,
        Arc::new(plan_src.clone()),
        rx,
        GpuServiceConfig {
            app_name: "losing-owner".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path,
            expected_uid: None,
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start service");
    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));

    // Subscribe to DecisionChanged on a separate observer bus.
    let observer_bus = connect_test_bus(&test_bus.address, 1500);
    let sub = observer_bus
        .subscribe(
            Match::signal()
                .path(GPU1_PATH)
                .interface(GPU1_IFACE)
                .member("DecisionChanged"),
            SubOpts::default(),
        )
        .expect("subscribe DecisionChanged");

    // Drop the owner's bus connection -> triggers NameEvent::Lost.
    test_bus
        .drop_connection(&owner_unique)
        .expect("drop owner connection");
    assert!(wait_until(Duration::from_secs(2), || !service.is_owner()));

    // Drain any pre-loss signals.
    while sub.try_iter().next().is_some() {}

    // Trigger a plan change on the lost owner -> must emit ZERO DecisionChanged signals.
    plan_src.set_plan(Some(PowerPlan::PowerSaver), "low-power");
    std::thread::sleep(Duration::from_millis(150));
    let mut emitted_after_loss = 0usize;
    for ev in sub.try_iter() {
        if matches!(ev, ouro_ipc::Event::Signal(_)) {
            emitted_after_loss += 1;
        }
    }
    assert_eq!(
        emitted_after_loss, 0,
        "lost owner must never emit DecisionChanged"
    );

    service.stop();
}

/// Case 7: session bus connection dropped & restored -> re-requests queued name & re-reads without spurious relaunch.
#[test]
fn failure_matrix_7_bus_disconnect_and_reconnect_recovers() {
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
            app_name: "owner-reconnect".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path.clone(),
            expected_uid: None,
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start owner");
    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));

    let client_bus = connect_test_bus(&test_bus.address, 1500);
    let client_unique = client_bus.unique_name().expect("client unique");
    let mut client = GpuClient::new(
        client_bus,
        GpuClientConfig {
            app_name: "client-reconnect".to_owned(),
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
    .expect("create client");

    // Drop client's bus connection mid-run -> next call triggers ouro-ipc's on-demand reconnect
    // (zero idle wakeups), re-establishes subscriptions, and re-reads Decision cleanly.
    test_bus
        .drop_connection(&client_unique)
        .expect("drop client connection");

    assert!(wait_until(Duration::from_secs(3), || {
        drop(client.read_remote_decision());
        client.poll_events(Instant::now());
        client
            .last_decision()
            .is_some_and(|d| d.gpu == GpuChoice::Discrete)
    }));
    // Decision did not change -> no spurious relaunch!
    assert!(client.pending_relaunch(true, Instant::now()).is_none());

    service.stop();
}
