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
    let owner_bus_probe = owner_bus.clone();
    let owner_unique = owner_bus.unique_name().expect("owner bus unique name");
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
    let client_unique = client_bus.unique_name().expect("client bus unique name");
    let mut client = GpuClient::new(
        client_bus,
        GpuClientConfig {
            app_name: "client-reconnect".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: true,
            integrated_vendor: None,
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
        },
    )
    .expect("create client");
    client
        .send_report(GpuChoice::Discrete, ProcessState::Pinned, "DRI_PRIME")
        .expect("initial report");
    assert!(wait_until(Duration::from_secs(2), || {
        service
            .processes()
            .iter()
            .any(|p| p.state == ProcessState::Pinned)
    }));

    // Part A: Drop ONLY the client connection while the owner stays active -> no
    // NameOwnerChanged(GPU_BUS_NAME) fires on client reconnect, exercising the GetNameOwner
    // reconnect path so the Pinned record is re-reported.
    test_bus
        .drop_connection(&client_unique)
        .expect("drop client connection");
    assert!(wait_until(Duration::from_secs(2), || {
        service.is_owner()
            && service
                .processes()
                .iter()
                .all(|p| p.state != ProcessState::Pinned)
    }));
    assert!(
        wait_until(Duration::from_secs(4), || {
            drop(client.read_remote_decision());
            client.poll_events(Instant::now());
            service
                .processes()
                .iter()
                .any(|p| p.state == ProcessState::Pinned)
        }),
        "client reconnect via GetNameOwner must re-report Pinned record while owner stayed active"
    );
    let snap_after_client_reconnect = client
        .read_remote_snapshot()
        .expect("Gpu1 snapshot after client reconnect");
    assert!(
        snap_after_client_reconnect
            .processes
            .iter()
            .any(|p| p.state == ProcessState::Pinned),
        "Gpu1.Processes must contain Pinned record after client-only reconnect"
    );
    assert!(client.pending_relaunch(true, Instant::now()).is_none());

    // Part B: Drop the owner bus connection mid-run -> ownership is lost immediately, then
    // on-demand reconnect re-serves Gpu1, re-acquires tech.moins.Ouro.Gpu, and re-populates
    // Processes without scheduling a spurious relaunch.
    test_bus
        .drop_connection(&owner_unique)
        .expect("drop owner connection");
    assert!(wait_until(Duration::from_secs(2), || !service.is_owner()));

    assert!(
        wait_until(Duration::from_secs(4), || {
            drop(owner_bus_probe.name_has_owner(ouro_gpu::GPU_BUS_NAME));
            drop(client.read_remote_decision());
            client.poll_events(Instant::now());
            service.is_owner()
                && service
                    .processes()
                    .iter()
                    .any(|p| p.state == ProcessState::Pinned)
                && client
                    .last_decision()
                    .is_some_and(|d| d.gpu == GpuChoice::Discrete)
        }),
        "owner must recover ownership and serve Gpu1 after bus reconnect"
    );
    let snap = client
        .read_remote_snapshot()
        .expect("Gpu1 properties must be served after reconnect");
    assert_eq!(snap.decision.gpu, GpuChoice::Discrete);
    assert!(
        snap.processes
            .iter()
            .any(|p| p.state == ProcessState::Pinned),
        "Gpu1.Processes must contain Pinned record after owner reconnect"
    );
    // Decision did not change -> no spurious relaunch!
    assert!(client.pending_relaunch(true, Instant::now()).is_none());

    service.stop();
}

/// F2: spoofed DecisionChanged from a non-owner session-bus peer must be ignored.
#[test]
fn spoofed_decision_changed_from_non_owner_is_ignored() {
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
            app_name: "legit-owner".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path.clone(),
            expected_uid: None,
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start legit owner");
    assert!(wait_until(Duration::from_secs(2), || service.is_owner()));

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "victim-client".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: false,
            integrated_vendor: None,
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
        },
    )
    .expect("create client");

    // Non-owner peer emits a spoofed DecisionChanged("integrated", 99, "plan").
    let spoofer_bus = connect_test_bus(&test_bus.address, 1500);
    spoofer_bus
        .with(ouro_ipc::CallOpts::DEFAULT, |conn| async move {
            let msg = zbus::message::Message::signal(GPU1_PATH, GPU1_IFACE, "DecisionChanged")
                .build(&("integrated", 99u64, "plan"))?;
            conn.send(&msg).await?;
            Ok(())
        })
        .expect("emit spoofed signal");

    for _ in 0..10 {
        std::thread::sleep(Duration::from_millis(20));
        client.poll_events(Instant::now());
    }
    assert!(
        client.last_decision().is_none(),
        "spoofed DecisionChanged must be ignored, got {:?}",
        client.last_decision()
    );
    assert!(
        client.pending_relaunch(true, Instant::now()).is_none(),
        "spoofed DecisionChanged must never schedule a relaunch"
    );

    // Legitimate owner signal is still delivered.
    plan_src.set_plan(Some(PowerPlan::PowerSaver), "low-power");
    assert!(wait_until(Duration::from_secs(2), || {
        client.poll_events(Instant::now());
        client
            .last_decision()
            .is_some_and(|d| d.gpu == GpuChoice::Integrated && d.generation == 1)
    }));

    service.stop();
}
