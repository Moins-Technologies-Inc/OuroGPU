//! Queued owner election, handover, `Processes` rebuild, and `Unusable` persistence tests (R75-4, R77-2).

mod common;

use common::{FakePlanSource, connect_test_bus, switchable_render_config, wait_until};
use ouro_gpu::{
    DecisionReason, GPU_BUS_NAME, GpuChoice, GpuClient, GpuClientConfig, GpuService,
    GpuServiceConfig, ProcessState, read_decision_file,
};
use ouro_ipc::NameState;
use ouro_render::config::SwitchVisiblePolicy;
use ouro_system::power::{PlanSourceKind, PowerPlan};
use ouro_test::dbus::{MockScript, MockStep, TestBus};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn queued_owner_handover_rebuilds_processes_within_one_second() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let (plan1, rx1) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );
    let (plan2, rx2) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );

    let owner1 = GpuService::start(
        connect_test_bus(&test_bus.address, 1500),
        Arc::new(plan1),
        rx1,
        GpuServiceConfig {
            app_name: "owner-1".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path.clone(),
            expected_uid: None,
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start owner1");
    assert!(wait_until(Duration::from_secs(2), || owner1.is_owner()));

    let owner2 = GpuService::start(
        connect_test_bus(&test_bus.address, 1500),
        Arc::new(plan2),
        rx2,
        GpuServiceConfig {
            app_name: "owner-2".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path.clone(),
            expected_uid: None,
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start owner2");
    assert_eq!(owner2.name_state(), NameState::InQueue);

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 1500),
        GpuClientConfig {
            app_name: "surviving-client".to_owned(),
            current_gpu: GpuChoice::Discrete,
            start_generation: 0,
            started_from_sysfs: false,
            pinned: true,
            integrated_vendor: None,
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            runtime_dir: dir.path().to_path_buf(),
            decision_file_path: decision_path,
        },
    )
    .expect("start client");
    client
        .send_report(GpuChoice::Discrete, ProcessState::Pinned, "DRI_PRIME")
        .expect("initial report");
    assert!(wait_until(Duration::from_secs(1), || {
        owner1
            .processes()
            .iter()
            .any(|p| p.state == ProcessState::Pinned)
    }));

    // Kill owner1 mid-test: owner2 must acquire and rebuild Processes from client's re-send within 1s (R75-4).
    let start = Instant::now();
    owner1.stop();

    assert!(wait_until(Duration::from_secs(1), || {
        client.poll_events(Instant::now());
        owner2.is_owner()
            && owner2
                .processes()
                .iter()
                .any(|p| p.state == ProcessState::Pinned)
    }));
    assert!(
        start.elapsed() <= Duration::from_secs(1),
        "handover Processes rebuild exceeded 1s"
    );

    owner2.stop();
}

#[test]
fn handover_preserves_unusable_from_decision_file_without_resends_until_plan_changes() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    let (plan1, rx1) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );
    let (plan2, rx2) = FakePlanSource::new(
        Some(PowerPlan::Performance),
        "performance",
        Some(PlanSourceKind::PlatformProfile),
        true,
    );

    let owner1 = GpuService::start(
        connect_test_bus(&test_bus.address, 1500),
        Arc::new(plan1),
        rx1,
        GpuServiceConfig {
            app_name: "owner-1".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path.clone(),
            expected_uid: None,
            self_gpu: GpuChoice::Discrete,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start owner1");
    assert!(wait_until(Duration::from_secs(2), || owner1.is_owner()));

    // A client reports Discrete Failed, then disconnects completely so ZERO re-sends can arrive after handover.
    {
        let mut client = GpuClient::new(
            connect_test_bus(&test_bus.address, 1500),
            GpuClientConfig {
                app_name: "ephemeral-client".to_owned(),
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
        .expect("start client");
        client
            .send_report(GpuChoice::Discrete, ProcessState::Failed, "no adapter")
            .expect("send Failed");
    }

    assert!(wait_until(Duration::from_secs(2), || {
        owner1.current_decision().gpu == GpuChoice::Integrated
    }));
    let persisted = read_decision_file(&decision_path)
        .expect("read decision file")
        .expect("decision file exists");
    assert!(persisted.unusable.contains(&GpuChoice::Discrete));

    // Queue owner2 and drop owner1 (no clients exist to re-send!).
    let owner2 = GpuService::start(
        connect_test_bus(&test_bus.address, 1500),
        Arc::new(plan2.clone()),
        rx2,
        GpuServiceConfig {
            app_name: "owner-2".to_owned(),
            render_config: switchable_render_config(0, SwitchVisiblePolicy::Defer, 600),
            switchable: true,
            initial_on_ac: false,
            decision_file_path: decision_path.clone(),
            expected_uid: None,
            self_gpu: GpuChoice::Integrated,
            self_state: ProcessState::Ready,
        },
    )
    .expect("start owner2");
    assert_eq!(owner2.name_state(), NameState::InQueue);

    owner1.stop();

    // Owner2 adopts Unusable from the decision file while plan is unchanged (R77-2).
    assert!(wait_until(Duration::from_secs(2), || owner2.is_owner()));
    let adopted = owner2.current_decision();
    assert_eq!(adopted.gpu, GpuChoice::Integrated);
    assert_eq!(adopted.reason, DecisionReason::Unusable);
    assert!(adopted.unusable.contains(&GpuChoice::Discrete));

    // Plan change clears Unusable and allows switching back to Discrete on Performance.
    plan2.set_plan(Some(PowerPlan::Balanced), "balanced");
    assert!(wait_until(Duration::from_secs(2), || {
        owner2.current_decision().unusable.is_empty()
    }));
    plan2.set_plan(Some(PowerPlan::Performance), "performance");
    assert!(wait_until(Duration::from_secs(2), || {
        owner2.current_decision().gpu == GpuChoice::Discrete
    }));

    owner2.stop();
}

#[test]
fn timed_out_resend_is_not_retried_until_next_owner_change() {
    let test_bus = TestBus::session_like().expect("start TestBus");
    let dir = tempfile::tempdir().expect("tempdir");
    let decision_path = dir.path().join("ouro/gpu-decision");

    // Mock owner whose Report never replies (triggers timeout).
    let script = MockScript::new()
        .on("Report", MockStep::NeverReply)
        .on("Report", MockStep::ReplyEmpty);
    let mut mock = test_bus
        .spawn_mock(GPU_BUS_NAME, script)
        .expect("spawn mock");

    let mut client = GpuClient::new(
        connect_test_bus(&test_bus.address, 150),
        GpuClientConfig {
            app_name: "client-a".to_owned(),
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
    .expect("start client");

    // Trigger owner change by restarting mock -> first Report times out.
    mock.restart().expect("restart mock 1");
    assert!(wait_until(Duration::from_secs(2), || {
        client.poll_events(Instant::now());
        client.resend_attempts() == 1
    }));

    // Wait > 300ms and poll repeatedly: NO timer retry may occur (E15, R77-2).
    for _ in 0..10 {
        std::thread::sleep(Duration::from_millis(35));
        client.poll_events(Instant::now());
    }
    assert_eq!(
        client.resend_attempts(),
        1,
        "timed-out re-send must NOT be retried on a timer"
    );

    // Next owner change triggers exactly one more re-send.
    mock.restart().expect("restart mock 2");
    assert!(wait_until(Duration::from_secs(2), || {
        client.poll_events(Instant::now());
        client.resend_attempts() == 2
    }));
}

#[test]
fn prepare_for_sleep_false_rechecks_plan_and_republishes() {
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
            app_name: "owner-resume".to_owned(),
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
    assert_eq!(service.current_decision().gpu, GpuChoice::Discrete);

    // Simulate resume from suspend where plan changed while asleep.
    plan_src.emit_resume(Some(PowerPlan::PowerSaver), "low-power");
    assert!(wait_until(Duration::from_secs(2), || {
        service.current_decision().gpu == GpuChoice::Integrated
    }));

    service.stop();
}
