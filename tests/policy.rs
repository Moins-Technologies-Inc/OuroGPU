//! Policy state machine unit and property tests (`CORE-002` acceptance 2, R18, R77-2).

use ouro_gpu::{DecisionFile, DecisionReason, GpuChoice, Policy, PolicyOutput, ProcessState};
use ouro_render::config::RenderConfig;
use ouro_system::power::{PlanReading, PlanSourceKind, PowerPlan};
use proptest::prelude::*;
use std::collections::BTreeSet;
use std::time::{Duration, Instant};

fn reading(plan: Option<PowerPlan>, raw: &str) -> PlanReading {
    PlanReading {
        plan,
        raw: raw.into(),
        source: PlanSourceKind::PlatformProfile,
    }
}

fn default_switchable_policy() -> Policy {
    let cfg = RenderConfig::default();
    Policy::new(
        cfg,
        true,
        false,
        Some(reading(Some(PowerPlan::Performance), "performance")),
    )
}

#[test]
fn plan_mapping_on_battery_follows_config_defaults() {
    let t0 = Instant::now();
    let mut policy = default_switchable_policy();
    assert_eq!(policy.current().gpu, GpuChoice::Discrete);
    assert_eq!(policy.current().reason, DecisionReason::Plan);

    let out = policy.on_plan_reading(reading(Some(PowerPlan::PowerSaver), "low-power"), t0);
    match out {
        PolicyOutput::Changed(d) => {
            assert_eq!(d.gpu, GpuChoice::Integrated);
            assert_eq!(d.reason, DecisionReason::Plan);
            assert_eq!(d.generation, 1);
        }
        other => panic!("expected Changed, got {other:?}"),
    }

    let t1 = t0 + Duration::from_secs(5);
    let out = policy.on_plan_reading(reading(Some(PowerPlan::Balanced), "balanced"), t1);
    assert_eq!(out, PolicyOutput::Unchanged);
    assert_eq!(policy.current().gpu, GpuChoice::Integrated);
}

#[test]
fn ac_override_forces_discrete_when_auto_switch_on_ac_is_false() {
    let t0 = Instant::now();
    let mut policy = Policy::new(
        RenderConfig::default(),
        true,
        false,
        Some(reading(Some(PowerPlan::PowerSaver), "low-power")),
    );
    assert_eq!(policy.current().gpu, GpuChoice::Integrated);

    let out = policy.on_ac_changed(true, t0);
    match out {
        PolicyOutput::Changed(d) => {
            assert_eq!(d.gpu, GpuChoice::Discrete);
            assert_eq!(d.reason, DecisionReason::Ac);
        }
        other => panic!("expected Changed to discrete on AC, got {other:?}"),
    }
}

#[test]
fn plan_none_keeps_decision_and_warns_once_per_distinct_raw() {
    let t0 = Instant::now();
    let mut policy = Policy::new(
        RenderConfig::default(),
        true,
        false,
        Some(reading(Some(PowerPlan::PowerSaver), "low-power")),
    );
    assert_eq!(policy.current().gpu, GpuChoice::Integrated);

    // First unknown raw ("custom") -> keeps decision, warns once.
    assert_eq!(
        policy.on_plan_reading(reading(None, "custom"), t0),
        PolicyOutput::Unchanged
    );
    assert_eq!(policy.current().gpu, GpuChoice::Integrated);
    assert!(policy.has_warned_unknown_raw("custom"));
    assert_eq!(policy.warned_unknown_raw_count(), 1);

    // Second identical raw ("custom") -> does not re-warn.
    assert_eq!(
        policy.on_plan_reading(reading(None, "custom"), t0 + Duration::from_secs(5)),
        PolicyOutput::Unchanged
    );
    assert_eq!(policy.warned_unknown_raw_count(), 1);

    // Distinct garbage raw -> warns once more.
    assert_eq!(
        policy.on_plan_reading(reading(None, "turbo-weird"), t0 + Duration::from_secs(10)),
        PolicyOutput::Unchanged
    );
    assert!(policy.has_warned_unknown_raw("turbo-weird"));
    assert_eq!(policy.warned_unknown_raw_count(), 2);
}

#[test]
fn failed_report_marks_unusable_persists_across_non_failed_and_clears_on_plan_change_r77_2() {
    let t0 = Instant::now();
    let mut policy = default_switchable_policy();
    assert_eq!(policy.current().gpu, GpuChoice::Discrete);

    // Report(Failed) on Discrete -> marks Discrete unusable, switches to Integrated.
    let out = policy.report_process_state(GpuChoice::Discrete, ProcessState::Failed, t0);
    match out {
        PolicyOutput::Changed(d) => {
            assert_eq!(d.gpu, GpuChoice::Integrated);
            assert_eq!(d.reason, DecisionReason::Unusable);
            assert!(d.unusable.contains(&GpuChoice::Discrete));
        }
        other => panic!("expected Changed to Integrated(Unusable), got {other:?}"),
    }

    // Later Ready / Pinned / Deferred reports for Discrete NEVER clear the mark (R77-2).
    for state in [
        ProcessState::Ready,
        ProcessState::Pinned,
        ProcessState::Deferred,
    ] {
        let out =
            policy.report_process_state(GpuChoice::Discrete, state, t0 + Duration::from_secs(1));
        assert_eq!(out, PolicyOutput::Unchanged);
        assert!(policy.current().unusable.contains(&GpuChoice::Discrete));
        assert_eq!(policy.current().gpu, GpuChoice::Integrated);
    }

    // plan: None does NOT clear unusable.
    assert_eq!(
        policy.on_plan_reading(reading(None, "custom"), t0 + Duration::from_secs(2)),
        PolicyOutput::Unchanged
    );
    assert!(policy.current().unusable.contains(&GpuChoice::Discrete));

    // A real plan change clears unusable!
    let t_later = t0 + Duration::from_secs(5);
    let _ = policy.on_plan_reading(reading(Some(PowerPlan::PowerSaver), "low-power"), t_later);
    assert!(policy.current().unusable.is_empty());

    let t_perf = t_later + Duration::from_secs(5);
    let out = policy.on_plan_reading(reading(Some(PowerPlan::Performance), "performance"), t_perf);
    match out {
        PolicyOutput::Changed(d) => {
            assert_eq!(d.gpu, GpuChoice::Discrete);
            assert_eq!(d.reason, DecisionReason::Plan);
            assert!(d.unusable.is_empty());
        }
        other => panic!("expected Changed back to Discrete after plan change, got {other:?}"),
    }
}

#[test]
fn debounce_limits_to_at_most_one_change_per_window() {
    let t0 = Instant::now();
    let mut policy = default_switchable_policy(); // debounce = 1500ms default

    // First change applies immediately.
    let out1 = policy.on_plan_reading(reading(Some(PowerPlan::PowerSaver), "low-power"), t0);
    assert!(matches!(out1, PolicyOutput::Changed(ref d) if d.gpu == GpuChoice::Integrated));

    // Second change 500ms later is debounced.
    let t1 = t0 + Duration::from_millis(500);
    let out2 = policy.on_plan_reading(reading(Some(PowerPlan::Performance), "performance"), t1);
    let deadline = match out2 {
        PolicyOutput::Pending { deadline } => deadline,
        other => panic!("expected Pending, got {other:?}"),
    };
    assert_eq!(deadline, t0 + Duration::from_millis(1500));
    assert_eq!(policy.current().gpu, GpuChoice::Integrated);

    // Before deadline: still unchanged.
    assert_eq!(
        policy.on_debounce_elapsed(t0 + Duration::from_millis(1499)),
        PolicyOutput::Unchanged
    );

    // At deadline: applies.
    let out3 = policy.on_debounce_elapsed(deadline);
    assert!(matches!(out3, PolicyOutput::Changed(ref d) if d.gpu == GpuChoice::Discrete));
}

#[test]
fn retry_bounds_match_render_config_defaults() {
    let policy = default_switchable_policy();
    assert_eq!(policy.other_gpu_retries(), 1);
    assert_eq!(policy.relaunch_retries(), 1);
}

fn arb_plan() -> impl Strategy<Value = Option<PowerPlan>> {
    prop_oneof![
        Just(Some(PowerPlan::Performance)),
        Just(Some(PowerPlan::Balanced)),
        Just(Some(PowerPlan::PowerSaver)),
        Just(None),
    ]
}

proptest! {
    #[test]
    fn prop_debounce_never_exceeds_one_change_per_window(
        events in prop::collection::vec((0u64..=3000u64, arb_plan()), 1..40),
    ) {
        let base = Instant::now();
        let cfg = RenderConfig::default();
        let debounce = Duration::from_millis(u64::from(*cfg.switch_debounce_ms()));
        let mut policy = Policy::new(
            cfg,
            true,
            false,
            Some(reading(Some(PowerPlan::Performance), "performance")),
        );

        let mut now = base;
        let mut change_times: Vec<Instant> = Vec::new();
        let mut pending_deadline: Option<Instant> = None;

        for (dt_ms, plan) in events {
            let next_now = now + Duration::from_millis(dt_ms);
            if let Some(dl) = pending_deadline
                && next_now >= dl
            {
                if matches!(policy.on_debounce_elapsed(dl), PolicyOutput::Changed(_)) {
                    change_times.push(dl);
                }
                pending_deadline = None;
            }
            now = next_now;
            let raw = match plan {
                Some(PowerPlan::Performance) => "performance",
                Some(PowerPlan::Balanced) => "balanced",
                Some(PowerPlan::PowerSaver) => "low-power",
                None => "custom",
            };
            match policy.on_plan_reading(reading(plan, raw), now) {
                PolicyOutput::Changed(_) => {
                    change_times.push(now);
                    pending_deadline = None;
                }
                PolicyOutput::Pending { deadline } => {
                    pending_deadline = Some(deadline);
                }
                PolicyOutput::Unchanged => {}
            }
        }

        for pair in change_times.windows(2) {
            prop_assert!(
                pair[1].saturating_duration_since(pair[0]) >= debounce,
                "two changes within debounce window: {:?} -> {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn prop_handover_determinism(
        switchable in any::<bool>(),
        on_ac in any::<bool>(),
        plan in arb_plan(),
        prior_gpu in prop_oneof![Just(GpuChoice::Discrete), Just(GpuChoice::Integrated)],
        discrete_unusable in any::<bool>(),
        integrated_unusable in any::<bool>(),
    ) {
        let mut unusable = BTreeSet::new();
        if discrete_unusable {
            unusable.insert(GpuChoice::Discrete);
        }
        if integrated_unusable {
            unusable.insert(GpuChoice::Integrated);
        }
        let raw = match plan {
            Some(PowerPlan::Performance) => "performance",
            Some(PowerPlan::Balanced) => "balanced",
            Some(PowerPlan::PowerSaver) => "low-power",
            None => "custom",
        };
        let r = reading(plan, raw);
        let file = DecisionFile {
            decision: prior_gpu,
            generation: 4,
            reason: DecisionReason::Plan,
            plan,
            plan_raw: raw.to_owned(),
            unusable: unusable.clone(),
        };

        let mut p1 = Policy::new(RenderConfig::default(), switchable, on_ac, Some(r.clone()));
        p1.adopt_decision_file(&file);

        let mut p2 = Policy::new(RenderConfig::default(), switchable, on_ac, Some(r));
        p2.adopt_decision_file(&file);

        prop_assert_eq!(p1.current().gpu, p2.current().gpu);
        prop_assert_eq!(p1.current().reason, p2.current().reason);
        prop_assert_eq!(&p1.current().unusable, &p2.current().unusable);

        if plan.is_none() && switchable && !on_ac && !unusable.contains(&prior_gpu) {
            prop_assert_eq!(p1.current().gpu, prior_gpu);
        }
    }
}

#[test]
fn unusable_survives_plan_none_and_return_to_same_plan_f3() {
    let t0 = Instant::now();
    let mut policy = default_switchable_policy(); // Performance -> Discrete
    assert_eq!(policy.current().gpu, GpuChoice::Discrete);

    let out = policy.report_process_state(GpuChoice::Discrete, ProcessState::Failed, t0);
    assert!(matches!(out, PolicyOutput::Changed(ref d) if d.gpu == GpuChoice::Integrated));
    assert!(policy.current().unusable.contains(&GpuChoice::Discrete));

    // Transient unknown/custom plan -> keeps decision and unusable.
    assert_eq!(
        policy.on_plan_reading(reading(None, "custom"), t0 + Duration::from_secs(2)),
        PolicyOutput::Unchanged
    );
    assert!(policy.current().unusable.contains(&GpuChoice::Discrete));

    // Returning to the same known plan (Performance) must NOT clear unusable!
    assert_eq!(
        policy.on_plan_reading(
            reading(Some(PowerPlan::Performance), "performance"),
            t0 + Duration::from_secs(5),
        ),
        PolicyOutput::Unchanged
    );
    assert!(
        policy.current().unusable.contains(&GpuChoice::Discrete),
        "returning to Performance after None(custom) must not clear unusable"
    );
    assert_eq!(policy.current().gpu, GpuChoice::Integrated);

    // Changing to a genuinely different known plan clears unusable.
    let _ = policy.on_plan_reading(
        reading(Some(PowerPlan::PowerSaver), "low-power"),
        t0 + Duration::from_secs(10),
    );
    assert!(policy.current().unusable.is_empty());
}

#[test]
fn handover_under_plan_none_and_raw_synonyms_preserves_decision_and_unusable_f3() {
    // 1. Handover under None("custom") with file.decision == Integrated must not flip to Discrete.
    let file_custom = DecisionFile {
        decision: GpuChoice::Integrated,
        generation: 3,
        reason: DecisionReason::Plan,
        plan: None,
        plan_raw: "custom".to_owned(),
        unusable: BTreeSet::new(),
    };
    let mut policy_custom = Policy::new(
        RenderConfig::default(),
        true,
        false,
        Some(reading(None, "custom")),
    );
    policy_custom.adopt_decision_file(&file_custom);
    assert_eq!(
        policy_custom.current().gpu,
        GpuChoice::Integrated,
        "handover under None(custom) must preserve file.decision=Integrated"
    );

    // 2. Handover during None("custom") when file recorded Performance + Discrete unusable:
    //    must keep Discrete unusable and keep it when Performance returns.
    let mut unusable = BTreeSet::new();
    unusable.insert(GpuChoice::Discrete);
    let file_perf = DecisionFile {
        decision: GpuChoice::Integrated,
        generation: 7,
        reason: DecisionReason::Unusable,
        plan: Some(PowerPlan::Performance),
        plan_raw: "performance".to_owned(),
        unusable,
    };
    let mut policy_none = Policy::new(
        RenderConfig::default(),
        true,
        false,
        Some(reading(None, "custom")),
    );
    policy_none.adopt_decision_file(&file_perf);
    assert!(
        policy_none
            .current()
            .unusable
            .contains(&GpuChoice::Discrete),
        "handover under None(custom) must keep unusable from file with Some(plan)"
    );
    assert_eq!(policy_none.current().gpu, GpuChoice::Integrated);

    // Performance returns after handover -> still same last_known_plan, unusable stays!
    let t0 = Instant::now();
    assert_eq!(
        policy_none.on_plan_reading(
            reading(Some(PowerPlan::Performance), "high-performance"),
            t0
        ),
        PolicyOutput::Unchanged
    );
    assert!(
        policy_none
            .current()
            .unusable
            .contains(&GpuChoice::Discrete)
    );
    assert_eq!(policy_none.current().gpu, GpuChoice::Integrated);

    // 3. Raw synonym handover: same Some(Performance), different plan_raw -> keeps unusable.
    let mut policy_syn = Policy::new(
        RenderConfig::default(),
        true,
        false,
        Some(reading(Some(PowerPlan::Performance), "high-performance")),
    );
    policy_syn.adopt_decision_file(&file_perf);
    assert!(
        policy_syn.current().unusable.contains(&GpuChoice::Discrete),
        "raw synonym for same PowerPlan must preserve unusable on handover"
    );
}

#[test]
fn adopt_decision_file_increments_generation_when_gpu_flips() {
    let file = DecisionFile {
        decision: GpuChoice::Discrete,
        generation: 3,
        reason: DecisionReason::Plan,
        plan: Some(PowerPlan::Performance),
        plan_raw: "performance".to_owned(),
        unusable: BTreeSet::new(),
    };
    let mut policy = Policy::new(
        RenderConfig::default(),
        true,
        false,
        Some(reading(Some(PowerPlan::PowerSaver), "low-power")),
    );
    policy.adopt_decision_file(&file);
    assert_eq!(policy.current().gpu, GpuChoice::Integrated);
    assert_eq!(
        policy.current().generation,
        4,
        "flipping GPU relative to file.decision must increment generation by 1"
    );
}
