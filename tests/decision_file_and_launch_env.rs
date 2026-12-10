//! Decision file, env-override detection, marker round-trip, and `apply_launch_env` tests
//! (`CORE-002` acceptances 8 & 11, R77-2, E14).

use ouro_gpu::{
    DecisionFile, DecisionReason, GpuChoice, HostProbePaths, IntegratedVendor, LaunchMarker,
    OVERRIDE_ENV_VARS, Policy, apply_launch_env, apply_launch_env_with, detect_foreign_overrides,
    icd_select_glob, read_decision_file, write_decision_file,
};
use ouro_render::config::RenderConfig;
use ouro_runtime::child_env::{LAUNCH_MARKER, REEXEC_MARKER};
use ouro_runtime::{HookNote, PreThreadHook};
use ouro_system::power::{PlanReading, PlanSourceKind, PowerPlan};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use tempfile::TempDir;

fn write_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

fn laptop_sysfs(tmp: &TempDir, profile: &str, ac_online: &str) -> HostProbePaths {
    let root = tmp.path();
    let pci = root.join("sys/bus/pci/devices");
    let ps = root.join("sys/class/power_supply");
    let nv = root.join("proc/driver/nvidia/gpus");
    let prof = root.join("sys/firmware/acpi/platform_profile");

    write_file(&pci.join("0000:00:02.0/vendor"), "0x8086\n");
    write_file(&pci.join("0000:00:02.0/device"), "0x46a6\n");
    write_file(&pci.join("0000:00:02.0/class"), "0x030000\n");
    write_file(&pci.join("0000:00:02.0/boot_vga"), "1\n");

    write_file(&pci.join("0000:01:00.0/vendor"), "0x10de\n");
    write_file(&pci.join("0000:01:00.0/device"), "0x1fb6\n");
    write_file(&pci.join("0000:01:00.0/class"), "0x030200\n");
    write_file(&pci.join("0000:01:00.0/boot_vga"), "0\n");
    write_file(&pci.join("0000:01:00.0/power/control"), "auto\n");

    write_file(
        &nv.join("0000:01:00.0/power"),
        "Runtime D3 status:          Enabled\n",
    );

    write_file(&ps.join("BAT0/type"), "Battery\n");
    write_file(&ps.join("BAT0/scope"), "System\n");
    write_file(&ps.join("AC/type"), "Mains\n");
    write_file(&ps.join("AC/online"), &format!("{ac_online}\n"));
    write_file(&prof, &format!("{profile}\n"));

    HostProbePaths {
        pci_devices_dir: pci,
        power_supply_dir: ps,
        nvidia_proc_gpus_dir: nv,
        platform_profile_path: prof,
    }
}

#[test]
fn apply_launch_env_matches_pre_thread_hook_signature() {
    let _hook: PreThreadHook = apply_launch_env;
}

#[test]
fn decision_file_atomic_write_0600_and_round_trip() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("ouro");
    let path = dir.join("gpu-decision");

    let mut unusable = BTreeSet::new();
    unusable.insert(GpuChoice::Discrete);

    let file = DecisionFile {
        decision: GpuChoice::Integrated,
        generation: 42,
        reason: DecisionReason::Unusable,
        plan: Some(PowerPlan::Performance),
        plan_raw: "performance".to_owned(),
        unusable,
    };

    write_decision_file(&path, &file).unwrap();

    let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "decision file must be mode 0600");

    let read_back = read_decision_file(&path).unwrap().unwrap();
    assert_eq!(read_back, file);
}

#[test]
fn corrupt_decision_file_returns_error() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("ouro/gpu-decision");
    write_file(&path, "not valid key value garbage\nversion=999\n");

    let res = read_decision_file(&path);
    assert!(res.is_err(), "corrupt decision file must error");
}

#[test]
fn decision_file_unusable_adopted_on_unchanged_plan_and_cleared_on_changed_plan_r77_2() {
    let mut unusable = BTreeSet::new();
    unusable.insert(GpuChoice::Discrete);

    let file = DecisionFile {
        decision: GpuChoice::Integrated,
        generation: 5,
        reason: DecisionReason::Unusable,
        plan: Some(PowerPlan::Performance),
        plan_raw: "performance".to_owned(),
        unusable,
    };

    // Unchanged plan reading -> adopts unusable set and generation.
    let mut policy_same = Policy::new(
        RenderConfig::default(),
        true,
        false,
        Some(PlanReading {
            plan: Some(PowerPlan::Performance),
            raw: "performance".into(),
            source: PlanSourceKind::PlatformProfile,
        }),
    );
    policy_same.adopt_decision_file(&file);
    assert!(
        policy_same
            .current()
            .unusable
            .contains(&GpuChoice::Discrete)
    );
    assert_eq!(policy_same.current().gpu, GpuChoice::Integrated);
    assert_eq!(policy_same.current().reason, DecisionReason::Unusable);
    assert_eq!(policy_same.current().generation, 5);

    // Changed plan reading -> drops unusable set.
    let mut policy_diff = Policy::new(
        RenderConfig::default(),
        true,
        false,
        Some(PlanReading {
            plan: Some(PowerPlan::PowerSaver),
            raw: "low-power".into(),
            source: PlanSourceKind::PlatformProfile,
        }),
    );
    policy_diff.adopt_decision_file(&file);
    assert!(policy_diff.current().unusable.is_empty());
}

#[test]
fn launch_marker_format_and_parse_round_trip() {
    let marker = LaunchMarker {
        generation: 12,
        vars: vec![
            "VK_LOADER_DRIVERS_SELECT".to_owned(),
            "__EGL_VENDOR_LIBRARY_FILENAMES".to_owned(),
        ],
    };
    let encoded = marker.format();
    assert_eq!(
        encoded,
        "12:VK_LOADER_DRIVERS_SELECT,__EGL_VENDOR_LIBRARY_FILENAMES"
    );
    assert_eq!(LaunchMarker::parse(&encoded), Some(marker));

    assert_eq!(LaunchMarker::parse(""), None);
    assert_eq!(LaunchMarker::parse("nope:VK_LOADER_DRIVERS_SELECT"), None);
    assert_eq!(LaunchMarker::parse("12:"), None);
    assert_eq!(LaunchMarker::parse("12"), None);
}

#[test]
fn foreign_env_overrides_pin_but_own_marker_vars_do_not() {
    // Every override variable without marker -> pinned.
    for &var in OVERRIDE_ENV_VARS {
        let foreign = detect_foreign_overrides(|k| (k == var).then(|| "1".to_owned()));
        assert_eq!(foreign, vec![var], "{var} must be detected as foreign");
    }

    // Own marker-listed variable -> NOT pinned.
    let foreign = detect_foreign_overrides(|k| match k {
        "VK_LOADER_DRIVERS_SELECT" => Some("intel_icd*".to_owned()),
        m if m == LAUNCH_MARKER => Some("3:VK_LOADER_DRIVERS_SELECT".to_owned()),
        _ => None,
    });
    assert!(foreign.is_empty());

    // Own marker + foreign override -> only foreign override reported.
    let foreign = detect_foreign_overrides(|k| match k {
        "VK_LOADER_DRIVERS_SELECT" => Some("intel_icd*".to_owned()),
        "DRI_PRIME" => Some("1".to_owned()),
        m if m == LAUNCH_MARKER => Some("3:VK_LOADER_DRIVERS_SELECT".to_owned()),
        _ => None,
    });
    assert_eq!(foreign, vec!["DRI_PRIME"]);
}

#[test]
fn icd_glob_resolves_from_vendor_and_config() {
    let cfg = RenderConfig::default();
    assert_eq!(
        icd_select_glob(GpuChoice::Integrated, Some(IntegratedVendor::Intel), &cfg),
        "intel_icd*"
    );
    assert_eq!(
        icd_select_glob(GpuChoice::Integrated, Some(IntegratedVendor::Amd), &cfg),
        "radeon_icd*"
    );
    assert_eq!(
        icd_select_glob(GpuChoice::Discrete, Some(IntegratedVendor::Intel), &cfg),
        "nvidia_icd*"
    );
}

#[test]
fn apply_launch_env_reads_decision_file_and_is_idempotent_across_reexec() {
    let tmp = TempDir::new().unwrap();
    let paths = laptop_sysfs(&tmp, "performance", "1");
    let decision_path = tmp.path().join("ouro/gpu-decision");

    let file = DecisionFile {
        decision: GpuChoice::Integrated,
        generation: 7,
        reason: DecisionReason::Plan,
        plan: Some(PowerPlan::PowerSaver),
        plan_raw: "low-power".to_owned(),
        unusable: BTreeSet::new(),
    };
    write_decision_file(&decision_path, &file).unwrap();

    let cfg = RenderConfig::default();

    // Pass 1: clean env
    let out1 = apply_launch_env_with(&paths, &decision_path, &cfg, |_| None).unwrap();
    let env_map: BTreeMap<OsString, OsString> = out1.set_env.iter().cloned().collect();
    assert_eq!(
        env_map.get(&OsString::from("VK_LOADER_DRIVERS_SELECT")),
        Some(&OsString::from("intel_icd*"))
    );
    assert_eq!(
        env_map.get(&OsString::from(LAUNCH_MARKER)),
        Some(&OsString::from("7:VK_LOADER_DRIVERS_SELECT"))
    );

    // Pass 2: after self re-exec with OURO_INIT_REEXEC=<pid> and the applied env -> idempotent!
    let mut post_reexec_env = env_map.clone();
    post_reexec_env.insert(OsString::from(REEXEC_MARKER), OsString::from("12345"));
    let out2 = apply_launch_env_with(&paths, &decision_path, &cfg, |k| {
        post_reexec_env.get(&OsString::from(k)).cloned()
    })
    .unwrap();
    assert_eq!(out2.set_env, out1.set_env);
    assert!(!out2.notes.is_empty());
}

#[test]
fn apply_launch_env_pins_on_foreign_override() {
    let tmp = TempDir::new().unwrap();
    let paths = laptop_sysfs(&tmp, "low-power", "0");
    let decision_path = tmp.path().join("ouro/gpu-decision");
    let cfg = RenderConfig::default();

    let out = apply_launch_env_with(&paths, &decision_path, &cfg, |k| {
        (k == "WGPU_POWER_PREF").then(|| OsString::from("high"))
    })
    .unwrap();

    assert!(out.set_env.is_empty());
    assert!(
        out.notes
            .iter()
            .any(|n| n.level == HookNote::warn("", "").level
                && n.message.contains("WGPU_POWER_PREF"))
    );
}

#[test]
fn apply_launch_env_missing_or_corrupt_decision_file_decides_from_sysfs_only() {
    let tmp = TempDir::new().unwrap();
    let paths = laptop_sysfs(&tmp, "low-power", "0");
    let decision_path = tmp.path().join("ouro/gpu-decision");
    let cfg = RenderConfig::default();

    // Missing decision file -> sysfs low-power on battery -> integrated, gen 0.
    let out = apply_launch_env_with(&paths, &decision_path, &cfg, |_| None).unwrap();
    let env_map: BTreeMap<OsString, OsString> = out.set_env.iter().cloned().collect();
    assert_eq!(
        env_map.get(&OsString::from("VK_LOADER_DRIVERS_SELECT")),
        Some(&OsString::from("intel_icd*"))
    );
    assert_eq!(
        env_map.get(&OsString::from(LAUNCH_MARKER)),
        Some(&OsString::from("0:VK_LOADER_DRIVERS_SELECT"))
    );

    // Corrupt decision file + on AC -> recomputes from sysfs -> discrete, gen 0.
    let tmp2 = TempDir::new().unwrap();
    let paths2 = laptop_sysfs(&tmp2, "low-power", "1");
    let decision_path2 = tmp2.path().join("ouro/gpu-decision");
    write_file(&decision_path2, "corrupt=yes\n");

    let out2 = apply_launch_env_with(&paths2, &decision_path2, &cfg, |_| None).unwrap();
    let env_map2: BTreeMap<OsString, OsString> = out2.set_env.iter().cloned().collect();
    assert_eq!(
        env_map2.get(&OsString::from("VK_LOADER_DRIVERS_SELECT")),
        Some(&OsString::from("nvidia_icd*"))
    );
}

#[test]
fn apply_launch_env_non_switchable_host_without_decision_file_sets_nothing() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let pci = root.join("sys/bus/pci/devices");
    let ps = root.join("sys/class/power_supply");
    let nv = root.join("proc/driver/nvidia/gpus");
    let prof = root.join("sys/firmware/acpi/platform_profile");
    write_file(&pci.join("0000:01:00.0/vendor"), "0x10de\n");
    write_file(&pci.join("0000:01:00.0/device"), "0x2204\n");
    write_file(&pci.join("0000:01:00.0/class"), "0x030000\n");
    write_file(&pci.join("0000:01:00.0/boot_vga"), "1\n");
    fs::create_dir_all(&ps).unwrap();
    fs::create_dir_all(&nv).unwrap();

    let paths = HostProbePaths {
        pci_devices_dir: pci,
        power_supply_dir: ps,
        nvidia_proc_gpus_dir: nv,
        platform_profile_path: prof,
    };
    let decision_path = root.join("ouro/gpu-decision");
    let cfg = RenderConfig::default();

    let out = apply_launch_env_with(&paths, &decision_path, &cfg, |_| None).unwrap();
    assert!(out.set_env.is_empty());
}
