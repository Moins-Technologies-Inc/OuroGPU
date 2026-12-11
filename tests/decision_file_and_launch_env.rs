//! Decision file, env-override detection, marker round-trip, and `apply_launch_env` tests
//! (`CORE-002` acceptances 8 & 11, R77-2, E14).

use ouro_config::{ConfigDirs, OpenOptions, Registry, Store};
use ouro_gpu::{
    DecisionFile, DecisionReason, GpuChoice, GpuError, HostProbePaths, IntegratedVendor,
    LaunchMarker, OVERRIDE_ENV_VARS, Policy, RTD3_DISABLED_MESSAGE, apply_launch_env,
    apply_launch_env_with, decision_file_path, detect_foreign_overrides, icd_select_glob,
    read_decision_file, write_decision_file,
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

fn single_gpu_sysfs(tmp: &TempDir, vendor: &str, with_battery: bool) -> HostProbePaths {
    let root = tmp.path();
    let pci = root.join("sys/bus/pci/devices");
    let ps = root.join("sys/class/power_supply");
    let nv = root.join("proc/driver/nvidia/gpus");
    let prof = root.join("sys/firmware/acpi/platform_profile");

    write_file(&pci.join("0000:00:02.0/vendor"), &format!("{vendor}\n"));
    write_file(&pci.join("0000:00:02.0/device"), "0x46a6\n");
    write_file(&pci.join("0000:00:02.0/class"), "0x030000\n");
    write_file(&pci.join("0000:00:02.0/boot_vga"), "1\n");
    fs::create_dir_all(&ps).unwrap();
    fs::create_dir_all(&nv).unwrap();
    if with_battery {
        write_file(&ps.join("BAT0/type"), "Battery\n");
        write_file(&ps.join("BAT0/scope"), "System\n");
    }

    HostProbePaths {
        pci_devices_dir: pci,
        power_supply_dir: ps,
        nvidia_proc_gpus_dir: nv,
        platform_profile_path: prof,
    }
}

fn render_config_auto_switch_false(tmp: &TempDir) -> RenderConfig {
    let registry = Registry::builder().with::<RenderConfig>().build().unwrap();
    let mut dirs = ConfigDirs::under(tmp.path());
    dirs.env.push((
        "OURO_CONFIG__RENDER__AUTO_SWITCH".to_owned(),
        "false".to_owned(),
    ));
    let opts = OpenOptions::user(ouro_config::app_name!("ouro-gpu"), dirs);
    let (store, _warnings) = Store::open(&opts, &registry).unwrap();
    let cfg = (*store.get::<RenderConfig>().unwrap()).clone();
    assert!(!*cfg.auto_switch());
    cfg
}

#[test]
fn read_decision_file_rejects_non_0600_modes_and_launch_env_recomputes() {
    let tmp = TempDir::new().unwrap();
    let paths = laptop_sysfs(&tmp, "low-power", "0");
    let decision_path = tmp.path().join("ouro/gpu-decision");

    let file = DecisionFile {
        decision: GpuChoice::Discrete,
        generation: 9,
        reason: DecisionReason::Plan,
        plan: Some(PowerPlan::Performance),
        plan_raw: "performance".to_owned(),
        unusable: BTreeSet::new(),
    };
    write_decision_file(&decision_path, &file).unwrap();

    for bad_mode in [0o644_u32, 0o666_u32] {
        fs::set_permissions(&decision_path, fs::Permissions::from_mode(bad_mode)).unwrap();
        let res = read_decision_file(&decision_path);
        assert!(
            matches!(res, Err(GpuError::Decision { .. })),
            "mode {bad_mode:o} must fail with GpuError::Decision, got {res:?}"
        );
    }

    // apply_launch_env_with ignores the rejected 0666 file (Discrete gen 9) and recomputes
    // from sysfs (low-power on battery -> Integrated gen 0).
    let cfg = RenderConfig::default();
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
}

#[test]
fn read_decision_file_rejects_symlink() {
    let tmp = TempDir::new().unwrap();
    let real_path = tmp.path().join("real/gpu-decision");
    let file = DecisionFile {
        decision: GpuChoice::Integrated,
        generation: 3,
        reason: DecisionReason::Plan,
        plan: Some(PowerPlan::PowerSaver),
        plan_raw: "low-power".to_owned(),
        unusable: BTreeSet::new(),
    };
    write_decision_file(&real_path, &file).unwrap();

    let link_dir = tmp.path().join("ouro");
    fs::create_dir_all(&link_dir).unwrap();
    fs::set_permissions(&link_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let link_path = link_dir.join("gpu-decision");
    std::os::unix::fs::symlink(&real_path, &link_path).unwrap();

    let res = read_decision_file(&link_path);
    assert!(
        matches!(res, Err(GpuError::Decision { .. })),
        "symlink decision file must fail with GpuError::Decision, got {res:?}"
    );
}

#[test]
fn read_decision_file_rejects_fifo_without_blocking() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("ouro");
    fs::create_dir_all(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    let fifo_path = dir.join("gpu-decision");

    let status = std::process::Command::new("/usr/bin/mkfifo")
        .arg("-m")
        .arg("0600")
        .arg(&fifo_path)
        .status()
        .unwrap();
    assert!(status.success(), "mkfifo failed");

    let res = read_decision_file(&fifo_path);
    assert!(
        matches!(res, Err(GpuError::Decision { .. })),
        "FIFO decision file must fail with GpuError::Decision, got {res:?}"
    );
}

#[test]
fn read_decision_file_rejects_oversized_file() {
    let tmp = TempDir::new().unwrap();
    let dir = tmp.path().join("ouro");
    fs::create_dir_all(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
    let path = dir.join("gpu-decision");

    let mut payload = String::from(
        "version=1\ndecision=integrated\ngeneration=1\nreason=plan\nplan=power-saver\nunusable=\nplan_raw=",
    );
    payload.push_str(&"a".repeat(5000));
    payload.push('\n');
    fs::write(&path, payload).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();

    let res = read_decision_file(&path);
    assert!(
        matches!(res, Err(GpuError::Decision { .. })),
        "oversized decision file (>4096 bytes) must fail with GpuError::Decision, got {res:?}"
    );
}

#[test]
fn decision_file_path_rejects_relative_xdg_runtime_dir() {
    if std::env::var_os("OURO_GPU_REL_XDG_CHILD").is_some() {
        assert_eq!(
            decision_file_path(),
            None,
            "relative XDG_RUNTIME_DIR must be rejected"
        );
        return;
    }

    let exe = std::env::current_exe().unwrap();
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "decision_file_path_rejects_relative_xdg_runtime_dir",
            "--nocapture",
        ])
        .env("OURO_GPU_REL_XDG_CHILD", "1")
        .env("XDG_RUNTIME_DIR", "relative/runtime/dir")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child process failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn apply_launch_env_single_gpu_intel_only_with_decision_file_sets_nothing() {
    let tmp = TempDir::new().unwrap();
    let paths = single_gpu_sysfs(&tmp, "0x8086", true);
    let decision_path = tmp.path().join("ouro/gpu-decision");
    let file = DecisionFile {
        decision: GpuChoice::Discrete,
        generation: 9,
        reason: DecisionReason::Plan,
        plan: Some(PowerPlan::Performance),
        plan_raw: "performance".to_owned(),
        unusable: BTreeSet::new(),
    };
    write_decision_file(&decision_path, &file).unwrap();

    let cfg = RenderConfig::default();
    let out = apply_launch_env_with(&paths, &decision_path, &cfg, |_| None).unwrap();
    assert!(
        out.set_env.is_empty(),
        "Intel-only host must not export VK_LOADER_DRIVERS_SELECT even with DecisionFile: {:?}",
        out.set_env
    );
}

#[test]
fn apply_launch_env_single_gpu_nvidia_only_with_decision_file_sets_nothing() {
    let tmp = TempDir::new().unwrap();
    let paths = single_gpu_sysfs(&tmp, "0x10de", false);
    let decision_path = tmp.path().join("ouro/gpu-decision");
    let file = DecisionFile {
        decision: GpuChoice::Integrated,
        generation: 9,
        reason: DecisionReason::Plan,
        plan: Some(PowerPlan::PowerSaver),
        plan_raw: "low-power".to_owned(),
        unusable: BTreeSet::new(),
    };
    write_decision_file(&decision_path, &file).unwrap();

    let cfg = RenderConfig::default();
    let out = apply_launch_env_with(&paths, &decision_path, &cfg, |_| None).unwrap();
    assert!(
        out.set_env.is_empty(),
        "NVIDIA-only host must not export VK_LOADER_DRIVERS_SELECT even with DecisionFile: {:?}",
        out.set_env
    );
}

#[test]
fn apply_launch_env_rtd3_disabled_parity_with_and_without_decision_file() {
    let tmp = TempDir::new().unwrap();
    let paths = laptop_sysfs(&tmp, "low-power", "0");
    write_file(
        &paths.pci_devices_dir.join("0000:01:00.0/power/control"),
        "on\n",
    );
    write_file(
        &paths.nvidia_proc_gpus_dir.join("0000:01:00.0/power"),
        "Runtime D3 status:          Disabled by default\n",
    );
    let decision_path = tmp.path().join("ouro/gpu-decision");
    let cfg = RenderConfig::default();

    let without_file = apply_launch_env_with(&paths, &decision_path, &cfg, |_| None).unwrap();
    assert!(without_file.set_env.is_empty());
    assert!(
        without_file
            .notes
            .iter()
            .any(|n| n.message.contains(RTD3_DISABLED_MESSAGE))
    );

    let file = DecisionFile {
        decision: GpuChoice::Integrated,
        generation: 5,
        reason: DecisionReason::Plan,
        plan: Some(PowerPlan::PowerSaver),
        plan_raw: "low-power".to_owned(),
        unusable: BTreeSet::new(),
    };
    write_decision_file(&decision_path, &file).unwrap();

    let with_file = apply_launch_env_with(&paths, &decision_path, &cfg, |_| None).unwrap();
    assert!(
        with_file.set_env.is_empty(),
        "RTD3-disabled host must leave env unfiltered even with DecisionFile: {:?}",
        with_file.set_env
    );
    assert!(
        with_file
            .notes
            .iter()
            .any(|n| n.message.contains(RTD3_DISABLED_MESSAGE))
    );
}

#[test]
fn apply_launch_env_auto_switch_false_parity_with_and_without_decision_file() {
    let tmp = TempDir::new().unwrap();
    let paths = laptop_sysfs(&tmp, "low-power", "0");
    let decision_path = tmp.path().join("ouro/gpu-decision");
    let cfg = render_config_auto_switch_false(&tmp);

    let without_file = apply_launch_env_with(&paths, &decision_path, &cfg, |_| None).unwrap();
    assert!(without_file.set_env.is_empty());

    let file = DecisionFile {
        decision: GpuChoice::Integrated,
        generation: 5,
        reason: DecisionReason::Plan,
        plan: Some(PowerPlan::PowerSaver),
        plan_raw: "low-power".to_owned(),
        unusable: BTreeSet::new(),
    };
    write_decision_file(&decision_path, &file).unwrap();

    let with_file = apply_launch_env_with(&paths, &decision_path, &cfg, |_| None).unwrap();
    assert!(
        with_file.set_env.is_empty(),
        "auto_switch=false must leave env unfiltered even with DecisionFile: {:?}",
        with_file.set_env
    );
}

#[test]
fn decision_file_io_rejects_async_worker() {
    let ex = ouro_test::exec();
    let tmp = TempDir::new().unwrap();
    let decision_path = tmp.path().join("ouro/gpu-decision");
    let file = DecisionFile {
        decision: GpuChoice::Integrated,
        generation: 1,
        reason: DecisionReason::Plan,
        plan: Some(PowerPlan::PowerSaver),
        plan_raw: "low-power".to_owned(),
        unusable: BTreeSet::new(),
    };
    write_decision_file(&decision_path, &file).expect("sync write off async worker succeeds");

    let write_path = decision_path.clone();
    let write_file = file.clone();
    let write_res = ex
        .run(
            async move { write_decision_file(&write_path, &write_file) },
            std::time::Duration::from_secs(2),
        )
        .expect("run write task");
    assert!(
        write_res.is_err(),
        "write_decision_file must reject calls on ouro-async (R21), got {write_res:?}"
    );

    let read_path = decision_path.clone();
    let read_res = ex
        .run(
            async move { read_decision_file(&read_path) },
            std::time::Duration::from_secs(2),
        )
        .expect("run read task");
    assert!(
        read_res.is_err(),
        "read_decision_file must reject calls on ouro-async (R21), got {read_res:?}"
    );
}
