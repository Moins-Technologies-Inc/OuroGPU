//! Launcher environment, `OURO_GPU_LAUNCH` marker, override detection, and `apply_launch_env`
//! pre-thread hook (`CORE-002` acceptances 8 & 11, E14).

use crate::decision_file::{decision_file_path_from_runtime_dir, read_decision_file};
use crate::detect::{
    HostProbePaths, detect_host_sysfs_only, is_on_ac_sysfs, read_platform_profile_sysfs,
};
use crate::policy::compute_target;
use crate::types::{GpuChoice, IntegratedVendor};
use ouro_config::{ConfigDirs, OpenOptions, Registry, Store};
use ouro_render::config::RenderConfig;
use ouro_runtime::child_env::LAUNCH_MARKER;
use ouro_runtime::{HookError, HookNote, HookOutput, PreThreadCtx};
use std::collections::{BTreeSet, HashSet};
use std::ffi::OsString;
use std::path::Path;

/// Environment variables that pin a process when set outside `OURO_GPU_LAUNCH`
/// (`CORE-002` §5 / acceptance 8).
pub const OVERRIDE_ENV_VARS: &[&str] = &[
    "WGPU_POWER_PREF",
    "WGPU_ADAPTER_NAME",
    "WGPU_BACKEND",
    "VK_LOADER_DRIVERS_SELECT",
    "VK_LOADER_DRIVERS_DISABLE",
    "VK_DRIVER_FILES",
    "VK_ICD_FILENAMES",
    "__NV_PRIME_RENDER_OFFLOAD",
    "__VK_LAYER_NV_optimus",
    "DRI_PRIME",
    "MESA_VK_DEVICE_SELECT",
];

const MESA_EGL_VENDOR_FILE: &str = "/usr/share/glvnd/egl_vendor.d/50_mesa.json";

/// Parsed `OURO_GPU_LAUNCH=<generation>:<NAME>[,<NAME>...]` marker (`CORE-002`, `INTERFACES.md`).
///
/// ```
/// use ouro_gpu::LaunchMarker;
///
/// let marker = LaunchMarker {
///     generation: 3,
///     vars: vec!["VK_LOADER_DRIVERS_SELECT".to_owned()],
/// };
/// assert_eq!(marker.format(), "3:VK_LOADER_DRIVERS_SELECT");
/// assert_eq!(LaunchMarker::parse("3:VK_LOADER_DRIVERS_SELECT"), Some(marker));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchMarker {
    /// Decision generation that produced the launcher variables.
    pub generation: u64,
    /// Exact environment variable names set by the launcher.
    pub vars: Vec<String>,
}

impl LaunchMarker {
    /// Encode as `<generation>:<NAME>[,<NAME>...]`.
    #[must_use]
    pub fn format(&self) -> String {
        format!("{}:{}", self.generation, self.vars.join(","))
    }

    /// Parse `<generation>:<NAME>[,<NAME>...]`, rejecting malformed or empty markers.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let (gen_str, names_str) = raw.split_once(':')?;
        let generation = gen_str.parse::<u64>().ok()?;
        let vars: Vec<String> = names_str
            .split(',')
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(ToOwned::to_owned)
            .collect();
        if vars.is_empty() {
            return None;
        }
        Some(Self { generation, vars })
    }
}

/// Detect user-supplied GPU environment override variables not listed in `OURO_GPU_LAUNCH`.
///
/// Variables listed by a valid `OURO_GPU_LAUNCH` marker belong to our own launcher / relaunch
/// path and never pin the process.
///
/// ```
/// use ouro_gpu::detect_foreign_overrides;
///
/// let foreign = detect_foreign_overrides(|k| (k == "DRI_PRIME").then(|| "1".to_owned()));
/// assert_eq!(foreign, vec!["DRI_PRIME"]);
/// ```
#[must_use]
pub fn detect_foreign_overrides<F>(mut lookup: F) -> Vec<&'static str>
where
    F: FnMut(&str) -> Option<String>,
{
    let owned: HashSet<String> = lookup(LAUNCH_MARKER)
        .as_deref()
        .and_then(LaunchMarker::parse)
        .map(|m| m.vars.into_iter().collect())
        .unwrap_or_default();

    let mut foreign = Vec::new();
    for &var in OVERRIDE_ENV_VARS {
        if lookup(var).is_some() && !owned.contains(var) {
            foreign.push(var);
        }
    }
    foreign
}

/// Resolve the `VK_LOADER_DRIVERS_SELECT` glob for `gpu` from the integrated vendor and
/// [`RenderConfig`].
///
/// ```
/// use ouro_gpu::{GpuChoice, IntegratedVendor, icd_select_glob};
/// use ouro_render::config::RenderConfig;
///
/// let cfg = RenderConfig::default();
/// assert_eq!(icd_select_glob(GpuChoice::Integrated, Some(IntegratedVendor::Intel), &cfg), "intel_icd*");
/// assert_eq!(icd_select_glob(GpuChoice::Discrete, Some(IntegratedVendor::Intel), &cfg), "nvidia_icd*");
/// ```
#[must_use]
pub fn icd_select_glob(
    gpu: GpuChoice,
    integrated_vendor: Option<IntegratedVendor>,
    config: &RenderConfig,
) -> String {
    match gpu {
        GpuChoice::Discrete => config.gpu().icd_select().discrete().to_owned(),
        GpuChoice::Integrated => {
            let configured = config.gpu().icd_select().integrated();
            if configured == "auto" {
                integrated_vendor
                    .unwrap_or(IntegratedVendor::Intel)
                    .default_icd_glob()
                    .to_owned()
            } else {
                configured.to_owned()
            }
        }
    }
}

/// Build the per-process launcher environment variable pairs (`VK_LOADER_DRIVERS_SELECT`,
/// optional glvnd variables for external GL launchers, and `OURO_GPU_LAUNCH`).
#[must_use]
pub fn build_launch_env(
    gpu: GpuChoice,
    generation: u64,
    integrated_vendor: Option<IntegratedVendor>,
    config: &RenderConfig,
    include_glvnd: bool,
) -> Vec<(OsString, OsString)> {
    let icd = icd_select_glob(gpu, integrated_vendor, config);
    let mut vars: Vec<(OsString, OsString)> = Vec::new();
    let mut names: Vec<String> = Vec::new();

    vars.push((
        OsString::from("VK_LOADER_DRIVERS_SELECT"),
        OsString::from(icd),
    ));
    names.push("VK_LOADER_DRIVERS_SELECT".to_owned());

    if include_glvnd && gpu == GpuChoice::Integrated {
        vars.push((
            OsString::from("__EGL_VENDOR_LIBRARY_FILENAMES"),
            OsString::from(MESA_EGL_VENDOR_FILE),
        ));
        names.push("__EGL_VENDOR_LIBRARY_FILENAMES".to_owned());
        vars.push((
            OsString::from("__GLX_VENDOR_LIBRARY_NAME"),
            OsString::from("mesa"),
        ));
        names.push("__GLX_VENDOR_LIBRARY_NAME".to_owned());
    }

    let marker = LaunchMarker {
        generation,
        vars: names,
    };
    vars.push((
        OsString::from(LAUNCH_MARKER),
        OsString::from(marker.format()),
    ));
    vars
}

/// Pre-thread hook passed to `ouro_runtime::main_init!(kind, pre_thread = [ouro_gpu::apply_launch_env])`
/// (`CORE-002` §1, E14).
///
/// Runs while the process is single-threaded, never mutates the environment directly, and
/// performs **zero D-Bus connections** and **zero Vulkan enumeration**. Returns
/// [`HookOutput`] idempotently across `main_init!`'s single safe self re-exec.
pub fn apply_launch_env(ctx: &PreThreadCtx) -> Result<HookOutput, HookError> {
    let config = load_cached_render_config();
    let paths = HostProbePaths::system();
    let decision_path = decision_file_path_from_runtime_dir(ctx.env("XDG_RUNTIME_DIR").as_deref());

    match decision_path {
        Some(ref path) => apply_launch_env_with(&paths, path, &config, |name| ctx.env(name)),
        None => apply_launch_env_with(
            &paths,
            Path::new("/nonexistent/ouro/gpu-decision"),
            &config,
            |name| ctx.env(name),
        ),
    }
}

/// Testable implementation of [`apply_launch_env`] with injectable sysfs/procfs paths,
/// decision file path, [`RenderConfig`], and environment lookup.
pub fn apply_launch_env_with<F>(
    paths: &HostProbePaths,
    decision_path: &Path,
    config: &RenderConfig,
    mut lookup_env: F,
) -> Result<HookOutput, HookError>
where
    F: FnMut(&str) -> Option<OsString>,
{
    let foreign =
        detect_foreign_overrides(|k| lookup_env(k).map(|v| v.to_string_lossy().into_owned()));
    if !foreign.is_empty() {
        let notes = foreign
            .into_iter()
            .map(|var| {
                HookNote::warn(
                    "ouro-gpu",
                    format!("GPU selection pinned by environment override: {var}"),
                )
            })
            .collect();
        return Ok(HookOutput {
            set_env: Vec::new(),
            notes,
        });
    }

    let host = detect_host_sysfs_only(paths)
        .map_err(|err| HookError::failed("ouro-gpu", format!("host detection failed: {err}")))?;

    let mut notes = Vec::new();
    let switchable = host.is_switchable(*config.gpu().require_rtd3());
    if !switchable || !*config.auto_switch() {
        if let Some(reason) = host.inactive_reason(*config.gpu().require_rtd3()) {
            notes.push(HookNote::warn("ouro-gpu", reason));
        } else {
            notes.push(HookNote::debug(
                "ouro-gpu",
                "host is not switchable or auto_switch disabled; leaving GPU env unfiltered",
            ));
        }
        return Ok(HookOutput {
            set_env: Vec::new(),
            notes,
        });
    }

    let decision_from_file = match read_decision_file(decision_path) {
        Ok(Some(file)) => Some(file),
        Ok(None) => None,
        Err(err) => {
            notes.push(HookNote::debug(
                "ouro-gpu",
                format!("ignoring corrupt gpu-decision file; recomputing from sysfs: {err}"),
            ));
            None
        }
    };

    let (gpu, generation, source_label) = if let Some(file) = decision_from_file {
        (file.decision, file.generation, "file")
    } else {
        let plan = read_platform_profile_sysfs(&paths.platform_profile_path).unwrap_or(None);
        let on_ac = is_on_ac_sysfs(&paths.power_supply_dir)
            .unwrap_or(None)
            .unwrap_or(false);
        let empty_unusable = BTreeSet::new();
        let (gpu, _reason) = compute_target(
            config,
            switchable,
            on_ac,
            plan.as_ref(),
            GpuChoice::Discrete,
            &empty_unusable,
        );
        (gpu, 0, "sysfs")
    };
    let _span = ouro_runtime::perf_span!("gpu.launch_env", source = source_label).entered();

    let set_env = build_launch_env(gpu, generation, host.integrated_vendor, config, false);
    notes.push(HookNote::info(
        "ouro-gpu",
        format!(
            "applied launch env for gpu={} generation={generation} source={source_label}",
            gpu.as_str()
        ),
    ));

    Ok(HookOutput { set_env, notes })
}

fn load_cached_render_config() -> RenderConfig {
    let Ok(registry) = Registry::builder().with::<RenderConfig>().build() else {
        return RenderConfig::default();
    };
    let dirs = ConfigDirs::from_env();
    let opts = OpenOptions::user(ouro_config::app_name!("ouro-gpu"), dirs);
    let Ok((store, _warnings)) = Store::open(&opts, &registry) else {
        return RenderConfig::default();
    };
    store
        .get::<RenderConfig>()
        .map(|arc| (*arc).clone())
        .unwrap_or_default()
}
