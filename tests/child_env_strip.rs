//! Child-environment GPU variable and marker stripping tests (`CORE-002` acceptance 10a).

use ouro_runtime::ProcessSpec;
use ouro_runtime::child_env::{GPU_ENV_VARS, LAUNCH_MARKER, REEXEC_MARKER, sanitize};
use std::process::{Command, Stdio};
use std::time::Duration;

/// Acceptance 10a: child spawned via `Exec::spawn_process` carries none of `GPU_ENV_VARS`,
/// `OURO_GPU_LAUNCH`, or `OURO_INIT_REEXEC`, while an explicit caller env var is preserved.
#[test]
fn spawn_process_strips_gpu_env_vars_and_markers_while_keeping_explicit() {
    let ex = ouro_test::exec();

    // Run a helper `/usr/bin/env` through `/bin/sh`? No: spawn `/usr/bin/env` directly via
    // `Exec::spawn_process`, first setting GPU vars in a wrapper shell that then invokes a child?
    // Even cleaner: `ProcessSpec::new("/usr/bin/env")` inherits our process env minus stripped vars,
    // AND we also verify `child_env::sanitize` directly on a `Command` that inherits GPU vars via
    // `/usr/bin/env` in a subshell or direct `ProcessSpec`!
    // Let's test both:
    // 1. `Exec::spawn_process` with explicit `DRI_PRIME=1` -> `DRI_PRIME=1` is present, and none
    //    of the other `GPU_ENV_VARS`, `OURO_GPU_LAUNCH`, `OURO_INIT_REEXEC` appear.
    let spec = ProcessSpec::new("/usr/bin/env")
        .env("DRI_PRIME", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let child = ex
        .spawn_process("child-env-strip", spec)
        .wait_timeout(Duration::from_secs(5))
        .expect("spawn job")
        .expect("spawn /usr/bin/env");
    let output = child.wait_with_output().expect("wait /usr/bin/env");
    assert!(output.status.success());

    let env_text = String::from_utf8_lossy(&output.stdout);
    let mut saw_dri_prime = false;
    for line in env_text.lines() {
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        if key == "DRI_PRIME" {
            assert_eq!(val, "1", "explicit DRI_PRIME must be preserved");
            saw_dri_prime = true;
            continue;
        }
        assert!(
            !GPU_ENV_VARS.contains(&key),
            "leaked GPU env var into child: {key}"
        );
        assert_ne!(key, LAUNCH_MARKER, "leaked OURO_GPU_LAUNCH into child");
        assert_ne!(key, REEXEC_MARKER, "leaked OURO_INIT_REEXEC into child");
    }
    assert!(saw_dri_prime, "explicit DRI_PRIME=1 must reach child");

    // 2. Synchronous `Command` with `child_env::sanitize` also strips all markers and GPU vars
    //    except those explicitly set by the caller.
    let mut cmd = Command::new("/usr/bin/env");
    cmd.env("DRI_PRIME", "1");
    sanitize(&mut cmd);
    let out2 = cmd.output().expect("run sanitized /usr/bin/env");
    assert!(out2.status.success());
    let env_text2 = String::from_utf8_lossy(&out2.stdout);
    assert!(env_text2.lines().any(|l| l == "DRI_PRIME=1"));
    for &var in GPU_ENV_VARS
        .iter()
        .chain(&[LAUNCH_MARKER, REEXEC_MARKER])
        .filter(|&&v| v != "DRI_PRIME")
    {
        assert!(
            !env_text2.lines().any(|l| l.starts_with(&format!("{var}="))),
            "sanitized Command leaked {var}"
        );
    }
}
