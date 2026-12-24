//! Unit tests for CLI binary resolution and version-gate probing.

use super::*;

#[test]
fn parses_typical_output() {
    assert_eq!(
        parse_version("2.0.4 (Claude Code)\n").as_deref(),
        Some("2.0.4")
    );
}

#[test]
fn rejects_non_numeric_prefix() {
    assert_eq!(parse_version("claude version 2.0.4"), None);
}

#[test]
fn version_compare() {
    assert!(version_lt("1.9.9", "2.0.0"));
    assert!(version_lt("2.0.0", "2.0.1"));
    assert!(!version_lt("2.0.0", "2.0.0"));
    assert!(!version_lt("2.1.0", "2.0.9"));
}

#[test]
fn version_compare_strips_prerelease() {
    assert!(!version_lt("2.0.0-rc.1", "2.0.0"));
}

#[test]
fn first_existing_skips_missing_candidates_and_returns_first_file() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("missing/claude");
    let real = dir.path().join("claude");
    std::fs::write(&real, b"#!/bin/sh\n").expect("write fake binary");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o755))
            .expect("set permissions");
    }

    assert_eq!(first_existing(std::slice::from_ref(&missing)), None);
    assert_eq!(first_existing(&[missing, real.clone()]), Some(real));
}

#[cfg(unix)]
#[test]
fn first_existing_skips_non_executable_files() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempfile::tempdir().expect("tempdir");
    let non_executable = dir.path().join("not-executable");
    let executable = dir.path().join("executable");
    std::fs::write(&non_executable, b"#!/bin/sh\n").expect("write file");
    std::fs::write(&executable, b"#!/bin/sh\n").expect("write file");
    std::fs::set_permissions(&non_executable, std::fs::Permissions::from_mode(0o644))
        .expect("set permissions");
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o755))
        .expect("set permissions");

    assert_eq!(
        first_existing(&[non_executable, executable.clone()]),
        Some(executable)
    );
}

#[test]
fn well_known_candidates_put_native_install_first() {
    let candidates = well_known_candidates();
    assert!(!candidates.is_empty());
    match dirs::home_dir() {
        Some(home) => assert_eq!(candidates[0], home.join(".local/bin/claude")),
        None => assert_eq!(candidates[0], std::path::Path::new("/usr/local/bin/claude")),
    }
}

/// A working `claude` is started once for its version; an updated one is asked again.
#[cfg(unix)]
#[test]
fn a_working_claude_is_asked_once_until_it_changes() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let (bin, log) = (dir.path().join("claude"), dir.path().join("asked"));
    let put = |version: &str| {
        // written apart and moved in, so it is never busy while it is started
        let new = dir.path().join("new");
        std::fs::write(&new, format!("#!/bin/sh\necho x >> '{}'\necho '{version} (Claude Code)'\n", log.display())).unwrap();
        std::fs::set_permissions(&new, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::rename(&new, &bin).unwrap();
    };
    let asked = || std::fs::read_to_string(&log).unwrap_or_default().lines().count();
    let version = || match known_or_ask(bin.clone()) {
        CliStatus::Ok { version, .. } => version,
        other => panic!("{other:?}"),
    };
    put("99.0.0");
    assert_eq!((version(), version(), version()), ("99.0.0".into(), "99.0.0".into(), "99.0.0".into()));
    assert_eq!(asked(), 1);
    put("99.10.0");
    assert_eq!((version(), asked()), ("99.10.0".to_string(), 2));
}
