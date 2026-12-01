use std::{
    fs,
    path::Path,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn fixture() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../verification/fixtures/molecular/explicit-force-switch")
}

#[test]
fn charged_inputs_fail_at_the_normal_command_without_partial_output() {
    let directory = std::env::temp_dir().join(format!(
        "dynamol-charged-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&directory).unwrap();
    for file in ["system.top", "frame.gro", "a.itp", "b.itp"] {
        fs::copy(fixture().join(file), directory.join(file)).unwrap();
    }
    let path = directory.join("a.itp");
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains("1 XT 1 MOLA A1 1 0 12"));
    fs::write(
        &path,
        text.replace("1 XT 1 MOLA A1 1 0 12", "1 XT 1 MOLA A1 1 0.1 12"),
    )
    .unwrap();
    for backend in ["cpu", "oracle"] {
        let output = Command::new(env!("CARGO_BIN_EXE_dynamol"))
            .args(["molecular-point", backend, "--gro"])
            .arg(directory.join("frame.gro"))
            .arg("--top")
            .arg(directory.join("system.top"))
            .args([
                "--cutoff",
                "1",
                "--modifier",
                "force-switch",
                "--switch",
                "0.8",
            ])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("requires zero partial charges"));
    }
    for file in ["system.top", "frame.gro", "a.itp", "b.itp"] {
        fs::remove_file(directory.join(file)).unwrap();
    }
    fs::remove_dir(directory).unwrap();
}

#[test]
fn invalid_cutoff_and_switch_parameters_produce_errors() {
    for (cutoff, switch) in [
        ("NaN", "0.8"),
        ("0", "0.8"),
        ("3", "0.8"),
        ("1", "1.1"),
        ("1", "NaN"),
    ] {
        let root = fixture();
        let output = Command::new(env!("CARGO_BIN_EXE_dynamol"))
            .args(["molecular-point", "cpu", "--gro"])
            .arg(root.join("frame.gro"))
            .arg("--top")
            .arg(root.join("system.top"))
            .args([
                "--cutoff",
                cutoff,
                "--modifier",
                "force-switch",
                "--switch",
                switch,
            ])
            .output()
            .unwrap();
        assert!(!output.status.success(), "{cutoff} {switch}");
        assert!(output.stdout.is_empty());
    }
}
