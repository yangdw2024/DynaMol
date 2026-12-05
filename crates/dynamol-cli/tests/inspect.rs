use serde_json::{Value, json};
use std::{path::Path, process::Command};

fn command(case: &str) -> Command {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../verification/fixtures/m2")
        .join(case);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dynamol"));
    cmd.arg("inspect")
        .arg("--gro")
        .arg(dir.join("frame.gro"))
        .arg("--top")
        .arg(dir.join("system.top"));
    cmd
}

#[test]
fn inspects_three_ordered_instances_and_resolves_source_atom() {
    for case in ["explicit", "generated"] {
        let output = command(case)
            .args(["--atom", "9", "--details"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let doc: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(doc["atom_count"], 10);
        assert_eq!(doc["mass_amu"], 140.0);
        assert_eq!(doc["blocks"][2]["atom_numbers"], json!([7, 10]));
        assert_eq!(doc["term_counts"][format!("pairs/1/{case}")], 2);
        assert_eq!(doc["term_counts"]["dihedrals/9"], 4);
        let atom = &doc["selected_atom"];
        assert_eq!(atom["position_nm"], json!([0.13, 2.28, 1.38]));
        assert_eq!(atom["molecule_number"], 3);
        assert_eq!(atom["atom"]["nr"], 3);
        assert_eq!(atom["atom"]["source"]["file"], "a.itp");
        assert_eq!(atom["excluded_atom_numbers"], json!([7, 8, 9, 10]));
        assert_eq!(
            doc["normalized_templates"]["TPL_A"]["exclusions"][0],
            json!([0, 1, 2, 3])
        );
        let pair = &doc["normalized_templates"]["TPL_A"]["pairs"][0];
        assert_eq!(pair["atoms"], json!([0, 3]));
        assert_eq!(pair["origin"], case);
        let expected_epsilon = if case == "explicit" {
            0.21
        } else {
            0.5_f64 * (0.4_f64 * 0.6_f64).sqrt()
        };
        assert!((pair["epsilon_kj_mol"].as_f64().unwrap() - expected_epsilon).abs() < 1e-15);
        assert_eq!(
            atom["interactions"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|t| t["global_atom_numbers"] == json!([7, 8, 9, 10]))
                .count(),
            2
        );
    }
}

#[test]
fn rejects_nonexistent_atoms_at_normal_entry_point() {
    for selector in ["0", "11", "-1"] {
        let output = command("explicit")
            .args(["--atom", selector])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn expands_exclusions_and_resolved_pairs_into_each_instance() {
    for number in [1, 7] {
        let output = command("exclusions")
            .args(["--atom", &number.to_string(), "--details"])
            .output()
            .unwrap();
        assert!(output.status.success());
        let doc: Value = serde_json::from_slice(&output.stdout).unwrap();
        let selected = &doc["selected_atom"];
        assert_eq!(
            selected["excluded_atom_numbers"],
            json!([number, number + 1, number + 2, number + 3])
        );
        assert_eq!(
            selected["resolved_pairs"][0]["global_atom_numbers"],
            json!([number, number + 3])
        );
        let norm = &doc["normalized_templates"]["TPL_A"];
        assert_eq!(norm["exclusions"][1], json!([0, 1, 2]));
        assert_eq!(norm["exclusions"][3], json!([0, 2, 3]));
        assert_eq!(
            doc["templates"]["TPL_A"]["excluded_unordered_nonself_pairs"],
            5
        );
    }
}
