use std::collections::HashMap;
fn update_top_molecules_count(top_raw: &str, mol_name: &str, new_count: usize) -> String {
    let mut in_molecules = false;
    let mut out = Vec::new();
    let mut counts: HashMap<String, usize> = HashMap::new();
    counts.insert(mol_name.to_ascii_uppercase(), new_count);

    for line in top_raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            in_molecules = trimmed.to_ascii_lowercase().contains("molecules");
            out.push(line.to_string());
            continue;
        }
        if in_molecules && !trimmed.is_empty() && !trimmed.starts_with(';') {
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() >= 2 && parts[0].eq_ignore_ascii_case(mol_name) {
                if new_count == 0 {
                    out.push(format!("; {line} (evaporated to 0)"));
                } else {
                    out.push(format!("{:<12} {}", parts[0], new_count));
                }
                continue;
            }
        }
        out.push(line.to_string());
    }
    out.join("\n") + "\n"
}

fn main() {
    let input = "[ molecules ]\nPM6 1\nCF 2\nL8B 1\nCF 3\n";
    let expected_remaining = 4usize;
    let output = update_top_molecules_count(input, "CF", expected_remaining);
    let counts: Vec<usize> = output.lines().filter_map(|line| {
        let fields: Vec<_> = line.split_whitespace().collect();
        if fields.len() >= 2 && fields[0] == "CF" { fields[1].parse().ok() } else { None }
    }).collect();
    let actual_total: usize = counts.iter().sum();
    println!("Input CF blocks: [2, 3]; desired remaining total: {}", expected_remaining);
    println!("Output topology:\n{}", output);
    println!("Output CF block counts: {:?}; total: {}", counts, actual_total);
    println!("TOTAL_MATCHES_EXPECTATION={}", actual_total == expected_remaining);
    assert_eq!(counts, vec![4, 4], "Observed result no longer matches source behavior");
    assert_ne!(actual_total, expected_remaining, "The targeted defect was not reproduced");
}