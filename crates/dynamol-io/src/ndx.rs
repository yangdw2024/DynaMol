//! GROMACS `.ndx` atom-index group reader and writer (`gmx make_ndx` compatible).
//!
//! Stores 0-based atom indices internally while reading/writing standard 1-based
//! whitespace-separated integer lists under `[ GroupName ]` headers.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

/// Parsed GROMACS `.ndx` index-group table.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IndexFile {
    /// Ordered group names preserving file appearance order.
    pub order: Vec<String>,
    /// Map from exact group name to 0-based atom indices.
    pub groups: BTreeMap<String, Vec<usize>>,
}

impl IndexFile {
    /// Parse `.ndx` content from an in-memory string (1-based indices converted to 0-based).
    pub fn parse_str(content: &str, source_label: &str) -> Result<Self, String> {
        let mut out = Self::default();
        let mut current: Option<String> = None;

        for (line_idx, raw_line) in content.lines().enumerate() {
            let line_no = line_idx + 1;
            let trimmed = raw_line.split(';').next().unwrap_or("").trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('[') {
                if !trimmed.ends_with(']') {
                    return Err(format!(
                        "{source_label}:{line_no}: unclosed index group header '{trimmed}'"
                    ));
                }
                let name = trimmed[1..trimmed.len() - 1].trim().to_string();
                if name.is_empty() {
                    return Err(format!(
                        "{source_label}:{line_no}: empty index group name"
                    ));
                }
                if !out.groups.contains_key(&name) {
                    out.order.push(name.clone());
                    out.groups.insert(name.clone(), Vec::new());
                }
                current = Some(name);
                continue;
            }
            let Some(group_name) = current.as_ref() else {
                return Err(format!(
                    "{source_label}:{line_no}: atom index found before any '[ Group ]' header"
                ));
            };
            let entry = out
                .groups
                .get_mut(group_name)
                .ok_or_else(|| format!("{source_label}:{line_no}: internal missing group '{group_name}'"))?;
            for tok in trimmed.split_whitespace() {
                let one_based: usize = tok.parse().map_err(|_| {
                    format!("{source_label}:{line_no}: invalid atom index '{tok}' in group '{group_name}'")
                })?;
                if one_based == 0 {
                    return Err(format!(
                        "{source_label}:{line_no}: atom indices in GROMACS .ndx are 1-based (got 0)"
                    ));
                }
                entry.push(one_based - 1);
            }
        }

        if out.groups.is_empty() {
            return Err(format!("{source_label}: no '[ Group ]' sections found in .ndx file"));
        }
        Ok(out)
    }

    /// Read and parse a GROMACS `.ndx` file from disk.
    pub fn read(path: &Path) -> Result<Self, String> {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("failed to read .ndx file '{}': {e}", path.display()))?;
        Self::parse_str(&content, &path.display().to_string())
    }

    /// Format as standard GROMACS `.ndx` text (1-based indices, 15 per line).
    pub fn to_ndx_string(&self) -> String {
        let mut buf = String::new();
        for name in &self.order {
            if let Some(indices) = self.groups.get(name) {
                buf.push_str(&format!("[ {name} ]\n"));
                for chunk in indices.chunks(15) {
                    for (j, &idx) in chunk.iter().enumerate() {
                        if j > 0 {
                            buf.push(' ');
                        }
                        buf.push_str(&format!("{:>6}", idx + 1));
                    }
                    buf.push('\n');
                }
                buf.push('\n');
            }
        }
        buf
    }

    /// Write this index table in GROMACS `.ndx` format.
    pub fn write(&self, path: &Path) -> Result<(), String> {
        fs::write(path, self.to_ndx_string())
            .map_err(|e| format!("failed to write .ndx file '{}': {e}", path.display()))
    }

    /// Look up a group by exact name first, then ASCII case-insensitive fallback.
    pub fn group(&self, name: &str) -> Option<&[usize]> {
        if let Some(v) = self.groups.get(name) {
            return Some(v.as_slice());
        }
        let target = name.trim();
        self.groups
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(target))
            .map(|(_, v)| v.as_slice())
    }

    /// Validate that every atom index across all groups is `< n_atoms`.
    pub fn validate_atom_count(&self, n_atoms: usize) -> Result<(), String> {
        for (name, indices) in &self.groups {
            for &idx in indices {
                if idx >= n_atoms {
                    return Err(format!(
                        ".ndx group '{name}' references atom {} (1-based), exceeding system atom count {n_atoms}",
                        idx + 1
                    ));
                }
            }
        }
        Ok(())
    }

    /// Resolve the set of uppercase molecule template names spanned by a named `.ndx` group.
    pub fn templates_for_group(
        &self,
        group_name: &str,
        atom_template_names: &[String],
    ) -> Result<BTreeSet<String>, String> {
        let indices = self.group(group_name).ok_or_else(|| {
            format!(
                "group '{group_name}' not found in .ndx (available: {})",
                self.order.join(", ")
            )
        })?;
        let mut templates = BTreeSet::new();
        for &idx in indices {
            let tmpl = atom_template_names.get(idx).ok_or_else(|| {
                format!(
                    ".ndx group '{group_name}' atom {} out of range (system has {} atoms)",
                    idx + 1,
                    atom_template_names.len()
                )
            })?;
            templates.insert(tmpl.to_ascii_uppercase());
        }
        Ok(templates)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_roundtrips_and_resolves_gromacs_ndx_groups() {
        let sample = "\
; GROMACS index file
[ System ]
   1    2    3    4    5    6

[ Donor ]
   1    2    3

[ Acceptor ]
   4    5
   6
";
        let ndx = IndexFile::parse_str(sample, "test.ndx").expect("parse ndx");
        assert_eq!(ndx.order, vec!["System", "Donor", "Acceptor"]);
        assert_eq!(ndx.group("donor"), Some(&[0usize, 1, 2][..]));
        assert_eq!(ndx.group("Acceptor"), Some(&[3usize, 4, 5][..]));
        ndx.validate_atom_count(6).expect("valid bounds");
        assert!(ndx.validate_atom_count(5).is_err());

        let atom_tmpls = vec![
            "PM6".into(),
            "PM6".into(),
            "PM6".into(),
            "Y6".into(),
            "Y6".into(),
            "Y6".into(),
        ];
        let d_set = ndx.templates_for_group("Donor", &atom_tmpls).expect("donor templates");
        assert_eq!(d_set.len(), 1);
        assert!(d_set.contains("PM6"));

        let reparsed = IndexFile::parse_str(&ndx.to_ndx_string(), "rt.ndx").expect("roundtrip");
        assert_eq!(reparsed, ndx);
    }

    #[test]
    fn rejects_zero_index_and_orphan_indices() {
        assert!(IndexFile::parse_str("1 2 3\n", "orphan.ndx").is_err());
        assert!(IndexFile::parse_str("[ Bad ]\n0 1\n", "zero.ndx").is_err());
        assert!(IndexFile::parse_str("[ Unclosed\n1 2\n", "bad.ndx").is_err());
    }
}
