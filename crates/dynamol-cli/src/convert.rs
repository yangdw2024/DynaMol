//! Native structure format conversion (`dynamol convert`) and GROMACS `.ndx` index
//! generator (`dynamol make-ndx`) — zero external GROMACS/OpenBabel dependency.

use dynamol_io::gro::{self, Gro};
use dynamol_io::ndx::IndexFile;
use dynamol_io::pdb;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn read_structure_any(path: &Path) -> Result<(Gro, &'static str), String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "gro" => Ok((gro::read_gro(path)?, "gro")),
        "pdb" | "ent" => Ok((pdb::read_pdb(path)?, "pdb")),
        other => Err(format!(
            "unsupported input structure format '.{other}' (expected .gro or .pdb)"
        )),
    }
}

pub fn run_convert(args: &[String]) -> Result<(), String> {
    let usage = "\
DynaMol Structure Converter (.gro <-> .pdb <-> .xyz)

USAGE:
  dynamol convert <input.gro|input.pdb> <output.gro|output.pdb|output.xyz>
  dynamol convert --in <input> --out <output>

EXAMPLES:
  dynamol convert examples/opv_pm6_y6_fullatom/wet_film.gro film.pdb
  dynamol convert film.pdb rebuilt.gro
  dynamol convert examples/quickstart/frame.gro frame.xyz";

    if args.is_empty()
        || args
            .iter()
            .any(|a| matches!(a.as_str(), "-h" | "--help" | "help"))
    {
        println!("{usage}");
        return Ok(());
    }

    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in" | "-i" => {
                i += 1;
                input = Some(PathBuf::from(
                    args.get(i).ok_or("missing path after --in")?,
                ));
            }
            "--out" | "-o" => {
                i += 1;
                output = Some(PathBuf::from(
                    args.get(i).ok_or("missing path after --out")?,
                ));
            }
            other if !other.starts_with('-') => {
                if input.is_none() {
                    input = Some(PathBuf::from(other));
                } else if output.is_none() {
                    output = Some(PathBuf::from(other));
                } else {
                    return Err(format!("unexpected extra argument '{other}'\n\n{usage}"));
                }
            }
            other => return Err(format!("unknown option '{other}'\n\n{usage}")),
        }
        i += 1;
    }

    let in_path = input.ok_or_else(|| format!("missing input path\n\n{usage}"))?;
    let out_path = output.ok_or_else(|| format!("missing output path\n\n{usage}"))?;
    let (structure, in_fmt) = read_structure_any(&in_path)?;

    let out_ext = out_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    match out_ext.as_str() {
        "gro" => gro::write_gro(&out_path, &structure)?,
        "pdb" => pdb::write_pdb(&out_path, &structure)?,
        "xyz" => pdb::write_xyz(&out_path, &structure)?,
        other => {
            return Err(format!(
                "unsupported output structure format '.{other}' (expected .gro, .pdb, or .xyz)"
            ));
        }
    }

    let summary = json!({
        "status": "ok",
        "input": in_path.display().to_string(),
        "input_format": in_fmt,
        "output": out_path.display().to_string(),
        "output_format": out_ext,
        "atoms": structure.atoms.len(),
        "box_diagonal_nm": structure.cell.diagonal,
        "box_tilt_nm": structure.cell.tilt,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
    );
    Ok(())
}

pub fn run_make_ndx(args: &[String]) -> Result<(), String> {
    let usage = "\
DynaMol GROMACS Index Generator (dynamol make-ndx)

Automatically generates standard GROMACS `.ndx` atom groups ([ System ], [ Heavy ],
[ Hydrogens ], plus one group per unique residue name) and optional custom combinations.

USAGE:
  dynamol make-ndx --gro <structure.gro|structure.pdb> --out <index.ndx> [--group Name=RES1,RES2]...

EXAMPLES:
  dynamol make-ndx --gro examples/opv_pm6_y6_fullatom/wet_film.gro --out index.ndx \\
    --group Donor=PM6 --group Acceptor=Y6 --group ActiveLayer=PM6,Y6";

    if args.is_empty()
        || args
            .iter()
            .any(|a| matches!(a.as_str(), "-h" | "--help" | "help"))
    {
        println!("{usage}");
        return Ok(());
    }

    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut custom_specs: Vec<(String, Vec<String>)> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--gro" | "--pdb" | "--in" | "-f" => {
                i += 1;
                input = Some(PathBuf::from(
                    args.get(i).ok_or("missing path after --gro")?,
                ));
            }
            "--out" | "-o" => {
                i += 1;
                output = Some(PathBuf::from(
                    args.get(i).ok_or("missing path after --out")?,
                ));
            }
            "--group" | "-g" => {
                i += 1;
                let spec = args.get(i).ok_or("missing Name=RES1,RES2 after --group")?;
                let (name, rhs) = spec
                    .split_once('=')
                    .ok_or_else(|| format!("invalid --group '{spec}' (expected Name=RES1,RES2)"))?;
                let gname = name.trim();
                let res_list: Vec<String> = rhs
                    .split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if gname.is_empty() || res_list.is_empty() {
                    return Err(format!("invalid empty --group '{spec}'"));
                }
                custom_specs.push((gname.to_string(), res_list));
            }
            other => return Err(format!("unknown option '{other}'\n\n{usage}")),
        }
        i += 1;
    }

    let in_path = input.ok_or_else(|| format!("missing --gro <structure>\n\n{usage}"))?;
    let out_path = output.unwrap_or_else(|| PathBuf::from("index.ndx"));
    let (structure, _) = read_structure_any(&in_path)?;

    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut push_group = |name: String, atoms: Vec<usize>| {
        if !groups.contains_key(&name) {
            order.push(name.clone());
        }
        groups.insert(name, atoms);
    };

    let n = structure.atoms.len();
    push_group("System".into(), (0..n).collect());

    let mut heavy = Vec::new();
    let mut hydrogens = Vec::new();
    let mut residue_order: Vec<String> = Vec::new();
    let mut residue_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (idx0, atom) in structure.atoms.iter().enumerate() {
        let elem = pdb::infer_element_symbol(&atom.atom_name);
        if elem == "H" {
            hydrogens.push(idx0);
        } else {
            heavy.push(idx0);
        }
        if !residue_groups.contains_key(&atom.residue_name) {
            residue_order.push(atom.residue_name.clone());
        }
        residue_groups
            .entry(atom.residue_name.clone())
            .or_default()
            .push(idx0);
    }

    if !heavy.is_empty() {
        push_group("Heavy".into(), heavy);
    }
    if !hydrogens.is_empty() {
        push_group("Hydrogens".into(), hydrogens);
    }
    for rname in residue_order {
        if let Some(indices) = residue_groups.get(&rname) {
            push_group(rname, indices.clone());
        }
    }

    for (gname, res_list) in custom_specs {
        let wanted: BTreeSet<String> = res_list.into_iter().collect();
        let mut combined = Vec::new();
        for (idx0, atom) in structure.atoms.iter().enumerate() {
            if wanted.contains(&atom.residue_name) {
                combined.push(idx0);
            }
        }
        if combined.is_empty() {
            return Err(format!(
                "custom --group '{gname}' matched 0 atoms in '{}'",
                in_path.display()
            ));
        }
        push_group(gname, combined);
    }

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }

    let ndx = IndexFile { groups, order };
    ndx.write(&out_path)?;

    let group_counts: Vec<_> = ndx
        .order
        .iter()
        .map(|g| json!({ "name": g, "atoms": ndx.groups.get(g).map_or(0, Vec::len) }))
        .collect();
    let summary = json!({
        "status": "ok",
        "input": in_path.display().to_string(),
        "output": out_path.display().to_string(),
        "total_atoms": n,
        "groups": group_counts,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn make_ndx_writes_exact_1_based_indices_without_off_by_one() {
        let tmp = std::env::temp_dir().join(format!(
            "dynamol_make_ndx_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("mkdir");
        let gro = tmp.join("mini.gro");
        let ndx_out = tmp.join("index.ndx");
        std::fs::write(
            &gro,
            "mini\n3\n    1SOL     OW    1   0.100   0.100   0.100\n    1SOL    HW1    2   0.196   0.100   0.100\n    2CH4     C1    3   0.500   0.500   0.500\n   2.00000   2.00000   2.00000\n",
        )
        .expect("write gro");
        run_make_ndx(&[
            "--gro".into(),
            gro.display().to_string(),
            "--out".into(),
            ndx_out.display().to_string(),
            "--group".into(),
            "Solute=CH4".into(),
        ])
        .expect("run_make_ndx");
        let parsed = IndexFile::read(&ndx_out).expect("parse ndx");
        assert_eq!(parsed.group("System"), Some(&[0, 1, 2][..]));
        assert_eq!(parsed.group("Heavy"), Some(&[0, 2][..]));
        assert_eq!(parsed.group("Hydrogens"), Some(&[1][..]));
        assert_eq!(parsed.group("Solute"), Some(&[2][..]));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
