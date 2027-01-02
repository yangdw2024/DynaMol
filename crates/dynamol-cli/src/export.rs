//! Trajectory exporter (`dynamol export`) converting `.dmtj` or GROMACS `.xtc`
//! trajectories into standard `.gro` or `.pdb` multi-frame files for MolNova / VMD.

use dynamol_io::traj::{TrajFrame, read_trajectory_strided};
use dynamol_io::xtc::XtcWriter;
use serde_json::json;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Clone)]
struct AtomMeta {
    res_num: usize,
    res_name: String,
    atom_name: String,
    element: String,
}

fn infer_element(atom_name: &str) -> String {
    let letters: String = atom_name
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    let up = letters.to_ascii_uppercase();
    if up.starts_with("CL") {
        "CL".into()
    } else if up.starts_with("BR") {
        "BR".into()
    } else if up.starts_with("SI") {
        "SI".into()
    } else if let Some(ch) = up.chars().next() {
        ch.to_string()
    } else {
        "C".into()
    }
}

fn load_atom_meta(gro_path: Option<&Path>, top_path: Option<&Path>) -> Result<Vec<AtomMeta>, String> {
    if let (Some(g), Some(t)) = (gro_path, top_path) {
        let model = dynamol_io::load(g, t)?;
        return Ok(model
            .gro
            .atoms
            .iter()
            .map(|a| AtomMeta {
                res_num: a.residue_number as usize,
                res_name: a.residue_name.clone(),
                atom_name: a.atom_name.clone(),
                element: infer_element(&a.atom_name),
            })
            .collect());
    }
    if let Some(g) = gro_path {
        let gro = dynamol_io::gro::read_gro(g)?;
        return Ok(gro
            .atoms
            .iter()
            .map(|a| AtomMeta {
                res_num: a.residue_number as usize,
                res_name: a.residue_name.clone(),
                atom_name: a.atom_name.clone(),
                element: infer_element(&a.atom_name),
            })
            .collect());
    }
    if let Some(t) = top_path {
        let top = dynamol_io::top::read_top(t)?;
        let mut meta = Vec::new();
        let mut res_idx = 0usize;
        for block in &top.blocks {
            let tmpl = &top.templates[&block.name];
            for _ in 0..block.count {
                res_idx += 1;
                for a in &tmpl.atoms {
                    meta.push(AtomMeta {
                        res_num: res_idx,
                        res_name: a.residue.clone(),
                        atom_name: a.name.clone(),
                        element: infer_element(&a.name),
                    });
                }
            }
        }
        return Ok(meta);
    }
    Ok(Vec::new())
}

fn write_gro_frames(
    path: &Path,
    frames: &[&TrajFrame],
    meta: &[AtomMeta],
) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);
    for f in frames {
        let n = f.positions.len();
        writeln!(
            w,
            "DynaMol export topo_v={} step={} t={:.5} ps",
            f.topology_version, f.step, f.time_ps
        )
        .map_err(|e| e.to_string())?;
        writeln!(w, "{n:5}").map_err(|e| e.to_string())?;
        for (idx, p) in f.positions.iter().enumerate() {
            let (rnum, rname, aname) = if let Some(m) = meta.get(idx) {
                (m.res_num % 100_000, m.res_name.as_str(), m.atom_name.as_str())
            } else {
                (1usize, "MOL", "C")
            };
            let r5: String = rname.chars().take(5).collect();
            let a5: String = aname.chars().take(5).collect();
            writeln!(
                w,
                "{:5}{:<5}{:>5}{:5}{:8.3}{:8.3}{:8.3}",
                rnum,
                r5,
                a5,
                (idx + 1) % 100_000,
                p[0],
                p[1],
                p[2]
            )
            .map_err(|e| e.to_string())?;
        }
        let d = f.cell.diagonal;
        let t = f.cell.tilt;
        if t.iter().all(|&v| v.abs() < 1e-12) {
            writeln!(w, "{:10.5}{:10.5}{:10.5}", d[0], d[1], d[2]).map_err(|e| e.to_string())?;
        } else {
            writeln!(
                w,
                "{:10.5}{:10.5}{:10.5} {:10.5} {:10.5} {:10.5} {:10.5} {:10.5} {:10.5}",
                d[0], d[1], d[2], 0.0, 0.0, t[0], 0.0, t[1], t[2]
            )
            .map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_pdb_frames(
    path: &Path,
    frames: &[&TrajFrame],
    meta: &[AtomMeta],
) -> Result<(), String> {
    let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(file);
    for (m_idx, f) in frames.iter().enumerate() {
        let d = f.cell.diagonal;
        writeln!(
            w,
            "REMARK    DynaMol topo_v={} step={} t={:.5} ps",
            f.topology_version, f.step, f.time_ps
        )
        .map_err(|e| e.to_string())?;
        writeln!(
            w,
            "CRYST1{:9.3}{:9.3}{:9.3}{:7.2}{:7.2}{:7.2} P 1           1",
            d[0] * 10.0,
            d[1] * 10.0,
            d[2] * 10.0,
            90.0,
            90.0,
            90.0
        )
        .map_err(|e| e.to_string())?;
        writeln!(w, "MODEL {:8}", m_idx + 1).map_err(|e| e.to_string())?;
        for (idx, p) in f.positions.iter().enumerate() {
            let (rnum, rname, aname, elem) = if let Some(m) = meta.get(idx) {
                (
                    m.res_num % 10_000,
                    m.res_name.as_str(),
                    m.atom_name.as_str(),
                    m.element.as_str(),
                )
            } else {
                (1usize, "MOL", "C", "C")
            };
            let r3: String = rname.chars().take(3).collect();
            let a4: String = aname.chars().take(4).collect();
            let e2: String = elem.chars().take(2).collect();
            writeln!(
                w,
                "ATOM  {:5} {:<4} {:>3} A{:4}    {:8.3}{:8.3}{:8.3}  1.00  0.00          {:>2}",
                (idx + 1) % 100_000,
                a4,
                r3,
                rnum,
                p[0] * 10.0,
                p[1] * 10.0,
                p[2] * 10.0,
                e2
            )
            .map_err(|e| e.to_string())?;
        }
        writeln!(w, "ENDMDL").map_err(|e| e.to_string())?;
    }
    writeln!(w, "END").map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())
}

fn write_xtc_frames(path: &Path, frames: &[&TrajFrame]) -> Result<(), String> {
    let mut w = XtcWriter::create(path)?;
    for f in frames {
        w.write_frame(f)?;
    }
    w.flush()
}

pub fn run(args: &[String]) -> Result<(), String> {
    let usage = "usage: dynamol export <traj.dmtj|traj.xtc> --out <prefix> --format gro|pdb|xtc [--top <system.top>] [--gro <frame.gro>] [--frame-stride 1] [--max-frames N]";
    if args
        .first()
        .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        println!(
            "{usage}\n\nEXAMPLE:\n  dynamol export traj.xtc --out exported/vis --format pdb --gro frame.gro --top system.top"
        );
        return Ok(());
    }
    if args.is_empty() {
        return Err(usage.into());
    }
    let traj_path = PathBuf::from(&args[0]);
    let mut out_prefix: Option<PathBuf> = None;
    let mut format = String::from("gro");
    let mut top_path: Option<PathBuf> = None;
    let mut gro_path: Option<PathBuf> = None;
    let mut frame_stride = 1usize;
    let mut max_frames: Option<usize> = None;

    let mut i = 1;
    while i < args.len() {
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {}", args[idx]))
        };
        match args[i].as_str() {
            "--out" => { out_prefix = Some(PathBuf::from(next(i)?)); i += 2; }
            "--format" => { format = next(i)?.to_ascii_lowercase(); i += 2; }
            "--top" => { top_path = Some(PathBuf::from(next(i)?)); i += 2; }
            "--gro" => { gro_path = Some(PathBuf::from(next(i)?)); i += 2; }
            "--frame-stride" => {
                frame_stride = next(i)?.parse().map_err(|_| "bad --frame-stride")?;
                if frame_stride == 0 {
                    return Err("--frame-stride must be >= 1".into());
                }
                i += 2;
            }
            "--max-frames" => {
                max_frames = Some(next(i)?.parse().map_err(|_| "bad --max-frames")?);
                i += 2;
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }

    if format != "gro" && format != "pdb" && format != "xtc" {
        return Err(format!(
            "unsupported --format {format} (expected gro, pdb, or xtc)"
        ));
    }
    let prefix = out_prefix.ok_or("missing --out <prefix>")?;
    crate::onboarding::ensure_parent_dir(&prefix)?;
    let frames = read_trajectory_strided(&traj_path, frame_stride, max_frames)?;
    if frames.is_empty() {
        return Err("trajectory contains zero frames".into());
    }
    let meta = load_atom_meta(gro_path.as_deref(), top_path.as_deref())?;

    // Group frames by topology_version so variable-N evaporation trajectories produce valid per-version files
    let mut by_ver: BTreeMap<u64, Vec<&TrajFrame>> = BTreeMap::new();
    for f in &frames {
        by_ver.entry(f.topology_version).or_default().push(f);
    }

    let multi_ver = by_ver.len() > 1;
    let mut exported = Vec::new();
    let suffix = format!(".{format}");
    for (ver, vframes) in &by_ver {
        let p_str = prefix.to_string_lossy();
        let file_path = if multi_ver {
            let stem = p_str.strip_suffix(&suffix).unwrap_or(&p_str);
            PathBuf::from(format!("{stem}_v{ver}.{format}"))
        } else if p_str.ends_with(&suffix) {
            prefix.clone()
        } else {
            PathBuf::from(format!("{p_str}.{format}"))
        };
        if format == "gro" {
            write_gro_frames(&file_path, vframes, &meta)?;
        } else if format == "pdb" {
            write_pdb_frames(&file_path, vframes, &meta)?;
        } else {
            write_xtc_frames(&file_path, vframes)?;
        }
        exported.push(json!({
            "topology_version": ver,
            "frames": vframes.len(),
            "atoms": vframes[0].positions.len(),
            "path": file_path.display().to_string(),
        }));
    }

    let out = json!({
        "input": traj_path.display().to_string(),
        "format": format,
        "total_frames": frames.len(),
        "topology_versions": by_ver.len(),
        "exported_files": exported,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?
    );
    Ok(())
}
