//! Native PDB (Protein Data Bank) structure reader/writer and XYZ exporter.
//!
//! Coordinates are converted cleanly between PDB Angstroms (1e-10 m) and DynaMol's
//! internal nanometer (nm) convention, preserving full orthorhombic and skewed
//! triclinic `CRYST1` lattice geometry in GROMACS upper-triangular basis order.

use crate::gro::{Gro, GroAtom};
use dynamol_core::{Cell, Vec3};
use sha2::{Digest, Sha256};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

/// Convert a DynaMol `Cell` (nm) to PDB `CRYST1` parameters `(a, b, c, alpha, beta, gamma)` in Angstrom & degrees.
pub fn cell_to_cryst1(cell: Cell) -> (f64, f64, f64, f64, f64, f64) {
    let [ax, by, cz] = cell.diagonal;
    let [bx, cx, cy] = cell.tilt;
    let a = ax;
    let b = (bx * bx + by * by).sqrt();
    let c = (cx * cx + cy * cy + cz * cz).sqrt();
    let dot_bc = bx * cx + by * cy;
    let dot_ac = ax * cx;
    let dot_ab = ax * bx;
    let alpha = (dot_bc / (b * c).max(1e-18)).clamp(-1.0, 1.0).acos().to_degrees();
    let beta = (dot_ac / (a * c).max(1e-18)).clamp(-1.0, 1.0).acos().to_degrees();
    let gamma = (dot_ab / (a * b).max(1e-18)).clamp(-1.0, 1.0).acos().to_degrees();
    (a * 10.0, b * 10.0, c * 10.0, alpha, beta, gamma)
}

/// Convert PDB `CRYST1` parameters `(a, b, c, alpha, beta, gamma)` in Angstrom & degrees to a DynaMol `Cell` (nm).
pub fn cryst1_to_cell(
    a_ang: f64,
    b_ang: f64,
    c_ang: f64,
    alpha_deg: f64,
    beta_deg: f64,
    gamma_deg: f64,
) -> Result<Cell, String> {
    if !(a_ang.is_finite()
        && b_ang.is_finite()
        && c_ang.is_finite()
        && a_ang > 0.0
        && b_ang > 0.0
        && c_ang > 0.0)
    {
        return Err("invalid CRYST1 box lengths".into());
    }
    if !(alpha_deg.is_finite()
        && beta_deg.is_finite()
        && gamma_deg.is_finite()
        && alpha_deg > 0.0
        && alpha_deg < 180.0
        && beta_deg > 0.0
        && beta_deg < 180.0
        && gamma_deg > 0.0
        && gamma_deg < 180.0)
    {
        return Err("invalid CRYST1 box angles".into());
    }
    let a = a_ang * 0.1;
    let b = b_ang * 0.1;
    let c = c_ang * 0.1;
    let cos_a = if (alpha_deg - 90.0).abs() < 1e-9 {
        0.0
    } else {
        alpha_deg.to_radians().cos()
    };
    let cos_b = if (beta_deg - 90.0).abs() < 1e-9 {
        0.0
    } else {
        beta_deg.to_radians().cos()
    };
    let cos_g = if (gamma_deg - 90.0).abs() < 1e-9 {
        0.0
    } else {
        gamma_deg.to_radians().cos()
    };
    let sin_g = if (gamma_deg - 90.0).abs() < 1e-9 {
        1.0
    } else {
        gamma_deg.to_radians().sin()
    };
    if sin_g <= 1e-12 {
        return Err("degenerate CRYST1 gamma angle".into());
    }
    let bx = b * cos_g;
    let by = b * sin_g;
    let cx = c * cos_b;
    let cy = c * (cos_a - cos_b * cos_g) / sin_g;
    let cz2 = c * c - cx * cx - cy * cy;
    if !cz2.is_finite() || cz2 <= 0.0 {
        return Err("degenerate CRYST1 triclinic cell volume".into());
    }
    let cell = Cell {
        diagonal: [a, by, cz2.sqrt()],
        tilt: [bx, cx, cy],
    };
    cell.reduced()?;
    Ok(cell)
}

/// Infer a 1- or 2-character chemical element symbol from an atom name when PDB columns 77-78 are absent.
pub fn infer_element_symbol(atom_name: &str) -> String {
    let trimmed = atom_name.trim();
    let letters: String = trimmed
        .chars()
        .skip_while(|c| c.is_ascii_digit())
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    if letters.is_empty() {
        return "C".into();
    }
    let up = letters.to_ascii_uppercase();
    for two in ["CL", "BR", "SI", "SE", "FE", "ZN", "MG", "CA", "NA", "CU", "AL", "LI"] {
        if up.starts_with(two) && (up.len() == 2 || matches!(two, "CL" | "BR" | "SI" | "SE" | "NA" | "MG" | "ZN" | "FE")) {
            let mut chs = two.chars();
            let first = chs.next().unwrap_or('C');
            let second = chs.next().unwrap_or(' ').to_ascii_lowercase();
            return format!("{first}{second}");
        }
    }
    up.chars().next().unwrap_or('C').to_string()
}

/// Parse a PDB file into a `Gro`-compatible structure (coordinates in nm).
///
/// If no `CRYST1` record is present, computes a padded bounding box (+2.0 nm margin)
/// so isolated molecules converted from PDB to GRO remain valid for simulation setup.
pub fn read_pdb(path: &Path) -> Result<Gro, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let input = String::from_utf8_lossy(&bytes);
    let mut gro = parse_pdb_str(&input).map_err(|e| format!("{}:{e}", path.display()))?;
    gro.sha256 = format!("{:x}", Sha256::digest(&bytes));
    Ok(gro)
}

pub fn parse_pdb_str(input: &str) -> Result<Gro, String> {
    let mut title = String::from("Converted from PDB by DynaMol");
    let mut cryst1_cell: Option<Cell> = None;
    let mut atoms: Vec<GroAtom> = Vec::new();
    let mut min_xyz = [f64::INFINITY; 3];
    let mut max_xyz = [f64::NEG_INFINITY; 3];

    for (line_idx, line) in input.lines().enumerate() {
        let line_no = line_idx + 1;
        if line.starts_with("TITLE ") || line.starts_with("COMPND") {
            let t = line.get(6..).unwrap_or("").trim();
            if !t.is_empty() && title == "Converted from PDB by DynaMol" {
                title = t.to_string();
            }
        } else if line.starts_with("CRYST1") {
            let fields: Vec<&str> = line
                .get(6..)
                .unwrap_or("")
                .split_whitespace()
                .collect();
            if fields.len() >= 6 {
                let a: f64 = fields[0]
                    .parse()
                    .map_err(|_| format!("{line_no}: invalid CRYST1 a"))?;
                let b: f64 = fields[1]
                    .parse()
                    .map_err(|_| format!("{line_no}: invalid CRYST1 b"))?;
                let c: f64 = fields[2]
                    .parse()
                    .map_err(|_| format!("{line_no}: invalid CRYST1 c"))?;
                let alpha: f64 = fields[3]
                    .parse()
                    .map_err(|_| format!("{line_no}: invalid CRYST1 alpha"))?;
                let beta: f64 = fields[4]
                    .parse()
                    .map_err(|_| format!("{line_no}: invalid CRYST1 beta"))?;
                let gamma: f64 = fields[5]
                    .parse()
                    .map_err(|_| format!("{line_no}: invalid CRYST1 gamma"))?;
                cryst1_cell = Some(
                    cryst1_to_cell(a, b, c, alpha, beta, gamma)
                        .map_err(|e| format!("{line_no}: {e}"))?,
                );
            }
        } else if line.starts_with("ATOM  ") || line.starts_with("HETATM") {
            if line.len() < 54 {
                return Err(format!("{line_no}: truncated PDB ATOM/HETATM record"));
            }
            let serial_str = line.get(6..11).unwrap_or("").trim();
            let display_id: u32 = serial_str
                .parse()
                .unwrap_or((atoms.len() + 1) as u32 % 100_000);
            let atom_name = line.get(12..16).unwrap_or("").trim().to_string();
            if atom_name.is_empty() {
                return Err(format!("{line_no}: empty PDB atom name"));
            }
            let residue_name = line
                .get(17..21)
                .or_else(|| line.get(17..20))
                .unwrap_or("MOL")
                .trim()
                .to_string();
            let res_str = line.get(22..26).unwrap_or("1").trim();
            let residue_number: u32 = res_str.parse().unwrap_or(1);
            let x_ang: f64 = line
                .get(30..38)
                .unwrap_or("")
                .trim()
                .parse()
                .map_err(|_| format!("{line_no}: invalid PDB x coordinate"))?;
            let y_ang: f64 = line
                .get(38..46)
                .unwrap_or("")
                .trim()
                .parse()
                .map_err(|_| format!("{line_no}: invalid PDB y coordinate"))?;
            let z_ang: f64 = line
                .get(46..54)
                .unwrap_or("")
                .trim()
                .parse()
                .map_err(|_| format!("{line_no}: invalid PDB z coordinate"))?;
            if !(x_ang.is_finite() && y_ang.is_finite() && z_ang.is_finite()) {
                return Err(format!("{line_no}: non-finite PDB coordinates"));
            }
            let pos: Vec3 = [x_ang * 0.1, y_ang * 0.1, z_ang * 0.1];
            for k in 0..3 {
                if pos[k] < min_xyz[k] {
                    min_xyz[k] = pos[k];
                }
                if pos[k] > max_xyz[k] {
                    max_xyz[k] = pos[k];
                }
            }
            atoms.push(GroAtom {
                residue_number,
                residue_name: if residue_name.is_empty() {
                    "MOL".into()
                } else {
                    residue_name
                },
                atom_name,
                display_id,
                position: pos,
                velocity: None,
                line: line_no,
            });
        } else if line.starts_with("ENDMDL") && !atoms.is_empty() {
            break;
        }
    }

    if atoms.is_empty() {
        return Err("1: PDB file contains no ATOM/HETATM records".into());
    }

    let cell = match cryst1_cell {
        Some(c) => c,
        None => Cell {
            diagonal: [
                (max_xyz[0] - min_xyz[0] + 2.0).max(2.0),
                (max_xyz[1] - min_xyz[1] + 2.0).max(2.0),
                (max_xyz[2] - min_xyz[2] + 2.0).max(2.0),
            ],
            tilt: [0.0; 3],
        },
    };

    Ok(Gro {
        title,
        atoms,
        cell,
        position_decimals: 4,
        has_velocities: false,
        sha256: String::new(),
    })
}

/// Format a `Gro` structure as a standards-compliant PDB string (with `CRYST1` and element columns).
pub fn format_pdb(gro: &Gro) -> String {
    let mut out = String::with_capacity(gro.atoms.len() * 82 + 200);
    let clean_title: String = gro.title.chars().take(68).collect();
    let _ = writeln!(out, "TITLE     {clean_title}");
    let (a, b, c, alpha, beta, gamma) = cell_to_cryst1(gro.cell);
    let _ = writeln!(
        out,
        "CRYST1{a:9.3}{b:9.3}{c:9.3}{alpha:7.2}{beta:7.2}{gamma:7.2} P 1           1"
    );
    for (idx, atom) in gro.atoms.iter().enumerate() {
        let serial = (idx + 1) % 100_000;
        let res_seq = atom.residue_number % 10_000;
        let aname: String = atom.atom_name.chars().take(4).collect();
        let aname_fmt = if aname.len() < 4 {
            format!(" {aname:<3}")
        } else {
            format!("{aname:<4}")
        };
        let rname: String = atom.residue_name.chars().take(3).collect();
        let x = atom.position[0] * 10.0;
        let y = atom.position[1] * 10.0;
        let z = atom.position[2] * 10.0;
        let elem = infer_element_symbol(&atom.atom_name);
        let _ = writeln!(
            out,
            "ATOM  {serial:5} {aname_fmt} {rname:>3} A{res_seq:4}    {x:8.3}{y:8.3}{z:8.3}  1.00  0.00          {elem:>2}"
        );
    }
    let _ = writeln!(out, "END");
    out
}

/// Write a `Gro` structure to a `.pdb` file.
pub fn write_pdb(path: &Path, gro: &Gro) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    fs::write(path, format_pdb(gro)).map_err(|e| format!("{}: {e}", path.display()))
}

/// Format a `Gro` structure as an extended XYZ string (Angstroms, with Lattice header for OVITO/ASE/MolNova).
pub fn format_xyz(gro: &Gro) -> String {
    let mut out = String::with_capacity(gro.atoms.len() * 48 + 160);
    let [ax, by, cz] = gro.cell.diagonal;
    let [bx, cx, cy] = gro.cell.tilt;
    let _ = writeln!(out, "{}", gro.atoms.len());
    let _ = writeln!(
        out,
        "Lattice=\"{:.6} 0.000000 0.000000 {:.6} {:.6} 0.000000 {:.6} {:.6} {:.6}\" Properties=species:S:1:pos:R:3",
        ax * 10.0,
        bx * 10.0,
        by * 10.0,
        cx * 10.0,
        cy * 10.0,
        cz * 10.0,
    );
    for atom in &gro.atoms {
        let elem = infer_element_symbol(&atom.atom_name);
        let _ = writeln!(
            out,
            "{elem:<2} {:12.6} {:12.6} {:12.6}",
            atom.position[0] * 10.0,
            atom.position[1] * 10.0,
            atom.position[2] * 10.0,
        );
    }
    out
}

/// Write a `Gro` structure to an extended `.xyz` file.
pub fn write_xyz(path: &Path, gro: &Gro) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    fs::write(path, format_xyz(gro)).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triclinic_cryst1_roundtrip_preserves_cell_and_coords() {
        let cell = Cell {
            diagonal: [4.2, 3.6, 5.1],
            tilt: [0.85, -0.40, 0.55],
        };
        let (a, b, c, alpha, beta, gamma) = cell_to_cryst1(cell);
        let back = cryst1_to_cell(a, b, c, alpha, beta, gamma).unwrap();
        for k in 0..3 {
            assert!((back.diagonal[k] - cell.diagonal[k]).abs() < 1e-9);
            assert!((back.tilt[k] - cell.tilt[k]).abs() < 1e-9);
        }

        let gro = Gro {
            title: "PM6:Y6 Triclinic Slab".into(),
            atoms: vec![
                GroAtom {
                    residue_number: 1,
                    residue_name: "PM6".into(),
                    atom_name: "C1".into(),
                    display_id: 1,
                    position: [1.234, 2.345, 3.456],
                    velocity: None,
                    line: 3,
                },
                GroAtom {
                    residue_number: 2,
                    residue_name: "CF".into(),
                    atom_name: "CL1".into(),
                    display_id: 2,
                    position: [0.500, 1.500, 2.500],
                    velocity: None,
                    line: 4,
                },
            ],
            cell,
            position_decimals: 3,
            has_velocities: false,
            sha256: String::new(),
        };
        let pdb_text = format_pdb(&gro);
        assert!(pdb_text.contains("CRYST1"));
        assert!(pdb_text.contains("Cl"));
        let parsed = parse_pdb_str(&pdb_text).unwrap();
        assert_eq!(parsed.atoms.len(), 2);
        assert_eq!(parsed.atoms[0].residue_name, "PM6");
        assert_eq!(parsed.atoms[1].atom_name, "CL1");
        assert!((parsed.atoms[0].position[0] - 1.234).abs() < 1e-4);
        for k in 0..3 {
            assert!((parsed.cell.diagonal[k] - cell.diagonal[k]).abs() < 1e-3);
            assert!((parsed.cell.tilt[k] - cell.tilt[k]).abs() < 1e-3);
        }

        let xyz_text = format_xyz(&gro);
        assert!(xyz_text.starts_with("2\nLattice=\""));
        assert!(xyz_text.contains("Cl "));
    }

    #[test]
    fn pdb_without_cryst1_generates_padded_box() {
        let raw = "\
ATOM      1  C1  MOL A   1       1.000   2.000   3.000  1.00  0.00           C
ATOM      2  H1  MOL A   1       2.090   2.000   3.000  1.00  0.00           H
END
";
        let gro = parse_pdb_str(raw).unwrap();
        assert_eq!(gro.atoms.len(), 2);
        assert!(gro.cell.diagonal[0] >= 2.0);
        assert_eq!(gro.cell.tilt, [0.0; 3]);
    }
}
