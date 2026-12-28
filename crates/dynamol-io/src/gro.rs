//! Single-frame GROMOS87 coordinates in nm and velocities in nm/ps.
use dynamol_core::{Cell, Vec3};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

#[derive(Debug)]
pub struct Gro {
    pub title: String,
    pub atoms: Vec<GroAtom>,
    pub cell: Cell,
    pub position_decimals: usize,
    pub has_velocities: bool,
    pub sha256: String,
}

#[derive(Debug, Serialize)]
pub struct GroAtom {
    pub residue_number: u32,
    pub residue_name: String,
    pub atom_name: String,
    /// The five-column label can wrap or repeat. Identity follows file order.
    pub display_id: u32,
    pub position: Vec3,
    pub velocity: Option<Vec3>,
    pub line: usize,
}

impl Gro {
    /// XYZ triples in file order, each component encoded as little-endian f64.
    /// Canonicalize signed zero for comparison with formatted external coordinates.
    pub fn vector_digests(&self) -> (String, Option<String>) {
        let mut positions = Sha256::new();
        let mut velocities = Sha256::new();
        fn append(digest: &mut Sha256, xyz: Vec3) {
            for value in xyz {
                let value = if value == 0.0 { 0.0 } else { value };
                digest.update(value.to_le_bytes());
            }
        }
        for atom in &self.atoms {
            append(&mut positions, atom.position);
            if let Some(v) = atom.velocity {
                append(&mut velocities, v);
            }
        }
        (
            format!("{:x}", positions.finalize()),
            self.has_velocities
                .then(|| format!("{:x}", velocities.finalize())),
        )
    }
}

pub fn read_gro(path: &Path) -> Result<Gro, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let input = String::from_utf8_lossy(&bytes);
    let mut gro = parse(&input).map_err(|e| format!("{}:{e}", path.display()))?;
    gro.sha256 = format!("{:x}", Sha256::digest(&bytes));
    Ok(gro)
}

fn parse(input: &str) -> Result<Gro, String> {
    let mut lines = input.lines();
    let title = lines.next().ok_or("1: missing GRO title")?.to_owned();
    let count = lines
        .next()
        .ok_or("2: missing GRO atom count")?
        .trim()
        .parse::<usize>()
        .map_err(|_| "2: invalid GRO atom count")?;
    if count == 0 {
        return Err("2: empty GRO system".into());
    }
    // Grow with actual rows, not a potentially corrupted count in the header.
    let mut atoms = Vec::new();
    let mut layout = None;
    for index in 0..count {
        let line_number = index + 3;
        let row = lines
            .next()
            .ok_or_else(|| format!("{line_number}: expected atom {} of {count}", index + 1))?;
        let (atom, decimals) =
            atom_row(row, line_number).map_err(|e| format!("{line_number}: {e}"))?;
        let observed = (decimals, atom.velocity.is_some());
        if layout.is_some_and(|first| first != observed) {
            return Err(format!(
                "{line_number}: inconsistent GRO precision or velocity presence"
            ));
        }
        layout = Some(observed);
        atoms.push(atom);
    }
    let box_line = count + 3;
    let raw_box = lines
        .next()
        .ok_or_else(|| format!("{box_line}: missing GRO box"))?;
    let cell = box_row(raw_box).map_err(|e| format!("{box_line}: {e}"))?;
    if let Some(offset) = lines.position(|line| !line.trim().is_empty()) {
        return Err(format!(
            "{}: expected a single GRO frame",
            box_line + 1 + offset
        ));
    }
    let (position_decimals, has_velocities) = layout.expect("positive atom count");
    Ok(Gro {
        title,
        atoms,
        cell,
        position_decimals,
        has_velocities,
        sha256: format!("{:x}", Sha256::digest(input.as_bytes())),
    })
}

fn atom_row(row: &str, line: usize) -> Result<(GroAtom, usize), String> {
    if !row.is_ascii() || row.len() < 20 {
        return Err("expected four fixed-width ASCII identifier fields".into());
    }
    let id = |field: &str, name: &str| {
        field
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("invalid {name}"))
    };
    let residue_number = id(&row[..5], "residue number")?;
    let residue_name = row[5..10].trim();
    let atom_name = row[10..15].trim();
    let display_id = id(&row[15..20], "atom number")?;
    if residue_name.is_empty() || atom_name.is_empty() {
        return Err("empty residue or atom name".to_owned());
    }
    let data = row[20..].trim_end_matches(' ');
    let width = if data.len() >= 15 && !data[..15].contains('.') && matches!(data.len(), 15 | 30) {
        // An f5.0 coordinate field has no decimal point.
        5
    } else {
        let mut dots = data.match_indices('.').map(|(i, _)| i);
        let first = dots.next().ok_or("missing fixed-point coordinates")?;
        let second = dots.next().ok_or("missing fixed-point coordinates")?;
        let third = dots.next().ok_or("missing fixed-point coordinates")?;
        if first != 4 || second - first != third - second || second - first < 6 {
            return Err("inconsistent GRO coordinate field widths".into());
        }
        second - first
    };
    if !data.len().is_multiple_of(width) || !matches!(data.len() / width, 3 | 6) {
        return Err("expected three coordinate fields and optional three velocity fields".into());
    }
    let decimals = width - 5;
    let vector = |start: usize, digits: usize| -> Result<Vec3, String> {
        let mut result = [0.0; 3];
        for (axis, value) in result.iter_mut().enumerate() {
            let begin = (start + axis) * width;
            let field = data[begin..begin + width].trim_start_matches(' ');
            let unsigned = field.strip_prefix(['+', '-']).unwrap_or(field);
            let (whole, fraction) = unsigned.split_once('.').unwrap_or((unsigned, ""));
            if whole.is_empty()
                || !whole.bytes().all(|b| b.is_ascii_digit())
                || fraction.len() != digits
                || !fraction.bytes().all(|b| b.is_ascii_digit())
                || (digits == 0 && unsigned.contains('.'))
            {
                return Err(format!("invalid fixed-point field {}", start + axis + 1));
            }
            *value = finite(field)?;
        }
        Ok(result)
    };
    let position = vector(0, decimals)?;
    let velocity = (data.len() / width == 6)
        .then(|| vector(3, decimals + 1))
        .transpose()?;
    Ok((
        GroAtom {
            residue_number,
            residue_name: residue_name.into(),
            atom_name: atom_name.into(),
            display_id,
            position,
            velocity,
            line,
        },
        decimals,
    ))
}

fn finite(field: &str) -> Result<f64, String> {
    field
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("invalid finite number {field:?}"))
}

fn box_row(row: &str) -> Result<Cell, String> {
    let values: Vec<f64> = row
        .split_ascii_whitespace()
        .map(finite)
        .collect::<Result<_, _>>()?;
    let (diagonal, tilt) = match values.as_slice() {
        [ax, by, cz] => ([*ax, *by, *cz], [0.0; 3]),
        [ax, by, cz, ay, az, bx, bz, cx, cy] => {
            if *ay != 0.0 || *az != 0.0 || *bz != 0.0 {
                return Err("unsupported GRO box orientation (expected v1y=v1z=v2z=0)".into());
            }
            ([*ax, *by, *cz], [*bx, *cx, *cy])
        }
        _ => return Err("GRO box requires exactly 3 or 9 components".into()),
    };
    let cell = Cell { diagonal, tilt };
    cell.reduced()?;
    // Keep the original cell basis together with its unmodified coordinates.
    Ok(cell)
}

/// Format a `Gro` structure into standard GROMOS87 `.gro` text (nm, optional velocities in nm/ps).
pub fn format_gro(gro: &Gro) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(gro.atoms.len() * 68 + 128);
    let _ = writeln!(out, "{}", gro.title);
    let _ = writeln!(out, "{:5}", gro.atoms.len());
    for (idx, a) in gro.atoms.iter().enumerate() {
        let rnum = a.residue_number % 100_000;
        let rname: String = a.residue_name.chars().take(5).collect();
        let aname: String = a.atom_name.chars().take(5).collect();
        let anum = (idx + 1) % 100_000;
        if let Some(v) = a.velocity {
            let _ = writeln!(
                out,
                "{rnum:5}{rname:<5}{aname:>5}{anum:5}{:8.3}{:8.3}{:8.3}{:8.4}{:8.4}{:8.4}",
                a.position[0], a.position[1], a.position[2], v[0], v[1], v[2]
            );
        } else {
            let _ = writeln!(
                out,
                "{rnum:5}{rname:<5}{aname:>5}{anum:5}{:8.3}{:8.3}{:8.3}",
                a.position[0], a.position[1], a.position[2]
            );
        }
    }
    let [ax, by, cz] = gro.cell.diagonal;
    let [bx, cx, cy] = gro.cell.tilt;
    if bx.abs() < 1e-12 && cx.abs() < 1e-12 && cy.abs() < 1e-12 {
        let _ = writeln!(out, "{ax:10.5}{by:10.5}{cz:10.5}");
    } else {
        let _ = writeln!(
            out,
            "{ax:10.5}{by:10.5}{cz:10.5}{:10.5}{:10.5}{bx:10.5}{:10.5}{cx:10.5}{cy:10.5}",
            0.0, 0.0, 0.0
        );
    }
    out
}

/// Write a `Gro` structure to a `.gro` file (auto-creating parent directories).
pub fn write_gro(path: &Path, gro: &Gro) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    fs::write(path, format_gro(gro)).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(rows: &[&str], cell: &str) -> String {
        format!("fixture\n{}\n{}\n{cell}\n", rows.len(), rows.join("\n"))
    }

    const POSITION: &str = "    1MOLA    A199999-123.456-234.567-345.678";
    const WRAPPED: &str = "    1MOLA    A2    0 123.456 234.567 345.678";
    const PRECISE: &str = "    1MOLA    A1    1   0.70000   0.80000   1.10000";

    #[test]
    fn preserves_display_wrap_packed_signs_and_triclinic_order() {
        let gro = parse(&frame(&[POSITION, WRAPPED], "4 5 6 0 0 1 0 -2 0.5")).unwrap();
        assert_eq!(gro.position_decimals, 3);
        assert!(!gro.has_velocities);
        assert_eq!(gro.cell.cartesian([1., 1., 1.]), [3., 5.5, 6.]);
        assert_eq!(gro.atoms[0].position, [-123.456, -234.567, -345.678]);
        assert_eq!(gro.atoms[0].display_id, 99_999);
        assert_eq!(gro.atoms[1].display_id, 0);
        assert_eq!(gro.atoms[1].line, 4);
        assert_eq!(gro.atoms[1].atom_name, "A2");
    }

    #[test]
    fn preserves_extended_precision_and_velocity_units() {
        let row = format!("{PRECISE} -0.012345  0.123456 -0.123450");
        let gro = parse(&frame(&[&row], "2 3 4")).unwrap();
        assert_eq!(gro.position_decimals, 5);
        assert!(gro.has_velocities);
        assert_eq!(
            gro.atoms[0].velocity,
            Some([-0.012345, 0.123456, -0.123450])
        );
        assert_eq!(gro.cell.tilt, [0.; 3]);
        assert_eq!(gro.atoms[0].position, [0.7, 0.8, 1.1]);
    }

    #[test]
    fn rejects_malformed_or_mixed_rows_and_extra_frames() {
        let partial = format!("{PRECISE}  0.123456");
        let complete = format!("{PRECISE}  0.123456  0.123456  0.123456");
        for input in [
            frame(&[&partial], "1 2 3"),
            frame(&[PRECISE, &complete], "1 2 3"),
            frame(&[PRECISE, POSITION], "1 2 3"),
            frame(&[&PRECISE.replace("0.70000", "NaN0000")], "1 2 3"),
            frame(&[PRECISE], "1 2 3 0.1 0 0 0 0 0"),
            frame(&[PRECISE], "1 2 NaN"),
            frame(&[PRECISE], "0 2 3"),
            frame(&[PRECISE], "1 2 3 4"),
            frame(&[PRECISE], "1 2 3") + "other frame",
            "truncated\n99999999999\n".into(),
        ] {
            assert!(parse(&input).is_err(), "{input}");
        }
    }

    #[test]
    fn preserves_crlf_bytes_for_digest_and_whole_nm_positions() {
        let source = frame(
            &["12345ABCDE  A1012345   -2    1 1234 -1.2  0.0 11.2"],
            "1 2 3",
        );
        let windows = source.replace('\n', "\r\n");
        let gro = parse(&windows).unwrap();
        assert_eq!(
            gro.sha256,
            format!("{:x}", Sha256::digest(windows.as_bytes()))
        );
        assert_ne!(gro.sha256, parse(&source).unwrap().sha256);
        assert_eq!(gro.position_decimals, 0);
        assert_eq!(gro.atoms[0].velocity, Some([-1.2, 0., 11.2]));
    }
}
