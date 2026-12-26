use dynamol_core::{Cell, Lj, Modifier, Vec3};
use std::{fs, path::Path};

fn row<const N: usize>(line: &str) -> Result<[f64; N], String> {
    let values: Vec<_> = line
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    values
        .try_into()
        .map_err(|_| format!("expected {N} numbers in {line:?}"))
}

pub fn load(path: &Path) -> Result<(Cell, Vec<Vec3>, Lj), String> {
    let input = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut lines = input
        .lines()
        .map(|s| s.split('#').next().unwrap_or("").trim())
        .filter(|s| !s.is_empty());
    let [ax, by, cz, bx, cx, cy] = row(lines.next().ok_or("missing box")?)?;
    let [sigma, epsilon, cutoff] = row(lines.next().ok_or("missing LJ parameters")?)?;
    let tokens: Vec<_> = lines
        .next()
        .ok_or("missing cutoff modifier")?
        .split_whitespace()
        .collect();
    let modifier = match tokens.as_slice() {
        ["plain"] => Modifier::Plain,
        ["shift"] => Modifier::PotentialShift,
        ["switch", start] => Modifier::ForceSwitch {
            start: start.parse().map_err(|_| "invalid switch radius")?,
        },
        _ => return Err("expected plain, shift or switch <start>".into()),
    };
    let positions: Vec<Vec3> = lines.map(row).collect::<Result<_, _>>()?;
    Ok((
        Cell {
            diagonal: [ax, by, cz],
            tilt: [bx, cx, cy],
        },
        positions,
        Lj {
            sigma,
            epsilon,
            cutoff,
            modifier,
        },
    ))
}
