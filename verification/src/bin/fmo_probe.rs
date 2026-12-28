//! Probe binary invoking `dynamol_transport::fmo_coupling` directly on reference dimer geometries
//! for quantitative calibration against first-principles DFT (ORCA / CalChem) transfer integrals.

use dynamol_core::Cell;
use dynamol_transport::fmo_coupling::{
    FrontierOrbitalKind, build_fmo_molecule, eval_fmo_slater_koster_unit_overlap,
};
use dynamol_transport::topology::MolSpan;
use serde::Deserialize;
use std::env;
use std::fs;
use std::process::ExitCode;

#[derive(Deserialize)]
struct DimerRefFile {
    dz_angstrom: f64,
    dimers: std::collections::BTreeMap<String, DimerEntry>,
}

#[derive(Deserialize)]
struct DimerEntry {
    monomer_xyz_angstrom: Vec<(String, f64, f64, f64)>,
    slip_scan: Vec<SlipPoint>,
}

#[derive(Deserialize)]
struct SlipPoint {
    dx_angstrom: f64,
    j_hole_esd_ev: f64,
    j_elec_esd_ev: f64,
}

fn elem_mass(el: &str) -> f64 {
    match el.to_ascii_uppercase().as_str() {
        "H" => 1.008,
        "C" => 12.011,
        "N" => 14.007,
        "O" => 15.999,
        "F" => 18.998,
        "S" => 32.06,
        "CL" => 35.45,
        "SE" => 78.971,
        _ => 12.011,
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() != 1 {
        eprintln!("usage: fmo_probe <dft_dimer_j_ref.json>");
        return ExitCode::from(2);
    }
    let raw = match fs::read_to_string(&args[0]) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to read {}: {e}", args[0]);
            return ExitCode::from(1);
        }
    };
    let data: DimerRefFile = match serde_json::from_str(&raw) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("invalid JSON: {e}");
            return ExitCode::from(1);
        }
    };

    let cell = Cell {
        diagonal: [6.0, 6.0, 6.0],
        tilt: [0.0; 3],
    };
    let dz_nm = data.dz_angstrom * 0.1;
    let mut out = serde_json::Map::new();

    for (name, entry) in &data.dimers {
        let mut masses = Vec::with_capacity(entry.monomer_xyz_angstrom.len());
        let mut heavy_offsets = Vec::new();
        let mut total_mass = 0.0;
        let mut pos_bot = Vec::with_capacity(entry.monomer_xyz_angstrom.len());
        let mut com_bot = [0.0f64; 3];

        for (idx, (el, x, y, z)) in entry.monomer_xyz_angstrom.iter().enumerate() {
            let m = elem_mass(el);
            let p = [3.0 + x * 0.1, 3.0 + y * 0.1, 2.5 + z * 0.1];
            masses.push(m);
            if m >= 2.5 {
                heavy_offsets.push(idx);
            }
            total_mass += m;
            for k in 0..3 {
                com_bot[k] += m * p[k];
            }
            pos_bot.push(p);
        }
        for c in &mut com_bot {
            *c /= total_mass.max(1e-6);
        }
        let sp = MolSpan {
            template: name.to_ascii_uppercase(),
            start: 0,
            len: pos_bot.len(),
            masses,
            total_mass,
            heavy_offsets,
        };
        let bot_h = build_fmo_molecule(&pos_bot, &sp, cell, [0.0, 0.0, 1.0], com_bot, FrontierOrbitalKind::Homo);
        let bot_e = build_fmo_molecule(&pos_bot, &sp, cell, [0.0, 0.0, 1.0], com_bot, FrontierOrbitalKind::Lumo);

        let mut rows = Vec::with_capacity(entry.slip_scan.len());
        for pt in &entry.slip_scan {
            let dx_nm = pt.dx_angstrom * 0.1;
            let pos_top: Vec<[f64; 3]> = pos_bot.iter().map(|p| [p[0] + dx_nm, p[1], p[2] + dz_nm]).collect();
            let com_top = [com_bot[0] + dx_nm, com_bot[1], com_bot[2] + dz_nm];
            let top_h = build_fmo_molecule(&pos_top, &sp, cell, [0.0, 0.0, 1.0], com_top, FrontierOrbitalKind::Homo);
            let top_e = build_fmo_molecule(&pos_top, &sp, cell, [0.0, 0.0, 1.0], com_top, FrontierOrbitalKind::Lumo);

            let fmo_h = eval_fmo_slater_koster_unit_overlap(cell, &bot_h, &top_h);
            let fmo_e = eval_fmo_slater_koster_unit_overlap(cell, &bot_e, &top_e);
            // Empirical exponential baseline using min heavy-atom distance `d_min` and beta = 5.0 nm^-1
            let mut d_min = f64::INFINITY;
            for &i in &sp.heavy_offsets {
                for &j in &sp.heavy_offsets {
                    let dx = pos_top[j][0] - pos_bot[i][0];
                    let dy = pos_top[j][1] - pos_bot[i][1];
                    let dz = pos_top[j][2] - pos_bot[i][2];
                    d_min = d_min.min((dx * dx + dy * dy + dz * dz).sqrt());
                }
            }
            let emp = (-5.0 * d_min).exp();
            rows.push(serde_json::json!({
                "dx_angstrom": pt.dx_angstrom,
                "dft_j_hole_ev": pt.j_hole_esd_ev,
                "dft_j_elec_ev": pt.j_elec_esd_ev,
                "fmo_unit_hole": fmo_h,
                "fmo_unit_elec": fmo_e,
                "emp_unit": emp,
                "pi_atoms": bot_h.atom_pos.len(),
            }));
        }
        out.insert(name.clone(), serde_json::Value::Array(rows));
    }

    println!("{}", serde_json::Value::Object(out));
    ExitCode::SUCCESS
}
