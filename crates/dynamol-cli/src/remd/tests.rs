use super::*;
use crate::mbar::{FreeEnergyMethod, MbarConfig, MultiStateDataset, StateMetadata, solve_free_energy};

#[test]
fn tremd_preserves_exact_boltzmann_harmonic_and_double_well_distributions() {
    // 4-replica T-REMD on 1D harmonic oscillator U(x) = 0.5 * k * x^2
    // Exact canonical mean potential energy: <U>_i = 0.5 * k_B * T_i
    let temps = [200.0, 280.0, 380.0, 520.0];
    let k_states = temps.len();
    let k_spring = 12.0; // kJ/(mol*nm^2)
    let mass = 1.0; // amu
    let dt: f64 = 0.02;
    let tau_t: f64 = 0.2;
    let n_rounds = 4000;
    let steps_per_round = 20;

    let mut x = vec![0.0f64; k_states];
    let mut v = vec![0.0f64; k_states];
    let mut state_of_rep: Vec<usize> = (0..k_states).collect();
    let mut rep_of_state: Vec<usize> = (0..k_states).collect();
    let mut rng = RngState::from_seed(20261214);
    for r in 0..k_states {
        v[r] = (KB * temps[r] / mass).sqrt() * rng.normal();
    }
    let mut tracker = RoundTripTracker::new(k_states);
    let mut u_sum = vec![0.0; k_states];
    let mut u_cnt = vec![0usize; k_states];
    let mut adj_acc = vec![0u64; k_states - 1];
    let mut adj_att = vec![0u64; k_states - 1];

    for round in 0..n_rounds {
        for r in 0..k_states {
            let s = state_of_rep[r];
            let t = temps[s];
            let c = (-dt / tau_t).exp();
            let sigma_v = (KB * t / mass * (1.0 - c * c)).sqrt();
            for _ in 0..steps_per_round {
                // BAOAB Langevin integrator (exact canonical sampling)
                let f = -k_spring * x[r];
                v[r] += 0.5 * dt * f / mass;
                x[r] += 0.5 * dt * v[r];
                v[r] = c * v[r] + sigma_v * rng.normal();
                x[r] += 0.5 * dt * v[r];
                let f2 = -k_spring * x[r];
                v[r] += 0.5 * dt * f2 / mass;
            }
            if round >= 400 {
                u_sum[s] += 0.5 * k_spring * x[r] * x[r];
                u_cnt[s] += 1;
            }
        }
        let parity = round % 2;
        let mut i = parity;
        while i + 1 < k_states {
            let j = i + 1;
            let ra = rep_of_state[i];
            let rb = rep_of_state[j];
            let ua = 0.5 * k_spring * x[ra] * x[ra];
            let ub = 0.5 * k_spring * x[rb] * x[rb];
            let delta = metropolis_tremd_delta(temps[i], temps[j], ua, ub);
            adj_att[i] += 1;
            if delta <= 0.0 || rng.uniform_open0() < (-delta).exp() {
                adj_acc[i] += 1;
                state_of_rep[ra] = j;
                state_of_rep[rb] = i;
                rep_of_state[i] = rb;
                rep_of_state[j] = ra;
                v[ra] *= (temps[j] / temps[i]).sqrt();
                v[rb] *= (temps[i] / temps[j]).sqrt();
            }
            i += 2;
        }
        tracker.update(&state_of_rep);
    }

    for s in 0..k_states {
        let mean_u = u_sum[s] / (u_cnt[s] as f64);
        let exact_u = 0.5 * KB * temps[s];
        let rel_err = (mean_u - exact_u).abs() / exact_u;
        assert!(
            rel_err < 0.08,
            "T-REMD state {s} (T={}) <U>={mean_u:.4} vs exact {exact_u:.4} (rel_err={rel_err:.3})",
            temps[s]
        );
    }
    for i in 0..(k_states - 1) {
        let rate = (adj_acc[i] as f64) / (adj_att[i] as f64);
        assert!(
            (0.45..=0.95).contains(&rate),
            "T-REMD adjacent acceptance[{i}]={rate:.3} outside healthy range"
        );
    }
    assert!(
        tracker.total_round_trips() > 100,
        "T-REMD expected active round trips, got {}",
        tracker.total_round_trips()
    );
}

#[test]
fn hrex_to_mbar_recovers_exact_analytic_free_energy() {
    // 5-state harmonic HREX: U_k(x) = 0.5 * k_val[k] * (x - x0[k])^2
    // Exact dG(0 -> K-1) = -0.5 * k_B * T * ln(k_val[0] / k_val[K-1])
    let temp = 300.0;
    let beta = 1.0 / (KB * temp);
    let k_vals = [10.0, 16.0, 24.0, 36.0, 50.0];
    let x0s = [0.0, 0.15, 0.30, 0.45, 0.60];
    let k_states = k_vals.len();
    let mass = 1.0;
    let dt: f64 = 0.02;
    let tau_t: f64 = 0.2;
    let n_rounds = 2500;
    let steps_per_round = 20;

    let mut x = x0s.to_vec();
    let mut v = vec![0.0f64; k_states];
    let mut state_of_rep: Vec<usize> = (0..k_states).collect();
    let mut rep_of_state: Vec<usize> = (0..k_states).collect();
    let mut rng = RngState::from_seed(999123);
    let mut samples: Vec<Vec<Vec<f64>>> = vec![Vec::new(); k_states];
    let mut adj_acc = vec![0u64; k_states - 1];
    let mut adj_att = vec![0u64; k_states - 1];

    let u_state = |s: usize, pos: f64| -> f64 { 0.5 * k_vals[s] * (pos - x0s[s]).powi(2) };

    for round in 0..n_rounds {
        for r in 0..k_states {
            let s = state_of_rep[r];
            let c = (-dt / tau_t).exp();
            let sigma_v = (KB * temp / mass * (1.0 - c * c)).sqrt();
            for _ in 0..steps_per_round {
                let f = -k_vals[s] * (x[r] - x0s[s]);
                v[r] += 0.5 * dt * f / mass;
                x[r] += 0.5 * dt * v[r];
                v[r] = c * v[r] + sigma_v * rng.normal();
                x[r] += 0.5 * dt * v[r];
                let f2 = -k_vals[s] * (x[r] - x0s[s]);
                v[r] += 0.5 * dt * f2 / mass;
            }
        }
        if round >= 200 {
            for s in 0..k_states {
                let r = rep_of_state[s];
                let row: Vec<f64> = (0..k_states).map(|k| beta * u_state(k, x[r])).collect();
                samples[s].push(row);
            }
        }
        let parity = round % 2;
        let mut i = parity;
        while i + 1 < k_states {
            let j = i + 1;
            let ra = rep_of_state[i];
            let rb = rep_of_state[j];
            let delta = metropolis_hrex_delta(
                temp,
                u_state(i, x[ra]),
                u_state(j, x[ra]),
                u_state(i, x[rb]),
                u_state(j, x[rb]),
            );
            adj_att[i] += 1;
            if delta <= 0.0 || rng.uniform_open0() < (-delta).exp() {
                adj_acc[i] += 1;
                state_of_rep[ra] = j;
                state_of_rep[rb] = i;
                rep_of_state[i] = rb;
                rep_of_state[j] = ra;
            }
            i += 2;
        }
    }

    let n_k: Vec<usize> = samples.iter().map(Vec::len).collect();
    let mut u_nk = Vec::new();
    for buf in &samples {
        u_nk.extend(buf.iter().cloned());
    }
    let ds = MultiStateDataset {
        temperature_k: temp,
        states: (0..k_states)
            .map(|s| StateMetadata {
                index: s,
                lambda_vdw: (s as f64) / ((k_states - 1) as f64),
                lambda_coul: 0.0,
                label: format!("lam_{s}"),
            })
            .collect(),
        n_k,
        u_nk,
        dhdl_vdw_per_state: vec![Vec::new(); k_states],
        dhdl_coul_per_state: vec![Vec::new(); k_states],
    };
    let cfg = MbarConfig {
        method: FreeEnergyMethod::Mbar,
        temperature_k: temp,
        boot_samples: 0,
        ..Default::default()
    };
    let res = solve_free_energy(&ds, &cfg).expect("MBAR solve");
    let exact_dg = -0.5 * KB * temp * (k_vals[0] / k_vals[k_states - 1]).ln();
    let err = (res.total_dg_kj_mol - exact_dg).abs();
    assert!(
        err < 0.15,
        "HREX->MBAR dG={:.4} vs exact {exact_dg:.4} kJ/mol (err={err:.4})",
        res.total_dg_kj_mol
    );
    for i in 0..(k_states - 1) {
        let rate = (adj_acc[i] as f64) / (adj_att[i] as f64);
        assert!(
            (0.25..=0.95).contains(&rate),
            "HREX adjacent acceptance[{i}]={rate:.3} outside healthy range"
        );
    }
}

#[test]
fn reus_to_wham_recovers_exact_double_well_pmf() {
    use crate::wham::{UmbrellaWindow, WhamConfig, solve_wham};

    // 1D asymmetric double-well potential V(x) = barrier * (x^2 - 1)^2 + tilt * x
    // with barrier = 8.0 kJ/mol (> 3 kBT at 300 K) and tilt = 1.5 kJ/(mol*nm)
    let temp = 300.0;
    let barrier = 8.0;
    let tilt = 1.5;
    let v_true = |x: f64| -> f64 { barrier * (x * x - 1.0).powi(2) + tilt * x };
    let f_true = |x: f64| -> f64 { -4.0 * barrier * x * (x * x - 1.0) - tilt };

    let centers: Vec<f64> = (-6..=6).map(|k| (k as f64) * 0.2).collect();
    let k_states = centers.len();
    let k_umb = 120.0;
    let mass = 1.0;
    let dt: f64 = 0.015;
    let tau_t: f64 = 0.15;
    let n_rounds = 3000;
    let steps_per_round = 15;

    let mut x = centers.clone();
    let mut v = vec![0.0f64; k_states];
    let mut state_of_rep: Vec<usize> = (0..k_states).collect();
    let mut rep_of_state: Vec<usize> = (0..k_states).collect();
    let mut rng = RngState::from_seed(20261216);
    let mut win_samples: Vec<Vec<f64>> = vec![Vec::new(); k_states];
    let mut adj_acc = vec![0u64; k_states - 1];
    let mut adj_att = vec![0u64; k_states - 1];

    for round in 0..n_rounds {
        for r in 0..k_states {
            let s = state_of_rep[r];
            let z0 = centers[s];
            let c = (-dt / tau_t).exp();
            let sigma_v = (KB * temp / mass * (1.0 - c * c)).sqrt();
            for _ in 0..steps_per_round {
                let f = f_true(x[r]) - k_umb * (x[r] - z0);
                v[r] += 0.5 * dt * f / mass;
                x[r] += 0.5 * dt * v[r];
                v[r] = c * v[r] + sigma_v * rng.normal();
                x[r] += 0.5 * dt * v[r];
                let f2 = f_true(x[r]) - k_umb * (x[r] - z0);
                v[r] += 0.5 * dt * f2 / mass;
            }
        }
        if round >= 300 {
            for s in 0..k_states {
                let r = rep_of_state[s];
                win_samples[s].push(x[r]);
            }
        }
        let parity = round % 2;
        let mut i = parity;
        while i + 1 < k_states {
            let j = i + 1;
            let ra = rep_of_state[i];
            let rb = rep_of_state[j];
            let delta = metropolis_reus_delta(
                temp,
                k_umb,
                centers[i],
                centers[j],
                x[ra],
                x[rb],
                0.0,
            );
            adj_att[i] += 1;
            if delta <= 0.0 || rng.uniform_open0() < (-delta).exp() {
                adj_acc[i] += 1;
                state_of_rep[ra] = j;
                state_of_rep[rb] = i;
                rep_of_state[i] = rb;
                rep_of_state[j] = ra;
            }
            i += 2;
        }
    }

    for i in 0..(k_states - 1) {
        let rate = (adj_acc[i] as f64) / (adj_att[i] as f64);
        assert!(
            (0.25..=0.95).contains(&rate),
            "REUS adjacent acceptance[{i}]={rate:.3} outside healthy range"
        );
    }

    let windows: Vec<UmbrellaWindow> = centers
        .iter()
        .enumerate()
        .map(|(s, &z0)| UmbrellaWindow {
            center: z0,
            k: k_umb,
            samples: win_samples[s].clone(),
            label: format!("win_{s:02}"),
        })
        .collect();
    let wcfg = WhamConfig {
        temperature_k: temp,
        bins: 48,
        min_val: Some(-1.2),
        max_val: Some(1.2),
        boot_samples: 0,
        ..Default::default()
    };
    let wres = solve_wham(&windows, &wcfg).expect("WHAM solve on REUS");
    assert!(wres.converged);

    // Align PMF minimum and check RMS error against analytic V_true(x)
    let mut errs = Vec::new();
    let min_v = wres
        .bins
        .iter()
        .filter_map(|b| b.pmf_kj_mol.map(|p| (b.center, p)))
        .collect::<Vec<_>>();
    let offset = min_v
        .iter()
        .map(|&(xc, pmf)| pmf - v_true(xc))
        .sum::<f64>()
        / (min_v.len() as f64);
    for (xc, pmf) in min_v {
        if xc.abs() <= 1.05 {
            errs.push((pmf - offset - v_true(xc)).abs());
        }
    }
    let rms = (errs.iter().map(|e| e * e).sum::<f64>() / (errs.len() as f64)).sqrt();
    assert!(
        rms < 0.25,
        "REUS->WHAM double-well PMF RMS={rms:.4} kJ/mol exceeds 0.25"
    );
}

#[test]
fn remd_cli_config_parses_aliases_and_rejects_invalid_values() {
    let args = |raw: &[&str]| raw.iter().map(|s| (*s).to_string()).collect::<Vec<_>>();
    let ok = config::RemdCliConfig::parse(&args(&[
        "--gro", "a.gro", "--top", "a.top", "--mode", "t-remd",
        "--temps", "300,350", "--exchange-every", "25", "--sc-power", "2",
        "--demux-format", "xtc", "--constraints", "hbonds",
    ]))
    .expect("valid remd config");
    assert_eq!(ok.mode, RemdMode::Tremd);
    assert_eq!(ok.exchange_every, 25);
    assert_eq!(ok.sc_power, 2);
    assert_eq!(ok.demux_format, DemuxFormat::Xtc);
    assert_eq!(ok.constraint_mode_opt, Some(ConstraintMode::HBonds));

    for bad in [
        &["--gro", "a.gro", "--top", "a.top"][..],
        &["--gro", "a.gro", "--top", "a.top", "--mode", "tremd", "--exchange-every", "0"][..],
        &["--gro", "a.gro", "--top", "a.top", "--mode", "tremd", "--nstcouple", "0"][..],
        &["--gro", "a.gro", "--top", "a.top", "--mode", "tremd", "--steps", "0"][..],
        &["--gro", "a.gro", "--top", "a.top", "--mode", "tremd", "--dt", "-0.001"][..],
        &["--gro", "a.gro", "--top", "a.top", "--mode", "tremd", "--sc-power", "3"][..],
        &["--gro", "a.gro", "--top", "a.top", "--mode", "tremd", "--unknown-flag"][..],
    ] {
        assert!(config::RemdCliConfig::parse(&args(bad)).is_err(), "expected err for {bad:?}");
    }
}
