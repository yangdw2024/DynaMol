//! OPV mesoscale morphology & Marcus kMC charge-transport module:
//! - 3D voxel Domain Purity & Donor/Acceptor interface area / S:V ratio
//! - Conjugated-core pi-pi / hopping network & 3D Z-spanning Percolation
//! - Marcus hopping rate k_ij & BKL Kinetic Monte Carlo (kMC) carrier mobility (mu_h, mu_e)
//!
//! Facade module: the implementation is split into cohesive submodules
//! (`config`, `types`, `util`, `purity`, `network`, `marcus_kmc`, `onsager_braun`,
//! `exciton_kmc`, `frame`, `summary`). Their public items are re-exported here so that
//! `dynamol_transport::morphology::*` and `dynamol_transport::*` keep the same public API.

mod config;
mod exciton_kmc;
mod frame;
mod marcus_kmc;
mod network;
mod onsager_braun;
mod purity;
mod summary;
mod types;
mod util;

pub use crate::kpm_tlt::{
    analyze_dynamic_disorder_species, symmetric_eigen_exact,
};
pub use self::config::{ExternalCouplingTable, KmcMode, MorphologyConfig, SpeciesRole};
pub use self::frame::compute_frame_morphology;
pub use self::network::{HopEdge, SpeciesNetwork};
pub use self::onsager_braun::onsager_braun_dissociation;
pub use self::purity::classify_templates;
pub use self::summary::{
    summarize_and_write_morphology, summarize_and_write_morphology_with_config,
};
pub use self::types::{
    BipolarDeviceFrameResult, DynamicDisorderFrameResult, DynamicDisorderSpeciesSummary,
    ExcitonFrameResult, FrameMorphologyOut, PercolationSpeciesResult, PurityFrameResult, TbEdge,
    TightBindingFrameSnapshot, TltConductivityPoint, TltTempPoint, TofBin,
    TransportSpeciesResult,
};
pub(crate) use self::marcus_kmc::pair_transfer_integral_ev;
pub(crate) use self::util::{KB_EV_K, SplitMix64};
// Private imports consumed through `use super::*;` by the `thole` and `bipolar_kmc` child modules.
use crate::topology::{TransportTopology, mic_cell};
use dynamol_core::Cell;
use self::marcus_kmc::marcus_rate_s_inv;
use self::network::mol_core_center_and_normal;
use self::util::F_ELEC_EV_NM;
use std::f64::consts::PI;

/// 3D Bipolar Device Proxy kMC: synchronous hole (Donor) + electron (Acceptor) Pauli-exclusion
/// transport with D/A interface bimolecular Coulomb-capture recombination (reduced Langevin factor),
/// coupled with exciton diffusion/dissociation to yield IQE_proxy, Delta V_nr(sigma_E), and mu_h/mu_e.
pub mod bipolar_kmc;

/// Fast 3D cell-list computation of local electrostatic site energies `Delta E_i^elec` (in eV)
/// for every molecule in `net`, using damped Ewald real-space screened Coulomb (`erfc(alpha * r) / r`)
/// from all environmental atoms `b` belonging to *other* molecules within `elec_cutoff_nm`.
///
/// `carrier_charge`: `+1.0` for holes (Donor), `-1.0` for electrons (Acceptor).
/// Returns `(site_energies_ev, mean_ev, sigma_e_ev)`.
pub mod thole;
pub use self::thole::{SiteEnergyStats, compute_electrostatic_site_energies, compute_polarizable_site_energies};

#[cfg(test)]
mod tests {
    use super::exciton_kmc::forster_kappa2;
    use super::marcus_kmc::marcus_rate_s_inv;
    use super::network::analyze_percolation;
    use super::*;
    use crate::kpm_tlt::{
        HBAR_EV_PS, solve_frame_tlt, solve_frame_tlt_with_kpm, solve_frame_tlt_with_spectra,
    };

    #[test]
    fn z_percolation_handles_periodic_chain_and_thin_film_and_marcus_rate() {
        // 1. Bulk periodic Z-spanning chain of 3 nodes (lz = 3.0)
        let net_bulk = SpeciesNetwork {
            centers: vec![[0.0, 0.0, 0.5], [0.0, 0.0, 1.5], [0.0, 0.0, 2.5]],
            dipoles: vec![[1.0, 0.0, 0.0]; 3],
            mol_indices: vec![0, 1, 2],
            adj: vec![
                vec![
                    HopEdge { to: 1, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                    HopEdge { to: 2, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: -1 },
                ],
                vec![
                    HopEdge { to: 0, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                    HopEdge { to: 2, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                ],
                vec![
                    HopEdge { to: 1, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                    HopEdge { to: 0, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 1 },
                ],
            ],
            n_undirected_edges: 3,
        };
        let p_bulk = analyze_percolation(&net_bulk, 3.0, 2.9);
        assert!(p_bulk.z_percolating);
        assert!((p_bulk.spanning_mol_frac - 1.0).abs() < 1e-12);
        assert!((p_bulk.eff_coord_num - 2.0).abs() < 1e-12);

        // 2. Thin-film spanning (no PBC wrap across vacuum, spans >= 75% of film_z_span)
        let net_film = SpeciesNetwork {
            centers: vec![[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]],
            dipoles: vec![[1.0, 0.0, 0.0]; 3],
            mol_indices: vec![0, 1, 2],
            adj: vec![
                vec![HopEdge { to: 1, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 }],
                vec![
                    HopEdge { to: 0, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                    HopEdge { to: 2, dr: [0.0, 0.0, 1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 },
                ],
                vec![HopEdge { to: 1, dr: [0.0, 0.0, -1.0], d_nm: 0.4, abs_dot: 1.0, fmo_unit_overlap: 1.0, shift_z: 0 }],
            ],
            n_undirected_edges: 2,
        };
        let p_film = analyze_percolation(&net_film, 10.0, 2.2);
        assert!(p_film.z_percolating);
        assert!((p_film.spanning_mol_frac - 1.0).abs() < 1e-12);

        // 3. Marcus rate formula sanity & ExternalCouplingTable serde
        let k1 = marcus_rate_s_inv(0.05, 0.20, 0.0, 300.0);
        let k2 = marcus_rate_s_inv(0.10, 0.20, 0.0, 300.0);
        assert!(k1 > 1e11 && (k2 / k1 - 4.0).abs() < 1e-12);

        let tbl: ExternalCouplingTable = serde_json::from_str(
            r#"{"pair_couplings_ev":{"0-1":0.08},"template_v0_ev":{"PM6":0.06},"site_energies_ev":{"0":0.05,"1":-0.04},"lambda_hole_ev":0.18,"lambda_elec_ev":0.22}"#,
        )
        .unwrap();
        assert!((tbl.pair_couplings_ev["0-1"] - 0.08).abs() < 1e-12);
        assert!((tbl.template_v0_ev["PM6"] - 0.06).abs() < 1e-12);
        assert!((tbl.site_energies_ev["0"] - 0.05).abs() < 1e-12);
        assert_eq!(tbl.lambda_hole_ev, Some(0.18));
        assert_eq!(tbl.lambda_elec_ev, Some(0.22));

        // 4. Energetic disorder & multi-carrier Pauli-exclusion kMC check on periodic chain
        let k_zero = marcus_rate_s_inv(0.05, 0.20, 0.0, 300.0);
        let k_up = marcus_rate_s_inv(0.05, 0.20, 0.08, 300.0);
        let k_dn = marcus_rate_s_inv(0.05, 0.20, -0.08, 300.0);
        // Detailed balance: k_dn / k_up = exp(+0.08 / kBT)
        let db_ratio = k_dn / k_up;
        let exact_boltz = (0.08 / (KB_EV_K * 300.0)).exp();
        assert!(
            (db_ratio - exact_boltz).abs() / exact_boltz < 1e-12,
            "Marcus detailed balance violated: {db_ratio} vs {exact_boltz}"
        );
        assert!(k_up < k_zero);

        // 5. Forster transition dipole orientation factor kappa^2 exact values:
        // Parallel side-by-side (mu || x, r || z): kappa^2 = 1.0
        assert!((forster_kappa2([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]) - 1.0).abs() < 1e-12);
        // Collinear head-to-tail (mu || x, r || x): kappa^2 = 4.0
        assert!((forster_kappa2([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]) - 4.0).abs() < 1e-12);
        // Perpendicular (mu_i || x, mu_j || y, r || z): kappa^2 = 0.0
        assert!(forster_kappa2([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).abs() < 1e-12);
    }

    #[test]
    fn symmetric_eigen_and_tlt_exact_dimer_and_peierls_acf() {
        // 1. Orthonormality & residual check on symmetric_eigen_exact (4x4 tridiagonal + off-diag)
        let a = vec![
            vec![0.02, -0.05, 0.0, 0.01],
            vec![-0.05, -0.03, -0.04, 0.0],
            vec![0.0, -0.04, 0.04, -0.06],
            vec![0.01, 0.0, -0.06, -0.01],
        ];
        let (evals, evecs) = symmetric_eigen_exact(a.clone());
        assert_eq!(evals.len(), 4);
        for k in 0..4 {
            for m in 0..4 {
                let dot: f64 = evecs[k].iter().zip(evecs[m].iter()).map(|(&x, &y)| x * y).sum();
                let target = if k == m { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-11, "orthonormality failed: {dot} vs {target}");
            }
            for i in 0..4 {
                let av: f64 = a[i].iter().zip(evecs[k].iter()).map(|(&aij, &vj)| aij * vj).sum();
                assert!(
                    (av - evals[k] * evecs[k][i]).abs() < 1e-11,
                    "eigenresidual failed for state {k}, row {i}"
                );
            }
        }

        // 2. Exact 2-site TLT dimer formula: L_x^2(tau) = 2 * a^2 * J^2 / (4*J^2 + (hbar/tau)^2)
        let a_dist = 0.40;
        let j_ev = 0.05;
        let tau_ps = 0.50;
        let snap_dimer = TightBindingFrameSnapshot {
            step: 0,
            time_ps: 0.0,
            temp_k: 300.0,
            cell_vol_nm3: 1000.0,
            mol_indices: vec![0, 1],
            site_energies_ev: vec![0.0, 0.0],
            edges: vec![TbEdge {
                u: 0,
                v: 1,
                mol_u: 0,
                mol_v: 1,
                j_ev,
                dr: [a_dist, 0.0, 0.0],
            }],
            mu_marcus_iso_cm2_vs: 1e-2,
            mu_marcus_z_cm2_vs: 0.0,
        };
        let (l_loc_nm, l_loc_z_nm, mu_tlt_iso, mu_tlt_z, ipr) = solve_frame_tlt(&snap_dimer, tau_ps);
        let gamma = HBAR_EV_PS / tau_ps;
        let expected_l2_x = 2.0 * a_dist * a_dist * j_ev * j_ev / (4.0 * j_ev * j_ev + gamma * gamma);
        let expected_l_iso = (expected_l2_x / 3.0).sqrt();
        assert!(
            (l_loc_nm - expected_l_iso).abs() < 1e-11,
            "dimer L_loc mismatch: {l_loc_nm} vs {expected_l_iso}"
        );
        assert!(l_loc_z_nm.abs() < 1e-12 && mu_tlt_z.abs() < 1e-12);
        assert!((ipr - 2.0).abs() < 1e-12, "dimer IPR should be 2.0, got {ipr}");
        let kbt = KB_EV_K * 300.0;
        let expected_mu = (expected_l2_x / 3.0) * 1.0e-2 / (2.0 * tau_ps * kbt);
        assert!((mu_tlt_iso - expected_mu).abs() < 1e-12);

        // 3. Synthetic Peierls dynamic disorder time series on 3-site periodic chain
        let tau_true = 0.20f64;
        let dt = 0.05f64;
        let mut snaps = Vec::new();
        // Ornstein-Uhlenbeck modulated J(t) -> C_J(tau) ~ exp(-tau / tau_true)
        let rho = (-dt / tau_true).exp();
        let mut dj = 0.015f64;
        let mut state_rng = SplitMix64(12345);
        let innov_scale = 0.015 * (1.0 - rho * rho).sqrt();
        for fi in 0..64 {
            let u1 = state_rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
            let u2 = state_rng.next_f64();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
            dj = rho * dj + innov_scale * z;
            let j01 = (0.05 + dj).clamp(0.005, 0.12);
            snaps.push(TightBindingFrameSnapshot {
                step: fi as u64,
                time_ps: (fi as f64) * dt,
                temp_k: 300.0,
                cell_vol_nm3: 1000.0,
                mol_indices: vec![10, 11, 12],
                site_energies_ev: vec![0.0, 0.01 * ((fi as f64) * 0.2).sin(), -0.01],
                edges: vec![
                    TbEdge { u: 0, v: 1, mol_u: 10, mol_v: 11, j_ev: j01, dr: [0.0, 0.0, 0.4] },
                    TbEdge { u: 1, v: 2, mol_u: 11, mol_v: 12, j_ev: 0.05 - 0.5 * dj, dr: [0.0, 0.0, 0.4] },
                    TbEdge { u: 2, v: 0, mol_u: 12, mol_v: 10, j_ev: 0.045 + 0.5 * dj, dr: [0.0, 0.0, 0.4] },
                ],
                mu_marcus_iso_cm2_vs: 1e-3,
                mu_marcus_z_cm2_vs: 2e-3,
            });
        }
        let dd = analyze_dynamic_disorder_species("hole", &snaps);
        assert!(dd.sigma_j_ev > 0.004 && dd.sigma_j_ev < 0.03);
        assert!(dd.g_peierls > 0.08 && dd.peierls_reorg_ev > 0.0);
        assert!(dd.tau_vib_ps > 0.08 && dd.tau_vib_ps < 0.60, "tau_vib={}", dd.tau_vib_ps);
        assert!(dd.mean_mu_tlt_z_cm2_vs > dd.mean_mu_tlt_iso_cm2_vs);

        // 4. Connected-component decomposition vs brute-force dense exact solve on M = 500 sites
        // Built from multiple disconnected oligomers (spanning M = 500 > 450 legacy threshold)
        let n_big = 500usize;
        let mut diag_big = vec![0.0f64; n_big];
        let mut edges_big = Vec::new();
        let mut a_dense = vec![vec![0.0f64; n_big]; n_big];
        for i in 0..n_big {
            let e_i = 0.02 * ((i as f64) * 0.73).sin();
            diag_big[i] = e_i;
            a_dense[i][i] = e_i;
            // Create 5-mer linear clusters
            if i % 5 < 4 {
                let j_ev = 0.045 + 0.005 * ((i as f64) * 0.31).cos();
                a_dense[i][i + 1] = -j_ev;
                a_dense[i + 1][i] = -j_ev;
                edges_big.push(TbEdge {
                    u: i,
                    v: i + 1,
                    mol_u: i,
                    mol_v: i + 1,
                    j_ev,
                    dr: [0.0, 0.0, 0.38],
                });
            }
        }
        let snap_big = TightBindingFrameSnapshot {
            step: 0,
            time_ps: 0.0,
            temp_k: 300.0,
            cell_vol_nm3: 1000.0,
            mol_indices: (0..n_big).collect(),
            site_energies_ev: diag_big,
            edges: edges_big,
            mu_marcus_iso_cm2_vs: 1e-2,
            mu_marcus_z_cm2_vs: 1e-2,
        };
        let (l_cc, _lz_cc, mu_cc, _muz_cc, ipr_cc) = solve_frame_tlt(&snap_big, 0.4);
        // Reference direct 500x500 dense solve
        let (ev_full, vec_full) = symmetric_eigen_exact(a_dense);
        let kbt = KB_EV_K * 300.0;
        let z_full: f64 = ev_full.iter().map(|&ev| (-(ev - ev_full[0]) / kbt).exp()).sum();
        let gamma = HBAR_EV_PS / 0.4;
        let mut l2_z_ref = 0.0f64;
        for (n_i, psi_n) in vec_full.iter().enumerate() {
            let wn = (-(ev_full[n_i] - ev_full[0]) / kbt).exp() / z_full;
            if wn <= 1e-12 {
                continue;
            }
            for (m_i, psi_m) in vec_full.iter().enumerate() {
                if m_i == n_i {
                    continue;
                }
                let mut v_nm = 0.0f64;
                for edge in &snap_big.edges {
                    let h_uv = -edge.j_ev;
                    v_nm += edge.dr[2] * h_uv * (psi_n[edge.u] * psi_m[edge.v] - psi_n[edge.v] * psi_m[edge.u]);
                }
                let de = ev_full[m_i] - ev_full[n_i];
                l2_z_ref += wn * 2.0 * v_nm * v_nm / (de * de + gamma * gamma);
            }
        }
        let l_ref = (l2_z_ref / 3.0).sqrt();
        let mu_ref = (l2_z_ref / 3.0) * 1e-2 / (2.0 * 0.4 * kbt);
        assert!((l_cc - l_ref).abs() < 1e-11, "M=500 component TLT vs full dense L_loc mismatch: {l_cc} vs {l_ref}");
        assert!((mu_cc - mu_ref).abs() < 1e-11, "M=500 component TLT vs full dense mu mismatch: {mu_cc} vs {mu_ref}");
        assert!(ipr_cc > 1.0 && ipr_cc <= 5.0);
    }

    #[test]
    fn kpm_tlt_matches_exact_within_2_percent_and_scales_to_2500() {
        // 1. M=144 2D crystalline network: KPM-TLT (cheb_order=256, n_vecs=32) vs Exact
        let nx = 12usize;
        let ny = 12usize;
        let m = nx * ny;
        let mut edges = Vec::new();
        let mut diag = Vec::with_capacity(m);
        let mut rng = SplitMix64(12345);
        for ix in 0..nx {
            for iy in 0..ny {
                let u = ix * ny + iy;
                let r_u = (rng.next_u64() as f64) / (u64::MAX as f64) - 0.5;
                diag.push(0.01 * r_u);
                if ix + 1 < nx {
                    let v = (ix + 1) * ny + iy;
                    edges.push(TbEdge { u, v, mol_u: u, mol_v: v, j_ev: 0.06, dr: [0.38, 0.0, 0.0] });
                }
                if iy + 1 < ny {
                    let v = ix * ny + (iy + 1);
                    edges.push(TbEdge { u, v, mol_u: u, mol_v: v, j_ev: 0.04, dr: [0.0, 0.45, 0.0] });
                }
            }
        }
        let snap = TightBindingFrameSnapshot {
            step: 0,
            time_ps: 0.0,
            temp_k: 300.0,
            cell_vol_nm3: 1000.0,
            mol_indices: (0..m).collect(),
            site_energies_ev: diag,
            edges,
            mu_marcus_iso_cm2_vs: 0.5,
            mu_marcus_z_cm2_vs: 0.5,
        };
        let (l_ex, _, mu_ex, _, _, used_ex, _, _, _) =
            solve_frame_tlt_with_kpm(&snap, 0.25, 1000, 256, 32, 77);
        assert!(!used_ex);
        let (l_kpm, _, mu_kpm, _, _, used_kpm, max_mc, dos_e, dos_v) =
            solve_frame_tlt_with_kpm(&snap, 0.25, 50, 384, 64, 77);
        assert!(used_kpm);
        assert_eq!(max_mc, m);
        assert!(!dos_e.is_empty() && dos_v.iter().any(|&v| v > 0.0));
        let rel_l = (l_kpm - l_ex).abs() / l_ex.max(1e-12);
        let rel_mu = (mu_kpm - mu_ex).abs() / mu_ex.max(1e-12);
        assert!(
            rel_l < 0.02 && rel_mu < 0.02,
            "KPM-TLT vs Exact error too high: L_loc {l_kpm:.4} vs {l_ex:.4} ({rel_l:.3}), mu {mu_kpm:.4} vs {mu_ex:.4} ({rel_mu:.3})"
        );

        // 2. M_c = 2500 percolating network scalability check
        let n2 = 50usize;
        let m2 = n2 * n2;
        let mut e2 = Vec::with_capacity(2 * m2);
        let mut d2 = Vec::with_capacity(m2);
        for ix in 0..n2 {
            for iy in 0..n2 {
                let u = ix * n2 + iy;
                d2.push(0.01 * (((u % 7) as f64) - 3.0) / 3.0);
                if ix + 1 < n2 {
                    e2.push(TbEdge { u, v: (ix + 1) * n2 + iy, mol_u: u, mol_v: (ix + 1) * n2 + iy, j_ev: 0.05, dr: [0.38, 0.0, 0.0] });
                }
                if iy + 1 < n2 {
                    e2.push(TbEdge { u, v: ix * n2 + iy + 1, mol_u: u, mol_v: ix * n2 + iy + 1, j_ev: 0.04, dr: [0.0, 0.42, 0.0] });
                }
            }
        }
        let snap2500 = TightBindingFrameSnapshot {
            step: 0,
            time_ps: 0.0,
            temp_k: 300.0,
            cell_vol_nm3: 25000.0,
            mol_indices: (0..m2).collect(),
            site_energies_ev: d2,
            edges: e2,
            mu_marcus_iso_cm2_vs: 0.5,
            mu_marcus_z_cm2_vs: 0.5,
        };
        let temps_scan = [200.0, 300.0, 400.0];
        let omegas = [0.0, 0.06, 0.12];
        let out2500 = solve_frame_tlt_with_spectra(
            &snap2500,
            0.25,
            1200,
            128,
            12,
            &temps_scan,
            &omegas,
            99,
        );
        assert!(out2500.used_kpm && out2500.max_mc == 2500);
        assert!(out2500.l_loc_nm > 0.5 && out2500.mu_tlt_iso > 0.1);
        assert_eq!(out2500.temp_scan.len(), 3);
        assert_eq!(out2500.sigma_omega.len(), 3);
        // Check Kubo-Greenwood omega=0 matches base mu_tlt_iso and M=144 KPM sigma(omega) matches Exact within 3%
        assert!(
            (out2500.sigma_omega[0].mu1_iso_cm2_vs - out2500.mu_tlt_iso).abs() / out2500.mu_tlt_iso < 1e-10
        );
        let ex_sp = solve_frame_tlt_with_spectra(&snap, 0.25, 1000, 256, 32, &temps_scan, &omegas, 77);
        let kpm_sp = solve_frame_tlt_with_spectra(&snap, 0.25, 50, 384, 128, &temps_scan, &omegas, 77);
        for (ex_t, kpm_t) in ex_sp.temp_scan.iter().zip(&kpm_sp.temp_scan) {
            let rel = (kpm_t.mu_tlt_iso_cm2_vs - ex_t.mu_tlt_iso_cm2_vs).abs() / ex_t.mu_tlt_iso_cm2_vs.max(1e-12);
            assert!(rel < 0.03, "KPM T={}K mu mismatch: kpm={} vs ex={} (rel={rel})", ex_t.temp_k, kpm_t.mu_tlt_iso_cm2_vs, ex_t.mu_tlt_iso_cm2_vs);
        }
        let sig0_ref = ex_sp.sigma_omega[0].sigma1_iso_s_cm.max(1e-12);
        for (wi, (ex_w, kpm_w)) in ex_sp.sigma_omega.iter().zip(&kpm_sp.sigma_omega).enumerate() {
            let denom = if wi == 0 { ex_w.sigma1_iso_s_cm } else { ex_w.sigma1_iso_s_cm.max(0.25 * sig0_ref) };
            let rel = (kpm_w.sigma1_iso_s_cm - ex_w.sigma1_iso_s_cm).abs() / denom.max(1e-12);
            assert!(rel < 0.03, "KPM hw={}eV sigma mismatch: kpm={} vs ex={} (rel={rel})", ex_w.hbar_omega_ev, kpm_w.sigma1_iso_s_cm, ex_w.sigma1_iso_s_cm);
        }
    }

    #[test]
    fn onsager_braun_dissociation_monotone_in_field_and_permittivity() {
        let (eta_low_f, kd_low, b_low, eb3, _) = onsager_braun_dissociation(300.0, 1.0e4, 3.0, 1.2, 0.05, 2.0e9);
        let (eta_hi_f, kd_hi, b_hi, _, _) = onsager_braun_dissociation(300.0, 5.0e5, 3.0, 1.2, 0.05, 2.0e9);
        let (eta_hi_eps, kd_eps, _, eb5, _) = onsager_braun_dissociation(300.0, 1.0e5, 5.0, 1.2, 0.05, 2.0e9);
        let (eta_lo_eps, kd_eps3, _, _, _) = onsager_braun_dissociation(300.0, 1.0e5, 3.0, 1.2, 0.05, 2.0e9);
        let (eta_zero_mu, kd_zero_mu, _, _, _) = onsager_braun_dissociation(300.0, 1.0e5, 3.0, 1.2, 0.0, 2.0e9);
        assert!(kd_hi > kd_low && eta_hi_f > eta_low_f && b_hi > b_low);
        assert!(kd_eps > kd_eps3 && eta_hi_eps > eta_lo_eps && eb5 < eb3);
        assert!((0.0..=1.0).contains(&eta_low_f) && (0.0..=1.0).contains(&eta_hi_f));
        assert_eq!(eta_zero_mu, 0.0);
        assert_eq!(kd_zero_mu, 0.0);
    }
}
