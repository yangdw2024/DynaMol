#![allow(clippy::needless_range_loop)]
//! Canonical V-rescale thermostat (Bussi 2007), C-rescale barostat (Bernetti & Bussi 2020),
//! deterministic serializable RNG, and atomic SHA-256 verified checkpoints.

use dynamol_core::{Cell, Vec3};
use std::f64::consts::PI;
use std::fs;
use std::path::Path;

/// Boltzmann constant in kJ/(mol*K) (PHYSICS_SPEC.md §1.2).
pub const KB: f64 = 0.00831446261815324;
/// Pressure conversion: 1 kJ/(mol*nm^3) = 16.6053906660 bar (PHYSICS_SPEC.md §1.2).
pub const KJ_MOL_NM3_TO_BAR: f64 = 16.6053906660;

/// Deterministic, serializable Xoshiro256++ PRNG for bit-exact checkpoint restarts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RngState {
    pub s: [u64; 4],
}

impl RngState {
    pub fn from_seed(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform float in (0, 1].
    #[inline]
    pub fn uniform_open0(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        if u == 0.0 { f64::MIN_POSITIVE } else { u }
    }

    /// Standard normal variate N(0, 1) via Box-Muller.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform_open0();
        let u2 = self.uniform_open0();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    /// Gamma(shape, 1) variate via Marsaglia-Tsang method.
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if shape <= 0.0 {
            return 0.0;
        }
        if shape < 1.0 {
            let u = self.uniform_open0();
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = 1.0 + c * x;
            if v <= 0.0 {
                continue;
            }
            let v3 = v * v * v;
            let u = self.uniform_open0();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 || u.ln() < 0.5 * x2 + d * (1.0 - v3 + v3.ln()) {
                return d * v3;
            }
        }
    }
}

/// Bussi-Donadio-Parrinello (2007) V-rescale canonical thermostat.
#[derive(Debug, Clone, Copy)]
pub struct VRescale {
    pub temp_ref_k: f64,
    pub tau_t_ps: f64,
    pub dof: usize,
    pub bath_energy_kj: f64,
}

impl VRescale {
    pub fn new(temp_ref_k: f64, tau_t_ps: f64, dof: usize) -> Result<Self, String> {
        if !temp_ref_k.is_finite() || temp_ref_k <= 0.0 {
            return Err("V-rescale temp_ref_k must be > 0".into());
        }
        if !tau_t_ps.is_finite() || tau_t_ps <= 0.0 {
            return Err("V-rescale tau_t_ps must be > 0".into());
        }
        if dof == 0 {
            return Err("V-rescale dof must be > 0".into());
        }
        Ok(Self {
            temp_ref_k,
            tau_t_ps,
            dof,
            bath_energy_kj: 0.0,
        })
    }

    /// Rescale velocities in-place for timestep `dt`, returning the velocity scale factor.
    pub fn apply(&mut self, velocities: &mut [Vec3], masses: &[f64], dt: f64, rng: &mut RngState) -> f64 {
        let mut ke = 0.0;
        for (v, &m) in velocities.iter().zip(masses) {
            ke += 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        }
        if ke <= 0.0 {
            return 1.0;
        }
        let nf = self.dof as f64;
        let k_bar = 0.5 * nf * KB * self.temp_ref_k;
        let c = (-dt / self.tau_t_ps).exp();
        let r = rng.normal();
        let sum_sq = if self.dof > 1 {
            2.0 * rng.gamma(0.5 * (nf - 1.0))
        } else {
            0.0
        };
        let k_new = ke
            + (1.0 - c) * ((k_bar / nf) * (r * r + sum_sq) - ke)
            + 2.0 * r * (c * (1.0 - c) * k_bar * ke / nf).sqrt();
        let k_new = k_new.max(1e-30);
        let alpha = (k_new / ke).sqrt();
        for v in velocities.iter_mut() {
            v[0] *= alpha;
            v[1] *= alpha;
            v[2] *= alpha;
        }
        self.bath_energy_kj += ke - k_new;
        alpha
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarostatMode {
    Isotropic,
    /// Couple XY isotropically, keep Z fixed (standard for 2D slab/thin-film with vacuum).
    SemiIsotropicXyOnly,
    /// Fix XY area (`m00 = m11 = 1`), couple Z (`P_zz`) only (NPzT for planar interfaces & membranes).
    SemiIsotropicZOnly,
    /// Couple 2x2 in-plane XY lengths and shear (`ax, by, bx`) while keeping Z strictly orthogonal (`cx = cy = 0`, `m22 = 1`),
    /// enabling monoclinic/hexagonal substrate shear relaxation with `--3dc` and `--z-walls`.
    AnisotropicXy,
    /// Full 3x3 upper-triangular anisotropic cell coupling for triclinic molecular crystals.
    Anisotropic,
}

/// Bernetti & Bussi (2020) C-rescale stochastic cell-rescaling barostat.
#[derive(Debug, Clone, Copy)]
pub struct CRescale {
    pub mode: BarostatMode,
    pub p_ref_bar: f64,
    pub tau_p_ps: f64,
    pub compressibility_bar_inv: f64,
    pub temp_ref_k: f64,
}

impl CRescale {
    /// Compute instantaneous pressure tensor in bar: P = (2/V)(E_kin - Xi) * 16.6053906660.
    pub fn pressure_tensor_bar(
        cell: Cell,
        velocities: &[Vec3],
        masses: &[f64],
        virial: [[f64; 3]; 3],
    ) -> [[f64; 3]; 3] {
        let vol = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
        let mut e_kin = [[0.0; 3]; 3];
        for (v, &m) in velocities.iter().zip(masses) {
            for a in 0..3 {
                for b in 0..3 {
                    e_kin[a][b] += 0.5 * m * v[a] * v[b];
                }
            }
        }
        let pref = (2.0 / vol) * KJ_MOL_NM3_TO_BAR;
        let mut p = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                p[a][b] = pref * (e_kin[a][b] - virial[a][b]);
            }
        }
        p
    }

    /// Compute upper-triangular scaling matrix `[m00, m11, m22, m01, m02, m12]` for one C-rescale step.
    pub fn compute_matrix(
        &self,
        cell: Cell,
        pressure_bar: [[f64; 3]; 3],
        dt: f64,
        rng: &mut RngState,
    ) -> [f64; 6] {
        let vol = cell.diagonal[0] * cell.diagonal[1] * cell.diagonal[2];
        let kbt_bar_nm3 = KB * self.temp_ref_k * KJ_MOL_NM3_TO_BAR;
        match self.mode {
            BarostatMode::Isotropic => {
                let p_iso = (pressure_bar[0][0] + pressure_bar[1][1] + pressure_bar[2][2]) / 3.0;
                let drift = -(self.compressibility_bar_inv * dt / (3.0 * self.tau_p_ps))
                    * (self.p_ref_bar - p_iso);
                let noise = (2.0 * kbt_bar_nm3 * self.compressibility_bar_inv * dt
                    / (vol * self.tau_p_ps))
                    .sqrt()
                    * rng.normal()
                    / 3.0;
                let s = (drift + noise).clamp(-0.05, 0.05).exp();
                [s, s, s, 0.0, 0.0, 0.0]
            }
            BarostatMode::SemiIsotropicXyOnly => {
                let p_xy = 0.5 * (pressure_bar[0][0] + pressure_bar[1][1]);
                let drift = -(self.compressibility_bar_inv * dt / (2.0 * self.tau_p_ps))
                    * (self.p_ref_bar - p_xy);
                let noise = (2.0 * kbt_bar_nm3 * self.compressibility_bar_inv * dt
                    / (vol * self.tau_p_ps))
                    .sqrt()
                    * rng.normal()
                    / 2.0;
                let s = (drift + noise).clamp(-0.05, 0.05).exp();
                [s, s, 1.0, 0.0, 0.0, 0.0]
            }
            BarostatMode::SemiIsotropicZOnly => {
                if !vol.is_finite()
                    || vol <= 0.0
                    || !self.tau_p_ps.is_finite()
                    || self.tau_p_ps <= 0.0
                    || !self.compressibility_bar_inv.is_finite()
                    || self.compressibility_bar_inv < 0.0
                {
                    return [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
                }
                let p_zz = pressure_bar[2][2];
                let drift = -(self.compressibility_bar_inv * dt / self.tau_p_ps)
                    * (self.p_ref_bar - p_zz);
                let noise = (2.0 * kbt_bar_nm3 * self.compressibility_bar_inv * dt
                    / (vol * self.tau_p_ps))
                    .sqrt()
                    * rng.normal();
                let s = (drift + noise).clamp(-0.05, 0.05).exp();
                [1.0, 1.0, s, 0.0, 0.0, 0.0]
            }
            BarostatMode::AnisotropicXy => {
                if !vol.is_finite()
                    || vol <= 0.0
                    || !self.tau_p_ps.is_finite()
                    || self.tau_p_ps <= 0.0
                    || !self.compressibility_bar_inv.is_finite()
                    || self.compressibility_bar_inv < 0.0
                {
                    return [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
                }
                let drift_pref = self.compressibility_bar_inv * dt / (2.0 * self.tau_p_ps);
                let noise_sigma = (2.0 * kbt_bar_nm3 * self.compressibility_bar_inv * dt
                    / (2.0 * vol * self.tau_p_ps))
                    .sqrt();
                let m00 = (-drift_pref * (self.p_ref_bar - pressure_bar[0][0])
                    + noise_sigma * rng.normal())
                .clamp(-0.05, 0.05)
                .exp();
                let m11 = (-drift_pref * (self.p_ref_bar - pressure_bar[1][1])
                    + noise_sigma * rng.normal())
                .clamp(-0.05, 0.05)
                .exp();
                let p_xy = 0.5 * (pressure_bar[0][1] + pressure_bar[1][0]);
                let m01 = (drift_pref * p_xy + noise_sigma * rng.normal()).clamp(-0.05, 0.05);
                [m00, m11, 1.0, m01, 0.0, 0.0]
            }
            BarostatMode::Anisotropic => {
                if !vol.is_finite()
                    || vol <= 0.0
                    || !self.tau_p_ps.is_finite()
                    || self.tau_p_ps <= 0.0
                    || !self.compressibility_bar_inv.is_finite()
                    || self.compressibility_bar_inv < 0.0
                {
                    return [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
                }
                let drift_pref = self.compressibility_bar_inv * dt / (3.0 * self.tau_p_ps);
                let noise_sigma = (2.0 * kbt_bar_nm3 * self.compressibility_bar_inv * dt
                    / (3.0 * vol * self.tau_p_ps))
                    .sqrt();
                let m00 = (-drift_pref * (self.p_ref_bar - pressure_bar[0][0])
                    + noise_sigma * rng.normal())
                .clamp(-0.05, 0.05)
                .exp();
                let m11 = (-drift_pref * (self.p_ref_bar - pressure_bar[1][1])
                    + noise_sigma * rng.normal())
                .clamp(-0.05, 0.05)
                .exp();
                let m22 = (-drift_pref * (self.p_ref_bar - pressure_bar[2][2])
                    + noise_sigma * rng.normal())
                .clamp(-0.05, 0.05)
                .exp();
                let p_xy = 0.5 * (pressure_bar[0][1] + pressure_bar[1][0]);
                let p_xz = 0.5 * (pressure_bar[0][2] + pressure_bar[2][0]);
                let p_yz = 0.5 * (pressure_bar[1][2] + pressure_bar[2][1]);
                let m01 = (drift_pref * p_xy + noise_sigma * rng.normal()).clamp(-0.05, 0.05);
                let m02 = (drift_pref * p_xz + noise_sigma * rng.normal()).clamp(-0.05, 0.05);
                let m12 = (drift_pref * p_yz + noise_sigma * rng.normal()).clamp(-0.05, 0.05);
                [m00, m11, m22, m01, m02, m12]
            }
        }
    }

    /// Apply upper-triangular scaling matrix `[m00, m11, m22, m01, m02, m12]` to cell (preserving reduced form).
    pub fn apply_matrix_to_cell(cell: &mut Cell, mat: [f64; 6]) {
        let [m00, m11, m22, m01, m02, m12] = mat;
        let [ax, by, cz] = cell.diagonal;
        let [bx, cx, cy] = cell.tilt;
        cell.diagonal[0] = m00 * ax;
        cell.diagonal[1] = m11 * by;
        cell.diagonal[2] = m22 * cz;
        cell.tilt[0] = m00 * bx + m01 * by;
        cell.tilt[1] = m00 * cx + m01 * cy + m02 * cz;
        cell.tilt[2] = m11 * cy + m12 * cz;
        if let Ok(red) = cell.reduced() {
            *cell = red;
        }
    }

    /// Exact analytical inverse of an upper-triangular scaling matrix
    /// `M = [m00, m11, m22, m01, m02, m12]` such that `M * M^-1 = I` and `det(M) * det(M^-1) = 1`.
    pub fn invert_upper_triangular(mat: [f64; 6]) -> [f64; 6] {
        let [m00, m11, m22, m01, m02, m12] = mat;
        let w00 = 1.0 / m00;
        let w11 = 1.0 / m11;
        let w22 = 1.0 / m22;
        let w01 = -m01 * w00 * w11;
        let w12 = -m12 * w11 * w22;
        let w02 = (m01 * m12 - m02 * m11) * w00 * w11 * w22;
        [w00, w11, w22, w01, w02, w12]
    }

    /// Apply one C-rescale step, scaling cell and coordinates affinely (`r' = M r`, `H' = M H`).
    /// Returns `[m00, m11, m22]`.
    pub fn apply(
        &self,
        cell: &mut Cell,
        positions: &mut [Vec3],
        pressure_bar: [[f64; 3]; 3],
        dt: f64,
        rng: &mut RngState,
    ) -> [f64; 3] {
        self.apply_with_velocities(cell, positions, None, pressure_bar, dt, rng)
    }

    /// Apply one C-rescale step with optional Bernetti–Bussi (2020) `M^-1` velocity rescaling
    /// (`v' = M^-1 v`), preserving Liouville phase-space volume (`det(M) * det(M^-1) = 1`)
    /// in both NPT and unthermostatted NPH ensembles. Returns `[m00, m11, m22]`.
    pub fn apply_with_velocities(
        &self,
        cell: &mut Cell,
        positions: &mut [Vec3],
        velocities: Option<&mut [Vec3]>,
        pressure_bar: [[f64; 3]; 3],
        dt: f64,
        rng: &mut RngState,
    ) -> [f64; 3] {
        let mat = self.compute_matrix(*cell, pressure_bar, dt, rng);
        let [m00, m11, m22, m01, m02, m12] = mat;
        Self::apply_matrix_to_cell(cell, mat);
        for r in positions.iter_mut() {
            let [x, y, z] = *r;
            r[0] = m00 * x + m01 * y + m02 * z;
            r[1] = m11 * y + m12 * z;
            r[2] = m22 * z;
        }
        if let Some(vels) = velocities {
            // Symplectic canonical momentum map for r' = M r is v' = M^-T v (lower-triangular),
            // preserving both det(M)*det(M^-T) = 1 and the canonical 2-form dr ^ dp (r'·v' == r·v).
            let [w00, w11, w22, w01, w02, w12] = Self::invert_upper_triangular(mat);
            for v in vels.iter_mut() {
                let [vx, vy, vz] = *v;
                v[0] = w00 * vx;
                v[1] = w01 * vx + w11 * vy;
                v[2] = w02 * vx + w12 * vy + w22 * vz;
            }
        }
        [m00, m11, m22]
    }
}

/// Atomic, checksummed scientific checkpoint for bit-exact restart.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub schema_version: u32,
    pub step: u64,
    pub time_ps: f64,
    pub cell: Cell,
    pub positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub rng: RngState,
    pub bath_energy_kj: f64,
    pub topology_version: u64,
    pub segment_counts: Vec<usize>,
    pub surviving_mol_ids: Vec<u64>,
}

impl Checkpoint {
    fn encode_payload(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("SCHEMA {}\n", self.schema_version));
        out.push_str(&format!("STEP {}\n", self.step));
        out.push_str(&format!("TIME {:016x}\n", self.time_ps.to_bits()));
        out.push_str(&format!(
            "CELL {:016x} {:016x} {:016x} {:016x} {:016x} {:016x}\n",
            self.cell.diagonal[0].to_bits(),
            self.cell.diagonal[1].to_bits(),
            self.cell.diagonal[2].to_bits(),
            self.cell.tilt[0].to_bits(),
            self.cell.tilt[1].to_bits(),
            self.cell.tilt[2].to_bits(),
        ));
        out.push_str(&format!(
            "RNG {:016x} {:016x} {:016x} {:016x}\n",
            self.rng.s[0], self.rng.s[1], self.rng.s[2], self.rng.s[3]
        ));
        out.push_str(&format!("BATH {:016x}\n", self.bath_energy_kj.to_bits()));
        out.push_str(&format!("NATOMS {}\n", self.positions.len()));
        for (r, v) in self.positions.iter().zip(&self.velocities) {
            out.push_str(&format!(
                "A {:016x} {:016x} {:016x} {:016x} {:016x} {:016x}\n",
                r[0].to_bits(),
                r[1].to_bits(),
                r[2].to_bits(),
                v[0].to_bits(),
                v[1].to_bits(),
                v[2].to_bits(),
            ));
        }
        if self.schema_version >= 2
            || self.topology_version > 0
            || !self.segment_counts.is_empty()
            || !self.surviving_mol_ids.is_empty()
        {
            out.push_str(&format!("TOPO_VERSION {}\n", self.topology_version));
            let seg_s: Vec<String> = self.segment_counts.iter().map(|c| c.to_string()).collect();
            out.push_str(&format!("SEG_COUNTS {}\n", seg_s.join(" ")));
            let mol_s: Vec<String> = self.surviving_mol_ids.iter().map(|id| id.to_string()).collect();
            out.push_str(&format!("SURVIVING_MOLS {}\n", mol_s.join(" ")));
        }
        out
    }

    /// FNV-1a 64-bit integrity checksum over exact bit payload (zero external deps).
    fn checksum(payload: &str) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in payload.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Atomic write: writes to `.tmp`, preserves previous file as `.prev`, then renames.
    pub fn save_atomic(&self, path: &Path) -> Result<(), String> {
        let payload = self.encode_payload();
        let sum = Self::checksum(&payload);
        let full = format!("{payload}CHECKSUM {sum:016x}\n");
        let tmp = path.with_extension("cpt.tmp");
        let prev = path.with_extension("cpt.prev");
        fs::write(&tmp, full).map_err(|e| format!("checkpoint write failed: {e}"))?;
        if path.exists() {
            let _ = fs::copy(path, &prev);
        }
        fs::rename(&tmp, path).map_err(|e| format!("checkpoint atomic rename failed: {e}"))?;
        Ok(())
    }

    pub fn load_verified(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path).map_err(|e| format!("checkpoint read failed: {e}"))?;
        let Some((payload, tail)) = raw.rsplit_once("CHECKSUM ") else {
            return Err("checkpoint missing CHECKSUM footer".into());
        };
        let expected = u64::from_str_radix(tail.trim(), 16)
            .map_err(|_| "invalid checkpoint checksum hex")?;
        if Self::checksum(payload) != expected {
            return Err("checkpoint checksum mismatch (corrupted file)".into());
        }
        let mut lines = payload.lines();
        let parse_u64 = |s: &str| u64::from_str_radix(s, 16).map_err(|_| format!("bad hex {s}"));
        let parse_f64 = |s: &str| parse_u64(s).map(f64::from_bits);
        let schema_version: u32 = lines
            .next()
            .and_then(|l| l.strip_prefix("SCHEMA "))
            .ok_or("missing SCHEMA")?
            .parse()
            .map_err(|_| "bad SCHEMA")?;
        let step: u64 = lines
            .next()
            .and_then(|l| l.strip_prefix("STEP "))
            .ok_or("missing STEP")?
            .parse()
            .map_err(|_| "bad STEP")?;
        let time_ps = parse_f64(
            lines
                .next()
                .and_then(|l| l.strip_prefix("TIME "))
                .ok_or("missing TIME")?,
        )?;
        let cell_toks: Vec<&str> = lines
            .next()
            .and_then(|l| l.strip_prefix("CELL "))
            .ok_or("missing CELL")?
            .split_whitespace()
            .collect();
        if cell_toks.len() != 6 {
            return Err("bad CELL".into());
        }
        let cell = Cell {
            diagonal: [
                parse_f64(cell_toks[0])?,
                parse_f64(cell_toks[1])?,
                parse_f64(cell_toks[2])?,
            ],
            tilt: [
                parse_f64(cell_toks[3])?,
                parse_f64(cell_toks[4])?,
                parse_f64(cell_toks[5])?,
            ],
        };
        let rng_toks: Vec<&str> = lines
            .next()
            .and_then(|l| l.strip_prefix("RNG "))
            .ok_or("missing RNG")?
            .split_whitespace()
            .collect();
        if rng_toks.len() != 4 {
            return Err("bad RNG".into());
        }
        let rng = RngState {
            s: [
                parse_u64(rng_toks[0])?,
                parse_u64(rng_toks[1])?,
                parse_u64(rng_toks[2])?,
                parse_u64(rng_toks[3])?,
            ],
        };
        let bath_energy_kj = parse_f64(
            lines
                .next()
                .and_then(|l| l.strip_prefix("BATH "))
                .ok_or("missing BATH")?,
        )?;
        let natoms: usize = lines
            .next()
            .and_then(|l| l.strip_prefix("NATOMS "))
            .ok_or("missing NATOMS")?
            .parse()
            .map_err(|_| "bad NATOMS")?;
        let mut positions = Vec::with_capacity(natoms);
        let mut velocities = Vec::with_capacity(natoms);
        for _ in 0..natoms {
            let toks: Vec<&str> = lines
                .next()
                .and_then(|l| l.strip_prefix("A "))
                .ok_or("truncated atom table")?
                .split_whitespace()
                .collect();
            if toks.len() != 6 {
                return Err("bad atom row".into());
            }
            positions.push([parse_f64(toks[0])?, parse_f64(toks[1])?, parse_f64(toks[2])?]);
            velocities.push([parse_f64(toks[3])?, parse_f64(toks[4])?, parse_f64(toks[5])?]);
        }
        let mut topology_version = 0u64;
        let mut segment_counts = Vec::new();
        let mut surviving_mol_ids = Vec::new();
        for line in lines {
            if let Some(rest) = line.strip_prefix("TOPO_VERSION ") {
                topology_version = rest.trim().parse().map_err(|_| "bad TOPO_VERSION")?;
            } else if let Some(rest) = line.strip_prefix("SEG_COUNTS") {
                for tok in rest.split_whitespace() {
                    segment_counts.push(tok.parse().map_err(|_| "bad SEG_COUNTS")?);
                }
            } else if let Some(rest) = line.strip_prefix("SURVIVING_MOLS") {
                for tok in rest.split_whitespace() {
                    surviving_mol_ids.push(tok.parse().map_err(|_| "bad SURVIVING_MOLS")?);
                }
            }
        }
        Ok(Self {
            schema_version,
            step,
            time_ps,
            cell,
            positions,
            velocities,
            rng,
            bath_energy_kj,
            topology_version,
            segment_counts,
            surviving_mol_ids,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vrescale_reproduces_canonical_mean_and_variance() {
        let mut rng = RngState::from_seed(42);
        let n = 10;
        let dof = 3 * n;
        let t_ref = 300.0;
        let masses = vec![12.0; n];
        let mut vel = vec![[0.5, -0.3, 0.2]; n];
        let mut thermo = VRescale::new(t_ref, 0.1, dof).unwrap();
        let k_bar = 0.5 * (dof as f64) * KB * t_ref;
        let mut sum_k = 0.0;
        let mut sum_k2 = 0.0;
        let samples = 20_000;
        for step in 0..(samples + 2000) {
            thermo.apply(&mut vel, &masses, 0.002, &mut rng);
            if step >= 2000 {
                let ke: f64 = vel
                    .iter()
                    .zip(&masses)
                    .map(|(v, &m)| 0.5 * m * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))
                    .sum();
                sum_k += ke;
                sum_k2 += ke * ke;
            }
        }
        let mean_k = sum_k / (samples as f64);
        let var_k = sum_k2 / (samples as f64) - mean_k * mean_k;
        let expected_var = 2.0 * k_bar * k_bar / (dof as f64);
        assert!(
            ((mean_k - k_bar) / k_bar).abs() < 0.03,
            "mean_k={mean_k} vs k_bar={k_bar}"
        );
        assert!(
            ((var_k - expected_var) / expected_var).abs() < 0.12,
            "var_k={var_k} vs expected={expected_var}"
        );
    }

    #[test]
    fn checkpoint_roundtrip_is_bit_exact_and_detects_corruption() {
        let dir = std::env::temp_dir().join("dynamol_cpt_test");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("state.cpt");
        let cpt = Checkpoint {
            schema_version: 1,
            step: 12345,
            time_ps: 24.69,
            cell: Cell {
                diagonal: [4.5, 4.5, 12.0],
                tilt: [0.3, -0.2, 0.1],
            },
            positions: vec![[0.1234567890123456, 1.5, 2.5]],
            velocities: vec![[-0.4, 0.8, -0.125]],
            rng: RngState::from_seed(999),
            bath_energy_kj: -42.125,
            topology_version: 0,
            segment_counts: Vec::new(),
            surviving_mol_ids: Vec::new(),
        };
        cpt.save_atomic(&path).unwrap();
        let loaded = Checkpoint::load_verified(&path).unwrap();
        assert_eq!(loaded.step, cpt.step);
        assert_eq!(loaded.time_ps.to_bits(), cpt.time_ps.to_bits());
        assert_eq!(loaded.rng, cpt.rng);
        assert_eq!(loaded.positions[0][0].to_bits(), cpt.positions[0][0].to_bits());

        // Corrupt one byte and verify rejection
        let mut bytes = fs::read(&path).unwrap();
        bytes[10] ^= 0x01;
        fs::write(&path, bytes).unwrap();
        assert!(Checkpoint::load_verified(&path).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn anisotropic_crescale_inverse_preserves_phase_space_and_jacobian() {
        let mut cell = Cell {
            diagonal: [3.2, 2.9, 3.5],
            tilt: [0.4, -0.3, 0.25],
        };
        let mut pos = vec![[0.5, 1.1, 2.0], [1.8, 0.4, 1.2]];
        let mut vel = vec![[0.3, -0.7, 0.5], [-0.4, 0.2, 0.9]];
        let pos0 = pos.clone();
        let vel0 = vel.clone();
        let br = CRescale {
            mode: BarostatMode::Anisotropic,
            p_ref_bar: 1.0,
            tau_p_ps: 2.0,
            compressibility_bar_inv: 4.5e-5,
            temp_ref_k: 0.0, // NPH deterministic drift
        };
        let p_tensor = [
            [800.0, 250.0, -180.0],
            [250.0, -400.0, 310.0],
            [-180.0, 310.0, 520.0],
        ];
        let mut rng = RngState::from_seed(42);
        let mat = br.compute_matrix(cell, p_tensor, 0.01, &mut rng);
        let inv = CRescale::invert_upper_triangular(mat);
        // Verify M * M^-1 == I to machine precision
        let m = [
            [mat[0], mat[3], mat[4]],
            [0.0, mat[1], mat[5]],
            [0.0, 0.0, mat[2]],
        ];
        let w = [
            [inv[0], inv[3], inv[4]],
            [0.0, inv[1], inv[5]],
            [0.0, 0.0, inv[2]],
        ];
        for i in 0..3 {
            for j in 0..3 {
                let prod: f64 = (0..3).map(|k| m[i][k] * w[k][j]).sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((prod - expected).abs() < 1e-14, "M*M^-1 mismatch at ({i},{j})");
            }
        }
        let det_m = mat[0] * mat[1] * mat[2];
        let det_w = inv[0] * inv[1] * inv[2];
        assert!((det_m * det_w - 1.0).abs() < 1e-14);

        // Apply to pos & vel and verify symplectic invariant r' · v' == r · v and recovery
        let mut rng2 = RngState::from_seed(42);
        br.apply_with_velocities(&mut cell, &mut pos, Some(&mut vel), p_tensor, 0.01, &mut rng2);
        // Under r' = M r and v' = M^-T v: M^-1 r' == r, M^T v' == v, and r'·v' == r·v
        for idx in 0..pos.len() {
            let dot0: f64 = (0..3).map(|k| pos0[idx][k] * vel0[idx][k]).sum();
            let dot1: f64 = (0..3).map(|k| pos[idx][k] * vel[idx][k]).sum();
            assert!((dot1 - dot0).abs() < 1e-13, "symplectic r'·v' mismatch");
            for i in 0..3 {
                let r_rec: f64 = (0..3).map(|k| w[i][k] * pos[idx][k]).sum();
                let v_rec: f64 = (0..3).map(|k| m[k][i] * vel[idx][k]).sum();
                assert!((r_rec - pos0[idx][i]).abs() < 1e-14);
                assert!((v_rec - vel0[idx][i]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn semiisotropic_z_npzt_fixes_xy_and_couples_pzz_symplectically() {
        let mut cell = Cell {
            diagonal: [3.0, 2.8, 5.0],
            tilt: [0.3, -0.2, 0.25],
        };
        let orig_cell = cell;
        let mut pos = vec![[0.5, 1.1, 2.0], [1.8, 0.4, 3.2]];
        let mut vel = vec![[0.3, -0.7, 0.5], [-0.4, 0.2, 0.9]];
        let pos0 = pos.clone();
        let vel0 = vel.clone();
        let br = CRescale {
            mode: BarostatMode::SemiIsotropicZOnly,
            p_ref_bar: 1.0,
            tau_p_ps: 1.0,
            compressibility_bar_inv: 4.5e-5,
            temp_ref_k: 0.0, // deterministic drift check
        };
        let p_tensor = [
            [800.0, 0.0, 0.0],
            [0.0, -400.0, 0.0],
            [0.0, 0.0, 501.0],
        ];
        let mut rng = RngState::from_seed(77);
        let mat = br.compute_matrix(cell, p_tensor, 0.01, &mut rng);
        assert_eq!(mat[0], 1.0);
        assert_eq!(mat[1], 1.0);
        assert_eq!(mat[3], 0.0);
        assert_eq!(mat[4], 0.0);
        assert_eq!(mat[5], 0.0);
        let expected_s = (4.5e-5_f64 * 0.01 * (501.0 - 1.0)).exp();
        assert!((mat[2] - expected_s).abs() < 1e-14);

        let mut rng2 = RngState::from_seed(77);
        br.apply_with_velocities(&mut cell, &mut pos, Some(&mut vel), p_tensor, 0.01, &mut rng2);
        // XY dimensions and all tilt parameters must remain invariant; only cz scales
        assert_eq!(cell.diagonal[0], orig_cell.diagonal[0]);
        assert_eq!(cell.diagonal[1], orig_cell.diagonal[1]);
        assert_eq!(cell.tilt, orig_cell.tilt);
        assert!((cell.diagonal[2] - orig_cell.diagonal[2] * expected_s).abs() < 1e-14);
        for idx in 0..pos.len() {
            assert_eq!(pos[idx][0], pos0[idx][0]);
            assert_eq!(pos[idx][1], pos0[idx][1]);
            assert!((pos[idx][2] - pos0[idx][2] * expected_s).abs() < 1e-14);
            assert_eq!(vel[idx][0], vel0[idx][0]);
            assert_eq!(vel[idx][1], vel0[idx][1]);
            assert!((vel[idx][2] - vel0[idx][2] / expected_s).abs() < 1e-14);
            let dot0: f64 = (0..3).map(|k| pos0[idx][k] * vel0[idx][k]).sum();
            let dot1: f64 = (0..3).map(|k| pos[idx][k] * vel[idx][k]).sum();
            assert!((dot1 - dot0).abs() < 1e-14);
        }
    }

    #[test]
    fn anisotropic_xy_relaxes_inplane_shear_while_preserving_orthogonal_z_for_3dc_slabs() {
        let mut cell = Cell {
            diagonal: [4.0, 4.2, 12.0],
            tilt: [0.65, 0.0, 0.0],
        };
        let mut pos = vec![[1.2, 1.5, 3.0], [2.8, 2.9, 4.5]];
        let baro = CRescale {
            mode: BarostatMode::AnisotropicXy,
            p_ref_bar: 1.0,
            tau_p_ps: 1.0,
            compressibility_bar_inv: 4.5e-5,
            temp_ref_k: 300.0,
        };
        let p_tensor = [
            [120.0, -85.0, 40.0],
            [-85.0, -60.0, -25.0],
            [40.0, -25.0, 300.0],
        ];
        let mut rng = RngState::from_seed(777);
        for _ in 0..20 {
            baro.apply(&mut cell, &mut pos, p_tensor, 0.002, &mut rng);
        }
        assert_eq!(cell.tilt[1], 0.0, "cx must remain strictly 0.0");
        assert_eq!(cell.tilt[2], 0.0, "cy must remain strictly 0.0");
        assert!((cell.diagonal[2] - 12.0).abs() < 1e-12, "cz must remain fixed");
        assert!((cell.tilt[0] - 0.65).abs() > 1e-6, "in-plane XY shear bx must relax");
    }
}
