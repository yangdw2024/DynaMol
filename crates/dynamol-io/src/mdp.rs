//! Minimal GROMACS `.mdp` simulation parameter parser for `dynamol run` and `dynamol rerun`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MdpLjModifier {
    Plain,
    PotentialShift,
    ForceSwitch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MdpConstraintMode {
    None,
    HBonds,
    AllBonds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MdpBarostatMode {
    Isotropic,
    SemiIsotropicXyOnly,
    SemiIsotropicZOnly,
    /// Couple in-plane XY lengths and shear (`ax, by, bx`) while keeping Z orthogonal (`cx = cy = 0`, `cz` fixed).
    AnisotropicXy,
    Anisotropic,
}

#[derive(Clone, Debug, Default)]
pub struct MdpConfig {
    pub integrator: Option<String>,
    pub nsteps: Option<u64>,
    pub dt_ps: Option<f64>,
    pub stride: Option<u64>,
    pub nstlist: Option<usize>,
    pub cutoff_nm: Option<f64>,
    pub lj_modifier: Option<MdpLjModifier>,
    pub lj_rswitch_nm: Option<f64>,
    pub disp_corr_enerpres: Option<bool>,
    pub enable_spme: Option<bool>,
    pub coul_shift: Option<bool>,
    pub spme_grid: Option<[usize; 3]>,
    pub fourier_spacing_nm: Option<f64>,
    pub ewald_rtol: Option<f64>,
    pub enable_3dc: Option<bool>,
    pub ewald_zfac: Option<f64>,
    pub constraints: Option<MdpConstraintMode>,
    pub lincs_order: Option<usize>,
    pub lincs_iter: Option<usize>,
    pub temp_ref_k: Option<f64>,
    pub tau_t_ps: Option<f64>,
    pub thermostat_enabled: Option<bool>,
    pub pressure_bar: Option<f64>,
    pub barostat_enabled: Option<bool>,
    pub barostat_mode: Option<MdpBarostatMode>,
    pub tau_p_ps: Option<f64>,
    pub compressibility_bar_inv: Option<f64>,
    pub enable_walls: Option<bool>,
    pub wall_density: Option<f64>,
    pub wall_r_linpot: Option<f64>,
    pub wall_type: Option<String>,
    pub em_step_nm: Option<f64>,
    pub rng_seed: Option<u64>,
    /// Preprocessor macro definitions parsed from `define = -DPOSRES -DFLEXIBLE ...`.
    pub defines: Vec<String>,
    pub raw_fields: BTreeMap<String, String>,
}

fn norm_key(k: &str) -> String {
    k.trim().to_ascii_lowercase().replace('_', "-")
}

fn parse_first_f64(val: &str, key: &str) -> Result<f64, String> {
    let tok = val
        .split_whitespace()
        .next()
        .ok_or_else(|| format!(".mdp {key}: missing numeric value"))?;
    let v: f64 = tok
        .parse()
        .map_err(|_| format!(".mdp {key}: invalid float '{tok}'"))?;
    if !v.is_finite() {
        return Err(format!(".mdp {key}: non-finite value '{tok}'"));
    }
    Ok(v)
}

fn parse_f64_list(val: &str, key: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for tok in val.split_whitespace() {
        let v: f64 = tok
            .parse()
            .map_err(|_| format!(".mdp {key}: invalid float '{tok}'"))?;
        if !v.is_finite() {
            return Err(format!(".mdp {key}: non-finite value '{tok}'"));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err(format!(".mdp {key}: missing numeric value"));
    }
    Ok(out)
}

pub fn read_mdp(path: &Path) -> Result<MdpConfig, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let text = String::from_utf8_lossy(&bytes);
    parse_mdp_str(text.as_ref())
}

pub fn parse_mdp_str(text: &str) -> Result<MdpConfig, String> {
    let mut raw_fields = BTreeMap::new();
    for (lineno, raw_line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        let clean = raw_line.split_once(';').map_or(raw_line, |(s, _)| s).trim();
        if clean.is_empty() {
            continue;
        }
        let Some((k, v)) = clean.split_once('=') else {
            return Err(format!(".mdp line {}: expected 'key = value'", lineno + 1));
        };
        raw_fields.insert(norm_key(k), v.trim().to_string());
    }

    let mut cfg = MdpConfig {
        raw_fields: raw_fields.clone(),
        ..Default::default()
    };

    if let Some(v) = raw_fields.get("define") {
        for tok in v.split_whitespace() {
            let name = tok.strip_prefix("-D").unwrap_or(tok).trim();
            if !name.is_empty() && !cfg.defines.iter().any(|d| d == name) {
                cfg.defines.push(name.to_string());
            }
        }
    }
    if let Some(v) = raw_fields.get("integrator") {
        cfg.integrator = Some(v.to_ascii_lowercase());
    }
    if let Some(v) = raw_fields.get("nsteps") {
        let n: i64 = v
            .split_whitespace()
            .next()
            .ok_or(".mdp nsteps: missing value")?
            .parse()
            .map_err(|_| format!(".mdp nsteps: invalid integer '{v}'"))?;
        if n < 0 {
            return Err(format!(".mdp nsteps must be non-negative, got {n}"));
        }
        cfg.nsteps = Some(n as u64);
    }
    if let Some(v) = raw_fields.get("dt") {
        cfg.dt_ps = Some(parse_first_f64(v, "dt")?);
    }
    if let Some(v) = raw_fields.get("emstep") {
        cfg.em_step_nm = Some(parse_first_f64(v, "emstep")?);
    }
    if let Some(v) = raw_fields.get("nstlist") {
        let n: usize = v
            .split_whitespace()
            .next()
            .ok_or(".mdp nstlist: missing value")?
            .parse()
            .map_err(|_| format!(".mdp nstlist: invalid integer '{v}'"))?;
        if n > 0 {
            cfg.nstlist = Some(n);
        }
    }
    if let Some(v) = raw_fields
        .get("nstxout-compressed")
        .or_else(|| raw_fields.get("nstxout"))
        .or_else(|| raw_fields.get("nstenergy"))
    {
        let s: usize = v
            .split_whitespace()
            .next()
            .ok_or(".mdp stride: missing value")?
            .parse()
            .map_err(|_| format!(".mdp stride: invalid integer '{v}'"))?;
        if s > 0 {
            cfg.stride = Some(s as u64);
        }
    }

    let rcoul = raw_fields
        .get("rcoulomb")
        .map(|v| parse_first_f64(v, "rcoulomb"))
        .transpose()?;
    let rvdw = raw_fields
        .get("rvdw")
        .map(|v| parse_first_f64(v, "rvdw"))
        .transpose()?;
    match (rcoul, rvdw) {
        (Some(rc), Some(rv)) => {
            if (rc - rv).abs() > 1e-6 {
                return Err(format!(
                    ".mdp rcoulomb ({rc}) != rvdw ({rv}); DynaMol requires equal real-space LJ and Coulomb cutoff"
                ));
            }
            cfg.cutoff_nm = Some(rc);
        }
        (Some(rc), None) => cfg.cutoff_nm = Some(rc),
        (None, Some(rv)) => cfg.cutoff_nm = Some(rv),
        (None, None) => {}
    }

    if let Some(v) = raw_fields.get("vdw-modifier") {
        cfg.lj_modifier = Some(match v.to_ascii_lowercase().as_str() {
            "none" | "plain" => MdpLjModifier::Plain,
            "potential-shift" | "potential-shift-verlet" | "shift" => MdpLjModifier::PotentialShift,
            "force-switch" => MdpLjModifier::ForceSwitch,
            other => return Err(format!(".mdp unsupported vdw-modifier '{other}'")),
        });
    }
    if let Some(v) = raw_fields.get("rvdw-switch") {
        let rs = parse_first_f64(v, "rvdw-switch")?;
        if rs > 0.0 {
            cfg.lj_rswitch_nm = Some(rs);
        }
    }
    if let Some(v) = raw_fields.get("dispcorr") {
        cfg.disp_corr_enerpres = Some(match v.to_ascii_lowercase().as_str() {
            "no" | "none" => false,
            "enerpres" => true,
            other => return Err(format!(".mdp unsupported DispCorr '{other}' (supported: no|EnerPres)")),
        });
    }
    if let Some(v) = raw_fields.get("coulombtype") {
        cfg.enable_spme = Some(match v.to_ascii_lowercase().as_str() {
            "pme" | "ewald" => true,
            "cut-off" | "cutoff" => false,
            other => return Err(format!(".mdp unsupported coulombtype '{other}'")),
        });
    }
    if let Some(v) = raw_fields.get("coulomb-modifier") {
        cfg.coul_shift = Some(match v.to_ascii_lowercase().as_str() {
            "none" => false,
            "potential-shift" | "potential-shift-verlet" => true,
            other => return Err(format!(".mdp unsupported coulomb-modifier '{other}'")),
        });
    }
    let fnx = raw_fields.get("fourier-nx").and_then(|v| v.parse::<usize>().ok());
    let fny = raw_fields.get("fourier-ny").and_then(|v| v.parse::<usize>().ok());
    let fnz = raw_fields.get("fourier-nz").and_then(|v| v.parse::<usize>().ok());
    if let (Some(nx), Some(ny), Some(nz)) = (fnx, fny, fnz)
        && nx > 0
        && ny > 0
        && nz > 0
    {
        cfg.spme_grid = Some([nx, ny, nz]);
    }
    if let Some(v) = raw_fields.get("fourierspacing") {
        cfg.fourier_spacing_nm = Some(parse_first_f64(v, "fourierspacing")?);
    }
    if let Some(v) = raw_fields.get("ewald-rtol") {
        cfg.ewald_rtol = Some(parse_first_f64(v, "ewald-rtol")?);
    }
    if let Some(v) = raw_fields.get("ewald-geometry") {
        match v.to_ascii_lowercase().as_str() {
            "3d" => cfg.enable_3dc = Some(false),
            "3dc" => {
                cfg.enable_3dc = Some(true);
                cfg.ewald_zfac = Some(3.0);
            }
            other => return Err(format!(".mdp unsupported ewald-geometry '{other}'")),
        }
    }
    if let Some(v) = raw_fields.get("ewald-zfac") {
        cfg.ewald_zfac = Some(parse_first_f64(v, "ewald-zfac")?);
    }

    if let Some(v) = raw_fields.get("constraints") {
        cfg.constraints = Some(match v.to_ascii_lowercase().as_str() {
            "none" | "no" => MdpConstraintMode::None,
            "h-bonds" | "hbonds" => MdpConstraintMode::HBonds,
            "all-bonds" | "allbonds" => MdpConstraintMode::AllBonds,
            other => return Err(format!(".mdp unsupported constraints '{other}'")),
        });
    }
    if let Some(v) = raw_fields.get("lincs-order") {
        cfg.lincs_order = Some(
            v.parse()
                .map_err(|_| format!(".mdp lincs-order: invalid integer '{v}'"))?,
        );
    }
    if let Some(v) = raw_fields.get("lincs-iter") {
        cfg.lincs_iter = Some(
            v.parse()
                .map_err(|_| format!(".mdp lincs-iter: invalid integer '{v}'"))?,
        );
    }

    if let Some(v) = raw_fields.get("tcoupl") {
        let tc = v.to_ascii_lowercase();
        if matches!(tc.as_str(), "no" | "none") {
            cfg.thermostat_enabled = Some(false);
        } else {
            cfg.thermostat_enabled = Some(true);
        }
    }
    if let Some(v) = raw_fields.get("ref-t") {
        cfg.temp_ref_k = Some(parse_first_f64(v, "ref-t")?);
    }
    if let Some(v) = raw_fields.get("tau-t") {
        let vals = parse_f64_list(v, "tau-t")?;
        if let Some(&tau) = vals.iter().find(|&&x| x > 0.0).or(vals.first()) {
            cfg.tau_t_ps = Some(tau);
        }
    }
    if cfg.thermostat_enabled == Some(false) {
        cfg.temp_ref_k = None;
    }

    if let Some(v) = raw_fields.get("pcoupl") {
        let pc = v.to_ascii_lowercase();
        cfg.barostat_enabled = Some(!matches!(pc.as_str(), "no" | "none"));
    }
    if let Some(v) = raw_fields.get("tau-p") {
        cfg.tau_p_ps = Some(parse_first_f64(v, "tau-p")?);
    }
    if let Some(v) = raw_fields.get("ref-p") {
        cfg.pressure_bar = Some(parse_first_f64(v, "ref-p")?);
    }
    let comp_list = raw_fields
        .get("compressibility")
        .map(|v| parse_f64_list(v, "compressibility"))
        .transpose()?;
    if let Some(ref cl) = comp_list
        && let Some(&c_nz) = cl.iter().find(|&&x| x > 0.0).or(cl.first())
    {
        cfg.compressibility_bar_inv = Some(c_nz);
    }
    if let Some(v) = raw_fields.get("pcoupltype") {
        cfg.barostat_mode = Some(match v.to_ascii_lowercase().as_str() {
            "isotropic" => MdpBarostatMode::Isotropic,
            "semiisotropic" => {
                if let Some(ref cl) = comp_list
                    && cl.len() >= 2
                    && cl[0] == 0.0
                    && cl[1] > 0.0
                {
                    MdpBarostatMode::SemiIsotropicZOnly
                } else {
                    MdpBarostatMode::SemiIsotropicXyOnly
                }
            }
            "anisotropic-xy" | "xy-anisotropic" => MdpBarostatMode::AnisotropicXy,
            "anisotropic" => {
                if let Some(ref cl) = comp_list
                    && cl.len() >= 6
                    && cl[2] == 0.0
                    && cl[4] == 0.0
                    && cl[5] == 0.0
                    && (cl[0] > 0.0 || cl[1] > 0.0 || cl[3] > 0.0)
                {
                    MdpBarostatMode::AnisotropicXy
                } else {
                    MdpBarostatMode::Anisotropic
                }
            }
            other => return Err(format!(".mdp unsupported pcoupltype '{other}'")),
        });
    }
    if cfg.barostat_enabled == Some(false) {
        cfg.pressure_bar = None;
    }

    if let Some(v) = raw_fields.get("nwall") {
        let nw: usize = v
            .parse()
            .map_err(|_| format!(".mdp nwall: invalid integer '{v}'"))?;
        cfg.enable_walls = Some(nw > 0);
    }
    if let Some(v) = raw_fields.get("wall-density") {
        cfg.wall_density = Some(parse_first_f64(v, "wall-density")?);
    }
    if let Some(v) = raw_fields.get("wall-r-linpot") {
        cfg.wall_r_linpot = Some(parse_first_f64(v, "wall-r-linpot")?);
    }
    if let Some(v) = raw_fields.get("wall-atomtype") {
        cfg.wall_type = v.split_whitespace().next().map(str::to_string);
    }
    if let Some(v) = raw_fields.get("gen-seed").or_else(|| raw_fields.get("ld-seed"))
        && let Ok(seed) = v.parse::<i64>()
        && seed >= 0
    {
        cfg.rng_seed = Some(seed as u64);
    }

    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_standard_gromacs_mdp_fields_and_semiisotropic_z() {
        let txt = "
; Standard OPV slab / NPzT MDP
integrator = md
nsteps = 50000
dt = 0.004
nstlist = 20
nstxout-compressed = 500
rcoulomb = 1.2
rvdw = 1.2
vdw-modifier = Force-switch
rvdw-switch = 1.0
coulombtype = PME
fourier-nx = 64
fourier-ny = 64
fourier-nz = 64
ewald-rtol = 1e-5
ewald-geometry = 3dc
DispCorr = EnerPres
constraints = all-bonds
lincs_order = 6
lincs_iter = 2
tcoupl = V-rescale
ref-t = 300 300
tau-t = 0.2 0.2
pcoupl = C-rescale
pcoupltype = semiisotropic
tau-p = 2.0
compressibility = 0.0 4.5e-5
ref-p = 1.0 1.0
";
        let mdp = parse_mdp_str(txt).unwrap();
        assert_eq!(mdp.nsteps, Some(50000));
        assert_eq!(mdp.dt_ps, Some(0.004));
        assert_eq!(mdp.nstlist, Some(20));
        assert_eq!(mdp.stride, Some(500));
        assert_eq!(mdp.cutoff_nm, Some(1.2));
        assert_eq!(mdp.lj_modifier, Some(MdpLjModifier::ForceSwitch));
        assert_eq!(mdp.lj_rswitch_nm, Some(1.0));
        assert_eq!(mdp.spme_grid, Some([64, 64, 64]));
        assert_eq!(mdp.ewald_rtol, Some(1e-5));
        assert_eq!(mdp.enable_3dc, Some(true));
        assert_eq!(mdp.disp_corr_enerpres, Some(true));
        assert_eq!(mdp.constraints, Some(MdpConstraintMode::AllBonds));
        assert_eq!(mdp.lincs_order, Some(6));
        assert_eq!(mdp.lincs_iter, Some(2));
        assert_eq!(mdp.temp_ref_k, Some(300.0));
        assert_eq!(mdp.tau_t_ps, Some(0.2));
        assert_eq!(mdp.pressure_bar, Some(1.0));
        assert_eq!(mdp.barostat_mode, Some(MdpBarostatMode::SemiIsotropicZOnly));
        assert_eq!(mdp.compressibility_bar_inv, Some(4.5e-5));

        let auto_grid = parse_mdp_str(
            "coulombtype = PME\nfourier-nx = 0\nfourier-ny = 0\nfourier-nz = 0\nfourierspacing = 0.12\n",
        )
        .unwrap();
        assert_eq!(auto_grid.spme_grid, None);
        assert_eq!(auto_grid.fourier_spacing_nm, Some(0.12));
    }
}
