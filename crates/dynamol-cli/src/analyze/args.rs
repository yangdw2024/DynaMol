//! CLI argument parsing and validation for `dynamol analyze`.

use dynamol_transport::{CouplingModel, MorphologyConfig};
use std::path::PathBuf;

pub(crate) struct AnalyzeArgs {
    pub(crate) path: PathBuf,
    pub(crate) z_bins: usize,
    pub(crate) rdf_rmax: f64,
    pub(crate) rdf_bins: usize,
    pub(crate) rdf_atom_types_arg: Option<String>,
    pub(crate) rdf_residues_arg: Option<String>,
    pub(crate) ie_cutoff: f64,
    pub(crate) fvr_spacing: f64,
    pub(crate) fvr_probe_nm: f64,
    pub(crate) frame_stride: usize,
    pub(crate) max_frames: Option<usize>,
    pub(crate) req_blocks: Option<usize>,
    pub(crate) eq_skip: f64,
    pub(crate) n_interfaces: usize,
    pub(crate) thermo_path: Option<PathBuf>,
    pub(crate) top_path: Option<PathBuf>,
    pub(crate) ndx_path: Option<PathBuf>,
    pub(crate) donor_group_arg: Option<String>,
    pub(crate) acceptor_group_arg: Option<String>,
    pub(crate) top_opts: dynamol_io::top::TopReadOptions,
    pub(crate) csv_dir: Option<PathBuf>,
    pub(crate) morph_cfg: MorphologyConfig,
}

pub(crate) fn parse_args(args: &[String]) -> Result<Option<AnalyzeArgs>, String> {
    let usage = "usage: dynamol analyze <traj.dmtj|traj.xtc> [--top <system.top>] [--ndx <index.ndx>] [--z-bins 20] [--rdf-rmax 1.2] [--rdf-bins 60] [--rdf-atom-types ca,cc,cd] [--rdf-residues R1,R2] [--ie-cutoff 1.0] [--fvr-spacing 0.10] [--fvr-probe-nm 0.0] [--frame-stride 1] [--max-frames N] [--blocks 5] [--eq-skip 0.0] [--n-interfaces 2] [--thermo <run.json>] [--csv-dir <dir>]";
    if args
        .first()
        .is_some_and(|s| matches!(s.as_str(), "-h" | "--help" | "help"))
    {
        println!("{usage}\n\nEXAMPLE:\n  dynamol analyze traj.xtc --top system.top --eq-skip 0.2 --csv-dir analysis_csv");
        return Ok(None);
    }
    if args.is_empty() {
        return Err(usage.into());
    }
    let path = PathBuf::from(&args[0]);
    let mut z_bins = 20usize;
    let mut rdf_rmax = 1.2f64;
    let mut rdf_bins = 60usize;
    let mut rdf_atom_types_arg: Option<String> = None;
    let mut rdf_residues_arg: Option<String> = None;
    let mut ie_cutoff = 1.0f64;
    let mut fvr_spacing = 0.10f64;
    let mut fvr_probe_nm = 0.0f64;
    let mut frame_stride = 1usize;
    let mut max_frames: Option<usize> = None;
    let mut req_blocks: Option<usize> = None;
    let mut eq_skip = 0.0f64;
    let mut n_interfaces = 2usize;
    let mut thermo_path: Option<PathBuf> = None;
    let mut top_path: Option<PathBuf> = None;
    let mut ndx_path: Option<PathBuf> = None;
    let mut donor_group_arg: Option<String> = None;
    let mut acceptor_group_arg: Option<String> = None;
    let mut top_opts = dynamol_io::top::TopReadOptions::default();
    let mut csv_dir: Option<PathBuf> = None;
    let mut morph_cfg = MorphologyConfig::default();
    let mut i = 1;
    while i < args.len() {
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(String::as_str)
                .ok_or_else(|| format!("missing value for {}", args[idx]))
        };
        match args[i].as_str() {
            "--z-bins" => {
                z_bins = next(i)?.parse().map_err(|_| "bad --z-bins")?;
                i += 2;
            }
            "--rdf-rmax" => {
                rdf_rmax = next(i)?.parse().map_err(|_| "bad --rdf-rmax")?;
                i += 2;
            }
            "--rdf-bins" => {
                rdf_bins = next(i)?.parse().map_err(|_| "bad --rdf-bins")?;
                i += 2;
            }
            "--rdf-atom-types" => {
                rdf_atom_types_arg = Some(next(i)?.to_string());
                i += 2;
            }
            "--rdf-residues" => {
                rdf_residues_arg = Some(next(i)?.to_string());
                i += 2;
            }
            "--ie-cutoff" => {
                ie_cutoff = next(i)?.parse().map_err(|_| "bad --ie-cutoff")?;
                i += 2;
            }
            "--fvr-spacing" => {
                fvr_spacing = next(i)?.parse().map_err(|_| "bad --fvr-spacing")?;
                i += 2;
            }
            "--fvr-probe-nm" => {
                fvr_probe_nm = next(i)?.parse().map_err(|_| "bad --fvr-probe-nm")?;
                i += 2;
            }
            "--frame-stride" => {
                frame_stride = next(i)?.parse().map_err(|_| "bad --frame-stride")?;
                i += 2;
            }
            "--max-frames" => {
                max_frames = Some(next(i)?.parse().map_err(|_| "bad --max-frames")?);
                i += 2;
            }
            "--blocks" => {
                req_blocks = Some(next(i)?.parse().map_err(|_| "bad --blocks")?);
                i += 2;
            }
            "--eq-skip" => {
                eq_skip = next(i)?.parse().map_err(|_| "bad --eq-skip")?;
                if !eq_skip.is_finite() || !(0.0..0.95).contains(&eq_skip) {
                    return Err("--eq-skip must be in [0.0, 0.95)".into());
                }
                i += 2;
            }
            "--n-interfaces" => {
                n_interfaces = next(i)?.parse::<usize>().map_err(|_| "bad --n-interfaces")?.max(1);
                i += 2;
            }
            "--thermo" => {
                thermo_path = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--top" => {
                top_path = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--ndx" => {
                ndx_path = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--donor-group" => {
                donor_group_arg = Some(next(i)?.to_string());
                i += 2;
            }
            "--acceptor-group" => {
                acceptor_group_arg = Some(next(i)?.to_string());
                i += 2;
            }
            "--include-dir" | "-I" => {
                top_opts.include_dirs.push(PathBuf::from(next(i)?));
                i += 2;
            }
            "--define" => {
                let raw = next(i)?;
                if let Some((k, v)) = raw.split_once('=') {
                    top_opts.defines.insert(k.trim().to_string(), v.trim().to_string());
                } else {
                    top_opts.defines.insert(raw.trim().to_string(), String::new());
                }
                i += 2;
            }
            "--csv-dir" => {
                csv_dir = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--morphology-adv" => {
                morph_cfg.enabled = true;
                i += 1;
            }
            "--transport" => {
                morph_cfg.enabled = true;
                morph_cfg.transport = true;
                i += 1;
            }
            "--voxel-nm" => {
                morph_cfg.voxel_nm = next(i)?.parse().map_err(|_| "bad --voxel-nm")?;
                i += 2;
            }
            "--perc-cutoff" | "--pi-cutoff" => {
                morph_cfg.perc_cutoff_nm = next(i)?.parse().map_err(|_| "bad --perc-cutoff")?;
                i += 2;
            }
            "--perc-cos-min" => {
                morph_cfg.perc_cos_min = next(i)?.parse().map_err(|_| "bad --perc-cos-min")?;
                i += 2;
            }
            "--donor-templates" => {
                morph_cfg.donor_templates = next(i)?
                    .split(',')
                    .map(|s| s.trim().to_ascii_uppercase())
                    .filter(|s| !s.is_empty())
                    .collect();
                i += 2;
            }
            "--acceptor-templates" => {
                morph_cfg.acceptor_templates = next(i)?
                    .split(',')
                    .map(|s| s.trim().to_ascii_uppercase())
                    .filter(|s| !s.is_empty())
                    .collect();
                i += 2;
            }
            "--temp" => {
                morph_cfg.temp_k = next(i)?.parse().map_err(|_| "bad --temp")?;
                i += 2;
            }
            "--lambda-hole" => {
                morph_cfg.lambda_hole_ev = next(i)?.parse().map_err(|_| "bad --lambda-hole")?;
                i += 2;
            }
            "--lambda-elec" => {
                morph_cfg.lambda_elec_ev = next(i)?.parse().map_err(|_| "bad --lambda-elec")?;
                i += 2;
            }
            "--v0" => {
                morph_cfg.v0_ev = next(i)?.parse().map_err(|_| "bad --v0")?;
                i += 2;
            }
            "--beta" => {
                morph_cfg.beta_nm_inv = next(i)?.parse().map_err(|_| "bad --beta")?;
                i += 2;
            }
            "--efield" | "--e-field" => {
                morph_cfg.e_field_v_cm = next(i)?.parse().map_err(|_| "bad --efield")?;
                i += 2;
            }
            "--kmc-steps" => {
                morph_cfg.kmc_steps = next(i)?.parse().map_err(|_| "bad --kmc-steps")?;
                i += 2;
            }
            "--kmc-carriers" => {
                morph_cfg.kmc_carriers = next(i)?.parse().map_err(|_| "bad --kmc-carriers")?;
                i += 2;
            }
            "--coupling-json" => {
                morph_cfg.coupling_json = Some(PathBuf::from(next(i)?));
                i += 2;
            }
            "--coupling-model" => {
                morph_cfg.coupling_model = match next(i)?.to_ascii_lowercase().as_str() {
                    "fmo" | "fmo-slater-koster" | "slater-koster" => CouplingModel::FmoSlaterKoster,
                    "empirical" | "exp" | "exponential" => CouplingModel::EmpiricalExponential,
                    other => return Err(format!("unknown --coupling-model '{other}' (expected fmo|empirical)")),
                };
                i += 2;
            }
            "--no-electrode-images" => {
                morph_cfg.electrode_images = false;
                i += 1;
            }
            "--electrode-images" => {
                morph_cfg.electrode_images = true;
                i += 1;
            }
            "--langevin-zeta" => {
                morph_cfg.langevin_zeta = next(i)?.parse().map_err(|_| "bad --langevin-zeta")?;
                i += 2;
            }
            "--fmo-scale-hole" => {
                let v: f64 = next(i)?.parse().map_err(|_| "bad --fmo-scale-hole")?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--fmo-scale-hole must be positive".into());
                }
                morph_cfg.fmo_scale_hole = v;
                i += 2;
            }
            "--fmo-scale-elec" => {
                let v: f64 = next(i)?.parse().map_err(|_| "bad --fmo-scale-elec")?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--fmo-scale-elec must be positive".into());
                }
                morph_cfg.fmo_scale_elec = v;
                i += 2;
            }
            "--bipolar-k-rec0" => {
                let v: f64 = next(i)?.parse().map_err(|_| "bad --bipolar-k-rec0")?;
                if !v.is_finite() || v < 0.0 {
                    return Err("--bipolar-k-rec0 must be a finite non-negative number".into());
                }
                morph_cfg.bipolar_k_rec0 = Some(v);
                i += 2;
            }
            "--bipolar-rec-lambda" => {
                let v: f64 = next(i)?.parse().map_err(|_| "bad --bipolar-rec-lambda")?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--bipolar-rec-lambda must be positive".into());
                }
                morph_cfg.bipolar_rec_lambda_ev = v;
                i += 2;
            }
            "--bipolar-rec-dg" => {
                let v: f64 = next(i)?.parse().map_err(|_| "bad --bipolar-rec-dg")?;
                if !v.is_finite() {
                    return Err("--bipolar-rec-dg must be finite".into());
                }
                morph_cfg.bipolar_rec_dg_ev = v;
                i += 2;
            }
            "--bipolar-rec-j" => {
                let v: f64 = next(i)?.parse().map_err(|_| "bad --bipolar-rec-j")?;
                if !v.is_finite() || v < 0.0 {
                    return Err("--bipolar-rec-j must be non-negative".into());
                }
                morph_cfg.bipolar_rec_j_ev = v;
                i += 2;
            }
            "--no-mode-specific-tlt" => {
                morph_cfg.mode_specific_tlt = false;
                i += 1;
            }
            "--mode-specific-tlt" => {
                morph_cfg.mode_specific_tlt = true;
                i += 1;
            }
            "--kmc-mode" => {
                morph_cfg.kmc_mode = match next(i)?.to_ascii_lowercase().as_str() {
                    "single" => crate::morphology::KmcMode::Single,
                    "multi" => crate::morphology::KmcMode::Multi,
                    "exciton" => crate::morphology::KmcMode::Exciton,
                    "bipolar" => crate::morphology::KmcMode::Bipolar,
                    "all" => crate::morphology::KmcMode::All,
                    other => return Err(format!("unknown --kmc-mode '{other}' (expected single|multi|exciton|bipolar|all)")),
                };
                i += 2;
            }
            "--eps-r" => {
                morph_cfg.eps_r = next(i)?.parse().map_err(|_| "bad --eps-r")?;
                i += 2;
            }
            "--elec-cutoff" => {
                morph_cfg.elec_cutoff_nm = next(i)?.parse().map_err(|_| "bad --elec-cutoff")?;
                i += 2;
            }
            "--no-disorder" => {
                morph_cfg.use_disorder = false;
                i += 1;
            }
            "--polarizable" => {
                morph_cfg.polarizable = true;
                i += 1;
            }
            "--pol-alpha-heavy" => {
                morph_cfg.pol_alpha_heavy_nm3 =
                    next(i)?.parse().map_err(|_| "bad --pol-alpha-heavy")?;
                i += 2;
            }
            "--thole-a" => {
                morph_cfg.thole_a = next(i)?.parse().map_err(|_| "bad --thole-a")?;
                i += 2;
            }
            "--dynamic-coulomb" => {
                morph_cfg.dynamic_coulomb = true;
                i += 1;
            }
            "--dynamic-disorder" => {
                morph_cfg.dynamic_disorder = true;
                morph_cfg.enabled = true;
                morph_cfg.transport = true;
                i += 1;
            }
            "--vib-spectrum" => {
                morph_cfg.vib_spectrum = true;
                morph_cfg.dynamic_disorder = true;
                morph_cfg.enabled = true;
                morph_cfg.transport = true;
                i += 1;
            }
            "--tlt-kpm-threshold" => {
                morph_cfg.tlt_kpm_threshold =
                    next(i)?.parse().map_err(|_| "bad --tlt-kpm-threshold")?;
                i += 2;
            }
            "--tlt-kpm-order" => {
                morph_cfg.tlt_kpm_order =
                    next(i)?.parse().map_err(|_| "bad --tlt-kpm-order")?;
                i += 2;
            }
            "--tlt-kpm-vectors" => {
                morph_cfg.tlt_kpm_vectors =
                    next(i)?.parse().map_err(|_| "bad --tlt-kpm-vectors")?;
                i += 2;
            }
            "--tlt-temps" => {
                let mut temps = Vec::new();
                for tok in next(i)?.split(',') {
                    let s = tok.trim();
                    if !s.is_empty() {
                        let t: f64 = s.parse().map_err(|_| format!("bad --tlt-temps value '{s}'"))?;
                        if !(t.is_finite() && t > 1.0) {
                            return Err(format!("--tlt-temps must be > 1 K, got {t}"));
                        }
                        temps.push(t);
                    }
                }
                if temps.is_empty() {
                    return Err("--tlt-temps requires at least one temperature".into());
                }
                morph_cfg.tlt_temps_k = temps;
                i += 2;
            }
            "--ct-sep-nm" => {
                morph_cfg.ct_sep_nm = next(i)?.parse().map_err(|_| "bad --ct-sep-nm")?;
                i += 2;
            }
            "--forster-r0" => {
                morph_cfg.forster_r0_nm = next(i)?.parse().map_err(|_| "bad --forster-r0")?;
                i += 2;
            }
            "--exciton-tau-ps" => {
                morph_cfg.exciton_tau_ps = next(i)?.parse().map_err(|_| "bad --exciton-tau-ps")?;
                i += 2;
            }
            "--seed" => {
                morph_cfg.seed = next(i)?.parse().map_err(|_| "bad --seed")?;
                i += 2;
            }
            other => return Err(format!("unknown flag {other}")),
        }
    }

    if !(morph_cfg.temp_k.is_finite() && morph_cfg.temp_k > 1.0) {
        return Err(format!("--temp must be finite and > 1 K, got {}", morph_cfg.temp_k));
    }
    if !(morph_cfg.eps_r.is_finite() && morph_cfg.eps_r >= 1.0) {
        return Err(format!("--eps-r must be finite and >= 1.0, got {}", morph_cfg.eps_r));
    }
    if !(morph_cfg.ct_sep_nm.is_finite() && morph_cfg.ct_sep_nm > 0.0) {
        return Err(format!("--ct-sep-nm must be finite and > 0, got {}", morph_cfg.ct_sep_nm));
    }
    if !(morph_cfg.e_field_v_cm.is_finite() && morph_cfg.e_field_v_cm >= 0.0) {
        return Err(format!("--efield must be finite and >= 0, got {}", morph_cfg.e_field_v_cm));
    }
    Ok(Some(AnalyzeArgs {
        path,
        z_bins,
        rdf_rmax,
        rdf_bins,
        rdf_atom_types_arg,
        rdf_residues_arg,
        ie_cutoff,
        fvr_spacing,
        fvr_probe_nm,
        frame_stride,
        max_frames,
        req_blocks,
        eq_skip,
        n_interfaces,
        thermo_path,
        top_path,
        ndx_path,
        donor_group_arg,
        acceptor_group_arg,
        top_opts,
        csv_dir,
        morph_cfg,
    }))
}
