//! Onsager-Braun (1984) field- and temperature-assisted CT-exciton dissociation
//! analytics shared by the exciton kMC and the device-efficiency summary.

use super::util::{F_ELEC_EV_NM, KB_EV_K};
use std::f64::consts::PI;

/// Onsager-Braun (1984) field- and temperature-assisted charge-transfer (CT) exciton
/// dissociation rate `k_d(F, T)` and efficiency `eta_diss = k_d / (k_d + k_rec)`.
/// Returns `(eta_diss, k_diss_s_inv, b_param, eb_ev, r_c_nm)`.
pub fn onsager_braun_dissociation(
    temp_k: f64,
    e_field_v_cm: f64,
    eps_r: f64,
    ct_sep_nm: f64,
    sum_mu_cm2_vs: f64,
    k_rec_s_inv: f64,
) -> (f64, f64, f64, f64, f64) {
    if !temp_k.is_finite()
        || !e_field_v_cm.is_finite()
        || !eps_r.is_finite()
        || !ct_sep_nm.is_finite()
        || !sum_mu_cm2_vs.is_finite()
        || !k_rec_s_inv.is_finite()
    {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let a_nm = ct_sep_nm.clamp(0.4, 5.0);
    let eps = eps_r.max(1.0);
    let kbt_ev = (KB_EV_K * temp_k.max(10.0)).max(1e-6);
    let eb_ev = F_ELEC_EV_NM / (eps * a_nm);
    let r_c_nm = F_ELEC_EV_NM / (eps * kbt_ev);
    let f_v_nm = e_field_v_cm.abs() * 1.0e-7;
    let b_raw = 0.5 * f_v_nm * r_c_nm / kbt_ev;
    let b = b_raw.min(1.0e12);
    let mu_eff = sum_mu_cm2_vs.max(0.0);
    if mu_eff <= 0.0 {
        return (0.0, 0.0, b, eb_ev, r_c_nm);
    }

    // f_OB(b) = J_1(2*sqrt(-2b)) / sqrt(-2b) = I_1(sqrt(8b)) / sqrt(2b) = sum_{k>=0} (2b)^k / (k! (k+1)!)
    let (log_f_ob, f_ob_small) = if b <= 25.0 {
        let two_b = 2.0 * b;
        let mut term = 1.0f64;
        let mut sum = 1.0f64;
        for k in 0..80 {
            term *= two_b / (((k + 1) * (k + 2)) as f64);
            sum += term;
            if term <= 1e-15 * sum {
                break;
            }
        }
        (sum.ln(), sum)
    } else {
        let z = (8.0 * b).sqrt();
        let asym = z - 0.5 * (2.0 * PI * z).ln() + (1.0 - 3.0 / (8.0 * z)).max(0.1).ln()
            - (2.0 * b).sqrt().ln();
        (asym, f64::INFINITY)
    };

    // k_{d,0} = 3 * <mu> * e / (4 * pi * eps_0 * eps_r * a^3)
    // With mu in cm^2/(V*s) = 1e-4 m^2/(V*s), e/(4*pi*eps_0) = F_ELEC_EV_NM * 1e-9 V*m, a = a_nm * 1e-9 m:
    let k_d0 = 3.0 * mu_eff * F_ELEC_EV_NM * 1.0e14 / (eps * a_nm * a_nm * a_nm);
    let log_kd = k_d0.max(1e-300).ln() - (eb_ev / kbt_ev) + log_f_ob;
    let k_diss = if log_kd > 60.0 {
        1.0e26
    } else if log_kd < -60.0 {
        0.0
    } else if f_ob_small.is_finite() {
        k_d0 * (-eb_ev / kbt_ev).exp() * f_ob_small
    } else {
        log_kd.exp()
    };
    let k_rec = k_rec_s_inv.max(1.0);
    let eta = (k_diss / (k_diss + k_rec)).clamp(0.0, 1.0);
    (eta, k_diss, b, eb_ev, r_c_nm)
}
