//! Reusable Replica-Exchange Molecular Dynamics (`T-REMD`, `H-REMD/REST2`, `REUS`)
//! statistical-mechanics library: geometric temperature ladder planner, exact
//! Metropolis exchange delta evaluators, and acceptance-rate diagnostics.

use crate::KB;

pub fn generate_geometric_ladder(t_min_k: f64, t_max_k: f64, n_replicas: usize) -> Result<Vec<f64>, String> {
    if n_replicas == 0 {
        return Err("n_replicas must be >= 1".into());
    }
    if !(t_min_k.is_finite() && t_max_k.is_finite() && t_min_k > 0.0 && t_max_k >= t_min_k) {
        return Err("invalid temperature bounds for geometric REMD ladder".into());
    }
    if n_replicas == 1 {
        return Ok(vec![t_min_k]);
    }
    let ratio = (t_max_k / t_min_k).powf(1.0 / ((n_replicas - 1) as f64));
    Ok((0..n_replicas).map(|k| t_min_k * ratio.powi(k as i32)).collect())
}

#[inline]
pub fn metropolis_tremd_delta(t_i: f64, t_j: f64, u_i_kj: f64, u_j_kj: f64) -> f64 {
    let beta_i = 1.0 / (KB * t_i);
    let beta_j = 1.0 / (KB * t_j);
    (beta_i - beta_j) * (u_j_kj - u_i_kj)
}

#[inline]
pub fn metropolis_hrex_delta(t_i: f64, t_j: f64, u_ii_kj: f64, u_ij_kj: f64, u_ji_kj: f64, u_jj_kj: f64) -> f64 {
    let beta_i = 1.0 / (KB * t_i);
    let beta_j = 1.0 / (KB * t_j);
    beta_i * (u_ij_kj - u_ii_kj) + beta_j * (u_ji_kj - u_jj_kj)
}

#[inline]
pub fn metropolis_acceptance_prob(delta: f64) -> f64 {
    if delta <= 0.0 { 1.0 } else if delta >= 700.0 { 0.0 } else { (-delta).exp() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometric_ladder_and_metropolis_criteria_are_exact() {
        let ladder = generate_geometric_ladder(300.0, 450.0, 4).expect("valid ladder");
        assert_eq!(ladder.len(), 4);
        assert!((ladder[0] - 300.0).abs() < 1e-12);
        assert!((ladder[3] - 450.0).abs() < 1e-11);
        let d_fav = metropolis_tremd_delta(300.0, 350.0, -100.0, -120.0);
        assert!(d_fav < 0.0 && (metropolis_acceptance_prob(d_fav) - 1.0).abs() < 1e-15);
    }
}
