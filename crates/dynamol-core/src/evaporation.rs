//! M4 Solvent Evaporation Transaction Engine.
//! Implements whole-molecule absorption-zone removal at full integration step boundaries
//! with stable atom/molecule IDs, dual-segment solvent tracking (e.g. two separate CF blocks
//! in the 158,023-atom OPV film), thermodynamic/momentum/charge accounting, and atomic rollback.

use crate::Vec3;
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct MoleculeInstance {
    pub mol_id: u64,
    pub template_name: String,
    /// Preserves the exact `[ molecules ]` block index (e.g. distinguishes CF block #1 vs #4).
    pub segment_index: usize,
    /// Permanent stable atom IDs belonging to this molecule.
    pub stable_atom_ids: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct EvaporationConfig {
    /// Z threshold (nm): solvent molecules with z_COM >= z_absorb_nm are eligible for removal.
    pub z_absorb_nm: f64,
    /// Template names allowed to evaporate (e.g. ["CF"]).
    pub evaporable_templates: HashSet<String>,
    /// Maximum molecules removed in a single step (None = natural evaporation).
    pub max_removals_per_step: Option<usize>,
    /// Maximum allowed net charge residual (e) on a removed molecule before aborting transaction.
    pub max_mol_charge_residual_e: f64,
}

#[derive(Debug, Clone)]
pub struct RemovedMoleculeRecord {
    pub mol_id: u64,
    pub template_name: String,
    pub segment_index: usize,
    pub atom_count: usize,
    pub z_com_nm: f64,
    pub mass_amu: f64,
    pub charge_e: f64,
    pub kinetic_energy_kj: f64,
    pub momentum: Vec3,
}

#[derive(Debug, Clone)]
pub struct EvaporationEvent {
    pub step: u64,
    pub time_ps: f64,
    pub from_version: u64,
    pub to_version: u64,
    pub removed: Vec<RemovedMoleculeRecord>,
    pub total_removed_mass_amu: f64,
    pub total_removed_charge_e: f64,
    pub total_removed_ke_kj: f64,
    pub total_removed_momentum: Vec3,
    pub delta_dof: usize,
}

#[derive(Debug, Clone)]
pub struct DynamicSystemState {
    pub topology_version: u64,
    pub active_molecules: Vec<MoleculeInstance>,
    /// Active compact atom index -> permanent stable atom ID.
    pub compact_to_stable: Vec<u64>,
    pub positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub masses: Vec<f64>,
    pub charges: Vec<f64>,
    /// Live molecule count per `[ molecules ]` segment.
    pub segment_counts: Vec<usize>,
    pub history: Vec<EvaporationEvent>,
}

impl DynamicSystemState {
    pub fn new(
        molecules: Vec<MoleculeInstance>,
        positions: Vec<Vec3>,
        velocities: Vec<Vec3>,
        masses: Vec<f64>,
        charges: Vec<f64>,
        num_segments: usize,
    ) -> Result<Self, String> {
        let n = positions.len();
        if velocities.len() != n || masses.len() != n || charges.len() != n {
            return Err("DynamicSystemState: atom array length mismatch".into());
        }
        let mut segment_counts = vec![0usize; num_segments];
        let mut compact_to_stable = Vec::with_capacity(n);
        for m in &molecules {
            if m.segment_index >= num_segments {
                return Err(format!("invalid segment_index {}", m.segment_index));
            }
            segment_counts[m.segment_index] += 1;
            compact_to_stable.extend_from_slice(&m.stable_atom_ids);
        }
        if compact_to_stable.len() != n {
            return Err("molecule atom IDs do not match total atom count".into());
        }
        Ok(Self {
            topology_version: 0,
            active_molecules: molecules,
            compact_to_stable,
            positions,
            velocities,
            masses,
            charges,
            segment_counts,
            history: Vec::new(),
        })
    }

    /// Execute a transactional evaporation check at a full step boundary.
    /// On any invariant violation (e.g. non-neutral molecule or empty remaining system),
    /// returns Err and leaves `self` completely unmodified (atomic rollback).
    pub fn try_evaporate_step(
        &mut self,
        step: u64,
        time_ps: f64,
        cfg: &EvaporationConfig,
    ) -> Result<Option<EvaporationEvent>, String> {
        if !cfg.z_absorb_nm.is_finite() {
            return Err("invalid z_absorb_nm".into());
        }
        if !cfg.max_mol_charge_residual_e.is_finite() || cfg.max_mol_charge_residual_e < 0.0 {
            return Err("invalid max_mol_charge_residual_e".into());
        }
        if cfg.max_removals_per_step == Some(0) {
            return Ok(None);
        }
        // Build atom ranges per active molecule
        let mut cursor = 0usize;
        let mut ranges = Vec::with_capacity(self.active_molecules.len());
        for m in &self.active_molecules {
            let len = m.stable_atom_ids.len();
            ranges.push((cursor, cursor + len));
            cursor += len;
        }

        // Identify candidate molecules in absorption zone
        let mut to_remove_idx = Vec::new();
        let mut removed_records = Vec::new();
        for (m_idx, (m, &(start, end))) in self.active_molecules.iter().zip(&ranges).enumerate() {
            if !cfg.evaporable_templates.contains(&m.template_name) {
                continue;
            }
            let mut mass_sum = 0.0;
            let mut z_mass_sum = 0.0;
            let mut q_sum = 0.0;
            let mut ke_sum = 0.0;
            let mut p_sum = [0.0; 3];
            for a in start..end {
                let ma = self.masses[a];
                let r = self.positions[a];
                let v = self.velocities[a];
                mass_sum += ma;
                z_mass_sum += ma * r[2];
                q_sum += self.charges[a];
                ke_sum += 0.5 * ma * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                for k in 0..3 {
                    p_sum[k] += ma * v[k];
                }
            }
            if mass_sum <= 0.0 || !z_mass_sum.is_finite() {
                return Err(format!("invalid mass/position in molecule {}", m.mol_id));
            }
            let z_com = z_mass_sum / mass_sum;
            if z_com >= cfg.z_absorb_nm {
                if q_sum.abs() > cfg.max_mol_charge_residual_e {
                    // Abort transaction: preserve previous state untouched!
                    return Err(format!(
                        "evaporation aborted: molecule {} ({}) has net charge {q_sum:.3e} e > {:.3e} e",
                        m.mol_id, m.template_name, cfg.max_mol_charge_residual_e
                    ));
                }
                to_remove_idx.push(m_idx);
                removed_records.push(RemovedMoleculeRecord {
                    mol_id: m.mol_id,
                    template_name: m.template_name.clone(),
                    segment_index: m.segment_index,
                    atom_count: end - start,
                    z_com_nm: z_com,
                    mass_amu: mass_sum,
                    charge_e: q_sum,
                    kinetic_energy_kj: ke_sum,
                    momentum: p_sum,
                });
                if let Some(limit) = cfg.max_removals_per_step
                    && to_remove_idx.len() >= limit
                {
                    break;
                }
            }
        }

        if to_remove_idx.is_empty() {
            return Ok(None);
        }
        if to_remove_idx.len() == self.active_molecules.len() {
            return Err("evaporation aborted: cannot remove all molecules from system".into());
        }

        // Construct candidate next state (copy-on-write)
        let remove_set: HashSet<usize> = to_remove_idx.into_iter().collect();
        let mut next_mols = Vec::with_capacity(self.active_molecules.len() - remove_set.len());
        let mut next_stable = Vec::new();
        let mut next_pos = Vec::new();
        let mut next_vel = Vec::new();
        let mut next_mass = Vec::new();
        let mut next_q = Vec::new();
        let mut next_seg_counts = self.segment_counts.clone();

        for (m_idx, (m, &(start, end))) in self.active_molecules.iter().zip(&ranges).enumerate() {
            if remove_set.contains(&m_idx) {
                next_seg_counts[m.segment_index] -= 1;
                continue;
            }
            next_mols.push(m.clone());
            next_stable.extend_from_slice(&self.compact_to_stable[start..end]);
            next_pos.extend_from_slice(&self.positions[start..end]);
            next_vel.extend_from_slice(&self.velocities[start..end]);
            next_mass.extend_from_slice(&self.masses[start..end]);
            next_q.extend_from_slice(&self.charges[start..end]);
        }

        let total_mass: f64 = removed_records.iter().map(|r| r.mass_amu).sum();
        let total_q: f64 = removed_records.iter().map(|r| r.charge_e).sum();
        let total_ke: f64 = removed_records.iter().map(|r| r.kinetic_energy_kj).sum();
        let mut total_p = [0.0; 3];
        let mut total_atoms_removed = 0usize;
        for r in &removed_records {
            total_atoms_removed += r.atom_count;
            for (tp, &rm) in total_p.iter_mut().zip(&r.momentum) {
                *tp += rm;
            }
        }

        let event = EvaporationEvent {
            step,
            time_ps,
            from_version: self.topology_version,
            to_version: self.topology_version + 1,
            removed: removed_records,
            total_removed_mass_amu: total_mass,
            total_removed_charge_e: total_q,
            total_removed_ke_kj: total_ke,
            total_removed_momentum: total_p,
            delta_dof: 3 * total_atoms_removed,
        };

        // Atomic commit
        self.topology_version += 1;
        self.active_molecules = next_mols;
        self.compact_to_stable = next_stable;
        self.positions = next_pos;
        self.velocities = next_vel;
        self.masses = next_mass;
        self.charges = next_q;
        self.segment_counts = next_seg_counts;
        self.history.push(event.clone());

        Ok(Some(event))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaporation_tracks_dual_cf_segments_and_rolls_back_on_charged_molecule() {
        // Mimic OPV 5-segment layout: [0: PM6-5, 1: CF_block1, 2: L8B, 3: DIO, 4: CF_block2]
        let mols = vec![
            MoleculeInstance { mol_id: 1, template_name: "PM6-5".into(), segment_index: 0, stable_atom_ids: vec![100, 101] },
            MoleculeInstance { mol_id: 2, template_name: "CF".into(), segment_index: 1, stable_atom_ids: vec![200, 201] },
            MoleculeInstance { mol_id: 3, template_name: "CF".into(), segment_index: 4, stable_atom_ids: vec![300, 301] },
        ];
        let pos = vec![
            [1.0, 1.0, 2.0], [1.1, 1.0, 2.0], // PM6-5 in film
            [1.0, 1.0, 9.5], [1.1, 1.0, 9.7], // CF block 1 in absorption zone
            [2.0, 2.0, 9.2], [2.1, 2.0, 9.4], // CF block 2 in absorption zone
        ];
        let vel = vec![[0.1, 0.0, 0.2]; 6];
        let masses = vec![12.0; 6];
        let charges = vec![0.1, -0.1, 0.2, -0.2, 0.2, -0.2];

        let mut state = DynamicSystemState::new(mols, pos, vel, masses, charges, 5).unwrap();
        let cfg = EvaporationConfig {
            z_absorb_nm: 9.0,
            evaporable_templates: ["CF".to_string()].into_iter().collect(),
            max_removals_per_step: None,
            max_mol_charge_residual_e: 1e-6,
        };
        let ev = state.try_evaporate_step(100, 0.2, &cfg).unwrap().unwrap();
        assert_eq!(ev.from_version, 0);
        assert_eq!(ev.to_version, 1);
        assert_eq!(ev.removed.len(), 2);
        assert_eq!(ev.removed[0].segment_index, 1);
        assert_eq!(ev.removed[1].segment_index, 4);
        assert_eq!(state.segment_counts, vec![1, 0, 0, 0, 0]);
        assert_eq!(state.compact_to_stable, vec![100, 101]);
        assert_eq!(ev.delta_dof, 12);

        // Rollback test: non-neutral solvent molecule must abort without mutating state
        let bad_mols = vec![
            MoleculeInstance { mol_id: 1, template_name: "PM6-5".into(), segment_index: 0, stable_atom_ids: vec![1] },
            MoleculeInstance { mol_id: 2, template_name: "CF".into(), segment_index: 1, stable_atom_ids: vec![2] },
        ];
        let mut bad_state = DynamicSystemState::new(
            bad_mols,
            vec![[1.0, 1.0, 2.0], [1.0, 1.0, 9.5]],
            vec![[0.0; 3]; 2],
            vec![12.0, 12.0],
            vec![0.0, 0.5], // non-neutral!
            2,
        )
        .unwrap();
        assert!(bad_state.try_evaporate_step(1, 0.002, &cfg).is_err());
        assert_eq!(bad_state.topology_version, 0);
        assert_eq!(bad_state.active_molecules.len(), 2);
    }
}
