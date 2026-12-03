//! Velocity Verlet with a fixed periodic box and a displacement-checked Verlet list.
use super::{Grid, Potential, image};
use dynamol_core::verlet::Motion;
pub use dynamol_core::verlet::Sample;
use dynamol_core::{Cell, Lj, Vec3, validate};

/// Select a representable buffer inside the unique short-image range.
pub(super) fn buffered_radius(cell: Cell, cutoff: f64) -> f64 {
    let min_axis = cell.diagonal.into_iter().fold(f64::INFINITY, f64::min);
    let skin = (0.25 * cutoff).min((0.5 * min_axis - cutoff) * 0.5);
    let proposed = cutoff + skin;
    // If the box leaves no representable skin, rebuild each step.
    if proposed < 0.5 * min_axis {
        proposed
    } else {
        cutoff
    }
}

pub(super) fn anchors_cover(anchors: &[Vec3], positions: &[Vec3], skin: f64) -> bool {
    let limit = (0.5 * skin).powi(2);
    anchors.len() == positions.len()
        && positions
            .iter()
            .zip(anchors)
            .all(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>() < limit)
}

struct Pair {
    i: usize,
    j: usize,
    translation: Vec3,
}

struct List {
    pairs: Vec<Pair>,
    anchors: Vec<Vec3>,
    radius: f64,
    skin: f64,
}

impl List {
    fn update(&mut self, cell: Cell, positions: &[Vec3]) {
        if anchors_cover(&self.anchors, positions, self.skin) {
            return;
        }
        self.pairs.clear();
        let grid = Grid::new(cell, positions, self.radius);
        let mut candidates = Vec::new();
        for (i, p) in positions.iter().enumerate() {
            grid.neighbors(i, &mut candidates);
            for &j in &candidates {
                let raw: Vec3 = std::array::from_fn(|k| p[k] - positions[j][k]);
                let d = image(cell, raw);
                if d.iter().map(|x| x * x).sum::<f64>() < self.radius.powi(2) {
                    let offset = std::array::from_fn(|k| raw[k] - d[k]);
                    let translation = cell.cartesian(cell.fractional(offset).map(f64::round));
                    self.pairs.push(Pair { i, j, translation });
                }
            }
        }
        self.anchors.clear();
        self.anchors.extend_from_slice(positions);
    }
}

pub struct Nve {
    cell: Cell,
    motion: Motion,
    forces: Vec<Vec3>,
    potential: Potential,
    energy: f64,
    list: List,
    // On failure the partially advanced state cannot be resumed or sampled.
    valid: bool,
}

impl Nve {
    pub fn new(
        cell: Cell,
        lj: Lj,
        positions: Vec<Vec3>,
        mass: Vec<f64>,
        velocities: Vec<Vec3>,
    ) -> Result<Self, String> {
        let cell = validate(cell, &positions, lj)?;
        let radius = buffered_radius(cell, lj.cutoff);
        let skin = radius - lj.cutoff;
        let mut s = Self {
            cell,
            forces: vec![[0.; 3]; positions.len()],
            motion: Motion::new(positions, mass, velocities)?,
            potential: Potential::new(lj),
            energy: 0.,
            list: List {
                pairs: Vec::new(),
                anchors: Vec::new(),
                radius,
                skin,
            },
            valid: true,
        };
        s.refresh()?;
        s.sample()?;
        Ok(s)
    }

    fn refresh(&mut self) -> Result<(), String> {
        self.list.update(self.cell, self.motion.positions());
        self.forces.fill([0.; 3]);
        let mut total: f64 = 0.;
        let mut correction = 0.;
        let rc2 = self.potential.lj.cutoff.powi(2);
        for &Pair { i, j, translation } in &self.list.pairs {
            let d: Vec3 = std::array::from_fn(|k| {
                (self.motion.positions()[i][k] - self.motion.positions()[j][k]) - translation[k]
            });
            let r2 = d.iter().map(|x| x * x).sum();
            if r2 >= rc2 {
                continue;
            }
            if r2 == 0. {
                return Err(format!("overlapping atoms {i} and {j}"));
            }
            let (u, factor) = self.potential.value(r2);
            let next = total + u;
            correction += if total.abs() >= u.abs() {
                (total - next) + u
            } else {
                (u - next) + total
            };
            total = next;
            for (k, x) in d.iter().enumerate() {
                let f = factor * x;
                self.forces[i][k] += f;
                self.forces[j][k] -= f;
            }
        }
        self.energy = total + correction;
        if !self.energy.is_finite() || !self.forces.iter().flatten().all(|v| v.is_finite()) {
            return Err("nonfinite pair energy or force".into());
        }
        Ok(())
    }

    pub fn advance(&mut self, dt: f64) -> Result<(), String> {
        if !self.valid || !dt.is_finite() || dt <= 0. {
            return Err("invalid state or timestep".into());
        }
        self.valid = false;
        self.motion.drift(dt, &self.forces)?;
        validate(self.cell, self.motion.positions(), self.potential.lj)?;
        self.refresh()?;
        self.motion.half_kick(dt, &self.forces)?;
        self.valid = true;
        Ok(())
    }

    pub fn sample(&self) -> Result<Sample, String> {
        if !self.valid {
            return Err("failed integration state".into());
        }
        self.motion.sample(self.energy)
    }

    /// Unwrapped Cartesian positions retain continuous particle motion across box faces.
    pub fn positions(&self) -> &[Vec3] {
        self.motion.positions()
    }
    pub fn velocities(&self) -> &[Vec3] {
        self.motion.velocities()
    }
    pub fn forces(&self) -> &[Vec3] {
        &self.forces
    }
    pub fn cell(&self) -> Cell {
        self.cell
    }
}
