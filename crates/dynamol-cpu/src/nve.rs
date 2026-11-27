//! Velocity Verlet with a fixed periodic box and a displacement-checked Verlet list.
use super::{Grid, Potential, image};
use dynamol_core::{Cell, Lj, Vec3, validate};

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
        let limit = (0.5 * self.skin).powi(2);
        if self.anchors.len() == positions.len()
            && positions
                .iter()
                .zip(&self.anchors)
                .all(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>() < limit)
        {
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
    mass: Vec<f64>,
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    forces: Vec<Vec3>,
    potential: Potential,
    energy: f64,
    list: List,
    // On failure the partially advanced state cannot be resumed or sampled.
    valid: bool,
}

pub struct Sample {
    pub potential: f64,
    pub kinetic: f64,
    pub momentum: Vec3,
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
        if mass.len() != positions.len()
            || velocities.len() != positions.len()
            || !mass.iter().all(|m| m.is_finite() && *m > 0.)
            || !velocities.iter().flatten().all(|v| v.is_finite())
        {
            return Err(
                "expected one positive finite mass and one finite velocity per atom".into(),
            );
        }
        let min_axis = cell.diagonal.into_iter().fold(f64::INFINITY, f64::min);
        let skin = (0.25 * lj.cutoff).min((0.5 * min_axis - lj.cutoff) * 0.5);
        let proposed = lj.cutoff + skin;
        // If the box leaves no representable skin, rebuild each step.
        let radius = if proposed < 0.5 * min_axis {
            proposed
        } else {
            lj.cutoff
        };
        let skin = radius - lj.cutoff;
        let mut s = Self {
            cell,
            forces: vec![[0.; 3]; positions.len()],
            positions,
            velocities,
            mass,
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
        self.list.update(self.cell, &self.positions);
        self.forces.fill([0.; 3]);
        let mut total: f64 = 0.;
        let mut correction = 0.;
        let rc2 = self.potential.lj.cutoff.powi(2);
        for &Pair { i, j, translation } in &self.list.pairs {
            let d: Vec3 = std::array::from_fn(|k| {
                (self.positions[i][k] - self.positions[j][k]) - translation[k]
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
        for i in 0..self.positions.len() {
            let half = 0.5 * dt / self.mass[i];
            for k in 0..3 {
                self.velocities[i][k] += half * self.forces[i][k];
                self.positions[i][k] += dt * self.velocities[i][k];
            }
        }
        validate(self.cell, &self.positions, self.potential.lj)?;
        self.refresh()?;
        for (i, v) in self.velocities.iter_mut().enumerate() {
            let half = 0.5 * dt / self.mass[i];
            for (x, f) in v.iter_mut().zip(self.forces[i]) {
                *x += half * f;
                if !x.is_finite() {
                    return Err("nonfinite velocity".into());
                }
            }
        }
        self.valid = true;
        Ok(())
    }

    pub fn sample(&self) -> Result<Sample, String> {
        if !self.valid {
            return Err("failed integration state".into());
        }
        let mut kinetic = 0.;
        let mut momentum = [0.; 3];
        for (&m, v) in self.mass.iter().zip(&self.velocities) {
            kinetic += 0.5 * m * v.iter().map(|x| x * x).sum::<f64>();
            for (p, x) in momentum.iter_mut().zip(v) {
                *p += m * x
            }
        }
        if !kinetic.is_finite()
            || !(kinetic + self.energy).is_finite()
            || !momentum.iter().all(|p| p.is_finite())
        {
            return Err("nonfinite observables".into());
        }
        Ok(Sample {
            potential: self.energy,
            kinetic,
            momentum,
        })
    }

    /// Unwrapped Cartesian positions retain continuous particle motion across box faces.
    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }
    pub fn velocities(&self) -> &[Vec3] {
        &self.velocities
    }
    pub fn forces(&self) -> &[Vec3] {
        &self.forces
    }
    pub fn cell(&self) -> Cell {
        self.cell
    }
}
