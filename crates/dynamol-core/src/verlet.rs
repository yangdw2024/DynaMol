//! Full-step velocities and continuous Cartesian positions in a fixed box.
use crate::Vec3;

pub struct Motion {
    positions: Vec<Vec3>,
    velocities: Vec<Vec3>,
    masses: Vec<f64>,
}

pub struct Sample {
    pub potential: f64,
    pub kinetic: f64,
    pub momentum: Vec3,
}

impl Motion {
    pub fn new(
        positions: Vec<Vec3>,
        masses: Vec<f64>,
        velocities: Vec<Vec3>,
    ) -> Result<Self, String> {
        if positions.is_empty()
            || masses.len() != positions.len()
            || velocities.len() != positions.len()
            || !masses.iter().all(|m| m.is_finite() && *m > 0.)
            || !positions
                .iter()
                .chain(&velocities)
                .flatten()
                .all(|x| x.is_finite())
        {
            return Err(
                "expected one finite position, positive finite mass and finite velocity per atom"
                    .into(),
            );
        }
        Ok(Self {
            positions,
            masses,
            velocities,
        })
    }

    pub fn positions(&self) -> &[Vec3] {
        &self.positions
    }
    pub fn velocities(&self) -> &[Vec3] {
        &self.velocities
    }

    /// First half kick and full drift. The caller evaluates new forces at the resulting positions.
    pub fn drift(&mut self, dt: f64, forces: &[Vec3]) -> Result<(), String> {
        self.half_kick(dt, forces)?;
        for (r, v) in self.positions.iter_mut().zip(&self.velocities) {
            for (x, speed) in r.iter_mut().zip(v) {
                *x += dt * speed;
                if !x.is_finite() {
                    return Err("nonfinite position".into());
                }
            }
        }
        Ok(())
    }

    /// The caller discards a state after a failed update.
    pub fn half_kick(&mut self, dt: f64, forces: &[Vec3]) -> Result<(), String> {
        if forces.len() != self.masses.len() || !dt.is_finite() || dt <= 0. {
            return Err("invalid force count or timestep".into());
        }
        for ((v, m), force) in self.velocities.iter_mut().zip(&self.masses).zip(forces) {
            let half = 0.5 * dt / m;
            for (speed, f) in v.iter_mut().zip(force) {
                *speed += half * f;
                if !speed.is_finite() {
                    return Err("nonfinite velocity".into());
                }
            }
        }
        Ok(())
    }

    pub fn sample(&self, potential: f64) -> Result<Sample, String> {
        let mut kinetic = 0.;
        let mut momentum = [0.; 3];
        for (&m, v) in self.masses.iter().zip(&self.velocities) {
            kinetic += 0.5 * m * v.iter().map(|x| x * x).sum::<f64>();
            for (p, x) in momentum.iter_mut().zip(v) {
                *p += m * x;
            }
        }
        if !(kinetic + potential).is_finite() || !momentum.iter().all(|p| p.is_finite()) {
            return Err("nonfinite observables".into());
        }
        Ok(Sample {
            potential,
            kinetic,
            momentum,
        })
    }
}
