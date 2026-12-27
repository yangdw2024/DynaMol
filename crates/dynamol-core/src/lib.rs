//! Canonical Cartesian coordinates (nm), energies (kJ/mol), and pair virials.
pub type Vec3 = [f64; 3];
pub mod cmap;
pub mod dd;
pub mod evaporation;
pub mod external_force;
pub mod molecule;
pub mod nonbonded;
pub mod verlet;

#[derive(Clone, Copy, Debug)]
pub struct Cell {
    /// Axial lengths ax, by, cz and upper triangle bx, cx, cy.
    pub diagonal: Vec3,
    pub tilt: Vec3,
}

impl Cell {
    pub fn cartesian(self, [x, y, z]: Vec3) -> Vec3 {
        let [a, b, c] = self.diagonal;
        let [bx, cx, cy] = self.tilt;
        [a * x + bx * y + cx * z, b * y + cy * z, c * z]
    }

    pub fn fractional(self, r: Vec3) -> Vec3 {
        let [a, b, c] = self.diagonal;
        let [bx, cx, cy] = self.tilt;
        let z = r[2] / c;
        let y = (r[1] - cy * z) / b;
        [(r[0] - bx * y - cx * z) / a, y, z]
    }

    /// Reduce the upper triangle using integer column operations.
    pub fn reduced(mut self) -> Result<Self, String> {
        if !self.diagonal.iter().all(|&x| x.is_finite() && x > 0.0)
            || !self.tilt.iter().all(|x| x.is_finite())
        {
            return Err("invalid box vectors".into());
        }
        let [a, b, _] = self.diagonal;
        let [mut bx, mut cx, mut cy] = self.tilt;
        if bx.abs() > a / 2.0 {
            bx -= a * (bx / a).round();
        }
        if cy.abs() > b / 2.0 {
            let n = (cy / b).round();
            cy -= n * b;
            cx -= n * bx;
        }
        if cx.abs() > a / 2.0 {
            cx -= a * (cx / a).round();
        }
        self.tilt = [bx, cx, cy];
        if !(bx.abs() <= a / 2.0 && cx.abs() <= a / 2.0 && cy.abs() <= b / 2.0) {
            return Err("unrepresentable reduced box".into());
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Modifier {
    Plain,
    PotentialShift,
    ForceSwitch { start: f64 },
}

#[derive(Clone, Copy, Debug)]
pub struct Lj {
    pub sigma: f64,
    pub epsilon: f64,
    pub cutoff: f64,
    pub modifier: Modifier,
}

pub fn validate(cell: Cell, positions: &[Vec3], lj: Lj) -> Result<Cell, String> {
    let cell = cell.reduced()?;
    if !(lj.sigma.is_finite()
        && lj.sigma > 0.0
        && lj.epsilon.is_finite()
        && lj.epsilon >= 0.0
        && lj.cutoff.is_finite()
        && lj.cutoff > 0.0
        && cell.diagonal.iter().all(|&x| lj.cutoff < x / 2.0))
    {
        return Err("invalid LJ parameters or cutoff outside box limit".into());
    }
    if let Modifier::ForceSwitch { start } = lj.modifier
        && !(start > 0.0 && start < lj.cutoff)
    {
        return Err("invalid force-switch start".into());
    }
    for (i, r) in positions.iter().enumerate() {
        // Whole lattice indices must be resolvable by f64.
        if !cell
            .fractional(*r)
            .iter()
            .all(|x| x.abs() < (1_u64 << 52) as f64)
        {
            return Err(format!("unrepresentable coordinates at atom {i}"));
        }
    }
    if positions.is_empty() {
        return Err("empty system".into());
    }
    Ok(cell)
}

#[derive(Debug)]
pub struct SinglePoint {
    pub energy: f64,
    pub forces: Vec<Vec3>,
    pub virial: [Vec3; 3],
}

impl SinglePoint {
    pub fn zeros(n: usize) -> Self {
        Self {
            energy: 0.0,
            forces: vec![[0.0; 3]; n],
            virial: [[0.0; 3]; 3],
        }
    }
    pub fn checked(self) -> Result<Self, String> {
        if self.energy.is_finite()
            && self
                .forces
                .iter()
                .chain(self.virial.iter())
                .flatten()
                .all(|x| x.is_finite())
        {
            Ok(self)
        } else {
            Err("non-finite LJ energy, force, or virial".into())
        }
    }
}
