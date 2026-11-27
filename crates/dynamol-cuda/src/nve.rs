//! Fixed-cell Velocity Verlet with device-owned state and a buffered cluster list.
use crate::{
    TiledError,
    buffered::BufferedPairs,
    check_runtime,
    clusters::{Clusters, Neighbor},
    tiled_parameters,
};
use dynamol_core::{Cell, Lj, Vec3, validate};
use std::{ffi::c_void, ptr::NonNull};

/// One visit returns the thermodynamic samples for up to this many full steps.
pub const BATCH_STEPS: usize = 20;
const IMAGE_LIMIT: i64 = 1 << 52;

#[repr(C)]
#[derive(Default)]
struct Control {
    error: TiledError,
    rebuild: u32,
    completed: u32,
}

unsafe extern "C" {
    fn dynamol_nve_create(
        positions: *const f64,
        velocities: *const f64,
        mass: *const f64,
        params: *const f64,
        atoms: u32,
        mixed: u32,
        limit2: f64,
        output: *mut *mut c_void,
    ) -> i32;
    fn dynamol_nve_destroy(state: *mut c_void);
    fn dynamol_nve_rebase(state: *mut c_void, coordinates: *mut f64, control: *mut Control) -> i32;
    fn dynamol_nve_install(
        state: *mut c_void,
        ids: *const i32,
        ranges: *const [u32; 2],
        clusters: u32,
        neighbors: *const Neighbor,
        masks: *const u32,
        entries: u32,
        shifts: *const f64,
    ) -> i32;
    fn dynamol_nve_finish(
        state: *mut c_void,
        dt: f64,
        output: *mut f64,
        control: *mut Control,
    ) -> i32;
    fn dynamol_nve_batch(
        state: *mut c_void,
        dt: f64,
        count: u32,
        output: *mut f64,
        control: *mut Control,
    ) -> i32;
    fn dynamol_nve_snapshot(
        state: *mut c_void,
        positions: *mut f64,
        velocities: *mut f64,
        images: *mut i64,
    ) -> i32;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Precision {
    F64,
    Mixed,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub potential: f64,
    pub kinetic: f64,
    pub momentum: Vec3,
}

impl From<[f64; 5]> for Sample {
    fn from([potential, kinetic, px, py, pz]: [f64; 5]) -> Self {
        Self {
            potential,
            kinetic,
            momentum: [px, py, pz],
        }
    }
}

#[derive(Debug)]
pub struct Snapshot {
    pub positions: Vec<Vec3>,
    pub velocities: Vec<Vec3>,
    pub images: Vec<[i64; 3]>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Residency {
    pub coordinate_readbacks: usize,
    pub frame_readbacks: usize,
    pub batches: usize,
}

pub struct Nve {
    device: NonNull<c_void>,
    cell: Cell,
    list_radius: f64,
    scratch: Vec<Vec3>,
    step: usize,
    valid: bool,
    current: Sample,
    residency: Residency,
}

impl Nve {
    pub fn new(
        cell: Cell,
        lj: Lj,
        positions: &[Vec3],
        mass: &[f64],
        velocities: &[Vec3],
        precision: Precision,
    ) -> Result<Self, String> {
        let cell = validate(cell, positions, lj)?;
        if positions.len() != mass.len()
            || positions.len() != velocities.len()
            || !mass.iter().all(|&m| m.is_finite() && m > 0.0)
            || !velocities.iter().flatten().all(|v| v.is_finite())
        {
            return Err(
                "expected one positive finite mass and one finite velocity per atom".into(),
            );
        }
        let atoms =
            i32::try_from(positions.len()).map_err(|_| "CUDA atom count exceeds i32")? as u32;
        let mixed = precision == Precision::Mixed;
        let params = tiled_parameters(cell, lj, mixed)?;
        let half_box = 0.5 * cell.diagonal.into_iter().fold(f64::INFINITY, f64::min);
        let proposed = lj.cutoff + (0.25 * lj.cutoff).min(0.5 * (half_box - lj.cutoff));
        let list_radius = if proposed < half_box {
            proposed
        } else {
            lj.cutoff
        };
        let limit = (0.5 - 8.0 * f64::EPSILON) * (list_radius - lj.cutoff);
        let mut handle = std::ptr::null_mut();
        // Each native call completes its transfers before the borrowed buffers are released.
        check_runtime(unsafe {
            dynamol_nve_create(
                positions.as_ptr().cast(),
                velocities.as_ptr().cast(),
                mass.as_ptr(),
                params.as_ptr(),
                atoms,
                u32::from(mixed),
                limit * limit,
                &mut handle,
            )
        })?;
        let mut state = Self {
            device: NonNull::new(handle).ok_or("missing CUDA NVE device state")?,
            cell,
            list_radius,
            scratch: vec![[0.0; 3]; positions.len()],
            step: 0,
            valid: false,
            current: Sample::default(),
            residency: Residency::default(),
        };
        state.rebuild()?;
        state.current = state.finish(0.0)?;
        state.valid = true;
        Ok(state)
    }

    fn rebuild(&mut self) -> Result<(), String> {
        let mut control = Control::default();
        check_runtime(unsafe {
            dynamol_nve_rebase(
                self.device.as_ptr(),
                self.scratch.as_mut_ptr().cast(),
                &mut control,
            )
        })?;
        control.error.check()?;
        let layout = Clusters::from_wrapped(self.cell, &self.scratch, self.list_radius)?;
        let buffered = BufferedPairs::build(&layout, self.cell, self.list_radius)?;
        check_runtime(unsafe {
            dynamol_nve_install(
                self.device.as_ptr(),
                layout.ids.as_ptr(),
                buffered.ranges.as_ptr(),
                buffered.ranges.len() as u32,
                buffered.neighbors.as_ptr(),
                buffered.masks.as_ptr(),
                buffered.neighbors.len() as u32,
                layout.shifts.as_ptr().cast(),
            )
        })?;
        self.residency.coordinate_readbacks += 1;
        Ok(())
    }

    fn finish(&self, dt: f64) -> Result<Sample, String> {
        let mut raw = [0.0; 5];
        let mut control = Control::default();
        check_runtime(unsafe {
            dynamol_nve_finish(self.device.as_ptr(), dt, raw.as_mut_ptr(), &mut control)
        })?;
        control.error.check()?;
        if control.completed != 1 || control.rebuild != 0 {
            return Err("CUDA NVE did not finish the pending step".into());
        }
        Ok(raw.into())
    }

    /// On failure the device state is invalid and cannot be sampled or resumed.
    pub fn advance(&mut self, dt: f64, steps: usize) -> Result<Vec<Sample>, String> {
        if !self.valid {
            return Err("failed CUDA NVE state".into());
        }
        if !dt.is_finite()
            || dt <= 0.0
            || !(1..=BATCH_STEPS).contains(&steps)
            || self.step.checked_add(steps).is_none()
        {
            return Err(format!(
                "expected a positive timestep and 1 to {BATCH_STEPS} steps"
            ));
        }
        self.valid = false;
        let target = self.step + steps;
        let mut samples = Vec::with_capacity(steps);
        while self.step < target {
            let count = target - self.step;
            let mut raw = [[0.0; 5]; BATCH_STEPS];
            let mut control = Control::default();
            check_runtime(unsafe {
                dynamol_nve_batch(
                    self.device.as_ptr(),
                    dt,
                    count as u32,
                    raw.as_mut_ptr().cast(),
                    &mut control,
                )
            })
            .map_err(|err| format!("after step {}: {err}", self.step))?;
            let done = control.completed as usize;
            if done > count || (done == count && control.rebuild != 0) {
                return Err("invalid CUDA NVE progress counter".into());
            }
            self.step += done;
            control
                .error
                .check()
                .map_err(|err| format!("step {}: {err}", self.step + 1))?;
            self.residency.batches += 1;
            samples.extend(raw[..done].iter().copied().map(Sample::from));
            if control.rebuild != 0 {
                let pending = self.step + 1;
                self.rebuild()
                    .map_err(|err| format!("step {pending} rebuild: {err}"))?;
                samples.push(
                    self.finish(dt)
                        .map_err(|err| format!("step {pending}: {err}"))?,
                );
                self.step = pending;
            } else if done != count {
                return Err("CUDA NVE batch stopped without a rebuild or error".into());
            }
        }
        self.current = *samples.last().ok_or("missing CUDA NVE sample")?;
        self.valid = true;
        Ok(samples)
    }

    pub fn sample(&self) -> Result<Sample, String> {
        if !self.valid {
            return Err("failed CUDA NVE state".into());
        }
        Ok(self.current)
    }

    pub fn snapshot(&mut self) -> Result<Snapshot, String> {
        if !self.valid {
            return Err("failed CUDA NVE state".into());
        }
        let count = self.scratch.len();
        let mut positions = vec![[0.0; 3]; count];
        let mut velocities = vec![[0.0; 3]; count];
        let mut images = vec![[0_i64; 3]; count];
        check_runtime(unsafe {
            dynamol_nve_snapshot(
                self.device.as_ptr(),
                positions.as_mut_ptr().cast(),
                velocities.as_mut_ptr().cast(),
                images.as_mut_ptr().cast(),
            )
        })?;
        for (id, (position, image)) in positions.iter_mut().zip(&mut images).enumerate() {
            let fraction = self.cell.fractional(*position);
            if !fraction.iter().all(|f| f.abs() < IMAGE_LIMIT as f64) {
                return Err(format!("ERR_IMAGE_RANGE atom={id}"));
            }
            let local = fraction.map(f64::floor);
            for k in 0..3 {
                image[k] += local[k] as i64;
                if image[k].abs() >= IMAGE_LIMIT {
                    return Err(format!("ERR_IMAGE_RANGE atom={id}"));
                }
            }
            *position = self
                .cell
                .cartesian(std::array::from_fn(|k| fraction[k] - local[k]));
        }
        self.residency.frame_readbacks += 1;
        Ok(Snapshot {
            positions,
            velocities,
            images,
        })
    }

    pub fn residency(&self) -> Residency {
        self.residency
    }
    pub fn list_radius(&self) -> f64 {
        self.list_radius
    }

    pub fn cell(&self) -> Cell {
        self.cell
    }
}

impl Drop for Nve {
    fn drop(&mut self) {
        unsafe { dynamol_nve_destroy(self.device.as_ptr()) };
    }
}
