//! Fixed-cell Velocity Verlet with device-owned state and a buffered cluster list.
use crate::{
    TiledError,
    buffered::{BufferedPairs, buffered_radius2},
    check_runtime,
    clusters::{Clusters, Neighbor, bin_counts, images},
    tiled_parameters,
};
use dynamol_core::{Cell, Lj, Modifier, Vec3, validate};
use std::{ffi::c_void, num::NonZeroUsize, ptr::NonNull, time::Instant};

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
        mode: u32,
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
        list_radius2: f64,
    ) -> i32;
    fn dynamol_nve_rebuild_device(
        state: *mut c_void,
        shape: *const u32,
        shifts: *const f64,
        list_radius2: f64,
        control: *mut Control,
        capacity: *mut u32,
    ) -> i32;
    fn dynamol_nve_finish(
        state: *mut c_void,
        dt: f64,
        sample: u32,
        output: *mut f64,
        control: *mut Control,
    ) -> i32;
    fn dynamol_nve_batch(
        state: *mut c_void,
        dt: f64,
        count: u32,
        sample_mask: u32,
        rebuild_last: u32,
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

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ClusterShape {
    FourByFour,
    EightByFour,
    #[default]
    EightByEight,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Precision {
    F64,
    Mixed,
    Fast(ClusterShape),
}

impl Precision {
    fn native_mode(self, half_supported: bool) -> u32 {
        match self {
            Self::F64 => 0,
            Self::Mixed => 1,
            Self::Fast(ClusterShape::FourByFour) => 2,
            Self::Fast(ClusterShape::EightByFour) => 3,
            Self::Fast(ClusterShape::EightByEight) if half_supported => 5,
            Self::Fast(ClusterShape::EightByEight) => 4,
        }
    }

    fn widths(self) -> [usize; 2] {
        match self {
            Self::Fast(ClusterShape::EightByFour) => [8, 4],
            Self::Fast(ClusterShape::EightByEight) => [8, 8],
            _ => [4, 4],
        }
    }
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
    pub device_rebuilds: usize,
    pub frame_readbacks: usize,
    pub batches: usize,
    pub scheduled_rebuilds: usize,
    pub rebuild_ns: u128,
    pub peak_neighbor_entries: usize,
}

pub struct Nve {
    device: NonNull<c_void>,
    cell: Cell,
    atoms: usize,
    list_radius: f64,
    scratch: Vec<Vec3>,
    device_grid: Option<[u32; 3]>,
    step: usize,
    valid: bool,
    current: Option<Sample>,
    precision: Precision,
    rebuild_every: Option<NonZeroUsize>,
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
        let mixed = precision != Precision::F64;
        let params = tiled_parameters(cell, lj, mixed)?;
        let half_box = 0.5 * cell.diagonal.into_iter().fold(f64::INFINITY, f64::min);
        let proposed = lj.cutoff + (0.25 * lj.cutoff).min(0.5 * (half_box - lj.cutoff));
        let list_radius = if proposed < half_box {
            proposed
        } else {
            lj.cutoff
        };
        let limit = (0.5 - 8.0 * f64::EPSILON) * (list_radius - lj.cutoff);
        // The half list assumes at most one lattice image of any distinct
        // pair can lie inside the buffered radius.
        let half_supported = cell.tilt == [0.0; 3]
            && buffered_radius2(cell, list_radius) < half_box * half_box
            && matches!(lj.modifier, Modifier::ForceSwitch { .. });
        let mode = precision.native_mode(half_supported);
        let device_grid = if mode == 5 && atoms <= u32::MAX / 27 {
            let shape = bin_counts(cell, list_radius, atoms as i32)?.map(|count| count as u32);
            let cells = shape
                .into_iter()
                .try_fold(1_u32, |cells, count| cells.checked_mul(count));
            // Keep the dense bin table proportional to the number of atoms.
            cells
                .is_some_and(|cells| cells <= atoms.saturating_mul(4))
                .then_some(shape)
        } else {
            None
        };
        let mut handle = std::ptr::null_mut();
        // Each native call completes its transfers before the borrowed buffers are released.
        check_runtime(unsafe {
            dynamol_nve_create(
                positions.as_ptr().cast(),
                velocities.as_ptr().cast(),
                mass.as_ptr(),
                params.as_ptr(),
                atoms,
                if device_grid.is_some() {
                    7
                } else {
                    mode.min(4)
                },
                limit * limit,
                &mut handle,
            )
        })?;
        let mut state = Self {
            device: NonNull::new(handle).ok_or("missing CUDA NVE device state")?,
            cell,
            atoms: positions.len(),
            list_radius,
            scratch: if device_grid.is_some() {
                Vec::new()
            } else {
                vec![[0.0; 3]; positions.len()]
            },
            device_grid,
            step: 0,
            valid: false,
            current: None,
            precision,
            rebuild_every: None,
            residency: Residency::default(),
        };
        state.rebuild()?;
        state.current = Some(state.finish(0.0, true)?);
        state.valid = true;
        Ok(state)
    }

    fn rebuild(&mut self) -> Result<(), String> {
        let start = Instant::now();
        let mut control = Control::default();
        let radius2 = buffered_radius2(self.cell, self.list_radius);
        if let Some(shape) = self.device_grid {
            let shifts = images(self.cell);
            let mut capacity = 0;
            check_runtime(unsafe {
                dynamol_nve_rebuild_device(
                    self.device.as_ptr(),
                    shape.as_ptr(),
                    shifts.as_ptr().cast(),
                    radius2,
                    &mut control,
                    &mut capacity,
                )
            })?;
            control.error.check()?;
            self.residency.device_rebuilds += 1;
            self.residency.rebuild_ns += start.elapsed().as_nanos();
            self.residency.peak_neighbor_entries =
                self.residency.peak_neighbor_entries.max(capacity as usize);
            return Ok(());
        }
        check_runtime(unsafe {
            dynamol_nve_rebase(
                self.device.as_ptr(),
                self.scratch.as_mut_ptr().cast(),
                &mut control,
            )
        })?;
        control.error.check()?;
        let widths = self.precision.widths();
        let fast = matches!(self.precision, Precision::Fast(_));
        let layout =
            Clusters::from_wrapped(self.cell, &self.scratch, self.list_radius, widths, fast)?;
        let buffered = BufferedPairs::build(&layout, self.cell, self.list_radius, widths, !fast)?;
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
                radius2,
            )
        })?;
        self.residency.coordinate_readbacks += 1;
        self.residency.rebuild_ns += start.elapsed().as_nanos();
        self.residency.peak_neighbor_entries = self
            .residency
            .peak_neighbor_entries
            .max(buffered.neighbors.len());
        Ok(())
    }

    pub fn with_rebuild_period(mut self, steps: NonZeroUsize) -> Self {
        self.rebuild_every = Some(steps);
        self
    }

    fn finish(&self, dt: f64, sample: bool) -> Result<Sample, String> {
        let mut raw = [0.0; 5];
        let mut control = Control::default();
        check_runtime(unsafe {
            dynamol_nve_finish(
                self.device.as_ptr(),
                dt,
                u32::from(sample),
                raw.as_mut_ptr(),
                &mut control,
            )
        })?;
        control.error.check()?;
        if control.completed != 1 || control.rebuild != 0 {
            return Err("CUDA NVE did not finish the pending step".into());
        }
        Ok(raw.into())
    }

    /// On failure the device state is invalid and cannot be sampled or resumed.
    pub fn advance(&mut self, dt: f64, steps: usize) -> Result<Vec<Sample>, String> {
        let mask = if steps <= BATCH_STEPS {
            (1 << steps) - 1
        } else {
            0
        };
        Ok(self
            .advance_sampled(dt, steps, mask)?
            .into_iter()
            .map(|(_, sample)| sample)
            .collect())
    }

    /// Bit zero requests thermodynamics for the next full step. The returned
    /// sample indices are absolute steps, including across skin rebuilds.
    pub fn advance_sampled(
        &mut self,
        dt: f64,
        steps: usize,
        sample_mask: u32,
    ) -> Result<Vec<(usize, Sample)>, String> {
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
        let start = self.step;
        let target = start + steps;
        let mut samples = Vec::with_capacity(steps);
        while self.step < target {
            let mut count = target - self.step;
            let scheduled = self.rebuild_every.is_some_and(|period| {
                let period = period.get();
                let until = period - self.step % period;
                count = count.min(until);
                count == until
            });
            let mask = sample_mask >> (self.step - start);
            let mut raw = [[0.0; 5]; BATCH_STEPS];
            let mut control = Control::default();
            check_runtime(unsafe {
                dynamol_nve_batch(
                    self.device.as_ptr(),
                    dt,
                    count as u32,
                    mask,
                    u32::from(scheduled),
                    raw.as_mut_ptr().cast(),
                    &mut control,
                )
            })
            .map_err(|err| format!("after step {}: {err}", self.step))?;
            let done = control.completed as usize;
            if done > count || (done == count && control.rebuild != 0) {
                return Err("invalid CUDA NVE progress counter".into());
            }
            let batch_start = self.step;
            self.step += done;
            control
                .error
                .check()
                .map_err(|err| format!("step {}: {err}", self.step + 1))?;
            self.residency.batches += 1;
            for (index, sample) in raw[..done].iter().enumerate() {
                if mask & (1 << index) != 0 {
                    samples.push((batch_start + index + 1, Sample::from(*sample)));
                }
            }
            if control.rebuild != 0 {
                let pending = self.step + 1;
                self.rebuild()
                    .map_err(|err| format!("step {pending} rebuild: {err}"))?;
                if scheduled && done + 1 == count {
                    self.residency.scheduled_rebuilds += 1;
                }
                let sample = mask & (1 << done) != 0;
                let value = self
                    .finish(dt, sample)
                    .map_err(|err| format!("step {pending}: {err}"))?;
                if sample {
                    samples.push((pending, value));
                }
                self.step = pending;
            } else if done != count {
                return Err("CUDA NVE batch stopped without a rebuild or error".into());
            }
        }
        self.current = samples
            .last()
            .filter(|(step, _)| *step == target)
            .map(|(_, sample)| *sample);
        self.valid = true;
        Ok(samples)
    }

    pub fn sample(&self) -> Result<Sample, String> {
        if !self.valid {
            return Err("failed CUDA NVE state".into());
        }
        self.current
            .ok_or_else(|| "thermodynamics were not sampled for the current CUDA step".into())
    }

    pub fn snapshot(&mut self) -> Result<Snapshot, String> {
        if !self.valid {
            return Err("failed CUDA NVE state".into());
        }
        let count = self.atoms;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::BTreeSet, ptr::null_mut};

    unsafe extern "C" {
        fn dynamol_nve_inspect_list(
            state: *mut c_void,
            sizes: *mut u32,
            ids: *mut i32,
            ranges: *mut [u32; 2],
            neighbors: *mut Neighbor,
            masks: *mut u64,
        ) -> i32;
    }

    #[test]
    fn device_list_covers_buffered_pairs_and_images_once_per_direction() {
        let cell = Cell {
            diagonal: [5.0, 6.0, 7.0],
            tilt: [0.0; 3],
        };
        let lj = Lj {
            sigma: 0.34,
            epsilon: 0.997,
            cutoff: 1.2,
            modifier: Modifier::ForceSwitch { start: 0.96 },
        };
        let mut positions = vec![
            [0.19, 0.5, 0.6],
            [4.78, 0.5, 0.6],
            [0.25, 5.7, 6.8],
            [0.25, 0.01, 0.08],
            [0.5, 2.2, 3.6],
            [1.999_999, 2.2, 3.6],
            [2.000_001, 2.2, 4.15],
            // Near the skin boundary across the x face, with distances
            // rounding to the same f32 value on both sides.
            [0.25, 1.7, 5.9],
            [3.750_000_000_001, 1.7, 5.9],
            [0.25, 3.3, 5.9],
            [3.749_999_999_999, 3.3, 5.9],
            [0.25, 4.9, 5.9],
            [3.75, 4.9, 5.9],
        ];
        for x in 0..4 {
            for y in 0..4 {
                for z in 0..4 {
                    positions.push([
                        0.62 + f64::from(x) * 1.13,
                        0.9 + f64::from(y) * 1.25,
                        0.7 + f64::from(z) * 1.55,
                    ]);
                }
            }
        }
        let n = positions.len();
        let state = Nve::new(
            cell,
            lj,
            &positions,
            &vec![39.948; n],
            &vec![[0.0; 3]; n],
            Precision::Fast(ClusterShape::EightByEight),
        )
        .unwrap();
        assert_eq!(state.residency.device_rebuilds, 1);
        assert_eq!(state.residency.coordinate_readbacks, 0);
        let mut sizes = [0; 2];
        let handle = state.device.as_ptr();
        check_runtime(unsafe {
            dynamol_nve_inspect_list(
                handle,
                sizes.as_mut_ptr(),
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
            )
        })
        .unwrap();
        let mut ids = vec![-1_i32; sizes[0] as usize];
        let mut ranges = vec![[0_u32; 2]; ids.len() / 8];
        let count = sizes[1] as usize;
        let mut neighbors = vec![
            Neighbor {
                cluster: 0,
                image: 0
            };
            count
        ];
        let mut masks = vec![0_u64; count];
        check_runtime(unsafe {
            dynamol_nve_inspect_list(
                handle,
                sizes.as_mut_ptr(),
                ids.as_mut_ptr(),
                ranges.as_mut_ptr(),
                neighbors.as_mut_ptr(),
                masks.as_mut_ptr(),
            )
        })
        .unwrap();

        let mut actual = BTreeSet::new();
        for (cluster, &[first, end]) in ranges.iter().enumerate() {
            assert!(first <= end && end <= sizes[1]);
            for entry in first as usize..end as usize {
                assert_ne!(masks[entry], 0);
                let target = neighbors[entry];
                for bit in 0..64 {
                    if masks[entry] & (1 << bit) != 0 {
                        let i = ids[8 * cluster + bit / 8];
                        let j = ids[8 * target.cluster as usize + bit % 8];
                        assert!(i >= 0 && j >= 0 && i != j);
                        assert!(actual.insert((i as usize, j as usize, target.image)));
                    }
                }
            }
        }
        let mut expected = BTreeSet::new();
        for (i, a) in positions.iter().enumerate() {
            for (j, b) in positions.iter().enumerate() {
                if i == j {
                    continue;
                }
                for x in -1..=1 {
                    for y in -1..=1 {
                        for z in -1..=1 {
                            let image = [x, y, z];
                            let distance2: f64 = (0..3)
                                .map(|k| {
                                    (a[k] - b[k] - cell.diagonal[k] * f64::from(image[k])).powi(2)
                                })
                                .sum();
                            if distance2 <= state.list_radius.powi(2) {
                                expected.insert((i, j, ((x + 1) * 9 + (y + 1) * 3 + z + 1) as u32));
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(actual, expected);
    }
}
