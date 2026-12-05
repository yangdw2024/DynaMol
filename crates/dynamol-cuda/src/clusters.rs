use dynamol_core::{Cell, Vec3};
use std::collections::BTreeMap;
use std::ops::Range;

pub(crate) const WIDTH: usize = 4;
const BIN_MARGIN: f64 = 64.0 * f64::EPSILON;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Neighbor {
    pub cluster: u32,
    pub image: u32,
}

pub(crate) struct Clusters {
    pub positions: Vec<Vec3>,
    pub ids: Vec<i32>,
    pub ranges: Vec<[u32; 2]>,
    pub neighbors: Vec<Neighbor>,
    pub shifts: [Vec3; 27],
}

type BinKey = [i32; 3];

fn image_index([x, y, z]: [i32; 3]) -> u32 {
    ((x + 1) * 9 + (y + 1) * 3 + z + 1) as u32
}

pub(crate) fn images(cell: Cell) -> [Vec3; 27] {
    std::array::from_fn(|i| {
        let lattice = [
            (i / 9) as i32 - 1,
            (i / 3 % 3) as i32 - 1,
            (i % 3) as i32 - 1,
        ];
        cell.cartesian(lattice.map(f64::from))
    })
}

pub(crate) fn bin_counts(cell: Cell, cutoff: f64, atoms: i32) -> Result<[i32; 3], String> {
    let inverse_columns: [Vec3; 3] = std::array::from_fn(|k| {
        let mut basis = [0.0; 3];
        basis[k] = 1.0;
        cell.fractional(basis)
    });
    let mut counts = [1; 3];
    for k in 0..3 {
        // Cauchy-Schwarz bounds component k of H^-1 d for |d| <= cutoff.
        // The small bin margin also covers the normalized-coordinate boundary.
        let [x, y, z] = inverse_columns.map(|column| cutoff * column[k]);
        let projection = x.hypot(y).hypot(z) + BIN_MARGIN;
        if !projection.is_finite() || projection >= 1.0 {
            return Err("unrepresentable CUDA fractional bin width".into());
        }
        counts[k] = projection.recip().floor().clamp(1.0, f64::from(atoms)) as i32;
    }
    Ok(counts)
}

fn bin_address(
    cell: Cell,
    wrapped: Vec3,
    counts: [i32; 3],
    id: i32,
    spatial: bool,
) -> Result<(BinKey, u16), String> {
    let fraction = cell.fractional(wrapped);
    if !fraction
        .iter()
        .all(|f| (-BIN_MARGIN..=1.0 + BIN_MARGIN).contains(f))
    {
        return Err(format!(
            "unrepresentable CUDA wrapped coordinate at atom {id}"
        ));
    }
    let scaled = std::array::from_fn::<_, 3, _>(|k| fraction[k] * f64::from(counts[k]));
    let key = std::array::from_fn(|k| (scaled[k].floor() as i32).clamp(0, counts[k] - 1));
    let mut order = 0;
    if spatial {
        // Give nearby lanes compact bounding boxes, without changing the
        // enclosing fractional bin or its set of periodic images.
        for k in 0..3 {
            let subcell = ((8.0 * (scaled[k] - f64::from(key[k]))) as i32).clamp(0, 7) as u16;
            for bit in 0..3 {
                order |= ((subcell >> bit) & 1) << (3 * bit + k);
            }
        }
    }
    Ok((key, order))
}

impl Clusters {
    pub(crate) fn build(cell: Cell, positions: &[Vec3], cutoff: f64) -> Result<Self, String> {
        Self::pack(cell, positions, cutoff, false, [WIDTH, WIDTH], false)
    }

    pub(crate) fn from_wrapped(
        cell: Cell,
        positions: &[Vec3],
        radius: f64,
        widths: [usize; 2],
        spatial: bool,
    ) -> Result<Self, String> {
        // Bin the exact coordinates rebased by the resident kernel. Wrapping
        // them a second time could disagree with the GPU near a box face.
        Self::pack(cell, positions, radius, true, widths, spatial)
    }

    fn pack(
        cell: Cell,
        positions: &[Vec3],
        radius: f64,
        wrapped: bool,
        [source_width, target_width]: [usize; 2],
        spatial: bool,
    ) -> Result<Self, String> {
        let atoms = i32::try_from(positions.len()).map_err(|_| "CUDA atom count exceeds i32")?;
        let counts = bin_counts(cell, radius, atoms)?;
        let mut sorted = Vec::with_capacity(positions.len());
        for (id, &position) in (0..atoms).zip(positions) {
            let local = if wrapped {
                position
            } else {
                let shift = cell.cartesian(cell.fractional(position).map(f64::floor));
                std::array::from_fn(|k| position[k] - shift[k])
            };
            sorted.push((bin_address(cell, local, counts, id, spatial)?, id, local));
        }
        sorted.sort_unstable_by_key(|&(key, id, _)| (key, id));
        let mut layout = Self {
            positions: Vec::with_capacity(positions.len()),
            ids: Vec::with_capacity(positions.len()),
            ranges: Vec::new(),
            neighbors: Vec::new(),
            shifts: images(cell),
        };
        if !layout.shifts.iter().flatten().all(|s| s.is_finite()) {
            return Err("unrepresentable CUDA periodic shift".into());
        }
        let mut bins = BTreeMap::<BinKey, Range<u32>>::new();
        for bin in sorted.chunk_by(|a, b| a.0.0 == b.0.0) {
            let first = layout.positions.len() as u32;
            for &(_, id, wrapped) in bin {
                layout.ids.push(id);
                layout.positions.push(wrapped);
            }
            // The target width divides the source width for every supported shape.
            let padded = layout.ids.len().next_multiple_of(source_width);
            if padded > i32::MAX as usize {
                return Err("CUDA padded atom count exceeds i32".into());
            }
            layout.ids.resize(padded, -1);
            layout.positions.resize(padded, [0.0; 3]);
            let end = padded as u32;
            bins.insert(bin[0].0.0, first..end);
        }
        // All clusters in a bin share one contiguous list. On one- or two-bin
        // axes the same bin can occur at different images; the image is part of
        // the key. The strict cutoff allows at most one of those images per pair.
        for (key, own) in &bins {
            let first = layout.neighbors.len() as u32;
            for x in -1..=1 {
                for y in -1..=1 {
                    for z in -1..=1 {
                        let unwrapped: BinKey = std::array::from_fn(|k| key[k] + [x, y, z][k]);
                        let wrapped = std::array::from_fn(|k| unwrapped[k].rem_euclid(counts[k]));
                        if let Some(other) = bins.get(&wrapped) {
                            let image = image_index(std::array::from_fn(|k| {
                                unwrapped[k].div_euclid(counts[k])
                            }));
                            if layout.neighbors.len() + other.len() / target_width
                                > u32::MAX as usize
                            {
                                return Err("CUDA candidate neighbor count exceeds u32".into());
                            }
                            layout
                                .neighbors
                                .extend(other.clone().step_by(target_width).map(|slot| Neighbor {
                                    cluster: slot / target_width as u32,
                                    image,
                                }));
                        }
                    }
                }
            }
            let end = layout.neighbors.len() as u32;
            layout
                .ranges
                .extend(own.clone().step_by(source_width).map(|_| [first, end]));
        }
        Ok(layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn inside(d: Vec3, cutoff: f64) -> bool {
        d.iter().map(|x| x * x).sum::<f64>() < cutoff * cutoff
    }

    #[test]
    fn aliased_periodic_bins_and_padding_visit_each_active_pair_once_in_each_direction() {
        let cell = Cell {
            diagonal: [2.42, 2.41, 2.45],
            tilt: [1.18, -1.15, 1.17],
        };
        let cutoff = 1.2;
        let fractions = [
            [0.03, 0.03, 0.03],
            [0.97, 0.95, 0.98],
            [0.94, 0.06, 0.96],
            [0.04, 0.92, 0.08],
            [0.32, 0.38, 0.89],
            [0.48, 0.56, 0.51],
            [0.09, 0.65, 0.02],
            [0.57, 0.82, 0.19],
            [0.50, 0.28, 0.28],
            [0.04, 0.28, 0.09],
            [0.34, 0.81, 0.39],
        ];
        let positions: Vec<_> = fractions.into_iter().map(|s| cell.cartesian(s)).collect();
        assert_eq!(
            bin_counts(cell, cutoff, positions.len() as i32).unwrap(),
            [1, 1, 2]
        );
        let layout = Clusters::build(cell, &positions, cutoff).unwrap();
        assert!(layout.ids.contains(&-1));
        let mut actual = BTreeSet::new();
        for (i, &id) in layout.ids.iter().enumerate().filter(|&(_, id)| *id >= 0) {
            let [first, end] = layout.ranges[i / WIDTH];
            for other in &layout.neighbors[first as usize..end as usize] {
                for j in (other.cluster as usize * WIDTH)..((other.cluster as usize + 1) * WIDTH) {
                    if layout.ids[j] < 0 || id == layout.ids[j] {
                        continue;
                    }
                    let shift = layout.shifts[other.image as usize];
                    if inside(
                        std::array::from_fn(|k| {
                            layout.positions[i][k] - layout.positions[j][k] - shift[k]
                        }),
                        cutoff,
                    ) {
                        assert!(
                            actual.insert((id, layout.ids[j])),
                            "duplicate active image for {id},{}",
                            layout.ids[j]
                        );
                    }
                }
            }
        }
        let mut expected = BTreeSet::new();
        for (i, a) in positions.iter().enumerate() {
            for (j, b) in positions.iter().enumerate().filter(|&(j, _)| j != i) {
                for x in -2..=2 {
                    for y in -2..=2 {
                        for z in -2..=2 {
                            let shift = cell.cartesian([f64::from(x), f64::from(y), f64::from(z)]);
                            if inside(std::array::from_fn(|k| a[k] - b[k] - shift[k]), cutoff) {
                                assert!(expected.insert((i as i32, j as i32)));
                            }
                        }
                    }
                }
            }
        }
        assert!(!expected.is_empty());
        assert_eq!(actual, expected);
    }
}
