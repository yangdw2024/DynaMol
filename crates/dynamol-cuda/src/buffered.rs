use crate::clusters::{Clusters, Neighbor, WIDTH};
use dynamol_core::{Cell, Vec3};

pub(crate) struct BufferedPairs {
    pub ranges: Vec<[u32; 2]>,
    pub neighbors: Vec<Neighbor>,
    pub masks: Vec<u32>,
}

struct Bounds {
    low: Vec3,
    high: Vec3,
}

pub(crate) fn buffered_radius2(cell: Cell, radius: f64) -> f64 {
    // Cover roundoff in box-sized coordinate subtractions and translations.
    let scale = cell
        .diagonal
        .into_iter()
        .chain(cell.tilt.map(f64::abs))
        .fold(radius, f64::max);
    (radius + 64.0 * f64::EPSILON * scale).powi(2)
}

impl Bounds {
    fn new(positions: &[Vec3], ids: &[i32]) -> Self {
        let mut out = Self {
            low: [f64::INFINITY; 3],
            high: [f64::NEG_INFINITY; 3],
        };
        for (r, &id) in positions.iter().zip(ids) {
            if id < 0 {
                continue;
            }
            for (k, &x) in r.iter().enumerate() {
                out.low[k] = out.low[k].min(x);
                out.high[k] = out.high[k].max(x);
            }
        }
        out
    }

    fn separation2(&self, other: &Self, shift: Vec3) -> f64 {
        (0..3)
            .map(|k| {
                let to_right = (self.low[k] - other.high[k]) - shift[k];
                let to_left = (other.low[k] - self.high[k]) + shift[k];
                to_right.max(to_left).max(0.0).powi(2)
            })
            .sum()
    }
}

impl BufferedPairs {
    pub(crate) fn build(
        layout: &Clusters,
        cell: Cell,
        radius: f64,
        [source_width, target_width]: [usize; 2],
        use_pair_mask: bool,
    ) -> Result<Self, String> {
        let radius2 = buffered_radius2(cell, radius);
        let bounds = |width| -> Vec<_> {
            layout
                .positions
                .chunks_exact(width)
                .zip(layout.ids.chunks_exact(width))
                .map(|(r, ids)| Bounds::new(r, ids))
                .collect()
        };
        let source_bounds = bounds(source_width);
        let smaller_bounds = (source_width != target_width).then(|| bounds(target_width));
        let target_bounds = smaller_bounds.as_deref().unwrap_or(&source_bounds);
        let mut out = Self {
            ranges: Vec::with_capacity(source_bounds.len()),
            neighbors: Vec::new(),
            masks: Vec::new(),
        };
        for (source, &[start, end]) in layout.ranges.iter().enumerate() {
            let first = out.neighbors.len() as u32;
            let i0 = source * source_width;
            for &neighbor in &layout.neighbors[start as usize..end as usize] {
                let target = neighbor.cluster as usize;
                let shift = layout.shifts[neighbor.image as usize];
                if source_bounds[source].separation2(&target_bounds[target], shift) > radius2 {
                    continue;
                }
                if !use_pair_mask {
                    if out.neighbors.len() == u32::MAX as usize {
                        return Err("CUDA buffered neighbor count exceeds u32".into());
                    }
                    out.neighbors.push(neighbor);
                    continue;
                }
                let j0 = target * WIDTH;
                let mut mask = 0;
                for i in i0..i0 + WIDTH {
                    if layout.ids[i] < 0 {
                        continue;
                    }
                    for j in j0..j0 + WIDTH {
                        if i == j || layout.ids[j] < 0 {
                            continue;
                        }
                        let a = layout.positions[i];
                        let b = layout.positions[j];
                        let x = (a[0] - b[0]) - shift[0];
                        let y = (a[1] - b[1]) - shift[1];
                        let z = (a[2] - b[2]) - shift[2];
                        if x * x + y * y + z * z <= radius2 {
                            mask |= 1_u32 << ((i - i0) * WIDTH + (j - j0));
                        }
                    }
                }
                if mask != 0 {
                    if out.neighbors.len() == u32::MAX as usize {
                        return Err("CUDA buffered neighbor count exceeds u32".into());
                    }
                    out.neighbors.push(neighbor);
                    out.masks.push(mask);
                }
            }
            out.ranges.push([first, out.neighbors.len() as u32]);
        }
        Ok(out)
    }
}
