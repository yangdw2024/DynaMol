use serde_json::json;

#[derive(Debug, Clone, Default)]
pub(crate) struct BlockStats {
    pub(crate) n_samples: usize,
    pub(crate) mean: f64,
    pub(crate) std: f64,
    pub(crate) n_blocks: usize,
    pub(crate) block_size: usize,
    pub(crate) sem: f64,
    pub(crate) fp_max_sem: f64,
}

impl BlockStats {
    pub(crate) fn from_series(raw: &[f64], req_blocks: Option<usize>, eq_skip: f64) -> Self {
        let start = ((raw.len() as f64) * eq_skip).floor() as usize;
        let vals: Vec<f64> = raw
            .get(start.min(raw.len())..)
            .unwrap_or(&[])
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        let m = vals.len();
        if m == 0 {
            return Self::default();
        }
        let mean = vals.iter().sum::<f64>() / (m as f64);
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (m as f64);
        let std = var.sqrt();
        if m < 2 {
            return Self {
                n_samples: m,
                mean,
                std,
                n_blocks: m,
                block_size: m,
                sem: 0.0,
                fp_max_sem: 0.0,
            };
        }
        let sem_for = |slice: &[f64], bs: usize| -> (usize, f64) {
            let nb = slice.len() / bs;
            if nb < 2 {
                return (nb, 0.0);
            }
            let used = nb * bs;
            let s = &slice[(slice.len() - used)..];
            let mut bmeans = Vec::with_capacity(nb);
            for k in 0..nb {
                let bsum: f64 = s[(k * bs)..((k + 1) * bs)].iter().sum();
                bmeans.push(bsum / (bs as f64));
            }
            let bmu = bmeans.iter().sum::<f64>() / (nb as f64);
            let bvar = bmeans.iter().map(|v| (v - bmu).powi(2)).sum::<f64>() / ((nb - 1) as f64);
            (nb, (bvar / (nb as f64)).sqrt())
        };

        let nb_target = req_blocks.unwrap_or(5).max(2);
        let block_size = if m >= 2 * nb_target {
            (m / nb_target).max(1)
        } else {
            1
        };
        let (n_blocks, sem) = sem_for(&vals, block_size);
        let mut fp_max_sem = sem;
        let mut bs = 1usize;
        while m / bs >= 4 {
            let (_, s_bs) = sem_for(&vals, bs);
            if s_bs > fp_max_sem {
                fp_max_sem = s_bs;
            }
            bs *= 2;
        }
        Self {
            n_samples: m,
            mean,
            std,
            n_blocks,
            block_size,
            sem,
            fp_max_sem,
        }
    }

    pub(crate) fn to_json(&self) -> serde_json::Value {
        json!({
            "n_samples": self.n_samples,
            "mean": self.mean,
            "std": self.std,
            "n_blocks": self.n_blocks,
            "block_size": self.block_size,
            "sem": self.sem,
            "fp_max_sem": self.fp_max_sem,
        })
    }
}

