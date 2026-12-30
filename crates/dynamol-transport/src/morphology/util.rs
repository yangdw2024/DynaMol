//! Shared physical constants (`eV`, `nm`, `K` unit system) and the deterministic
//! SplitMix64 random number generator used by all kMC walkers.

pub(super) const HBAR_EV_S: f64 = 6.582_119_569e-16;
pub(crate) const KB_EV_K: f64 = 8.617_333_262e-5;
/// e^2 / (4 * pi * eps_0) in eV * nm (= 138.935457644382 / 96.48533212331002).
pub(super) const F_ELEC_EV_NM: f64 = 1.439_964_547_842_567;

pub(crate) struct SplitMix64(pub(crate) u64);

impl SplitMix64 {
    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub(crate) fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}
