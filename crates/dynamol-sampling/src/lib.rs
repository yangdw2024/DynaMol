//! Statistical mechanics & free-energy estimators (`WHAM`, `MBAR`, `BAR`, `TI`).

/// Boltzmann constant in kJ/(mol*K) (PHYSICS_SPEC.md §1.2).
pub const KB: f64 = 0.00831446261815324;

pub mod mbar;
pub mod wham;
pub mod remd;
