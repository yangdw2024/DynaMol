use dynamol_core::{Cell, Lj, Modifier};

fn cell() -> Cell {
    Cell {
        diagonal: [3.0; 3],
        tilt: [1.35, -0.75, 1.2],
    }
}

fn model(modifier: Modifier) -> Lj {
    Lj {
        sigma: 0.34,
        epsilon: 0.997,
        cutoff: 1.0,
        modifier,
    }
}

#[test]
fn analytic_sigma_and_periodic_pair_match_references() {
    let out = dynamol_cuda::evaluate_f64(
        cell(),
        &[[0.34, 0.0, 0.0], [0.0; 3]],
        model(Modifier::Plain),
    )
    .unwrap();
    assert!((out.forces[0][0] - 24.0 * 0.997 / 0.34).abs() < 1e-10);
    assert!(out.energy.abs() < 1e-13);
    for modifier in [
        Modifier::Plain,
        Modifier::PotentialShift,
        Modifier::ForceSwitch { start: 0.8 },
    ] {
        let positions = [[2.87, 0.38, 0.21], [0.24, 0.47, 0.30], [1.0, 1.0, 1.0]];
        let gpu = dynamol_cuda::evaluate_f64(cell(), &positions, model(modifier)).unwrap();
        for evaluate in [dynamol_cpu::evaluate, dynamol_oracle::evaluate] {
            let reference = evaluate(cell(), &positions, model(modifier)).unwrap();
            assert!((gpu.energy - reference.energy).abs() < 1e-12);
            for (a, b) in gpu.forces.iter().zip(reference.forces) {
                for (x, y) in a.iter().zip(b) {
                    assert!((x - y).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn overlap_and_force_guard_return_explicit_errors() {
    let overlapping =
        dynamol_cuda::evaluate_f64(cell(), &[[0.0; 3]; 2], model(Modifier::Plain)).unwrap_err();
    assert!(overlapping.contains("ERR_OVERLAP"));
    let close = dynamol_cuda::evaluate_f64(
        cell(),
        &[[0.04, 0.0, 0.0], [0.0; 3]],
        model(Modifier::Plain),
    )
    .unwrap_err();
    assert!(close.contains("ERR_FORCE_OVERFLOW"));
    let outside =
        dynamol_cuda::evaluate_f64(cell(), &[[1.0, 0.0, 0.0], [0.0; 3]], model(Modifier::Plain))
            .unwrap();
    assert_eq!(outside.energy, 0.0);
    assert_eq!(outside.forces, vec![[0.0; 3]; 2]);
}

#[test]
fn tiled_cutoff_keeps_binary64_membership_before_single_precision_force() {
    let lj = model(Modifier::Plain);
    for evaluate in [
        dynamol_cuda::evaluate_tiled_f64,
        dynamol_cuda::evaluate_tiled_mixed,
    ] {
        for (radius, active) in [(1.0 - 1e-10, true), (1.0, false), (1.0 + 1e-10, false)] {
            let result = evaluate(cell(), &[[0.0; 3], [0.0, radius, 0.0]], lj).unwrap();
            assert_eq!(result.forces[0][1] != 0.0, active, "radius {radius}");
            assert_eq!(result.forces[0][1], -result.forces[1][1]);
        }
    }
}

#[test]
fn mixed_detects_both_signed_accumulator_overflows_below_the_pair_guard() {
    let radius = 0.1016;
    let lj = model(Modifier::Plain);
    for sign in [-1.0, 1.0] {
        let mut positions = vec![[1.0; 3]];
        for index in 0..3 {
            let angle = std::f64::consts::TAU * f64::from(index) / 3.0;
            positions.push([
                1.0 + sign * 0.8 * radius,
                1.0 + 0.6 * radius * angle.cos(),
                1.0 + 0.6 * radius * angle.sin(),
            ]);
        }
        // The f64 path applies the same per-pair guard for every component.
        let double = dynamol_cuda::evaluate_tiled_f64(cell(), &positions, lj).unwrap();
        assert!(double.forces[0][0].abs() > (1_u64 << 31) as f64);
        let error = dynamol_cuda::evaluate_tiled_mixed(cell(), &positions, lj).unwrap_err();
        assert!(
            error.contains("ERR_FORCE_OVERFLOW int64 accumulation"),
            "{error}"
        );
        assert!(error.contains("atoms=0,"), "{error}");
    }
}

#[test]
fn mixed_retains_force_accuracy_for_the_s2_repulsive_pair() {
    let s2_box = Cell {
        diagonal: [4.8, 4.8, 2.4],
        tilt: [2.16, -1.95, 2.04],
    };
    let positions = [[4.49459, 0.59388, 0.26256], [4.73599, 0.59117, 0.22091]];
    let lj = model(Modifier::ForceSwitch { start: 0.8 });
    let reference = dynamol_oracle::evaluate(s2_box, &positions, lj).unwrap();
    let output = dynamol_cuda::evaluate_tiled_mixed(s2_box, &positions, lj).unwrap();
    assert!(reference.forces[1][0] > 9_000.0);
    for (actual, expected) in output
        .forces
        .iter()
        .flatten()
        .zip(reference.forces.iter().flatten())
    {
        assert!(
            (actual - expected).abs() < 1e-3,
            "{actual} versus {expected}"
        );
    }
}
