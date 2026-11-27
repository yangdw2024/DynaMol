use dynamol_core::{Cell, Lj, Modifier, Vec3};

fn model(modifier: Modifier) -> Lj {
    Lj {
        sigma: 0.34,
        epsilon: 0.997,
        cutoff: 1.0,
        modifier,
    }
}

#[test]
fn analytic_dimer_at_sigma_and_cutoff() {
    let cell = Cell {
        diagonal: [3.0; 3],
        tilt: [0.0; 3],
    };
    for eval in [dynamol_cpu::evaluate, dynamol_oracle::evaluate] {
        let lj = model(Modifier::Plain);
        let out = eval(cell, &[[lj.sigma, 0.0, 0.0], [0.0; 3]], lj).unwrap();
        assert!(out.energy.abs() < 1e-13);
        assert!((out.forces[0][0] - 24.0 * lj.epsilon / lj.sigma).abs() < 1e-12);
        assert!((out.virial[0][0] + 12.0 * lj.epsilon).abs() < 1e-12);
        for mode in [
            Modifier::Plain,
            Modifier::PotentialShift,
            Modifier::ForceSwitch { start: 0.8 },
        ] {
            for r in [1.0, 1.01] {
                let out = eval(cell, &[[r, 0.0, 0.0], [0.0; 3]], model(mode)).unwrap();
                assert_eq!(out.energy, 0.0);
                assert_eq!(out.forces, vec![[0.0; 3]; 2]);
            }
        }
        assert!(eval(cell, &[[0.0; 3]; 2], lj).is_err());
        assert!(eval(cell, &[[f64::NAN; 3]], lj).is_err());
        assert!(eval(cell, &[[0.0; 3]], Lj { cutoff: 1.5, ..lj }).is_err());
    }
}

fn rel(x: f64, y: f64) -> f64 {
    (x - y).abs() / y.abs().max(1e-12)
}

#[test]
fn cross_boundary_dimer_derivatives() {
    let h = 1e-6;
    let cell = Cell {
        diagonal: [3.0; 3],
        tilt: [1.35, -0.75, 1.2],
    };
    let lj = model(Modifier::ForceSwitch { start: 0.8 });
    for xyz in [[2.87, 0.38, 0.21], [2.42, 0.27, 0.11]] {
        let pos = [xyz, [0.24, 0.47, 0.30]];
        let base = dynamol_cpu::evaluate(cell, &pos, lj).unwrap();
        let mut worst_f: f64 = 0.0;
        let mut worst_v: f64 = 0.0;
        for k in 0..3 {
            for atom in 0..2 {
                let energy = |delta| {
                    let mut r = pos;
                    r[atom][k] += delta;
                    dynamol_cpu::evaluate(cell, &r, lj).unwrap().energy
                };
                let fd = -(energy(h) - energy(-h)) / (2.0 * h);
                worst_f = worst_f.max(rel(base.forces[atom][k], fd));
            }
            for l in k..3 {
                let energy = |strain: f64| {
                    let deform = |mut r: Vec3| {
                        r[k] += strain * r[l];
                        r
                    };
                    let [a, b, c] = [
                        deform(cell.cartesian([1., 0., 0.])),
                        deform(cell.cartesian([0., 1., 0.])),
                        deform(cell.cartesian([0., 0., 1.])),
                    ];
                    let strained = Cell {
                        diagonal: [a[0], b[1], c[2]],
                        tilt: [b[0], c[0], c[1]],
                    };
                    dynamol_cpu::evaluate(strained, &pos.map(deform), lj)
                        .unwrap()
                        .energy
                };
                let fd = (energy(h) - energy(-h)) / (4.0 * h);
                worst_v = worst_v.max(rel(base.virial[k][l], fd));
            }
        }
        println!(
            "dimer x={} max_rel_force_fd={worst_f:e} max_rel_virial_fd={worst_v:e}",
            xyz[0]
        );
        assert!(worst_f < 1e-8 && worst_v < 1e-7);
    }
}

#[test]
fn lattice_reduction_preserves_cartesian_interactions() {
    let reduced = Cell {
        diagonal: [4.0, 3.0, 2.8],
        tilt: [0.8, -0.2, 1.2],
    };
    // b' = b + a, c' = c + b - a
    let raw = Cell {
        tilt: [4.8, -3.4, 4.2],
        ..reduced
    };
    let r = [[-3.74, 0.54, 0.40], [8.70, 0.56, 0.48]];
    for eval in [dynamol_cpu::evaluate, dynamol_oracle::evaluate] {
        let reference = eval(reduced, &r, model(Modifier::PotentialShift)).unwrap();
        let actual = eval(raw, &r, model(Modifier::PotentialShift)).unwrap();
        assert!(reference.energy.abs() > 0.01);
        assert!((reference.energy - actual.energy).abs() < 1e-12);
        assert_eq!(reference.forces, actual.forces);
    }
}

#[test]
fn fractional_rounding_alone_misses_an_in_cutoff_pair() {
    let cell = Cell {
        diagonal: [2.2; 3],
        tilt: [1.1, -1.1, 1.1],
    };
    let d = [0.72, -0.36, 0.54];
    let s = cell.fractional(d);
    assert!(s[0] > 0.5);
    let rounded_image = cell.cartesian(s.map(|x| x - x.round()));
    assert!(rounded_image.iter().map(|x| x * x).sum::<f64>() > 1.0);
    let lattice = cell.cartesian([-2.0, 1.0, 3.0]);
    let translated = std::array::from_fn(|k| d[k] + lattice[k]);
    let lj = model(Modifier::Plain);
    let r2: f64 = d.iter().map(|x| x * x).sum();
    let q = (lj.sigma.powi(2) / r2).powi(3);
    let expected_energy = 4.0 * lj.epsilon * (q * q - q);
    let expected_force = d.map(|x| 24.0 * lj.epsilon * q * (2.0 * q - 1.0) * x / r2);
    for evaluate in [dynamol_cpu::evaluate, dynamol_oracle::evaluate] {
        let out = evaluate(cell, &[translated, [0.0; 3]], lj).unwrap();
        assert!((out.energy - expected_energy).abs() < 1e-13);
        for (actual, expected) in out.forces[0].iter().zip(expected_force) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn fl003_repulsive_pair_matches_independent_backend() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/repulsive_pair.lj");
    let (cell, positions, lj) = dynamol_cli::load(&path).unwrap();
    let cpu = dynamol_cpu::evaluate(cell, &positions, lj).unwrap();
    let oracle = dynamol_oracle::evaluate(cell, &positions, lj).unwrap();
    assert!(cpu.forces[1][0] > 9000.0);
    assert!(rel(cpu.energy, oracle.energy) < 1e-13);
    for (a, b) in cpu.forces.iter().zip(&oracle.forces) {
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-12, "CPU {x:e}, Oracle {y:e}");
        }
    }
}
