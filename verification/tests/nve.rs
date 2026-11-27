use dynamol_core::{Cell, Lj, Modifier};
use dynamol_cpu::nve::Nve;

#[test]
fn buffered_list_tracks_pairs_across_a_periodic_face_and_reverses() {
    let cell = Cell {
        diagonal: [3., 3.2, 3.1],
        tilt: [1.25, -0.7, 1.0],
    };
    let lj = Lj {
        sigma: 0.34,
        epsilon: 0.997,
        cutoff: 1.0,
        modifier: Modifier::ForceSwitch { start: 0.8 },
    };
    // The initial pair is beyond cutoff+skin. It enters the shell across the a face.
    let r = vec![[0.21, 0.4, 0.5], [1.85, 0.42, 0.48], [1.1, 1.7, 1.6]];
    let v = vec![[-0.5, 0., 0.], [0.5, 0., 0.], [0.01, -0.02, 0.03]];
    let m = vec![39.948, 41., 20.];
    let mut s = Nve::new(cell, lj, r.clone(), m.clone(), v.clone()).unwrap();
    let mut saw_interaction = false;
    for _ in 0..850 {
        s.advance(0.001).unwrap();
        let reference = dynamol_oracle::evaluate(cell, s.positions(), lj).unwrap();
        assert!((s.sample().unwrap().potential - reference.energy).abs() < 1e-12);
        for (actual, expected) in s
            .forces()
            .iter()
            .flatten()
            .zip(reference.forces.iter().flatten())
        {
            assert!((actual - expected).abs() < 1e-11);
        }
        saw_interaction |= reference.energy.abs() > 0.01;
    }
    assert!(saw_interaction && s.positions()[0][0] < 0.);
    let reverse = s.velocities().iter().map(|v| v.map(|x| -x)).collect();
    let mut back = Nve::new(cell, lj, s.positions().to_vec(), m, reverse).unwrap();
    for _ in 0..850 {
        back.advance(0.001).unwrap();
    }
    for i in 0..r.len() {
        for k in 0..3 {
            assert!((back.positions()[i][k] - r[i][k]).abs() < 1e-12);
            assert!((back.velocities()[i][k] + v[i][k]).abs() < 1e-12);
        }
    }
}

#[test]
fn free_particle_units_and_explicit_invalid_state() {
    let cell = Cell {
        diagonal: [3.; 3],
        tilt: [0.; 3],
    };
    let lj = Lj {
        sigma: 0.34,
        epsilon: 1.,
        cutoff: 1.,
        modifier: Modifier::Plain,
    };
    let make = |mass| Nve::new(cell, lj, vec![[0.; 3]], vec![mass], vec![[2., 0., 0.]]);
    assert!(make(0.).is_err());
    let mut s = make(3.).unwrap();
    assert_eq!(s.sample().unwrap().kinetic, 6.);
    assert!(s.advance(f64::NAN).is_err());
    s.advance(0.5).unwrap();
    assert_eq!(s.positions()[0], [1., 0., 0.]);
    assert_eq!(s.sample().unwrap().momentum, [6., 0., 0.]);
    assert!(s.advance(f64::MAX).is_err());
    assert!(s.sample().is_err());
    assert!(s.advance(0.1).is_err());
}
