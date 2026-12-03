use dynamol_core::{
    Cell, Modifier,
    nonbonded::{AtomType, Input, Pair},
};
fn difference(a: &dynamol_core::SinglePoint, b: &dynamol_core::SinglePoint) -> f64 {
    a.forces
        .iter()
        .flatten()
        .chain(a.virial.iter().flatten())
        .zip(b.forces.iter().flatten().chain(b.virial.iter().flatten()))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn special_pairs_remain_active_beyond_regular_cutoff() {
    let cell = Cell {
        diagonal: [4.5; 3],
        tilt: [0.0; 3],
    };
    let xyz = [[0.0; 3], [1.3, 0.0, 0.0]];
    let types = [AtomType {
        sigma: 0.34,
        epsilon: 0.4,
    }];
    let indices = [0, 0];
    let exclusions = vec![vec![0, 1], vec![0, 1]];
    let pairs = [Pair {
        atoms: [0, 1],
        parameters: types[0],
    }];
    let q = (0.34_f64 / 1.3).powi(6);
    let expected = 4.0 * 0.4 * q * (q - 1.0);
    for modifier in [
        Modifier::Plain,
        Modifier::PotentialShift,
        Modifier::ForceSwitch { start: 0.8 },
    ] {
        let input = Input {
            positions: &xyz,
            types: &types,
            atom_types: &indices,
            exclusions: &exclusions,
            pairs: &pairs,
            cutoff: 1.0,
            modifier,
        };
        let cpu = dynamol_cpu::molecular::evaluate(cell, &input).unwrap();
        let oracle = dynamol_oracle::molecular::evaluate(cell, &input).unwrap();
        assert_eq!(cpu.regular.energy, 0.0);
        assert!((cpu.special.energy - expected).abs() < 1e-14);
        assert!((cpu.special.energy - oracle.special.energy).abs() < 1e-14);
        assert!(difference(&cpu.special, &oracle.special) < 1e-14);
    }
}

#[test]
fn typed_grid_and_independent_direct_search_agree_in_orthogonal_and_skew_boxes() {
    let types = [
        AtomType {
            sigma: 0.3,
            epsilon: 0.4,
        },
        AtomType {
            sigma: 0.34,
            epsilon: 0.6,
        },
    ];
    let indices: Vec<_> = (0..64).map(|i| i % 2).collect();
    let exclusions: Vec<_> = (0..64)
        .map(|i| ((i / 4) * 4..(i / 4) * 4 + 4).collect())
        .collect();
    let pairs: Vec<_> = (0..64)
        .step_by(4)
        .map(|i| Pair {
            atoms: [i, i + 3],
            parameters: AtomType {
                sigma: 0.32,
                epsilon: 0.1,
            },
        })
        .collect();
    for tilt in [[0.0; 3], [1.0, -0.9, 1.0]] {
        let cell = Cell {
            diagonal: [2.4; 3],
            tilt,
        };
        let xyz: Vec<_> = (0..64)
            .map(|i| {
                cell.cartesian([
                    ((i / 16) as f64 + 0.5) / 4.0,
                    ((i / 4 % 4) as f64 + 0.5) / 4.0,
                    ((i % 4) as f64 + 0.5) / 4.0,
                ])
            })
            .collect();
        for modifier in [
            Modifier::Plain,
            Modifier::PotentialShift,
            Modifier::ForceSwitch { start: 0.8 },
        ] {
            let input = Input {
                positions: &xyz,
                types: &types,
                atom_types: &indices,
                exclusions: &exclusions,
                pairs: &pairs,
                cutoff: 1.0,
                modifier,
            };
            let cpu = dynamol_cpu::molecular::evaluate(cell, &input).unwrap();
            let oracle = dynamol_oracle::molecular::evaluate(cell, &input).unwrap();
            for (a, b) in [
                (&cpu.regular, &oracle.regular),
                (&cpu.special, &oracle.special),
            ] {
                assert!((a.energy - b.energy).abs() < 1e-10);
                assert!(difference(a, b) < 1e-10);
            }
        }
    }
}

#[test]
fn malformed_exclusions_are_rejected_before_traversal() {
    let cell = Cell {
        diagonal: [4.5; 3],
        tilt: [0.0; 3],
    };
    let positions = [[0.0; 3], [0.5, 0.0, 0.0]];
    let types = [AtomType {
        sigma: 0.34,
        epsilon: 0.4,
    }];
    for exclusions in [
        vec![vec![0, 1], vec![1]],
        vec![vec![0, 2], vec![1]],
        vec![vec![0, 1, 1], vec![0, 1]],
    ] {
        let input = Input {
            positions: &positions,
            types: &types,
            atom_types: &[0, 0],
            exclusions: &exclusions,
            pairs: &[],
            cutoff: 1.0,
            modifier: Modifier::Plain,
        };
        assert!(dynamol_cpu::molecular::evaluate(cell, &input).is_err());
        assert!(dynamol_oracle::molecular::evaluate(cell, &input).is_err());
    }
}
#[test]
fn displacement_checked_list_tracks_entering_pairs_and_periodic_crossings() {
    let cell = Cell {
        diagonal: [4.5; 3],
        tilt: [0.; 3],
    };
    let types = [AtomType {
        sigma: 0.34,
        epsilon: 0.4,
    }];
    let atom_types = [0, 0];
    let exclusions = [vec![0], vec![1]];
    let pairs = [];
    let frames = [
        [[0.20, 0.4, 0.4], [1.64, 0.4, 0.4]],
        [[0.08, 0.4, 0.4], [0.98, 0.4, 0.4]],
        [[4.49, 0.4, 0.4], [4.69, 0.4, 0.4]],
        [[4.54, 0.4, 0.4], [4.74, 0.4, 0.4]],
    ];
    let initial = Input {
        positions: &frames[0],
        types: &types,
        atom_types: &atom_types,
        exclusions: &exclusions,
        pairs: &pairs,
        cutoff: 1.,
        modifier: Modifier::ForceSwitch { start: 0.8 },
    };
    let mut list = dynamol_cpu::molecular::VerletList::new(cell, &initial).unwrap();
    for positions in frames {
        let input = Input {
            positions: &positions,
            types: &types,
            atom_types: &atom_types,
            exclusions: &exclusions,
            pairs: &pairs,
            cutoff: 1.,
            modifier: Modifier::ForceSwitch { start: 0.8 },
        };
        let buffered = list.evaluate(&positions).unwrap();
        let direct = dynamol_cpu::molecular::evaluate(cell, &input).unwrap();
        let oracle = dynamol_oracle::molecular::evaluate(cell, &input).unwrap();
        for expected in [&direct.regular, &oracle.regular] {
            assert!((buffered.regular.energy - expected.energy).abs() < 1e-12);
            for (a, b) in buffered
                .regular
                .forces
                .iter()
                .flatten()
                .zip(expected.forces.iter().flatten())
            {
                assert!((a - b).abs() < 1e-11);
            }
        }
        if positions == frames[1] {
            assert_ne!(buffered.regular.energy, 0.0);
        }
    }
}
