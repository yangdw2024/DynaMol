//! Candidate exact bonded single points. Uses local forward links and pair virials.
use dynamol_core::{Cell, SinglePoint, Vec3, cmap::CmapGrid};

#[derive(Clone, Copy, Debug)]
pub enum Potential {
    Bond {
        length_nm: f64,
        k: f64,
    },
    Angle {
        radians: f64,
        k: f64,
    },
    /// GROMACS `[ angles ] funct = 5`: V(theta, r13) = 0.5*k_theta*(theta-theta0)^2 + 0.5*k_ub*(r13-r13_0)^2
    UreyBradley {
        radians: f64,
        k_theta: f64,
        r13_nm: f64,
        k_ub: f64,
    },
    Periodic {
        phase_radians: f64,
        k: f64,
        multiplicity: u32,
    },
    /// GROMACS `[ dihedrals ] funct = 2`: V(xi) = 0.5 * k * wrap(xi - xi0)^2
    ImproperHarmonic {
        xi0_radians: f64,
        k: f64,
    },
    /// GROMACS `[ dihedrals ] funct = 3`: V(phi) = sum_{n=0..5} c[n] * (-cos(phi))^n
    RyckaertBellemans {
        c: [f64; 6],
    },
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn scale(a: Vec3, s: f64) -> Vec3 {
    a.map(|x| s * x)
}
fn add(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] + b[i])
}

pub(crate) struct DihedralGeom {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    n1: Vec3,
    n2: Vec3,
    normals_cross: Vec3,
    length: f64,
    x: f64,
    y: f64,
    pub(crate) phi: f64,
}

pub(crate) fn dihedral_geom(a: Vec3, b: Vec3, c: Vec3) -> Result<DihedralGeom, String> {
    let n1 = cross(a, b);
    let n2 = cross(b, c);
    if dot(n1, n1) == 0.0 || dot(n2, n2) == 0.0 {
        return Err("collinear dihedral".into());
    }
    let length = dot(b, b).sqrt();
    let normals_cross = cross(n1, n2);
    let x = dot(n1, n2);
    let y = dot(normals_cross, b) / length;
    let phi = y.atan2(x);
    Ok(DihedralGeom {
        a,
        b,
        c,
        n1,
        n2,
        normals_cross,
        length,
        x,
        y,
        phi,
    })
}

pub(crate) fn dihedral_link_grads(g: &DihedralGeom, dphi: f64) -> [Vec3; 3] {
    let denominator = g.x * g.x + g.y * g.y;
    let gx = -dphi * g.y / denominator;
    let gy = dphi * g.x / denominator;
    let gn1 = add(scale(g.n2, gx), scale(cross(g.n2, g.b), gy / g.length));
    let gn2 = add(scale(g.n1, gx), scale(cross(g.b, g.n1), gy / g.length));
    let ga = cross(g.b, gn1);
    let direct = scale(
        add(
            scale(g.normals_cross, 1.0 / g.length),
            scale(g.b, -g.y / (g.length * g.length)),
        ),
        gy,
    );
    let gb = add(direct, add(cross(gn1, g.a), cross(g.c, gn2)));
    let gc = cross(gn2, g.b);
    [ga, gb, gc]
}

/// Evaluate a 5-atom CHARMM CMAP term (`[ cmap ] funct = 1`) using bicubic spline interpolation.
pub fn evaluate_cmap(cell: Cell, xyz: &[Vec3; 5], grid: &CmapGrid) -> Result<SinglePoint, String> {
    let cell = cell.reduced()?;
    let links: [Vec3; 4] = std::array::from_fn(|i| crate::vsite::mic_vec(cell, xyz[i + 1], xyz[i]));
    let g1 = dihedral_geom(links[0], links[1], links[2])?;
    let g2 = dihedral_geom(links[1], links[2], links[3])?;
    let (energy, dphi, dpsi) = grid.eval(g1.phi, g2.phi);
    let [ga1, gb1, gc1] = dihedral_link_grads(&g1, dphi);
    let [ga2, gb2, gc2] = dihedral_link_grads(&g2, dpsi);
    let gradients = [ga1, add(gb1, ga2), add(gc1, gb2), gc2];

    let mut out = SinglePoint::zeros(5);
    out.energy = energy;
    for (i, (link, gradient)) in links.iter().zip(gradients).enumerate() {
        for (axis, g) in gradient.into_iter().enumerate() {
            out.forces[i][axis] += g;
            out.forces[i + 1][axis] -= g;
            for (row, &offset) in out.virial.iter_mut().zip(link.iter()) {
                row[axis] += 0.5 * offset * g;
            }
        }
    }
    out.checked()
}

/// Coordinates and forces follow the local topology order.
/// Links at or beyond half the smallest reduced diagonal are outside this candidate's scope.
pub fn evaluate(cell: Cell, xyz: &[Vec3], potential: Potential) -> Result<SinglePoint, String> {
    let cell = cell.reduced()?;
    let (arity, params_ok) = match potential {
        Potential::Bond { length_nm, k } => (2, length_nm.is_finite() && k.is_finite()),
        Potential::Angle { radians, k } => (3, radians.is_finite() && k.is_finite()),
        Potential::UreyBradley {
            radians,
            k_theta,
            r13_nm,
            k_ub,
        } => (
            3,
            radians.is_finite() && k_theta.is_finite() && r13_nm.is_finite() && k_ub.is_finite(),
        ),
        Potential::Periodic {
            phase_radians, k, ..
        } => (4, phase_radians.is_finite() && k.is_finite()),
        Potential::ImproperHarmonic { xi0_radians, k } => {
            (4, xi0_radians.is_finite() && k.is_finite())
        }
        Potential::RyckaertBellemans { c } => (4, c.iter().all(|v| v.is_finite())),
    };
    if xyz.len() != arity || !params_ok {
        return Err("invalid bonded parameter or atom count".into());
    }
    for r in xyz {
        if !cell
            .fractional(*r)
            .iter()
            .all(|v| v.abs() < (1_u64 << 52) as f64)
        {
            return Err("non-finite or unrepresentable bonded coordinates".into());
        }
    }
    let mut out = SinglePoint::zeros(arity);
    match potential {
        Potential::Bond { k, .. }
        | Potential::Angle { k, .. }
        | Potential::Periodic { k, .. }
        | Potential::ImproperHarmonic { k, .. }
            if k == 0.0 =>
        {
            return Ok(out);
        }
        Potential::UreyBradley { k_theta, k_ub, .. } if k_theta == 0.0 && k_ub == 0.0 => {
            return Ok(out);
        }
        Potential::Periodic {
            phase_radians,
            k,
            multiplicity: 0,
        } => {
            out.energy = k * (1.0 + phase_radians.cos());
            return out.checked();
        }
        Potential::RyckaertBellemans { c } if c[1..].iter().all(|&v| v == 0.0) => {
            out.energy = c[0];
            return out.checked();
        }
        _ => {}
    }
    let limit = cell.diagonal.into_iter().fold(f64::INFINITY, f64::min) / 2.0;
    let mut links = Vec::new();
    for (i, pair) in xyz.windows(2).enumerate() {
        let d = super::image(cell, std::array::from_fn(|j| pair[1][j] - pair[0][j]));
        let r2 = dot(d, d);
        if r2 == 0.0 {
            return Err(format!("zero bonded link {}-{}", i + 1, i + 2));
        }
        if !r2.is_finite() || r2 >= limit * limit {
            return Err(format!(
                "bonded link {}-{} outside unique short-image range",
                i + 1,
                i + 2
            ));
        }
        links.push(d);
    }
    let (energy, gradients) = match potential {
        Potential::Bond { length_nm, k } => {
            let r = dot(links[0], links[0]).sqrt();
            let delta = r - length_nm;
            (
                0.5 * k * delta * delta,
                vec![scale(links[0], k * delta / r)],
            )
        }
        Potential::Angle { radians, k } => {
            let u = scale(links[0], -1.0);
            let v = links[1];
            let u2 = dot(u, u);
            let v2 = dot(v, v);
            let normal = cross(u, v);
            let s = dot(normal, normal).sqrt();
            if s == 0.0 {
                return Err("collinear harmonic angle".into());
            }
            let c = dot(u, v);
            let delta = s.atan2(c) - radians;
            let g = k * delta / s;
            let du = scale(add(scale(u, c / u2), scale(v, -1.0)), g);
            let dv = scale(add(scale(v, c / v2), scale(u, -1.0)), g);
            (0.5 * k * delta * delta, vec![scale(du, -1.0), dv])
        }
        Potential::UreyBradley {
            radians,
            k_theta,
            r13_nm,
            k_ub,
        } => {
            let mut e = 0.0;
            let mut g0 = [0.0; 3];
            let mut g1 = [0.0; 3];
            if k_theta != 0.0 {
                let u = scale(links[0], -1.0);
                let v = links[1];
                let u2 = dot(u, u);
                let v2 = dot(v, v);
                let normal = cross(u, v);
                let s = dot(normal, normal).sqrt();
                if s == 0.0 {
                    return Err("collinear Urey-Bradley angle".into());
                }
                let c = dot(u, v);
                let delta = s.atan2(c) - radians;
                let g = k_theta * delta / s;
                let du = scale(add(scale(u, c / u2), scale(v, -1.0)), g);
                let dv = scale(add(scale(v, c / v2), scale(u, -1.0)), g);
                e += 0.5 * k_theta * delta * delta;
                g0 = scale(du, -1.0);
                g1 = dv;
            }
            if k_ub != 0.0 {
                let r_ik = add(links[0], links[1]);
                let r13 = dot(r_ik, r_ik).sqrt();
                if r13 == 0.0 {
                    return Err("zero Urey-Bradley 1-3 distance".into());
                }
                let d13 = r13 - r13_nm;
                let g_ub = scale(r_ik, k_ub * d13 / r13);
                e += 0.5 * k_ub * d13 * d13;
                g0 = add(g0, g_ub);
                g1 = add(g1, g_ub);
            }
            (e, vec![g0, g1])
        }
        Potential::Periodic { .. }
        | Potential::ImproperHarmonic { .. }
        | Potential::RyckaertBellemans { .. } => {
            let g = dihedral_geom(links[0], links[1], links[2])?;
            let phi = g.phi;
            let (energy, dphi) = match potential {
                Potential::Periodic {
                    phase_radians,
                    k,
                    multiplicity,
                } => {
                    let phase = f64::from(multiplicity) * phi - phase_radians;
                    (
                        k * (1.0 + phase.cos()),
                        -k * f64::from(multiplicity) * phase.sin(),
                    )
                }
                Potential::ImproperHarmonic { xi0_radians, k } => {
                    let mut dxi = phi - xi0_radians;
                    dxi -= std::f64::consts::TAU * (dxi / std::f64::consts::TAU).round();
                    (0.5 * k * dxi * dxi, k * dxi)
                }
                Potential::RyckaertBellemans { c } => {
                    // GROMACS polymer convention: psi = phi - pi => cos(psi) = -cos(phi)
                    let u = -phi.cos();
                    let val = c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * (c[4] + u * c[5]))));
                    let dv_du =
                        c[1] + u * (2.0 * c[2] + u * (3.0 * c[3] + u * (4.0 * c[4] + 5.0 * u * c[5])));
                    (val, dv_du * phi.sin())
                }
                _ => unreachable!(),
            };
            let [ga, gb, gc] = dihedral_link_grads(&g, dphi);
            (energy, vec![ga, gb, gc])
        }
    };
    out.energy = energy;
    for (i, (link, gradient)) in links.iter().zip(gradients).enumerate() {
        for (axis, g) in gradient.into_iter().enumerate() {
            out.forces[i][axis] += g;
            out.forces[i + 1][axis] -= g;
            for (row, offset) in out.virial.iter_mut().zip(link) {
                row[axis] += 0.5 * offset * g;
            }
        }
    }
    out.checked()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cell() -> Cell {
        Cell {
            diagonal: [4.0; 3],
            tilt: [0.0; 3],
        }
    }
    #[test]
    fn rejects_undefined_geometry_and_preserves_constant_terms() {
        let xyz = [[0.0; 3], [0.3, 0.0, 0.0], [0.6, 0.0, 0.0], [0.9, 0.0, 0.0]];
        assert!(
            evaluate(
                cell(),
                &xyz[..3],
                Potential::Angle {
                    radians: 1.0,
                    k: 1.0
                }
            )
            .unwrap_err()
            .contains("collinear")
        );
        assert!(
            evaluate(
                cell(),
                &xyz,
                Potential::Periodic {
                    phase_radians: 1.0,
                    k: 1.0,
                    multiplicity: 1
                }
            )
            .unwrap_err()
            .contains("collinear")
        );
        let out = evaluate(
            cell(),
            &xyz,
            Potential::Periodic {
                phase_radians: 1.0,
                k: 1.0,
                multiplicity: 0,
            },
        )
        .unwrap();
        assert_eq!(out.energy, 1.0 + 1.0_f64.cos());
        assert_eq!(out.forces, vec![[0.0; 3]; 4]);
        assert!(
            evaluate(
                cell(),
                &[[0.0; 3]; 2],
                Potential::Bond {
                    length_nm: 0.3,
                    k: 1.0
                }
            )
            .is_err()
        );
        assert!(
            evaluate(
                cell(),
                &[[0.0; 3], [2.0, 0.0, 0.0]],
                Potential::Bond {
                    length_nm: 0.3,
                    k: 1.0
                }
            )
            .is_err()
        );
    }
    #[test]
    fn signed_torsion_and_tension_virial_have_known_values() {
        let potential = Potential::Periodic {
            phase_radians: 30.0_f64.to_radians(),
            k: 2.0,
            multiplicity: 1,
        };
        for (z, expected) in [(0.3, 3.0), (-0.3, 1.0)] {
            let xyz = [[0.0; 3], [0.3, 0.0, 0.0], [0.3, 0.3, 0.0], [0.3, 0.3, z]];
            let out = evaluate(cell(), &xyz, potential).unwrap();
            assert!((out.energy - expected).abs() < 1e-14);
        }
        let out = evaluate(
            cell(),
            &[[0.0; 3], [0.4, 0.0, 0.0]],
            Potential::Bond {
                length_nm: 0.3,
                k: 100.0,
            },
        )
        .unwrap();
        assert!((out.virial[0][0] - 2.0).abs() < 1e-14);
        assert!((out.forces[0][0] - 10.0).abs() < 1e-14);
    }

    #[test]
    fn analytic_gradients_match_coordinate_and_affine_energy_differences() {
        let xyz = [
            [0.7, 0.8, 1.1],
            [1.0, 0.84, 1.13],
            [1.1, 1.08, 1.17],
            [1.21, 1.23, 1.40],
        ];
        let cases = [
            (
                2,
                Potential::Bond {
                    length_nm: 0.28,
                    k: 1200.0,
                },
            ),
            (
                3,
                Potential::Angle {
                    radians: 105.0_f64.to_radians(),
                    k: 110.0,
                },
            ),
            (
                3,
                Potential::UreyBradley {
                    radians: 109.5_f64.to_radians(),
                    k_theta: 320.0,
                    r13_nm: 0.242,
                    k_ub: 29288.0,
                },
            ),
            (
                4,
                Potential::Periodic {
                    phase_radians: 30.0_f64.to_radians(),
                    k: 0.7,
                    multiplicity: 3,
                },
            ),
            (
                4,
                Potential::ImproperHarmonic {
                    xi0_radians: 15.0_f64.to_radians(),
                    k: 167.36,
                },
            ),
            (
                4,
                Potential::RyckaertBellemans {
                    c: [9.2789, 12.156, -13.120, -3.0597, 26.240, -31.495],
                },
            ),
        ];
        let h = 1e-6;
        for (n, potential) in cases {
            let exact = evaluate(cell(), &xyz[..n], potential).unwrap();
            for atom in 0..n {
                for axis in 0..3 {
                    let mut plus = xyz;
                    let mut minus = xyz;
                    plus[atom][axis] += h;
                    minus[atom][axis] -= h;
                    let fd = -(evaluate(cell(), &plus[..n], potential).unwrap().energy
                        - evaluate(cell(), &minus[..n], potential).unwrap().energy)
                        / (2.0 * h);
                    assert!((fd - exact.forces[atom][axis]).abs() < 1e-6);
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    let mut plus = xyz;
                    let mut minus = xyz;
                    for i in 0..n {
                        plus[i][a] += h * xyz[i][b];
                        minus[i][a] -= h * xyz[i][b];
                    }
                    // This fixture has no periodic image offsets, so straining coordinates
                    // while holding its inactive box fixed gives the same derivative.
                    let fd = (evaluate(cell(), &plus[..n], potential).unwrap().energy
                        - evaluate(cell(), &minus[..n], potential).unwrap().energy)
                        / (4.0 * h);
                    assert!((fd - exact.virial[a][b]).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn rotation_transforms_forces_and_virial_consistently() {
        let xyz = [
            [0.7, 0.8, 1.1],
            [1.0, 0.84, 1.13],
            [1.1, 1.08, 1.17],
            [1.21, 1.23, 1.40],
        ];
        // Rodrigues rotation about an oblique axis, independent of potential gradients.
        let axis = scale([1.0, 2.0, 3.0], 1.0 / 14.0_f64.sqrt());
        let angle = 0.71_f64;
        let rotate = |r: Vec3| {
            add(
                add(scale(r, angle.cos()), scale(cross(axis, r), angle.sin())),
                scale(axis, dot(axis, r) * (1.0 - angle.cos())),
            )
        };
        let rotation: [Vec3; 3] = std::array::from_fn(|i| {
            let mut basis = [0.0; 3];
            basis[i] = 1.0;
            rotate(basis)
        });
        let transformed = xyz.map(rotate);
        let potential = Potential::Periodic {
            phase_radians: 0.37,
            k: 1.7,
            multiplicity: 3,
        };
        let a = evaluate(cell(), &xyz, potential).unwrap();
        let b = evaluate(cell(), &transformed, potential).unwrap();
        assert!((a.energy - b.energy).abs() < 1e-12);
        for (f, g) in a.forces.iter().zip(b.forces) {
            for (u, v) in rotate(*f).into_iter().zip(g) {
                assert!((u - v).abs() < 1e-11);
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                let expected = (0..3)
                    .flat_map(|p| {
                        (0..3).map(move |q| rotation[p][i] * a.virial[p][q] * rotation[q][j])
                    })
                    .sum::<f64>();
                assert!((expected - b.virial[i][j]).abs() < 1e-11);
            }
        }
    }
}
