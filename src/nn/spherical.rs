// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** real spherical harmonics `Y_{l,M}` for `l <= 3` in closed
//! form, plus the gradients needed by the NN-xTB exact-force reverse pass.
//!
//! Conventions:
//! * Orthonormal real spherical harmonics on the unit sphere (Condon-Shortley
//!   folded into the standard real combinations), ordered `M = -l..=l`.
//! * The flat feature index of `(l, M)` is `l*l + (M + l)`; `l <= 3` gives 16
//!   components.
//! * [`real_sh`] evaluates at a **unit** vector. Values are homogeneous
//!   polynomial representatives; [`real_sh_and_grad`] returns the
//!   unconstrained polynomial gradient, which callers must project with
//!   `(I - u u^T)/r` to obtain `dY(r-hat)/dr` (the radial component of the
//!   representative is gauge and is annihilated by that projector — see
//!   [`unit_vector_chain`]).

use crate::math::Vec3;
use std::f64::consts::PI;

/// Number of real-SH components for `l <= LMAX`.
pub const fn sh_len(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 1)
}

/// Flat index of `(l, M)` with `M in -l..=l`.
#[inline]
pub fn sh_index(l: usize, m: isize) -> usize {
    debug_assert!(m.unsigned_abs() <= l);
    l * l + (m + l as isize) as usize
}

/// All 16 real spherical harmonics `l <= 3` at the unit vector `u`.
pub fn real_sh(u: Vec3) -> [f64; 16] {
    let (x, y, z) = (u.x, u.y, u.z);
    let x2 = x * x;
    let y2 = y * y;
    let z2 = z * z;
    let c0 = 0.5 / PI.sqrt();
    let c1 = (3.0 / (4.0 * PI)).sqrt();
    let c2m2 = 0.5 * (15.0 / PI).sqrt();
    let c2m1 = 0.5 * (15.0 / PI).sqrt();
    let c20 = 0.25 * (5.0 / PI).sqrt();
    let c22 = 0.25 * (15.0 / PI).sqrt();
    let c3m3 = 0.25 * (35.0 / (2.0 * PI)).sqrt();
    let c3m2 = 0.5 * (105.0 / PI).sqrt();
    let c3m1 = 0.25 * (21.0 / (2.0 * PI)).sqrt();
    let c30 = 0.25 * (7.0 / PI).sqrt();
    [
        c0,
        c1 * y,
        c1 * z,
        c1 * x,
        c2m2 * x * y,
        c2m1 * y * z,
        c20 * (3.0 * z2 - 1.0),
        c2m1 * x * z,
        c22 * (x2 - y2),
        c3m3 * y * (3.0 * x2 - y2),
        c3m2 * x * y * z,
        c3m1 * y * (5.0 * z2 - 1.0),
        c30 * z * (5.0 * z2 - 3.0),
        c3m1 * x * (5.0 * z2 - 1.0),
        c3m2 * 0.5 * z * (x2 - y2),
        c3m3 * x * (x2 - 3.0 * y2),
    ]
}

/// Values and unconstrained polynomial gradients (w.r.t. the components of
/// `u`, treated as independent) of the 16 real spherical harmonics.
pub fn real_sh_and_grad(u: Vec3) -> ([f64; 16], [Vec3; 16]) {
    let (x, y, z) = (u.x, u.y, u.z);
    let x2 = x * x;
    let y2 = y * y;
    let z2 = z * z;
    let c1 = (3.0 / (4.0 * PI)).sqrt();
    let c2m2 = 0.5 * (15.0 / PI).sqrt();
    let c2m1 = 0.5 * (15.0 / PI).sqrt();
    let c20 = 0.25 * (5.0 / PI).sqrt();
    let c22 = 0.25 * (15.0 / PI).sqrt();
    let c3m3 = 0.25 * (35.0 / (2.0 * PI)).sqrt();
    let c3m2 = 0.5 * (105.0 / PI).sqrt();
    let c3m1 = 0.25 * (21.0 / (2.0 * PI)).sqrt();
    let c30 = 0.25 * (7.0 / PI).sqrt();
    let values = real_sh(u);
    let grads = [
        Vec3::zero(),
        Vec3::new(0.0, c1, 0.0),
        Vec3::new(0.0, 0.0, c1),
        Vec3::new(c1, 0.0, 0.0),
        Vec3::new(c2m2 * y, c2m2 * x, 0.0),
        Vec3::new(0.0, c2m1 * z, c2m1 * y),
        Vec3::new(0.0, 0.0, c20 * 6.0 * z),
        Vec3::new(c2m1 * z, 0.0, c2m1 * x),
        Vec3::new(c22 * 2.0 * x, -c22 * 2.0 * y, 0.0),
        Vec3::new(c3m3 * 6.0 * x * y, c3m3 * (3.0 * x2 - 3.0 * y2), 0.0),
        Vec3::new(c3m2 * y * z, c3m2 * x * z, c3m2 * x * y),
        Vec3::new(0.0, c3m1 * (5.0 * z2 - 1.0), c3m1 * 10.0 * y * z),
        Vec3::new(0.0, 0.0, c30 * (15.0 * z2 - 3.0)),
        Vec3::new(c3m1 * (5.0 * z2 - 1.0), 0.0, c3m1 * 10.0 * x * z),
        Vec3::new(
            c3m2 * x * z,
            -c3m2 * y * z,
            c3m2 * 0.5 * (x2 - y2),
        ),
        Vec3::new(c3m3 * (3.0 * x2 - 3.0 * y2), -c3m3 * 6.0 * x * y, 0.0),
    ];
    (values, grads)
}

/// Chain a polynomial-representative gradient at the unit vector `u = r/|r|`
/// down to the Cartesian gradient w.r.t. `r`:
/// `dY/dr = (I - u u^T) g / |r|`.
#[inline]
pub fn unit_vector_chain(grad_at_unit: Vec3, u: Vec3, r_norm: f64) -> Vec3 {
    let radial = grad_at_unit.dot(u);
    (grad_at_unit - u * radial) * (1.0 / r_norm)
}

/// Symmetric 3x3 polynomial Hessian of one SH representative.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShHess {
    pub xx: f64,
    pub xy: f64,
    pub yy: f64,
    pub xz: f64,
    pub yz: f64,
    pub zz: f64,
}

impl ShHess {
    #[inline]
    pub fn mul_vec(&self, v: Vec3) -> Vec3 {
        Vec3::new(
            self.xx * v.x + self.xy * v.y + self.xz * v.z,
            self.xy * v.x + self.yy * v.y + self.yz * v.z,
            self.xz * v.x + self.yz * v.y + self.zz * v.z,
        )
    }
}

/// Polynomial second derivatives of the 16 representatives (the l <= 3
/// representatives are at most cubic, so the Hessians are linear in `u`).
pub fn real_sh_poly_hessians(u: Vec3) -> [ShHess; 16] {
    let (x, y, z) = (u.x, u.y, u.z);
    let c2m2 = 0.5 * (15.0 / PI).sqrt();
    let c2m1 = 0.5 * (15.0 / PI).sqrt();
    let c20 = 0.25 * (5.0 / PI).sqrt();
    let c22 = 0.25 * (15.0 / PI).sqrt();
    let c3m3 = 0.25 * (35.0 / (2.0 * PI)).sqrt();
    let c3m2 = 0.5 * (105.0 / PI).sqrt();
    let c3m1 = 0.25 * (21.0 / (2.0 * PI)).sqrt();
    let c30 = 0.25 * (7.0 / PI).sqrt();
    let mut h = [ShHess::default(); 16];
    // l = 0, 1: zero Hessians.
    // l = 2
    h[4].xy = c2m2; // xy
    h[5].yz = c2m1; // yz
    h[6].zz = 6.0 * c20; // 3z^2 - 1
    h[7].xz = c2m2; // xz
    h[8].xx = 2.0 * c22;
    h[8].yy = -2.0 * c22;
    // l = 3
    // Y(3,-3) = c (3x^2 y - y^3)
    h[9].xx = 6.0 * c3m3 * y;
    h[9].xy = 6.0 * c3m3 * x;
    h[9].yy = -6.0 * c3m3 * y;
    // Y(3,-2) = c x y z
    h[10].xy = c3m2 * z;
    h[10].xz = c3m2 * y;
    h[10].yz = c3m2 * x;
    // Y(3,-1) = c y (5z^2 - 1)
    h[11].yz = 10.0 * c3m1 * z;
    h[11].zz = 10.0 * c3m1 * y;
    // Y(3,0) = c z (5z^2 - 3)
    h[12].zz = 30.0 * c30 * z;
    // Y(3,1) = c x (5z^2 - 1)
    h[13].xz = 10.0 * c3m1 * z;
    h[13].zz = 10.0 * c3m1 * x;
    // Y(3,2) = c/2 z (x^2 - y^2)
    h[14].xx = c3m2 * z;
    h[14].yy = -c3m2 * z;
    h[14].xz = c3m2 * x;
    h[14].yz = -c3m2 * y;
    // Y(3,3) = c (x^3 - 3 x y^2)
    h[15].xx = 6.0 * c3m3 * x;
    h[15].xy = -6.0 * c3m3 * y;
    h[15].yy = -6.0 * c3m3 * x;
    h
}

/// Fully symmetric 3x3x3 polynomial THIRD derivative of one SH
/// representative, by its ten distinct components.
///
/// The `l <= 3` representatives are at most cubic, so every one of these is a
/// CONSTANT — [`real_sh_poly_thirds`] takes no argument, and `l <= 2` is
/// identically zero.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShThird {
    pub xxx: f64,
    pub xxy: f64,
    pub xxz: f64,
    pub xyy: f64,
    pub xyz: f64,
    pub xzz: f64,
    pub yyy: f64,
    pub yyz: f64,
    pub yzz: f64,
    pub zzz: f64,
}

impl ShThird {
    /// `(T[p, q])_i = sum_jk T_ijk p_j q_k`, using full index symmetry so each
    /// distinct component is written once.
    #[inline]
    pub fn mul_vecs(&self, p: Vec3, q: Vec3) -> Vec3 {
        let sx = p.x * q.y + p.y * q.x;
        let sy = p.x * q.z + p.z * q.x;
        let sz = p.y * q.z + p.z * q.y;
        Vec3::new(
            self.xxx * p.x * q.x
                + self.xxy * sx
                + self.xxz * sy
                + self.xyy * p.y * q.y
                + self.xyz * sz
                + self.xzz * p.z * q.z,
            self.xxy * p.x * q.x
                + self.xyy * sx
                + self.xyz * sy
                + self.yyy * p.y * q.y
                + self.yyz * sz
                + self.yzz * p.z * q.z,
            self.xxz * p.x * q.x
                + self.xyz * sx
                + self.xzz * sy
                + self.yyz * p.y * q.y
                + self.yzz * sz
                + self.zzz * p.z * q.z,
        )
    }
}

/// Polynomial third derivatives of the 16 representatives.
///
/// Read straight off [`real_sh_poly_hessians`], whose `l = 3` entries are
/// linear in `u`: each third-derivative component is the coefficient of the
/// corresponding Hessian entry.
pub fn real_sh_poly_thirds() -> [ShThird; 16] {
    let c3m3 = 0.25 * (35.0 / (2.0 * PI)).sqrt();
    let c3m2 = 0.5 * (105.0 / PI).sqrt();
    let c3m1 = 0.25 * (21.0 / (2.0 * PI)).sqrt();
    let c30 = 0.25 * (7.0 / PI).sqrt();
    let mut t = [ShThird::default(); 16];
    // l = 0, 1, 2: at most quadratic, so identically zero.
    // Y(3,-3) = c (3 x^2 y - y^3)
    t[9].xxy = 6.0 * c3m3;
    t[9].yyy = -6.0 * c3m3;
    // Y(3,-2) = c x y z
    t[10].xyz = c3m2;
    // Y(3,-1) = c y (5 z^2 - 1)
    t[11].yzz = 10.0 * c3m1;
    // Y(3,0) = c z (5 z^2 - 3)
    t[12].zzz = 30.0 * c30;
    // Y(3,1) = c x (5 z^2 - 1)
    t[13].xzz = 10.0 * c3m1;
    // Y(3,2) = (c/2) z (x^2 - y^2)
    t[14].xxz = c3m2;
    t[14].yyz = -c3m2;
    // Y(3,3) = c (x^3 - 3 x y^2)
    t[15].xxx = 6.0 * c3m3;
    t[15].xyy = -6.0 * c3m3;
    t
}

/// Directional SECOND derivative of the Cartesian gradient `dY/dr` — the
/// tangent of [`unit_vector_chain_tangent`] along a second direction.
///
/// Writing `rho = |r|`, `u = r/rho` and, for a direction `w`,
/// `rdot_w = u.w`, `udot_w = (w - u rdot_w)/rho`:
///
/// ```text
/// rddot_ab = udot_a . b                       (symmetric in a, b)
/// uddot_ab = -(udot_b rdot_a + udot_a rdot_b + u rddot_ab) / rho
/// G_a      = H udot_a
/// G_ab     = T[udot_a, udot_b] + H uddot_ab
/// N        = g - u (g.u)
/// N_ab     = G_ab - uddot_ab (g.u) - udot_a rad_b - udot_b rad_a - u rad_ab
/// J_ab     = N_ab/rho - (N_a rdot_b + N_b rdot_a + N rddot_ab)/rho^2
///            + 2 N rdot_a rdot_b / rho^3
/// ```
///
/// with `rad_w` and `rad_ab` the matching derivatives of `g.u`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn unit_vector_chain_second_tangent(
    grad_at_unit: Vec3,
    hess_at_unit: &ShHess,
    third: &ShThird,
    u: Vec3,
    r_norm: f64,
    a: Vec3,
    b: Vec3,
) -> Vec3 {
    let inv_r = 1.0 / r_norm;
    let (ra, rb) = (u.dot(a), u.dot(b));
    let ua = (a - u * ra) * inv_r;
    let ub = (b - u * rb) * inv_r;
    let rab = ua.dot(b);
    let uab = (ua * rb + ub * ra + u * rab) * (-inv_r);

    let ga = hess_at_unit.mul_vec(ua);
    let gb = hess_at_unit.mul_vec(ub);
    let gab = third.mul_vecs(ua, ub) + hess_at_unit.mul_vec(uab);

    let radial = grad_at_unit.dot(u);
    let rada = ga.dot(u) + grad_at_unit.dot(ua);
    let radb = gb.dot(u) + grad_at_unit.dot(ub);
    let radab = gab.dot(u) + ga.dot(ub) + gb.dot(ua) + grad_at_unit.dot(uab);

    let n = grad_at_unit - u * radial;
    let na = ga - ua * radial - u * rada;
    let nb = gb - ub * radial - u * radb;
    let nab = gab - uab * radial - ua * radb - ub * rada - u * radab;

    (nab * inv_r)
        - (na * rb + nb * ra + n * rab) * (inv_r * inv_r)
        + n * (2.0 * ra * rb * inv_r * inv_r * inv_r)
}

/// Directional second derivative of `Y(r-hat(r))`: the tangent of
/// [`unit_vector_chain`] along a Cartesian direction `v` of the edge vector.
/// Inputs are the polynomial gradient `g` and Hessian `hess` at `u`, with
/// `u = r/|r|`, `r_norm = |r|`. Returns `d/d eps [dY/dr] (r + eps v)`.
#[inline]
pub fn unit_vector_chain_tangent(
    grad_at_unit: Vec3,
    hess_at_unit: &ShHess,
    u: Vec3,
    r_norm: f64,
    v: Vec3,
) -> Vec3 {
    let r_dot = u.dot(v);
    let u_dot = (v - u * r_dot) * (1.0 / r_norm);
    let g_dot = hess_at_unit.mul_vec(u_dot);
    let radial = grad_at_unit.dot(u);
    let radial_dot = g_dot.dot(u) + grad_at_unit.dot(u_dot);
    // d/de [ (g - u (g.u)) / r ]
    ((g_dot - u_dot * radial - u * radial_dot) * r_norm
        - (grad_at_unit - u * radial) * r_dot)
        * (1.0 / (r_norm * r_norm))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The constant third-derivative table against the central difference of
    /// [`real_sh_poly_hessians`], component by component.
    ///
    /// The Hessians are linear in `u` for `l = 3`, so this is exact rather
    /// than approximate — any deviation past the FD floor is a transcription
    /// error in the table, which is the failure mode a hand-written tensor
    /// actually has.
    #[test]
    fn third_derivative_table_is_the_gradient_of_the_hessians() {
        let thirds = real_sh_poly_thirds();
        let h = 1.0e-5;
        for i in 0..12 {
            let u = quasi_random_unit(i);
            for (axis, dir) in [
                (0usize, Vec3::new(1.0, 0.0, 0.0)),
                (1, Vec3::new(0.0, 1.0, 0.0)),
                (2, Vec3::new(0.0, 0.0, 1.0)),
            ] {
                let hp = real_sh_poly_hessians(u + dir * h);
                let hm = real_sh_poly_hessians(u - dir * h);
                for k in 0..16 {
                    let t = &thirds[k];
                    // d(H_jl)/d(axis) for the six distinct Hessian entries.
                    let want = |jl: (usize, usize)| -> f64 {
                        let idx = |m: &ShHess, p: (usize, usize)| match p {
                            (0, 0) => m.xx,
                            (0, 1) | (1, 0) => m.xy,
                            (1, 1) => m.yy,
                            (0, 2) | (2, 0) => m.xz,
                            (1, 2) | (2, 1) => m.yz,
                            _ => m.zz,
                        };
                        (idx(&hp[k], jl) - idx(&hm[k], jl)) / (2.0 * h)
                    };
                    let got = |jl: (usize, usize)| -> f64 {
                        let mut s = [0usize; 3];
                        s[jl.0] += 1;
                        s[jl.1] += 1;
                        s[axis] += 1;
                        match (s[0], s[1], s[2]) {
                            (3, 0, 0) => t.xxx,
                            (2, 1, 0) => t.xxy,
                            (2, 0, 1) => t.xxz,
                            (1, 2, 0) => t.xyy,
                            (1, 1, 1) => t.xyz,
                            (1, 0, 2) => t.xzz,
                            (0, 3, 0) => t.yyy,
                            (0, 2, 1) => t.yyz,
                            (0, 1, 2) => t.yzz,
                            _ => t.zzz,
                        }
                    };
                    for jl in [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)] {
                        let (w, g) = (want(jl), got(jl));
                        assert!(
                            (w - g).abs() < 1.0e-6 * (1.0 + w.abs()),
                            "component {k}, d/d{axis} H{jl:?}: FD {w:.9e} vs table {g:.9e}"
                        );
                    }
                }
            }
        }
        // l <= 2 must be exactly zero, not merely small.
        for k in 0..9 {
            let t = thirds[k];
            for v in [
                t.xxx, t.xxy, t.xxz, t.xyy, t.xyz, t.xzz, t.yyy, t.yyz, t.yzz, t.zzz,
            ] {
                assert_eq!(v, 0.0, "component {k} is at most quadratic");
            }
        }
    }

    /// `unit_vector_chain_second_tangent` is the derivative of
    /// `unit_vector_chain_tangent`, over the whole projector chain (the
    /// `1/rho` scaling, the `u u^T` projector and the polynomial curvature all
    /// contribute), and it is symmetric in its two directions.
    #[test]
    fn unit_vector_chain_second_tangent_matches_finite_difference() {
        let thirds = real_sh_poly_thirds();
        let step = 1.0e-6;
        let mut worst: f64 = 0.0;
        let mut biggest: f64 = 0.0;
        for i in 0..10 {
            let dir = quasi_random_unit(i);
            let rho = 0.8 + 0.37 * (i as f64 % 4.0);
            let rvec = dir * rho;
            let a = quasi_random_unit(i + 3) * 1.3;
            let b = quasi_random_unit(i + 7) * 0.9;
            for k in 0..16 {
                let at = |r: Vec3| -> Vec3 {
                    let n = r.norm();
                    let u = r * (1.0 / n);
                    let (_, g) = real_sh_and_grad(u);
                    let hess = real_sh_poly_hessians(u);
                    unit_vector_chain_tangent(g[k], &hess[k], u, n, a)
                };
                let fd = (at(rvec + b * step) - at(rvec - b * step)) * (1.0 / (2.0 * step));
                let u = dir;
                let (_, g) = real_sh_and_grad(u);
                let hess = real_sh_poly_hessians(u);
                let analytic =
                    unit_vector_chain_second_tangent(g[k], &hess[k], &thirds[k], u, rho, a, b);
                for c in 0..3 {
                    let (x, y) = (
                        [analytic.x, analytic.y, analytic.z][c],
                        [fd.x, fd.y, fd.z][c],
                    );
                    biggest = biggest.max(x.abs());
                    worst = worst.max((x - y).abs() / (1.0 + x.abs().max(y.abs())));
                }
                // Symmetry in the two directions.
                let swapped =
                    unit_vector_chain_second_tangent(g[k], &hess[k], &thirds[k], u, rho, b, a);
                for (x, y) in [
                    (analytic.x, swapped.x),
                    (analytic.y, swapped.y),
                    (analytic.z, swapped.z),
                ] {
                    assert!(
                        (x - y).abs() <= 1.0e-12 * (1.0 + x.abs()),
                        "asymmetric: {x:.15e} vs {y:.15e}"
                    );
                }
            }
        }
        println!("unit_vector_chain_second_tangent: worst relative {worst:.3e}, max |value| {biggest:.3e}");
        assert!(worst < 2.0e-6, "worst relative deviation {worst:.3e}");
        assert!(biggest > 1.0, "sweep too flat to be a test: {biggest:.3e}");
    }

    fn rotation(axis: Vec3, angle: f64) -> impl Fn(Vec3) -> Vec3 {
        let u = axis * (1.0 / axis.norm());
        let (s, c) = angle.sin_cos();
        move |v: Vec3| v * c + u.cross(v) * s + u * (u.dot(v) * (1.0 - c))
    }

    fn quasi_random_unit(i: usize) -> Vec3 {
        // Deterministic direction sweep (no RNG dependency).
        let a = 0.7 + 0.61803398875 * i as f64;
        let b = 0.3 + 0.41421356237 * i as f64;
        let z = (a.sin() * 0.99).clamp(-0.99, 0.99);
        let phi = 2.0 * PI * (b - b.floor());
        let s = (1.0 - z * z).sqrt();
        Vec3::new(s * phi.cos(), s * phi.sin(), z)
    }

    #[test]
    fn orthonormality_by_quadrature() {
        // Lebedev-free brute force: uniform-ish product grid with sin(theta)
        // weights, enough for ~1e-4 quadrature accuracy on l <= 3.
        let ntheta = 96;
        let nphi = 192;
        let mut overlap = [[0.0_f64; 16]; 16];
        for it in 0..ntheta {
            let theta = PI * (it as f64 + 0.5) / ntheta as f64;
            let w = theta.sin() * (PI / ntheta as f64) * (2.0 * PI / nphi as f64);
            for ip in 0..nphi {
                let phi = 2.0 * PI * ip as f64 / nphi as f64;
                let u = Vec3::new(
                    theta.sin() * phi.cos(),
                    theta.sin() * phi.sin(),
                    theta.cos(),
                );
                let y = real_sh(u);
                for a in 0..16 {
                    for b in a..16 {
                        overlap[a][b] += w * y[a] * y[b];
                    }
                }
            }
        }
        for a in 0..16 {
            for b in a..16 {
                let expect = if a == b { 1.0 } else { 0.0 };
                assert!(
                    (overlap[a][b] - expect).abs() < 5.0e-4,
                    "<Y{a}|Y{b}> = {} (expected {expect})",
                    overlap[a][b]
                );
            }
        }
    }

    #[test]
    fn per_l_norm_is_rotation_invariant() {
        // Sum over M of Y_{l,M}(u)^2 must be direction-independent
        // (= (2l+1)/(4 pi)); this pins every relative normalization inside
        // each l block and is the equivariance property MACE relies on.
        for i in 0..24 {
            let u = quasi_random_unit(i);
            let y = real_sh(u);
            for l in 0..=3usize {
                let mut s = 0.0;
                for m in -(l as isize)..=(l as isize) {
                    s += y[sh_index(l, m)] * y[sh_index(l, m)];
                }
                let expect = (2.0 * l as f64 + 1.0) / (4.0 * PI);
                assert!(
                    (s - expect).abs() < 1.0e-12,
                    "l={l} u={u:?}: sum M Y^2 = {s} vs {expect}"
                );
            }
        }
    }

    #[test]
    fn addition_theorem_under_rotation() {
        // sum_M Y_{l,M}(R a) Y_{l,M}(R b) must equal sum_M Y_{l,M}(a) Y_{l,M}(b)
        // for any rotation R (it is P_l(a . b) up to a constant): a stronger
        // rotation-equivariance probe than the norm alone.
        let rot = rotation(Vec3::new(0.3, -1.1, 0.7), 1.234567);
        for i in 0..12 {
            let a = quasi_random_unit(i);
            let b = quasi_random_unit(i + 100);
            let ya = real_sh(a);
            let yb = real_sh(b);
            let yra = real_sh(rot(a));
            let yrb = real_sh(rot(b));
            for l in 0..=3usize {
                let (mut s0, mut s1) = (0.0, 0.0);
                for m in -(l as isize)..=(l as isize) {
                    s0 += ya[sh_index(l, m)] * yb[sh_index(l, m)];
                    s1 += yra[sh_index(l, m)] * yrb[sh_index(l, m)];
                }
                assert!(
                    (s0 - s1).abs() < 1.0e-12,
                    "l={l}: addition theorem broken: {s0} vs {s1}"
                );
            }
        }
    }

    #[test]
    fn chain_tangent_matches_finite_difference() {
        // d/d eps [dY/dr](r + eps v) against central FD of the analytic
        // first-derivative chain, for all 16 components.
        let r0 = Vec3::new(0.7, -1.1, 0.45);
        let v = Vec3::new(-0.3, 0.8, 0.55);
        let chain_at = |r: Vec3| -> Vec<Vec3> {
            let rn = r.norm();
            let u = r * (1.0 / rn);
            let (_, grads) = real_sh_and_grad(u);
            (0..16).map(|i| unit_vector_chain(grads[i], u, rn)).collect()
        };
        let rn0 = r0.norm();
        let u0 = r0 * (1.0 / rn0);
        let (_, grads0) = real_sh_and_grad(u0);
        let hess0 = real_sh_poly_hessians(u0);
        let eps = 1.0e-6;
        let plus = chain_at(r0 + v * eps);
        let minus = chain_at(r0 - v * eps);
        for i in 0..16 {
            let analytic = unit_vector_chain_tangent(grads0[i], &hess0[i], u0, rn0, v);
            let fd = (plus[i] - minus[i]) * (1.0 / (2.0 * eps));
            assert!(
                (analytic - fd).norm() < 1.0e-7 * (1.0 + fd.norm()),
                "component {i}: tangent {analytic:?} vs FD {fd:?}"
            );
        }
    }

    #[test]
    fn full_chain_gradient_matches_finite_difference() {
        let r0 = Vec3::new(0.8, -1.3, 0.55);
        let step = 1.0e-6;
        let value_at = |r: Vec3| {
            let u = r * (1.0 / r.norm());
            real_sh(u)
        };
        let u0 = r0 * (1.0 / r0.norm());
        let (_, grads_poly) = real_sh_and_grad(u0);
        for idx in 0..16 {
            let analytic = unit_vector_chain(grads_poly[idx], u0, r0.norm());
            for axis in 0..3 {
                let mut plus = r0;
                let mut minus = r0;
                match axis {
                    0 => {
                        plus.x += step;
                        minus.x -= step;
                    }
                    1 => {
                        plus.y += step;
                        minus.y -= step;
                    }
                    _ => {
                        plus.z += step;
                        minus.z -= step;
                    }
                }
                let fd = (value_at(plus)[idx] - value_at(minus)[idx]) / (2.0 * step);
                let ana = match axis {
                    0 => analytic.x,
                    1 => analytic.y,
                    _ => analytic.z,
                };
                assert!(
                    (fd - ana).abs() < 1.0e-8 * (1.0 + fd.abs()),
                    "component {idx} axis {axis}: analytic {ana:.9e} vs FD {fd:.9e}"
                );
            }
        }
    }
}
