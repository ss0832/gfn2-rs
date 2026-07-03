// SPDX-License-Identifier: GPL-3.0-or-later
use crate::basis::{AOBasisFunction, BasisSet, CartesianPower};
use crate::error::Result;
use crate::lattice::ImageOffset;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::image_translations;
use crate::system::PeriodicSystem;
use std::f64::consts::PI;

#[path = "integrals_second_derivatives.rs"]
mod second_derivatives;
pub(crate) use second_derivatives::{
    contracted_pair_with_second_derivatives, ContractedPairSecondDerivatives,
};

#[derive(Clone, Copy, Debug)]
pub struct IntegralOptions {
    /// AO image-sum cutoff in Bohr. Non-positive means the home image only.
    pub cutoff: f64,
    /// Drop AO image pairs whose Gaussian-product upper bound is below this threshold.
    /// Set to zero for an unscreened, distance-cutoff-only build.
    pub screening_threshold: f64,
}

impl Default for IntegralOptions {
    fn default() -> Self {
        Self {
            cutoff: 30.0,
            screening_threshold: 0.0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct IntegralMatrices {
    pub overlap: Matrix,
    pub dipole_x: Matrix,
    pub dipole_y: Matrix,
    pub dipole_z: Matrix,
    pub quad_xx: Matrix,
    pub quad_xy: Matrix,
    pub quad_yy: Matrix,
    pub quad_xz: Matrix,
    pub quad_yz: Matrix,
    pub quad_zz: Matrix,
}

impl IntegralMatrices {
    /// Build non-periodic/minimum-image AO moments. For periodic gamma-point sums,
    /// prefer `build_with_cutoff` so image contributions are included explicitly.
    pub fn build(system: &PeriodicSystem, basis: &BasisSet) -> Result<Self> {
        Self::build_with_cutoff(system, basis, 0.0)
    }

    /// Build AO overlap and origin-independent moment integrals with a simple
    /// distance cutoff and no Gaussian screening.
    pub fn build_with_cutoff(
        system: &PeriodicSystem,
        basis: &BasisSet,
        cutoff: f64,
    ) -> Result<Self> {
        Self::build_with_options(
            system,
            basis,
            IntegralOptions {
                cutoff,
                screening_threshold: 0.0,
            },
        )
    }

    /// Build AO overlap and origin-independent moment integrals.
    ///
    /// The dipole/quadrupole operator origin is the ket AO centre:
    /// D_{mu,nu}=<mu|r-R_nu|nu>. In periodic cells the ket basis function is
    /// explicitly translated over lattice images up to `cutoff`.
    ///
    /// `screening_threshold` applies a conservative contracted-Gaussian product
    /// bound before expensive primitive moment evaluation. This does not change
    /// any method parameter; it is a numerical cutoff for cost control.
    pub fn build_with_options(
        system: &PeriodicSystem,
        basis: &BasisSet,
        options: IntegralOptions,
    ) -> Result<Self> {
        let cutoff = options.cutoff;
        let screening_threshold = options.screening_threshold.max(0.0);
        let n = basis.len();
        let mut out = Self {
            overlap: Matrix::zeros(n, n),
            dipole_x: Matrix::zeros(n, n),
            dipole_y: Matrix::zeros(n, n),
            dipole_z: Matrix::zeros(n, n),
            quad_xx: Matrix::zeros(n, n),
            quad_xy: Matrix::zeros(n, n),
            quad_yy: Matrix::zeros(n, n),
            quad_xz: Matrix::zeros(n, n),
            quad_yz: Matrix::zeros(n, n),
            quad_zz: Matrix::zeros(n, n),
        };

        let images = if system.lattice.is_some() && cutoff > 0.0 {
            image_translations(system, cutoff)
        } else {
            vec![(ImageOffset::origin(), Vec3::zero())]
        };
        let cutoff2 = cutoff * cutoff;

        for i in 0..n {
            let ri = system.atoms[basis.aos[i].atom_index].position;
            for j in 0..n {
                let rj0 = system.atoms[basis.aos[j].atom_index].position;
                let mut s = 0.0;
                let mut dx = 0.0;
                let mut dy = 0.0;
                let mut dz = 0.0;
                let mut qxx = 0.0;
                let mut qxy = 0.0;
                let mut qyy = 0.0;
                let mut qxz = 0.0;
                let mut qyz = 0.0;
                let mut qzz = 0.0;
                for (_, translation) in &images {
                    let rj = rj0 + *translation;
                    if cutoff > 0.0 && (rj - ri).norm2() > cutoff2 {
                        continue;
                    }
                    if screening_threshold > 0.0
                        && contracted_pair_bound(&basis.aos[i], &basis.aos[j], ri, rj, 2)
                            < screening_threshold
                    {
                        continue;
                    }
                    let pair = contracted_pair(&basis.aos[i], &basis.aos[j], ri, rj);
                    s += pair.0;
                    dx += pair.1;
                    dy += pair.2;
                    dz += pair.3;
                    qxx += pair.4;
                    qxy += pair.5;
                    qyy += pair.6;
                    qxz += pair.7;
                    qyz += pair.8;
                    qzz += pair.9;
                }
                out.overlap[(i, j)] = s;
                out.dipole_x[(i, j)] = dx;
                out.dipole_y[(i, j)] = dy;
                out.dipole_z[(i, j)] = dz;
                out.quad_xx[(i, j)] = qxx;
                out.quad_xy[(i, j)] = qxy;
                out.quad_yy[(i, j)] = qyy;
                out.quad_xz[(i, j)] = qxz;
                out.quad_yz[(i, j)] = qyz;
                out.quad_zz[(i, j)] = qzz;
            }
        }
        Ok(out)
    }
}

/// Conservative magnitude bound for all contracted overlap/moment integrals up
/// to `max_extra_order` on the ket centre. It is intentionally loose: false
/// positives cost time, false negatives would change the result.
pub(crate) fn contracted_pair_bound(
    a: &AOBasisFunction,
    b: &AOBasisFunction,
    ca: Vec3,
    cb: Vec3,
    max_extra_order: usize,
) -> f64 {
    let r = (cb - ca).norm();
    let component_abs_a = a
        .components
        .iter()
        .map(|c| c.coefficient.abs())
        .sum::<f64>();
    let component_abs_b = b
        .components
        .iter()
        .map(|c| c.coefficient.abs())
        .sum::<f64>();
    let component_degree = a.components.first().map(|c| c.power.total()).unwrap_or(0)
        + b.components.first().map(|c| c.power.total()).unwrap_or(0);
    let coefficient_scale = component_abs_a * component_abs_b;
    if coefficient_scale == 0.0 {
        return 0.0;
    }
    let mut bound = 0.0;
    for pa in &a.primitives {
        for pb in &b.primitives {
            let p = pa.exponent + pb.exponent;
            if p <= 0.0 {
                continue;
            }
            let mu = pa.exponent * pb.exponent / p;
            let gaussian = (-mu * r * r).exp() * (PI / p).powf(1.5);
            let spread = (1.0 / p).sqrt();
            let polynomial = (1.0 + r + spread).powi((component_degree + max_extra_order) as i32);
            bound +=
                (pa.coefficient * pb.coefficient).abs() * coefficient_scale * gaussian * polynomial;
        }
    }
    bound
}

pub(crate) fn contracted_pair(
    a: &AOBasisFunction,
    b: &AOBasisFunction,
    ca: Vec3,
    cb: Vec3,
) -> (f64, f64, f64, f64, f64, f64, f64, f64, f64, f64) {
    let mut s = 0.0;
    let mut dx = 0.0;
    let mut dy = 0.0;
    let mut dz = 0.0;
    let mut qxx = 0.0;
    let mut qxy = 0.0;
    let mut qyy = 0.0;
    let mut qxz = 0.0;
    let mut qyz = 0.0;
    let mut qzz = 0.0;

    for pa in &a.primitives {
        for pb in &b.primitives {
            let pref = pa.coefficient * pb.coefficient;
            for ca_term in &a.components {
                for cb_term in &b.components {
                    let cfac = pref * ca_term.coefficient * cb_term.coefficient;
                    let ap = ca_term.power;
                    let bp = cb_term.power;
                    let m = primitive_moments_up_to_quadrupole(
                        ap,
                        bp,
                        pa.exponent,
                        pb.exponent,
                        ca,
                        cb,
                    );
                    s += cfac * m[0];
                    dx += cfac * m[1];
                    dy += cfac * m[2];
                    dz += cfac * m[3];
                    qxx += cfac * m[4];
                    qxy += cfac * m[5];
                    qyy += cfac * m[6];
                    qxz += cfac * m[7];
                    qyz += cfac * m[8];
                    qzz += cfac * m[9];
                }
            }
        }
    }
    (s, dx, dy, dz, qxx, qxy, qyy, qxz, qyz, qzz)
}

pub(crate) fn contracted_pair_with_derivatives(
    a: &AOBasisFunction,
    b: &AOBasisFunction,
    ca: Vec3,
    cb: Vec3,
) -> ([f64; 10], [Vec3; 10], [Vec3; 10]) {
    let mut moments = [0.0_f64; 10];
    let mut da = [Vec3::zero(); 10];
    let mut db = [Vec3::zero(); 10];

    for pa in &a.primitives {
        for pb in &b.primitives {
            let pref = pa.coefficient * pb.coefficient;
            for ca_term in &a.components {
                for cb_term in &b.components {
                    let cfac = pref * ca_term.coefficient * cb_term.coefficient;
                    let (m, d_bra, d_ket) = primitive_moments_derivatives_up_to_quadrupole(
                        ca_term.power,
                        cb_term.power,
                        pa.exponent,
                        pb.exponent,
                        ca,
                        cb,
                    );
                    for k in 0..10 {
                        moments[k] += cfac * m[k];
                        da[k] += d_bra[k] * cfac;
                        db[k] += d_ket[k] * cfac;
                    }
                }
            }
        }
    }
    (moments, da, db)
}

fn primitive_moments_up_to_quadrupole(
    pa: CartesianPower,
    pb: CartesianPower,
    alpha: f64,
    beta: f64,
    ca: Vec3,
    cb: Vec3,
) -> [f64; 10] {
    let mx = [
        moment_1d(pa.x, pb.x, alpha, beta, ca.x, cb.x),
        moment_1d(pa.x, pb.x + 1, alpha, beta, ca.x, cb.x),
        moment_1d(pa.x, pb.x + 2, alpha, beta, ca.x, cb.x),
    ];
    let my = [
        moment_1d(pa.y, pb.y, alpha, beta, ca.y, cb.y),
        moment_1d(pa.y, pb.y + 1, alpha, beta, ca.y, cb.y),
        moment_1d(pa.y, pb.y + 2, alpha, beta, ca.y, cb.y),
    ];
    let mz = [
        moment_1d(pa.z, pb.z, alpha, beta, ca.z, cb.z),
        moment_1d(pa.z, pb.z + 1, alpha, beta, ca.z, cb.z),
        moment_1d(pa.z, pb.z + 2, alpha, beta, ca.z, cb.z),
    ];
    [
        mx[0] * my[0] * mz[0],
        mx[1] * my[0] * mz[0],
        mx[0] * my[1] * mz[0],
        mx[0] * my[0] * mz[1],
        mx[2] * my[0] * mz[0],
        mx[1] * my[1] * mz[0],
        mx[0] * my[2] * mz[0],
        mx[1] * my[0] * mz[1],
        mx[0] * my[1] * mz[1],
        mx[0] * my[0] * mz[2],
    ]
}

fn primitive_moments_derivatives_up_to_quadrupole(
    pa: CartesianPower,
    pb: CartesianPower,
    alpha: f64,
    beta: f64,
    ca: Vec3,
    cb: Vec3,
) -> ([f64; 10], [Vec3; 10], [Vec3; 10]) {
    let max_ix = pa.x + 1;
    let max_iy = pa.y + 1;
    let max_iz = pa.z + 1;
    let max_jx = pb.x + 3;
    let max_jy = pb.y + 3;
    let max_jz = pb.z + 3;
    let mx = moment_1d_table(max_ix, max_jx, alpha, beta, ca.x, cb.x);
    let my = moment_1d_table(max_iy, max_jy, alpha, beta, ca.y, cb.y);
    let mz = moment_1d_table(max_iz, max_jz, alpha, beta, ca.z, cb.z);
    let extras = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [2, 0, 0],
        [1, 1, 0],
        [0, 2, 0],
        [1, 0, 1],
        [0, 1, 1],
        [0, 0, 2],
    ];

    let total = |ix: usize, iy: usize, iz: usize, jx: usize, jy: usize, jz: usize| -> f64 {
        moment_1d_get(&mx, max_jx, ix, jx)
            * moment_1d_get(&my, max_jy, iy, jy)
            * moment_1d_get(&mz, max_jz, iz, jz)
    };

    let mut moments = [0.0_f64; 10];
    let mut da = [Vec3::zero(); 10];
    let mut db = [Vec3::zero(); 10];
    for (k, extra) in extras.iter().enumerate() {
        let jx = pb.x + extra[0];
        let jy = pb.y + extra[1];
        let jz = pb.z + extra[2];
        moments[k] = total(pa.x, pa.y, pa.z, jx, jy, jz);

        let dax = 2.0 * alpha * total(pa.x + 1, pa.y, pa.z, jx, jy, jz)
            - if pa.x > 0 {
                (pa.x as f64) * total(pa.x - 1, pa.y, pa.z, jx, jy, jz)
            } else {
                0.0
            };
        let day = 2.0 * alpha * total(pa.x, pa.y + 1, pa.z, jx, jy, jz)
            - if pa.y > 0 {
                (pa.y as f64) * total(pa.x, pa.y - 1, pa.z, jx, jy, jz)
            } else {
                0.0
            };
        let daz = 2.0 * alpha * total(pa.x, pa.y, pa.z + 1, jx, jy, jz)
            - if pa.z > 0 {
                (pa.z as f64) * total(pa.x, pa.y, pa.z - 1, jx, jy, jz)
            } else {
                0.0
            };
        da[k] = Vec3::new(dax, day, daz);

        let dbx = 2.0 * beta * total(pa.x, pa.y, pa.z, jx + 1, jy, jz)
            - if jx > 0 {
                (jx as f64) * total(pa.x, pa.y, pa.z, jx - 1, jy, jz)
            } else {
                0.0
            };
        let dby = 2.0 * beta * total(pa.x, pa.y, pa.z, jx, jy + 1, jz)
            - if jy > 0 {
                (jy as f64) * total(pa.x, pa.y, pa.z, jx, jy - 1, jz)
            } else {
                0.0
            };
        let dbz = 2.0 * beta * total(pa.x, pa.y, pa.z, jx, jy, jz + 1)
            - if jz > 0 {
                (jz as f64) * total(pa.x, pa.y, pa.z, jx, jy, jz - 1)
            } else {
                0.0
            };
        db[k] = Vec3::new(dbx, dby, dbz);
    }
    (moments, da, db)
}

fn moment_1d_table(max_i: usize, max_j: usize, alpha: f64, beta: f64, a: f64, b: f64) -> Vec<f64> {
    let mut out = vec![0.0_f64; (max_i + 1) * (max_j + 1)];
    for i in 0..=max_i {
        for j in 0..=max_j {
            out[i * (max_j + 1) + j] = moment_1d(i, j, alpha, beta, a, b);
        }
    }
    out
}

#[inline]
fn moment_1d_get(table: &[f64], max_j: usize, i: usize, j: usize) -> f64 {
    table[i * (max_j + 1) + j]
}

fn moment_1d(ia: usize, jb_total: usize, alpha: f64, beta: f64, a: f64, b: f64) -> f64 {
    let p = alpha + beta;
    let product_center = (alpha * a + beta * b) / p;
    let pa = product_center - a;
    let pb = product_center - b;
    let kab = (-alpha * beta / p * (a - b) * (a - b)).exp();
    let mut sum = 0.0;
    for u in 0..=ia {
        let ca = binom(ia, u) * pa.powi((ia - u) as i32);
        for v in 0..=jb_total {
            let cb = binom(jb_total, v) * pb.powi((jb_total - v) as i32);
            sum += ca * cb * even_gaussian_moment(u + v, p);
        }
    }
    kab * sum
}

fn even_gaussian_moment(n: usize, p: f64) -> f64 {
    if n % 2 == 1 {
        return 0.0;
    }
    if n == 0 {
        return (PI / p).sqrt();
    }
    let m = n / 2;
    odd_double_factorial(2 * m - 1) * PI.sqrt() / (2.0_f64.powi(m as i32) * p.powf(m as f64 + 0.5))
}

fn odd_double_factorial(n: usize) -> f64 {
    if n == 0 || n == 1 {
        return 1.0;
    }
    let mut prod = 1.0;
    let mut k = n;
    while k > 1 {
        prod *= k as f64;
        k -= 2;
    }
    prod
}

fn binom(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut out = 1.0;
    for i in 0..k {
        out *= (n - i) as f64 / (i + 1) as f64;
    }
    out
}
