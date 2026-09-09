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

/// Overlap + ket-centred moment integrals of one contracted AO pair together
/// with their SLATER-EXPONENT derivatives `d/d zeta_bra` and `d/d zeta_ket`.
///
/// The STO-nG chain is exact: every primitive exponent scales as
/// `alpha_p = a_p zeta^2` (`d alpha/d zeta = 2 alpha / zeta`) and every
/// normalized contraction coefficient as `c_p ~ alpha_p^{3/4 + l/2}`
/// (`d ln c/d zeta = (l + 3/2)/zeta`), so
///
/// `d I/d zeta_bra = sum_pq c_p c_q [ (l_a + 3/2)/zeta_a * g_pq
///                    - (2 alpha_p / zeta_a) * <r_A^2-inserted g_pq> ]`
///
/// with the `r_A^2` insertion realized exactly as bra Cartesian powers raised
/// by two per axis (and the ket-side mirror about the ket centre, where the
/// moment operator also lives). Normalization consistency:
/// `d <chi|chi>/d zeta = 0` holds analytically.
pub(crate) fn contracted_pair_with_exponent_derivatives(
    a: &AOBasisFunction,
    b: &AOBasisFunction,
    ca: Vec3,
    cb: Vec3,
) -> ([f64; 10], [f64; 10], [f64; 10]) {
    let mut moments = [0.0_f64; 10];
    let mut dza = [0.0_f64; 10];
    let mut dzb = [0.0_f64; 10];
    let la = a
        .components
        .first()
        .map(|c| c.power.total())
        .unwrap_or(0) as f64;
    let lb = b
        .components
        .first()
        .map(|c| c.power.total())
        .unwrap_or(0) as f64;
    let zeta_a = a.slater;
    let zeta_b = b.slater;
    let dlnc_a = (la + 1.5) / zeta_a;
    let dlnc_b = (lb + 1.5) / zeta_b;
    for pa in &a.primitives {
        for pb in &b.primitives {
            let pref = pa.coefficient * pb.coefficient;
            let dalpha_a = 2.0 * pa.exponent / zeta_a;
            let dalpha_b = 2.0 * pb.exponent / zeta_b;
            for ca_term in &a.components {
                for cb_term in &b.components {
                    let cfac = pref * ca_term.coefficient * cb_term.coefficient;
                    let (m, r2a, r2b) = primitive_moments_r2_up_to_quadrupole(
                        ca_term.power,
                        cb_term.power,
                        pa.exponent,
                        pb.exponent,
                        ca,
                        cb,
                    );
                    for k in 0..10 {
                        moments[k] += cfac * m[k];
                        dza[k] += cfac * (dlnc_a * m[k] - dalpha_a * r2a[k]);
                        dzb[k] += cfac * (dlnc_b * m[k] - dalpha_b * r2b[k]);
                    }
                }
            }
        }
    }
    (moments, dza, dzb)
}

/// Overlap + ket-centred moment integrals of one contracted AO pair with the
/// JOINT Slater-exponent x nuclear-position second derivatives, plus every
/// first derivative they are built from.
///
/// Field naming: `bra`/`ket` are the two AO CENTRES (the ket centre also
/// carries the moment operator's reference point, exactly as in
/// [`contracted_pair_with_derivatives`]), `za`/`zb` the two Slater exponents.
#[derive(Clone, Debug)]
pub(crate) struct ExponentPositionDerivatives {
    /// The 10 moments — bit-identical to [`contracted_pair`].
    pub moments: [f64; 10],
    /// `d/d zeta_bra`, `d/d zeta_ket` — bit-identical to
    /// [`contracted_pair_with_exponent_derivatives`].
    pub dza: [f64; 10],
    pub dzb: [f64; 10],
    /// `d/d R_bra`, `d/d R_ket` — bit-identical to
    /// [`contracted_pair_with_derivatives`].
    pub dbra: [Vec3; 10],
    pub dket: [Vec3; 10],
    /// `d2 / d zeta_bra d R_bra` and `d2 / d zeta_bra d R_ket`.
    pub dza_dbra: [Vec3; 10],
    pub dza_dket: [Vec3; 10],
    /// `d2 / d zeta_ket d R_bra` and `d2 / d zeta_ket d R_ket`.
    pub dzb_dbra: [Vec3; 10],
    pub dzb_dket: [Vec3; 10],
}

impl ExponentPositionDerivatives {
    fn zeros() -> Self {
        Self {
            moments: [0.0; 10],
            dza: [0.0; 10],
            dzb: [0.0; 10],
            dbra: [Vec3::zero(); 10],
            dket: [Vec3::zero(); 10],
            dza_dbra: [Vec3::zero(); 10],
            dza_dket: [Vec3::zero(); 10],
            dzb_dbra: [Vec3::zero(); 10],
            dzb_dket: [Vec3::zero(); 10],
        }
    }
}

/// [`contracted_pair_with_exponent_derivatives`] and
/// [`contracted_pair_with_derivatives`] evaluated together, plus their MIXED
/// second derivatives.
///
/// The two operations act on disjoint parts of the primitive integral, which
/// is what makes the joint object a plain product rule rather than a new
/// engine:
///
/// * the STO-nG exponent chain multiplies by the position-INDEPENDENT scalars
///   `d ln c/d zeta = (l + 3/2)/zeta` and `d alpha/d zeta = 2 alpha/zeta`, and
///   replaces the moment by its `r_A^2` / `r_B^2`-inserted twin;
/// * the position chain raises/lowers the Cartesian powers of the SAME 1-D
///   moment ladder (`d/dA_x = 2 alpha M(i+1) - i M(i-1)`), and the `r_A^2` /
///   `r_B^2` insertions ride along because each is centred on the centre being
///   differentiated (so its powers simply join the ladder index).
///
/// Hence `d2 I/(d zeta_a d A) = dlnc_a dI/dA - dalpha_a d<r_A^2 I>/dA`, and
/// likewise for the three remaining combinations. The 1-D tables are padded by
/// `+3` (bra: `r_A^2` insertion plus one raise) and `+5` (ket: moment order,
/// `r_B^2` insertion, one raise) so every lookup below is in range.
pub(crate) fn contracted_pair_with_exponent_and_position_derivatives(
    a: &AOBasisFunction,
    b: &AOBasisFunction,
    ca: Vec3,
    cb: Vec3,
) -> ExponentPositionDerivatives {
    let mut out = ExponentPositionDerivatives::zeros();
    let la = a
        .components
        .first()
        .map(|c| c.power.total())
        .unwrap_or(0) as f64;
    let lb = b
        .components
        .first()
        .map(|c| c.power.total())
        .unwrap_or(0) as f64;
    let zeta_a = a.slater;
    let zeta_b = b.slater;
    let dlnc_a = (la + 1.5) / zeta_a;
    let dlnc_b = (lb + 1.5) / zeta_b;
    for pa in &a.primitives {
        for pb in &b.primitives {
            let pref = pa.coefficient * pb.coefficient;
            let dalpha_a = 2.0 * pa.exponent / zeta_a;
            let dalpha_b = 2.0 * pb.exponent / zeta_b;
            for ca_term in &a.components {
                for cb_term in &b.components {
                    let cfac = pref * ca_term.coefficient * cb_term.coefficient;
                    let p = primitive_moments_r2_position_up_to_quadrupole(
                        ca_term.power,
                        cb_term.power,
                        pa.exponent,
                        pb.exponent,
                        ca,
                        cb,
                    );
                    for k in 0..10 {
                        out.moments[k] += cfac * p.m[k];
                        out.dza[k] += cfac * (dlnc_a * p.m[k] - dalpha_a * p.r2a[k]);
                        out.dzb[k] += cfac * (dlnc_b * p.m[k] - dalpha_b * p.r2b[k]);
                        out.dbra[k] += p.dm_bra[k] * cfac;
                        out.dket[k] += p.dm_ket[k] * cfac;
                        out.dza_dbra[k] +=
                            (p.dm_bra[k] * dlnc_a - p.dr2a_bra[k] * dalpha_a) * cfac;
                        out.dza_dket[k] +=
                            (p.dm_ket[k] * dlnc_a - p.dr2a_ket[k] * dalpha_a) * cfac;
                        out.dzb_dbra[k] +=
                            (p.dm_bra[k] * dlnc_b - p.dr2b_bra[k] * dalpha_b) * cfac;
                        out.dzb_dket[k] +=
                            (p.dm_ket[k] * dlnc_b - p.dr2b_ket[k] * dalpha_b) * cfac;
                    }
                }
            }
        }
    }
    out
}

/// Overlap + ket-centred moment integrals of one contracted AO pair with the
/// SECOND Slater-exponent derivatives.
#[derive(Clone, Debug)]
pub(crate) struct SecondExponentDerivatives {
    /// The 10 moments — bit-identical to [`contracted_pair`]. Kept so the
    /// module test can pin the shared ladder against the production routines;
    /// the `shell.exp` Hessian family reads its moments and first exponent
    /// derivatives from
    /// [`contracted_pair_with_exponent_and_position_derivatives`] instead.
    #[allow(dead_code)]
    pub moments: [f64; 10],
    /// First derivatives — bit-identical to
    /// [`contracted_pair_with_exponent_derivatives`]; see `moments`.
    #[allow(dead_code)]
    pub dza: [f64; 10],
    #[allow(dead_code)]
    pub dzb: [f64; 10],
    /// `d2/d zeta_bra^2`, `d2/d zeta_bra d zeta_ket`, `d2/d zeta_ket^2`.
    pub dzaa: [f64; 10],
    pub dzab: [f64; 10],
    pub dzbb: [f64; 10],
}

/// Second Slater-exponent derivatives of the overlap/moment integrals.
///
/// Continuing the STO-nG chain of
/// [`contracted_pair_with_exponent_derivatives`]: with
/// `A = d ln c/d zeta = (l + 3/2)/zeta` (so `dA/d zeta = -A/zeta`) and
/// `s = d alpha/d zeta = 2 alpha/zeta` (so `ds/d zeta = s/zeta`), and using
/// `dg/d alpha = -<r_A^2 g>`, `d2g/d alpha^2 = <r_A^4 g>`,
/// `d2g/d alpha d beta = <r_A^2 r_B^2 g>`, one primitive term `f = c(zeta) g`
/// gives
///
/// ```text
/// d2f/d zeta_a^2      = c [ (A_a^2 - A_a/z_a) g - (2 A_a + 1/z_a) s <r_A^2>
///                           + s^2 <r_A^4> ]
/// d2f/d z_a d z_b     = c [ A_a A_b g - A_b s <r_A^2> - A_a t <r_B^2>
///                           + s t <r_A^2 r_B^2> ]
/// ```
///
/// and the `zeta_b` mirror. The `r^2`/`r^4` insertions are again exact
/// Cartesian power raises on the padded 1-D moment ladder (bra `+4`, ket
/// `+6`), each centred on the centre whose exponent is being differentiated.
pub(crate) fn contracted_pair_with_second_exponent_derivatives(
    a: &AOBasisFunction,
    b: &AOBasisFunction,
    ca: Vec3,
    cb: Vec3,
) -> SecondExponentDerivatives {
    let mut out = SecondExponentDerivatives {
        moments: [0.0; 10],
        dza: [0.0; 10],
        dzb: [0.0; 10],
        dzaa: [0.0; 10],
        dzab: [0.0; 10],
        dzbb: [0.0; 10],
    };
    let la = a
        .components
        .first()
        .map(|c| c.power.total())
        .unwrap_or(0) as f64;
    let lb = b
        .components
        .first()
        .map(|c| c.power.total())
        .unwrap_or(0) as f64;
    let zeta_a = a.slater;
    let zeta_b = b.slater;
    let dlnc_a = (la + 1.5) / zeta_a;
    let dlnc_b = (lb + 1.5) / zeta_b;
    // The `c''/c` and `ds/d zeta` coefficients of the expansion above.
    let caa = dlnc_a * dlnc_a - dlnc_a / zeta_a;
    let cbb = dlnc_b * dlnc_b - dlnc_b / zeta_b;
    let mix_a = 2.0 * dlnc_a + 1.0 / zeta_a;
    let mix_b = 2.0 * dlnc_b + 1.0 / zeta_b;
    for pa in &a.primitives {
        for pb in &b.primitives {
            let pref = pa.coefficient * pb.coefficient;
            let s = 2.0 * pa.exponent / zeta_a;
            let t = 2.0 * pb.exponent / zeta_b;
            for ca_term in &a.components {
                for cb_term in &b.components {
                    let cfac = pref * ca_term.coefficient * cb_term.coefficient;
                    let p = primitive_moments_r4_up_to_quadrupole(
                        ca_term.power,
                        cb_term.power,
                        pa.exponent,
                        pb.exponent,
                        ca,
                        cb,
                    );
                    for k in 0..10 {
                        out.moments[k] += cfac * p.m[k];
                        out.dza[k] += cfac * (dlnc_a * p.m[k] - s * p.r2a[k]);
                        out.dzb[k] += cfac * (dlnc_b * p.m[k] - t * p.r2b[k]);
                        out.dzaa[k] += cfac
                            * (caa * p.m[k] - mix_a * s * p.r2a[k] + s * s * p.r4a[k]);
                        out.dzbb[k] += cfac
                            * (cbb * p.m[k] - mix_b * t * p.r2b[k] + t * t * p.r4b[k]);
                        out.dzab[k] += cfac
                            * (dlnc_a * dlnc_b * p.m[k] - dlnc_b * s * p.r2a[k]
                                - dlnc_a * t * p.r2b[k]
                                + s * t * p.r2ab[k]);
                    }
                }
            }
        }
    }
    out
}

/// One primitive Cartesian pair's moment ladder with the `r_A^2`, `r_B^2`,
/// `r_A^4`, `r_B^4` and `r_A^2 r_B^2` insertions.
struct PrimitiveR4Moments {
    m: [f64; 10],
    r2a: [f64; 10],
    r2b: [f64; 10],
    r4a: [f64; 10],
    r4b: [f64; 10],
    r2ab: [f64; 10],
}

fn primitive_moments_r4_up_to_quadrupole(
    pa: CartesianPower,
    pb: CartesianPower,
    alpha: f64,
    beta: f64,
    ca: Vec3,
    cb: Vec3,
) -> PrimitiveR4Moments {
    // bra: Cartesian power + `r_A^4` insertion (+4).
    let max_ix = pa.x + 4;
    let max_iy = pa.y + 4;
    let max_iz = pa.z + 4;
    // ket: Cartesian power + moment order (<= 2) + `r_B^4` insertion (+4).
    let max_jx = pb.x + 6;
    let max_jy = pb.y + 6;
    let max_jz = pb.z + 6;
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
    let mut out = PrimitiveR4Moments {
        m: [0.0; 10],
        r2a: [0.0; 10],
        r2b: [0.0; 10],
        r4a: [0.0; 10],
        r4b: [0.0; 10],
        r2ab: [0.0; 10],
    };
    // Per-axis power offsets of an `r^2` insertion, used for both centres.
    const AXES: [[usize; 3]; 3] = [[2, 0, 0], [0, 2, 0], [0, 0, 2]];
    for (k, extra) in extras.iter().enumerate() {
        let (jx, jy, jz) = (pb.x + extra[0], pb.y + extra[1], pb.z + extra[2]);
        let (ix, iy, iz) = (pa.x, pa.y, pa.z);
        out.m[k] = total(ix, iy, iz, jx, jy, jz);
        for u in AXES {
            out.r2a[k] += total(ix + u[0], iy + u[1], iz + u[2], jx, jy, jz);
            out.r2b[k] += total(ix, iy, iz, jx + u[0], jy + u[1], jz + u[2]);
            for v in AXES {
                // (x^2 + y^2 + z^2)^2 expands to the full 3x3 axis product.
                out.r4a[k] += total(
                    ix + u[0] + v[0],
                    iy + u[1] + v[1],
                    iz + u[2] + v[2],
                    jx,
                    jy,
                    jz,
                );
                out.r4b[k] += total(
                    ix,
                    iy,
                    iz,
                    jx + u[0] + v[0],
                    jy + u[1] + v[1],
                    jz + u[2] + v[2],
                );
                out.r2ab[k] += total(
                    ix + u[0],
                    iy + u[1],
                    iz + u[2],
                    jx + v[0],
                    jy + v[1],
                    jz + v[2],
                );
            }
        }
    }
    out
}

/// One primitive Cartesian pair's moment / `r_A^2` / `r_B^2` ladder together
/// with the bra- and ket-centre position derivatives of all three.
struct PrimitiveExponentPositionMoments {
    m: [f64; 10],
    r2a: [f64; 10],
    r2b: [f64; 10],
    dm_bra: [Vec3; 10],
    dm_ket: [Vec3; 10],
    dr2a_bra: [Vec3; 10],
    dr2a_ket: [Vec3; 10],
    dr2b_bra: [Vec3; 10],
    dr2b_ket: [Vec3; 10],
}

fn primitive_moments_r2_position_up_to_quadrupole(
    pa: CartesianPower,
    pb: CartesianPower,
    alpha: f64,
    beta: f64,
    ca: Vec3,
    cb: Vec3,
) -> PrimitiveExponentPositionMoments {
    // bra powers: Cartesian power + `r_A^2` insertion (+2) + one raise (+1).
    let max_ix = pa.x + 3;
    let max_iy = pa.y + 3;
    let max_iz = pa.z + 3;
    // ket powers: Cartesian power + moment order (<= 2) + `r_B^2` insertion
    // (+2) + one raise (+1).
    let max_jx = pb.x + 5;
    let max_jy = pb.y + 5;
    let max_jz = pb.z + 5;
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
    // `d/dA = 2 alpha M(i+1) - i M(i-1)` per axis (bra), and the ket mirror
    // with the FULL ket power (Cartesian + moment order + any insertion), which
    // is what makes the moving moment reference centre come out right.
    let d_bra = |ix: usize, iy: usize, iz: usize, jx: usize, jy: usize, jz: usize| -> Vec3 {
        let dx = 2.0 * alpha * total(ix + 1, iy, iz, jx, jy, jz)
            - if ix > 0 {
                (ix as f64) * total(ix - 1, iy, iz, jx, jy, jz)
            } else {
                0.0
            };
        let dy = 2.0 * alpha * total(ix, iy + 1, iz, jx, jy, jz)
            - if iy > 0 {
                (iy as f64) * total(ix, iy - 1, iz, jx, jy, jz)
            } else {
                0.0
            };
        let dz = 2.0 * alpha * total(ix, iy, iz + 1, jx, jy, jz)
            - if iz > 0 {
                (iz as f64) * total(ix, iy, iz - 1, jx, jy, jz)
            } else {
                0.0
            };
        Vec3::new(dx, dy, dz)
    };
    let d_ket = |ix: usize, iy: usize, iz: usize, jx: usize, jy: usize, jz: usize| -> Vec3 {
        let dx = 2.0 * beta * total(ix, iy, iz, jx + 1, jy, jz)
            - if jx > 0 {
                (jx as f64) * total(ix, iy, iz, jx - 1, jy, jz)
            } else {
                0.0
            };
        let dy = 2.0 * beta * total(ix, iy, iz, jx, jy + 1, jz)
            - if jy > 0 {
                (jy as f64) * total(ix, iy, iz, jx, jy - 1, jz)
            } else {
                0.0
            };
        let dz = 2.0 * beta * total(ix, iy, iz, jx, jy, jz + 1)
            - if jz > 0 {
                (jz as f64) * total(ix, iy, iz, jx, jy, jz - 1)
            } else {
                0.0
            };
        Vec3::new(dx, dy, dz)
    };
    let mut out = PrimitiveExponentPositionMoments {
        m: [0.0; 10],
        r2a: [0.0; 10],
        r2b: [0.0; 10],
        dm_bra: [Vec3::zero(); 10],
        dm_ket: [Vec3::zero(); 10],
        dr2a_bra: [Vec3::zero(); 10],
        dr2a_ket: [Vec3::zero(); 10],
        dr2b_bra: [Vec3::zero(); 10],
        dr2b_ket: [Vec3::zero(); 10],
    };
    for (k, extra) in extras.iter().enumerate() {
        let jx = pb.x + extra[0];
        let jy = pb.y + extra[1];
        let jz = pb.z + extra[2];
        out.m[k] = total(pa.x, pa.y, pa.z, jx, jy, jz);
        out.dm_bra[k] = d_bra(pa.x, pa.y, pa.z, jx, jy, jz);
        out.dm_ket[k] = d_ket(pa.x, pa.y, pa.z, jx, jy, jz);
        out.r2a[k] = total(pa.x + 2, pa.y, pa.z, jx, jy, jz)
            + total(pa.x, pa.y + 2, pa.z, jx, jy, jz)
            + total(pa.x, pa.y, pa.z + 2, jx, jy, jz);
        out.dr2a_bra[k] = d_bra(pa.x + 2, pa.y, pa.z, jx, jy, jz)
            + d_bra(pa.x, pa.y + 2, pa.z, jx, jy, jz)
            + d_bra(pa.x, pa.y, pa.z + 2, jx, jy, jz);
        out.dr2a_ket[k] = d_ket(pa.x + 2, pa.y, pa.z, jx, jy, jz)
            + d_ket(pa.x, pa.y + 2, pa.z, jx, jy, jz)
            + d_ket(pa.x, pa.y, pa.z + 2, jx, jy, jz);
        out.r2b[k] = total(pa.x, pa.y, pa.z, jx + 2, jy, jz)
            + total(pa.x, pa.y, pa.z, jx, jy + 2, jz)
            + total(pa.x, pa.y, pa.z, jx, jy, jz + 2);
        out.dr2b_bra[k] = d_bra(pa.x, pa.y, pa.z, jx + 2, jy, jz)
            + d_bra(pa.x, pa.y, pa.z, jx, jy + 2, jz)
            + d_bra(pa.x, pa.y, pa.z, jx, jy, jz + 2);
        out.dr2b_ket[k] = d_ket(pa.x, pa.y, pa.z, jx + 2, jy, jz)
            + d_ket(pa.x, pa.y, pa.z, jx, jy + 2, jz)
            + d_ket(pa.x, pa.y, pa.z, jx, jy, jz + 2);
    }
    out
}

/// One primitive Cartesian pair's 10 moments plus the same 10 moments with an
/// `r_A^2` (bra-centred) and `r_B^2` (ket-centred) factor inserted.
fn primitive_moments_r2_up_to_quadrupole(
    pa: CartesianPower,
    pb: CartesianPower,
    alpha: f64,
    beta: f64,
    ca: Vec3,
    cb: Vec3,
) -> ([f64; 10], [f64; 10], [f64; 10]) {
    let max_ix = pa.x + 2;
    let max_iy = pa.y + 2;
    let max_iz = pa.z + 2;
    // ket 1D powers combine the Cartesian power, the moment order (<= 2) and
    // the r_B^2 insertion (+2).
    let max_jx = pb.x + 4;
    let max_jy = pb.y + 4;
    let max_jz = pb.z + 4;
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
    let mut r2a = [0.0_f64; 10];
    let mut r2b = [0.0_f64; 10];
    for (k, extra) in extras.iter().enumerate() {
        let jx = pb.x + extra[0];
        let jy = pb.y + extra[1];
        let jz = pb.z + extra[2];
        moments[k] = total(pa.x, pa.y, pa.z, jx, jy, jz);
        r2a[k] = total(pa.x + 2, pa.y, pa.z, jx, jy, jz)
            + total(pa.x, pa.y + 2, pa.z, jx, jy, jz)
            + total(pa.x, pa.y, pa.z + 2, jx, jy, jz);
        r2b[k] = total(pa.x, pa.y, pa.z, jx + 2, jy, jz)
            + total(pa.x, pa.y, pa.z, jx, jy + 2, jz)
            + total(pa.x, pa.y, pa.z, jx, jy, jz + 2);
    }
    (moments, r2a, r2b)
}

fn primitive_moments_up_to_quadrupole(
    pa: CartesianPower,
    pb: CartesianPower,
    alpha: f64,
    beta: f64,
    ca: Vec3,
    cb: Vec3,
) -> [f64; 10] {
    // One axis context per Cartesian direction, shared by the three moment
    // orders (bit-identical to nine independent `moment_1d` calls).
    let axis_x = Moment1dAxis::new(alpha, beta, ca.x, cb.x, pa.x + pb.x + 2);
    let axis_y = Moment1dAxis::new(alpha, beta, ca.y, cb.y, pa.y + pb.y + 2);
    let axis_z = Moment1dAxis::new(alpha, beta, ca.z, cb.z, pa.z + pb.z + 2);
    let mx = [
        axis_x.moment(pa.x, pb.x),
        axis_x.moment(pa.x, pb.x + 1),
        axis_x.moment(pa.x, pb.x + 2),
    ];
    let my = [
        axis_y.moment(pa.y, pb.y),
        axis_y.moment(pa.y, pb.y + 1),
        axis_y.moment(pa.y, pb.y + 2),
    ];
    let mz = [
        axis_z.moment(pa.z, pb.z),
        axis_z.moment(pa.z, pb.z + 1),
        axis_z.moment(pa.z, pb.z + 2),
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

/// Cached size of the per-axis even-Gaussian-moment table. Covers
/// `ia + jb <= 23`, i.e. far beyond the `l <= 2` (plus the `r^2`/derivative
/// power raises) any GFN2 basis reaches; larger requests transparently fall
/// back to evaluating [`even_gaussian_moment`] on the spot.
const MOMENT_EGM_MAX: usize = 24;

/// The parts of the 1-D Gaussian moment integral that depend only on the
/// PRIMITIVE PAIR and the axis, not on the Cartesian powers `(i, j)`.
///
/// The naive form recomputes the Gaussian product centre, the `K_ab`
/// prefactor (one `exp`) and every `even_gaussian_moment` (one `powf` each)
/// inside the power loops, so a `(max_i + 1) x (max_j + 1)` moment table paid
/// them `O(max_i * max_j * ia * jb)` times over. Hoisting them here is a pure
/// common-subexpression elimination: every surviving floating-point operation,
/// and their order, is unchanged, so the moments are BIT-IDENTICAL to the
/// previous implementation (asserted by `moment_axis_matches_naive_bitwise`).
struct Moment1dAxis {
    p: f64,
    pa: f64,
    pb: f64,
    kab: f64,
    /// `even_gaussian_moment(n, p)` for `n = 0 ..= filled`.
    egm: [f64; MOMENT_EGM_MAX],
    filled: usize,
}

impl Moment1dAxis {
    fn new(alpha: f64, beta: f64, a: f64, b: f64, n_max: usize) -> Self {
        let p = alpha + beta;
        let product_center = (alpha * a + beta * b) / p;
        let pa = product_center - a;
        let pb = product_center - b;
        let kab = (-alpha * beta / p * (a - b) * (a - b)).exp();
        let filled = n_max.min(MOMENT_EGM_MAX - 1);
        let mut egm = [0.0_f64; MOMENT_EGM_MAX];
        for (n, e) in egm.iter_mut().enumerate().take(filled + 1) {
            *e = even_gaussian_moment(n, p);
        }
        Self {
            p,
            pa,
            pb,
            kab,
            egm,
            filled,
        }
    }

    #[inline]
    fn egm_at(&self, n: usize) -> f64 {
        if n <= self.filled {
            self.egm[n]
        } else {
            even_gaussian_moment(n, self.p)
        }
    }

    /// `<i|(x - b)^j|j>`-style 1-D moment for one Cartesian power pair.
    fn moment(&self, ia: usize, jb_total: usize) -> f64 {
        let mut sum = 0.0;
        if jb_total < MOMENT_EGM_MAX {
            // `cb` depends on `v` alone; hoisting it out of the `u` loop keeps
            // the identical values and the identical `(ca * cb) * egm`
            // multiplication order.
            let mut cbv = [0.0_f64; MOMENT_EGM_MAX];
            for (v, c) in cbv.iter_mut().enumerate().take(jb_total + 1) {
                *c = binom(jb_total, v) * self.pb.powi((jb_total - v) as i32);
            }
            for u in 0..=ia {
                let ca = binom(ia, u) * self.pa.powi((ia - u) as i32);
                for v in 0..=jb_total {
                    sum += ca * cbv[v] * self.egm_at(u + v);
                }
            }
        } else {
            for u in 0..=ia {
                let ca = binom(ia, u) * self.pa.powi((ia - u) as i32);
                for v in 0..=jb_total {
                    let cb = binom(jb_total, v) * self.pb.powi((jb_total - v) as i32);
                    sum += ca * cb * self.egm_at(u + v);
                }
            }
        }
        self.kab * sum
    }
}

fn moment_1d_table(max_i: usize, max_j: usize, alpha: f64, beta: f64, a: f64, b: f64) -> Vec<f64> {
    let axis = Moment1dAxis::new(alpha, beta, a, b, max_i + max_j);
    let mut out = vec![0.0_f64; (max_i + 1) * (max_j + 1)];
    for i in 0..=max_i {
        for j in 0..=max_j {
            out[i * (max_j + 1) + j] = axis.moment(i, j);
        }
    }
    out
}

#[inline]
fn moment_1d_get(table: &[f64], max_j: usize, i: usize, j: usize) -> f64 {
    table[i * (max_j + 1) + j]
}

/// Single-power convenience wrapper. Production callers go through
/// [`moment_1d_table`] or a shared [`Moment1dAxis`]; this exists so the
/// bit-identity test can drive the same entry point the old code used.
#[cfg(test)]
fn moment_1d(ia: usize, jb_total: usize, alpha: f64, beta: f64, a: f64, b: f64) -> f64 {
    Moment1dAxis::new(alpha, beta, a, b, ia + jb_total).moment(ia, jb_total)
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

#[cfg(test)]
mod moment_kernel_tests {
    use super::*;

    /// The literal pre-optimization kernel, kept as the bit-identity oracle for
    /// [`Moment1dAxis`] (which only hoists common subexpressions out of the
    /// power loops).
    fn naive_moment_1d(
        ia: usize,
        jb_total: usize,
        alpha: f64,
        beta: f64,
        a: f64,
        b: f64,
    ) -> f64 {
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

    #[test]
    fn moment_axis_matches_naive_bitwise() {
        // Exponent/centre combinations spanning the STO-6G range actually used
        // by GFN2, plus a same-centre pair (a == b, so K_ab == 1).
        let alphas = [0.031_f64, 0.24, 1.7, 13.0, 240.0];
        let centers = [-2.31_f64, 0.0, 0.77, 4.5];
        for &alpha in &alphas {
            for &beta in &alphas {
                for &a in &centers {
                    for &b in &centers {
                        for ia in 0..=6usize {
                            for jb in 0..=8usize {
                                let axis =
                                    Moment1dAxis::new(alpha, beta, a, b, ia + jb);
                                let fast = axis.moment(ia, jb);
                                let slow = naive_moment_1d(ia, jb, alpha, beta, a, b);
                                assert_eq!(
                                    fast.to_bits(),
                                    slow.to_bits(),
                                    "moment_1d({ia}, {jb}, {alpha}, {beta}, {a}, {b}): \
                                     {fast:e} vs {slow:e}"
                                );
                                // The public wrapper must agree too.
                                assert_eq!(
                                    moment_1d(ia, jb, alpha, beta, a, b).to_bits(),
                                    slow.to_bits()
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// A shared axis context must be reusable across power pairs: the cached
    /// even-moment table is indexed by `u + v` and the fallback beyond the
    /// cached range has to agree with the direct evaluation.
    #[test]
    fn shared_axis_matches_per_power_axis() {
        let (alpha, beta, a, b) = (0.83_f64, 2.61, -1.2, 0.44);
        let axis = Moment1dAxis::new(alpha, beta, a, b, 4);
        for ia in 0..=4usize {
            for jb in 0..=4usize {
                if ia + jb > 4 {
                    // beyond `filled`: exercises the `egm_at` fallback
                    assert_eq!(
                        axis.moment(ia, jb).to_bits(),
                        naive_moment_1d(ia, jb, alpha, beta, a, b).to_bits()
                    );
                } else {
                    assert_eq!(
                        axis.moment(ia, jb).to_bits(),
                        naive_moment_1d(ia, jb, alpha, beta, a, b).to_bits()
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod exponent_derivative_tests {
    use super::*;
    use crate::basis::{BasisOptions, BasisSet};
    use crate::params::Gfn2Parameters;
    use crate::system::{Atom, PeriodicSystem};

    /// Every AO-pair moment's analytic Slater-exponent derivative must match
    /// the central FD of a full basis rebuild at `zeta +- delta`, for every
    /// shell of a system with s/p shells, a same-atom H 1s/2s pair and
    /// cross-atom pairs. The normalized diagonal must give exactly zero.
    #[test]
    fn contracted_pair_exponent_derivatives_match_basis_rebuild_fd() {
        let b = 1.8897259886_f64;
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: crate::math::Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: crate::math::Vec3::new(0.95 * b, 0.3 * b, 0.1 * b),
                },
            ],
            None,
        );
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let basis = BasisSet::build(&system, &params, BasisOptions::default()).unwrap();
        let n = basis.len();
        let pos = |ao: usize| system.atoms[basis.aos[ao].atom_index].position;
        // Perturb each (element, slot) shell in turn.
        let mut probes: Vec<(u8, usize)> = Vec::new();
        for shell in &basis.shells {
            let key = (shell.z, shell.shell_param_index);
            if !probes.contains(&key) {
                probes.push(key);
            }
        }
        let mut checked = 0usize;
        for (z, slot) in probes {
            let delta = 1.0e-6;
            let mut plus = params.clone();
            plus.elements.get_mut(&z).unwrap().shells[slot].slater += delta;
            let mut minus = params.clone();
            minus.elements.get_mut(&z).unwrap().shells[slot].slater -= delta;
            let basis_p = BasisSet::build(&system, &plus, BasisOptions::default()).unwrap();
            let basis_m = BasisSet::build(&system, &minus, BasisOptions::default()).unwrap();
            for mu in 0..n {
                for nu in 0..n {
                    let (_, dza, dzb) = contracted_pair_with_exponent_derivatives(
                        &basis.aos[mu],
                        &basis.aos[nu],
                        pos(mu),
                        pos(nu),
                    );
                    let sh_mu = &basis.shells[basis.aos[mu].shell_index];
                    let sh_nu = &basis.shells[basis.aos[nu].shell_index];
                    let hits_mu = sh_mu.z == z && sh_mu.shell_param_index == slot;
                    let hits_nu = sh_nu.z == z && sh_nu.shell_param_index == slot;
                    if !hits_mu && !hits_nu {
                        continue;
                    }
                    let mp = primitive_pair_moments(&basis_p, mu, nu, pos(mu), pos(nu));
                    let mm = primitive_pair_moments(&basis_m, mu, nu, pos(mu), pos(nu));
                    for k in 0..10 {
                        let fd = (mp[k] - mm[k]) / (2.0 * delta);
                        let mut analytic = 0.0;
                        if hits_mu {
                            analytic += dza[k];
                        }
                        if hits_nu {
                            analytic += dzb[k];
                        }
                        let err = (analytic - fd).abs();
                        let tol = 1.0e-6 * fd.abs().max(1.0) + 1.0e-8;
                        assert!(
                            err <= tol,
                            "pair ({mu},{nu}) moment {k} shell (Z={z}, slot {slot}): \
                             analytic {analytic:.10e} vs FD {fd:.10e}"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 100, "the probe walk must exercise real pairs");
        // Normalized-diagonal identity: d S_mumu / d zeta = 0.
        for mu in 0..n {
            let (m, dza, dzb) = contracted_pair_with_exponent_derivatives(
                &basis.aos[mu],
                &basis.aos[mu],
                pos(mu),
                pos(mu),
            );
            assert!((m[0] - 1.0).abs() < 1.0e-10, "AO {mu} not normalized: {}", m[0]);
            assert!(
                (dza[0] + dzb[0]).abs() < 1.0e-9,
                "AO {mu}: d<chi|chi>/dzeta = {:.3e} != 0",
                dza[0] + dzb[0]
            );
        }
    }

    fn primitive_pair_moments(
        basis: &BasisSet,
        mu: usize,
        nu: usize,
        rmu: crate::math::Vec3,
        rnu: crate::math::Vec3,
    ) -> [f64; 10] {
        let t = contracted_pair(&basis.aos[mu], &basis.aos[nu], rmu, rnu);
        [t.0, t.1, t.2, t.3, t.4, t.5, t.6, t.7, t.8, t.9]
    }

    /// The JOINT exponent x position second derivatives against a central
    /// finite difference of [`contracted_pair_with_derivatives`] taken in
    /// `zeta` (the AO is rebuilt at `zeta +- delta`, so the FD sees exactly the
    /// STO-nG chain the analytic form claims).
    ///
    /// This is the foundation the `shell.exp` Hessian family stands on, so the
    /// walk covers s, p AND d shells (asserted), both centres of every ordered
    /// pair, and all ten moments. It additionally pins that the routine's FIRST
    /// derivatives reproduce the two production routines it must stay
    /// consistent with.
    #[test]
    fn contracted_pair_exponent_position_derivatives_match_derivative_fd() {
        let b = 1.8897259886_f64;
        let system = PeriodicSystem::new(
            vec![
                // S carries s/p/d shells in GFN2; O adds a second p-block
                // element and H the bare s case.
                Atom {
                    z: 16,
                    position: crate::math::Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 8,
                    position: crate::math::Vec3::new(1.62 * b, 0.21 * b, -0.13 * b),
                },
                Atom {
                    z: 1,
                    position: crate::math::Vec3::new(-0.41 * b, 1.29 * b, 0.36 * b),
                },
            ],
            None,
        );
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let basis = BasisSet::build(&system, &params, BasisOptions::default()).unwrap();
        let n = basis.len();
        let pos = |ao: usize| system.atoms[basis.aos[ao].atom_index].position;
        {
            use crate::params::AngularMomentum::{D, P, S};
            for want in [S, P, D] {
                assert!(
                    basis.shells.iter().any(|s| s.angular == want),
                    "the mixed-derivative test must exercise {want:?} shells"
                );
            }
        }

        // First derivatives must reproduce the production routines exactly
        // (same ladder, same accumulation order — only the table padding
        // differs, and the moment values are padding-independent).
        let mut first_res = 0.0_f64;
        for mu in 0..n {
            for nu in 0..n {
                let joint = contracted_pair_with_exponent_and_position_derivatives(
                    &basis.aos[mu],
                    &basis.aos[nu],
                    pos(mu),
                    pos(nu),
                );
                let (m, da, db) = contracted_pair_with_derivatives(
                    &basis.aos[mu],
                    &basis.aos[nu],
                    pos(mu),
                    pos(nu),
                );
                let (_, dza, dzb) = contracted_pair_with_exponent_derivatives(
                    &basis.aos[mu],
                    &basis.aos[nu],
                    pos(mu),
                    pos(nu),
                );
                for k in 0..10 {
                    let mut worst = (joint.moments[k] - m[k]).abs();
                    worst = worst.max((joint.dza[k] - dza[k]).abs());
                    worst = worst.max((joint.dzb[k] - dzb[k]).abs());
                    worst = worst.max((joint.dbra[k] - da[k]).norm());
                    worst = worst.max((joint.dket[k] - db[k]).norm());
                    first_res = first_res.max(worst);
                }
            }
        }
        println!(
            "mixed-derivative routine: max |first derivative - production| = {first_res:.3e}"
        );
        assert!(
            first_res < 1.0e-13,
            "the joint routine's first derivatives drifted from the production \
             routines by {first_res:.3e}"
        );

        // Distinct (element, shell slot) probes.
        let mut probes: Vec<(u8, usize)> = Vec::new();
        for shell in &basis.shells {
            let key = (shell.z, shell.shell_param_index);
            if !probes.contains(&key) {
                probes.push(key);
            }
        }
        let delta = 1.0e-5;
        let mut checked = 0usize;
        let mut max_abs_res = 0.0_f64;
        let mut max_rel_res = 0.0_f64;
        let mut worst_at = (0usize, 0usize, 0usize, ' ');
        for (z, slot) in probes {
            let mut plus = params.clone();
            plus.elements.get_mut(&z).unwrap().shells[slot].slater += delta;
            let mut minus = params.clone();
            minus.elements.get_mut(&z).unwrap().shells[slot].slater -= delta;
            let basis_p = BasisSet::build(&system, &plus, BasisOptions::default()).unwrap();
            let basis_m = BasisSet::build(&system, &minus, BasisOptions::default()).unwrap();
            for mu in 0..n {
                let sh_mu = &basis.shells[basis.aos[mu].shell_index];
                let hits_mu = sh_mu.z == z && sh_mu.shell_param_index == slot;
                for nu in 0..n {
                    let sh_nu = &basis.shells[basis.aos[nu].shell_index];
                    let hits_nu = sh_nu.z == z && sh_nu.shell_param_index == slot;
                    if !hits_mu && !hits_nu {
                        continue;
                    }
                    let joint = contracted_pair_with_exponent_and_position_derivatives(
                        &basis.aos[mu],
                        &basis.aos[nu],
                        pos(mu),
                        pos(nu),
                    );
                    let (_, da_p, db_p) = contracted_pair_with_derivatives(
                        &basis_p.aos[mu],
                        &basis_p.aos[nu],
                        pos(mu),
                        pos(nu),
                    );
                    let (_, da_m, db_m) = contracted_pair_with_derivatives(
                        &basis_m.aos[mu],
                        &basis_m.aos[nu],
                        pos(mu),
                        pos(nu),
                    );
                    for k in 0..10 {
                        let fd_bra = (da_p[k] - da_m[k]) * (1.0 / (2.0 * delta));
                        let fd_ket = (db_p[k] - db_m[k]) * (1.0 / (2.0 * delta));
                        let mut an_bra = Vec3::zero();
                        let mut an_ket = Vec3::zero();
                        if hits_mu {
                            an_bra += joint.dza_dbra[k];
                            an_ket += joint.dza_dket[k];
                        }
                        if hits_nu {
                            an_bra += joint.dzb_dbra[k];
                            an_ket += joint.dzb_dket[k];
                        }
                        for (label, an, fd) in
                            [('B', an_bra, fd_bra), ('K', an_ket, fd_ket)]
                        {
                            let err = (an - fd).norm();
                            let scale = fd.norm().max(1.0);
                            if err > max_abs_res {
                                max_abs_res = err;
                                worst_at = (mu, nu, k, label);
                            }
                            max_rel_res = max_rel_res.max(err / scale);
                            checked += 1;
                        }
                    }
                }
            }
        }
        println!(
            "mixed exponent x position derivatives: {checked} components checked, \
             max residual vs zeta-FD of contracted_pair_with_derivatives \
             {max_abs_res:.3e} (relative {max_rel_res:.3e}) at (mu, nu, moment, \
             centre) = {worst_at:?}"
        );
        assert!(checked > 1000, "the probe walk must exercise real pairs");
        assert!(
            max_abs_res < 1.0e-8 && max_rel_res < 1.0e-9,
            "joint exponent x position derivative off its finite difference by \
             {max_abs_res:.3e} (relative {max_rel_res:.3e}) at {worst_at:?}"
        );
    }

    /// The SECOND Slater-exponent derivatives against a central finite
    /// difference of [`contracted_pair_with_exponent_derivatives`] (again with
    /// a real basis rebuild at `zeta +- delta`), over s/p/d shells.
    ///
    /// When both AOs of a pair sit on the probed shell the FD sees the SUM of
    /// the two second partials along that shared direction, which is exactly
    /// what the accumulation below compares against.
    #[test]
    fn contracted_pair_second_exponent_derivatives_match_first_derivative_fd() {
        let b = 1.8897259886_f64;
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 16,
                    position: crate::math::Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 8,
                    position: crate::math::Vec3::new(1.62 * b, 0.21 * b, -0.13 * b),
                },
                Atom {
                    z: 1,
                    position: crate::math::Vec3::new(-0.41 * b, 1.29 * b, 0.36 * b),
                },
            ],
            None,
        );
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let basis = BasisSet::build(&system, &params, BasisOptions::default()).unwrap();
        let n = basis.len();
        let pos = |ao: usize| system.atoms[basis.aos[ao].atom_index].position;

        // First derivatives must reproduce the production routine exactly.
        let mut first_res = 0.0_f64;
        for mu in 0..n {
            for nu in 0..n {
                let second = contracted_pair_with_second_exponent_derivatives(
                    &basis.aos[mu],
                    &basis.aos[nu],
                    pos(mu),
                    pos(nu),
                );
                let (m, dza, dzb) = contracted_pair_with_exponent_derivatives(
                    &basis.aos[mu],
                    &basis.aos[nu],
                    pos(mu),
                    pos(nu),
                );
                for k in 0..10 {
                    first_res = first_res
                        .max((second.moments[k] - m[k]).abs())
                        .max((second.dza[k] - dza[k]).abs())
                        .max((second.dzb[k] - dzb[k]).abs());
                }
            }
        }
        println!(
            "second-exponent routine: max |first derivative - production| = {first_res:.3e}"
        );
        assert!(first_res < 1.0e-13);

        let mut probes: Vec<(u8, usize)> = Vec::new();
        for shell in &basis.shells {
            let key = (shell.z, shell.shell_param_index);
            if !probes.contains(&key) {
                probes.push(key);
            }
        }
        let delta = 1.0e-5;
        let mut checked = 0usize;
        let mut max_abs_res = 0.0_f64;
        let mut max_rel_res = 0.0_f64;
        let mut worst_at = (0usize, 0usize, 0usize, ' ');
        for (z, slot) in probes {
            let mut plus = params.clone();
            plus.elements.get_mut(&z).unwrap().shells[slot].slater += delta;
            let mut minus = params.clone();
            minus.elements.get_mut(&z).unwrap().shells[slot].slater -= delta;
            let basis_p = BasisSet::build(&system, &plus, BasisOptions::default()).unwrap();
            let basis_m = BasisSet::build(&system, &minus, BasisOptions::default()).unwrap();
            for mu in 0..n {
                let sh_mu = &basis.shells[basis.aos[mu].shell_index];
                let hits_mu = sh_mu.z == z && sh_mu.shell_param_index == slot;
                for nu in 0..n {
                    let sh_nu = &basis.shells[basis.aos[nu].shell_index];
                    let hits_nu = sh_nu.z == z && sh_nu.shell_param_index == slot;
                    if !hits_mu && !hits_nu {
                        continue;
                    }
                    let second = contracted_pair_with_second_exponent_derivatives(
                        &basis.aos[mu],
                        &basis.aos[nu],
                        pos(mu),
                        pos(nu),
                    );
                    let (_, dza_p, dzb_p) = contracted_pair_with_exponent_derivatives(
                        &basis_p.aos[mu],
                        &basis_p.aos[nu],
                        pos(mu),
                        pos(nu),
                    );
                    let (_, dza_m, dzb_m) = contracted_pair_with_exponent_derivatives(
                        &basis_m.aos[mu],
                        &basis_m.aos[nu],
                        pos(mu),
                        pos(nu),
                    );
                    for k in 0..10 {
                        let fd_a = (dza_p[k] - dza_m[k]) / (2.0 * delta);
                        let fd_b = (dzb_p[k] - dzb_m[k]) / (2.0 * delta);
                        let mut an_a = 0.0;
                        let mut an_b = 0.0;
                        if hits_mu {
                            an_a += second.dzaa[k];
                            an_b += second.dzab[k];
                        }
                        if hits_nu {
                            an_a += second.dzab[k];
                            an_b += second.dzbb[k];
                        }
                        for (label, an, fd) in [('A', an_a, fd_a), ('B', an_b, fd_b)] {
                            let err = (an - fd).abs();
                            if err > max_abs_res {
                                max_abs_res = err;
                                worst_at = (mu, nu, k, label);
                            }
                            max_rel_res = max_rel_res.max(err / fd.abs().max(1.0));
                            checked += 1;
                        }
                    }
                }
            }
        }
        println!(
            "second exponent derivatives: {checked} components checked, max residual \
             vs zeta-FD of contracted_pair_with_exponent_derivatives {max_abs_res:.3e} \
             (relative {max_rel_res:.3e}) at (mu, nu, moment, slot) = {worst_at:?}"
        );
        assert!(checked > 1000, "the probe walk must exercise real pairs");
        assert!(
            max_abs_res < 1.0e-7 && max_rel_res < 1.0e-8,
            "second exponent derivative off its finite difference by \
             {max_abs_res:.3e} (relative {max_rel_res:.3e}) at {worst_at:?}"
        );
    }
}
