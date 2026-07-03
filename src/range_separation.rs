// SPDX-License-Identifier: GPL-3.0-or-later
//! Range-separation long-range Coulomb kernel for the experimental
//! **GFN2-DeltaLRX** correction (not a full LC-GFN2-xTB reparametrization).
//!
//! Each atom carries a normalized spherical Slater charge cloud
//! `F_A(r) = (tau_A^3 / 8 pi) exp(-tau_A |r - R_A|)` with `tau_A = (16/5) U_A`
//! where `U_A` is the GFN2 element hardness (`GAM`). The long-range
//! (erf-screened) Coulomb interaction between two such clouds is
//!
//! ```text
//! gamma_lr_AB(R, w) = (2 tau_A^4 tau_B^4 / pi)
//!     * integral_0^inf sinc(qR) exp(-q^2 / 4 w^2)
//!       / [ (q^2 + tau_A^2)^2 (q^2 + tau_B^2)^2 ] dq
//! ```
//!
//! with `sinc(x) = sin(x)/x`, `sinc(0) = 1`. Boundary behaviour:
//! `gamma_lr(R, 0) = 0` (so omega = 0 recovers plain GFN2) and
//! `gamma_lr_AA(0, w -> inf) = U_A`.
//!
//! The integral is evaluated with the substitution `q = 2 w u`, which turns the
//! screening factor into a Gaussian weight `exp(-u^2)` and makes the integrand
//! an even function of `u`. A Gauss-Hermite rule then evaluates it stably for
//! every `w >= 0`:
//!
//! ```text
//! gamma_lr_AB(R, w) = (2 tau_A^4 tau_B^4 / pi) * w
//!     * sum_i w_i^GH sinc(2 w u_i R)
//!       / [ ((2 w u_i)^2 + tau_A^2)^2 ((2 w u_i)^2 + tau_B^2)^2 ]
//! ```
//!
//! Value and the `R, RR, w, ww, Rw` derivative jet are obtained from the *same*
//! quadrature by propagating a two-variable second-order hyperdual number, so
//! the derivatives are analytic and consistent with the value by construction.
//!
//! The skeleton supports a short-range (erfc) channel `gamma^SR = gamma_full -
//! gamma_lr` in addition to the long-range (erf) channel, so that an
//! omega-B97X-D-style range-separated hybrid exchange `c_SR*K[Gamma^SR] +
//! c_LR*K[Gamma^LR]` can be expressed on top of GFN2.
//!
//! # References
//! 1. T. A. Niehaus and F. Della Sala, "Range separated functionals in the
//!    density functional based tight binding method: Formalism,"
//!    Phys. Status Solidi B 249, 237-244 (2012). doi:10.1002/pssb.201100694.
//!    (Slater charge clouds, `gamma_lr`, Mulliken long-range exchange.)
//! 2. V. Lutsker, B. Aradi, and T. A. Niehaus, "Implementation and benchmark of
//!    a long-range corrected functional in the density functional based
//!    tight-binding method," J. Chem. Phys. 143, 184107 (2015).
//!    doi:10.1063/1.4935095. (Typical molecular `omega` range.)
//! 3. J.-D. Chai and M. Head-Gordon, "Long-range corrected hybrid density
//!    functionals with damped atom-atom dispersion corrections" (omega-B97X-D),
//!    Phys. Chem. Chem. Phys. 10, 6615-6620 (2008). doi:10.1039/B810189B.
//!    (Short-range + long-range exact-exchange mixing form.)
//! 4. C. Bannwarth, S. Ehlert, and S. Grimme, "GFN2-xTB," J. Chem. Theory
//!    Comput. 15, 1652-1671 (2019). doi:10.1021/acs.jctc.8b01176.
//!    (GFN2 chemical hardness `GAM` identified with `U_A`; `tau_A = 16 U_A / 5`.)

use crate::linalg::{symmetric_eigen_jacobi, Matrix};
use crate::math::Vec3;
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Density on which the range-separated exact exchange acts.
///
/// `Fluctuation` (default) applies it to `dP = P - P0`, keeping the fixed GFN2
/// parametrization consistent (no double counting; `omega -> 0` or zero
/// coefficients reproduce GFN2 exactly). `Full` applies it to the full AO
/// density `P` for a genuine omega-B97X-style range-separated hybrid; this
/// double-counts GFN2's effective semilocal exchange and is only meaningful with
/// a reparametrized baseline (experimental).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ExchangeDensity {
    #[default]
    Fluctuation,
    Full,
}

/// Fixed-`omega` range-separated exact-exchange options (experimental
/// LC-omega-xTB-style skeleton on top of GFN2). The exchange Fock is
/// `K^s = c_SR * K_Eq37[Gamma^SR] + c_LR * K_Eq37[Gamma^LR]`, where
/// `Gamma^LR = gamma_lr(erf, omega)` and `Gamma^SR = gamma_full - gamma_lr`.
#[derive(Clone, Copy, Debug)]
pub struct RangeSeparationOptions {
    /// Enable the experimental range-separated exchange.
    pub enabled: bool,
    /// Range-separation parameter `omega` in `bohr^-1`. `omega = 0` reproduces GFN2.
    pub omega: f64,
    /// Short-range exact-exchange coefficient `c_SR` (erfc channel). `0` = pure
    /// long-range correction (default); `>0` adds omega-B97X-style SR exchange.
    pub exx_short_range: f64,
    /// Long-range exact-exchange coefficient `c_LR` (erf channel). Default `1`.
    pub exx_long_range: f64,
    /// Density the exchange acts on (`Fluctuation` keeps GFN2 consistent).
    pub exchange_density: ExchangeDensity,
    /// Emit machine-readable diagnostics.
    pub diagnostics: bool,
}

impl Default for RangeSeparationOptions {
    fn default() -> Self {
        Self {
            enabled: false,
            // Provisional fixed default in the typical LC-DFTB organic range
            // (Lutsker 2015); structure-dependent tuning is a later milestone.
            omega: 0.3,
            // Default = pure long-range correction (the former Delta-LRX), a
            // special case of the SR+LR skeleton.
            exx_short_range: 0.0,
            exx_long_range: 1.0,
            exchange_density: ExchangeDensity::Fluctuation,
            diagnostics: false,
        }
    }
}

impl RangeSeparationOptions {
    /// Whether any exact-exchange channel is active.
    pub fn has_exchange(&self) -> bool {
        self.enabled && (self.exx_short_range != 0.0 || self.exx_long_range != 0.0)
    }
    /// Whether the short-range (erfc) channel is needed (`gamma^SR`/`gamma^full`).
    pub fn needs_short_range(&self) -> bool {
        self.enabled && self.exx_short_range != 0.0
    }
    /// Whether the long-range (erf) channel is needed.
    pub fn needs_long_range(&self) -> bool {
        self.enabled && self.exx_long_range != 0.0
    }
}

/// One-center onsite Fock-exchange (OFX) mode. `Off` disables it.
/// `OrbitalOnlyJK` adds the omega-independent rotation-invariant local J-K
/// residual over **all s/p/d shells** (+ s-p/p-d cross terms). `DOnlyJk`
/// restricts the residual to **d shells only** (no s/p, no cross terms), which
/// avoids double-counting GFN2's effective s/p exchange on light elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OneCenterDMode {
    #[default]
    Off,
    OrbitalOnlyJK,
    DOnlyJk,
}

/// One-center d-shell correction options. Independent of [`RangeSeparationOptions`]:
/// the local d correction is omega-independent and may be enabled on its own.
#[derive(Clone, Copy, Debug, Default)]
pub struct OneCenterDOptions {
    pub enabled: bool,
    pub mode: OneCenterDMode,
    pub diagnostics: bool,
}

impl OneCenterDOptions {
    /// Whether the one-center d correction is actively contributing.
    pub fn is_active(&self) -> bool {
        self.enabled && self.mode != OneCenterDMode::Off
    }
}

/// Calibrated **experimental-corrections** preset — the uniform MOR41-fit optimum
/// (v0.4.4). The CLI `--experimental-corrections` flag and the Python/ASE
/// `experimental_corrections=True` keyword apply these together, turning on, as one
/// switch: EEQ-BC D4 charges + range-separated exchange at the `(omega, c_SR, c_LR)`
/// below + on-site Fock exchange restricted to d shells + the parameter-free
/// 4th-order charge term `C`.
///
/// The values come from a randomized cross-validated energy+gradient fit to **all 41**
/// MOR41 reactions at `T = 300 K`; the loss basin is flat, so they are robust to small
/// changes. Element-dependent long-range damping on heavy metals was evaluated and
/// **rejected** — it trades a small heavy-metal force gain for a large reaction-energy
/// penalty (the inconsistent treatment unbalances reaction energies) — so the preset
/// keeps a single uniform `omega`.
pub mod experimental_corrections {
    use super::OneCenterDMode;
    /// Range-separation `omega` (`bohr^-1`). 0.05 is the convergence-safe floor; below it
    /// the spin-resolved LC SCF approaches the degenerate `omega = 0` corner.
    pub const OMEGA: f64 = 0.05;
    /// Short-range exact-exchange coefficient `c_SR` (erfc channel; off).
    pub const EXX_SHORT_RANGE: f64 = 0.0;
    /// Long-range exact-exchange coefficient `c_LR` (erf channel).
    pub const EXX_LONG_RANGE: f64 = 1.0576;
    /// On-site Fock exchange restricted to d shells (avoids s/p double counting).
    pub const ONE_CENTER_D: OneCenterDMode = OneCenterDMode::DOnlyJk;
    /// Parameter-free 4th-order charge coefficient `C` (`gamma4 = C kappa^2 / eta`).
    pub const FOURTH_ORDER_C: f64 = 0.6499;
}

/// Slater exponent of the long-range charge cloud from the GFN2 hardness `U_A`
/// (`GAM`): `tau_A = (16/5) U_A`, fixed by `gamma_lr_AA(0, w -> inf) = 5 tau/16 = U_A`.
#[inline]
pub fn tau_from_hardness(u_a: f64) -> f64 {
    (16.0 / 5.0) * u_a
}

/// Value and derivative jet of `gamma_lr` with respect to the scalar separation
/// `R` and the range-separation parameter `omega`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LrKernelJet {
    pub value: f64,
    pub d_r: f64,
    pub d_rr: f64,
    pub d_omega: f64,
    pub d_omega_omega: f64,
    pub d_r_omega: f64,
}

/// Largest range-separation parameter (`bohr^-1`) the Gauss-Hermite quadrature
/// resolves accurately. The integrand peak narrows as `~tau / (2 omega)`, so very
/// large `omega` is out of scope for v0.3.0 (the physical fixed-`omega` LC range is
/// ~0.1-0.5; this bound keeps 2x margin). Callers reject `omega` outside
/// `[0, OMEGA_MAX_SUPPORTED]`.
pub const OMEGA_MAX_SUPPORTED: f64 = 1.0;

/// Number of Gauss-Hermite nodes. `gamma_lr` is geometry/`omega`-fixed and thus
/// evaluated once per geometry (not per SCF iteration), so a generous order is
/// cheap. This resolves the oscillatory `sinc(qR)` factor for molecular
/// separations and the peak narrowing up to [`OMEGA_MAX_SUPPORTED`].
const GH_ORDER: usize = 512;

/// Gauss-Hermite nodes/weights `(u_i, w_i)` for the weight `exp(-u^2)` on
/// `(-inf, inf)` (`sum_i w_i = sqrt(pi)`), built once via Golub-Welsch.
fn gauss_hermite_nodes() -> &'static [(f64, f64)] {
    static CACHE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    CACHE.get_or_init(|| build_gauss_hermite(GH_ORDER))
}

fn build_gauss_hermite(n: usize) -> Vec<(f64, f64)> {
    // Symmetric tridiagonal Jacobi matrix for the (physicists') Hermite weight:
    // zero diagonal, off-diagonal beta_k = sqrt(k/2). Eigenvalues are the nodes
    // and weights are sqrt(pi) * (first eigenvector component)^2.
    let mut jac = Matrix::zeros(n, n);
    for k in 1..n {
        let beta = (k as f64 / 2.0).sqrt();
        jac[(k - 1, k)] = beta;
        jac[(k, k - 1)] = beta;
    }
    let eig =
        symmetric_eigen_jacobi(&jac, 1.0e-14, 0).expect("Gauss-Hermite Golub-Welsch eigensolve");
    let sqrt_pi = PI.sqrt();
    (0..n)
        .map(|idx| {
            let node = eig.values[idx];
            let v0 = eig.vectors[(0, idx)];
            (node, sqrt_pi * v0 * v0)
        })
        .collect()
}

/// Long-range kernel value and `(R, RR, w, ww, Rw)` derivative jet.
///
/// `tau_a`, `tau_b > 0`, `r >= 0`, `omega >= 0`. At `omega = 0` the value is
/// exactly 0 and `d_omega = 2/sqrt(pi)` (the universal small-`omega` slope),
/// recovered automatically by the quadrature without special casing.
pub fn gamma_lr_jet(tau_a: f64, tau_b: f64, r: f64, omega: f64) -> LrKernelJet {
    let ta2 = tau_a * tau_a;
    let tb2 = tau_b * tau_b;
    let pref = 2.0 * ta2 * ta2 * tb2 * tb2 / PI;
    let omega_hd = Hd2::var_omega(omega);
    let r_hd = Hd2::var_r(r);

    let mut sum = Hd2::ZERO;
    for &(u, w) in gauss_hermite_nodes() {
        let q = omega_hd.scaled(2.0 * u); // q = 2 w u
        let q2 = q.mul(q);
        let da = q2.plus_const(ta2);
        let db = q2.plus_const(tb2);
        let den = da.mul(da).mul(db.mul(db));
        let s = q.mul(r_hd).sinc();
        sum = sum.add(s.div(den).scaled(w));
    }
    let gamma = omega_hd.mul(sum.scaled(pref));
    LrKernelJet {
        value: gamma.v,
        d_r: gamma.dr,
        d_rr: gamma.drr,
        d_omega: gamma.dw,
        d_omega_omega: gamma.dww,
        d_r_omega: gamma.drw,
    }
}

/// Convenience: long-range kernel value only.
#[inline]
pub fn gamma_lr(tau_a: f64, tau_b: f64, r: f64, omega: f64) -> f64 {
    gamma_lr_jet(tau_a, tau_b, r, omega).value
}

/// Number of Gauss-Legendre nodes for the (omega-independent) full-Coulomb
/// kernel. Computed once per geometry.
const GL_ORDER: usize = 256;

/// Gauss-Legendre nodes/weights `(x_i, w_i)` mapped to `[0, 1]`
/// (`sum_i w_i = 1`), built once via Golub-Welsch.
fn gauss_legendre_nodes() -> &'static [(f64, f64)] {
    static CACHE: OnceLock<Vec<(f64, f64)>> = OnceLock::new();
    CACHE.get_or_init(|| build_gauss_legendre(GL_ORDER))
}

fn build_gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    // Symmetric tridiagonal Jacobi matrix for the Legendre weight on [-1, 1]:
    // zero diagonal, off-diagonal beta_k = k / sqrt(4 k^2 - 1).
    let mut jac = Matrix::zeros(n, n);
    for k in 1..n {
        let kf = k as f64;
        let beta = kf / (4.0 * kf * kf - 1.0).sqrt();
        jac[(k - 1, k)] = beta;
        jac[(k, k - 1)] = beta;
    }
    let eig =
        symmetric_eigen_jacobi(&jac, 1.0e-14, 0).expect("Gauss-Legendre Golub-Welsch eigensolve");
    (0..n)
        .map(|i| {
            let node = eig.values[i];
            let v0 = eig.vectors[(0, i)];
            // Weight on [-1, 1] is 2 * v0^2; map x -> (x+1)/2, w -> w/2 onto [0, 1].
            ((node + 1.0) / 2.0, v0 * v0)
        })
        .collect()
}

/// Full-Coulomb (un-screened, `omega -> inf`) kernel between the two Slater
/// clouds and its `R`-derivative jet (omega derivatives are identically zero).
/// `gamma_full_AA(0) = 5 tau / 16 = U_A`.
pub fn gamma_full_jet(tau_a: f64, tau_b: f64, r: f64) -> LrKernelJet {
    let ta2 = tau_a * tau_a;
    let tb2 = tau_b * tau_b;
    let pref = 2.0 * ta2 * ta2 * tb2 * tb2 / PI;
    // The integrand decays once q exceeds the smaller exponent, so scale the
    // rational map by min(tau) to resolve the slowest-decaying factor.
    let scale = tau_a.min(tau_b);
    let r_hd = Hd2::var_r(r);
    let mut sum = Hd2::ZERO;
    for &(x, w) in gauss_legendre_nodes() {
        // Rational map q = scale * x / (1 - x) of [0, 1] onto [0, inf).
        let one_minus = 1.0 - x;
        let q = scale * x / one_minus;
        let jac = scale / (one_minus * one_minus);
        let da = q * q + ta2;
        let db = q * q + tb2;
        let den = da * da * db * db;
        let s = r_hd.scaled(q).sinc();
        sum = sum.add(s.scaled(w * jac / den));
    }
    let g = sum.scaled(pref);
    LrKernelJet {
        value: g.v,
        d_r: g.dr,
        d_rr: g.drr,
        d_omega: 0.0,
        d_omega_omega: 0.0,
        d_r_omega: 0.0,
    }
}

/// Full-Coulomb kernel value only.
#[inline]
pub fn gamma_full(tau_a: f64, tau_b: f64, r: f64) -> f64 {
    gamma_full_jet(tau_a, tau_b, r).value
}

/// Short-range (erfc-screened) kernel and derivative jet,
/// `gamma^SR = gamma_full - gamma_lr(omega)`. `omega -> 0` gives `gamma_full`,
/// `omega -> inf` gives 0.
pub fn gamma_sr_jet(tau_a: f64, tau_b: f64, r: f64, omega: f64) -> LrKernelJet {
    let f = gamma_full_jet(tau_a, tau_b, r);
    let l = gamma_lr_jet(tau_a, tau_b, r, omega);
    LrKernelJet {
        value: f.value - l.value,
        d_r: f.d_r - l.d_r,
        d_rr: f.d_rr - l.d_rr,
        d_omega: f.d_omega - l.d_omega,
        d_omega_omega: f.d_omega_omega - l.d_omega_omega,
        d_r_omega: f.d_r_omega - l.d_r_omega,
    }
}

/// Short-range kernel value only.
#[inline]
pub fn gamma_sr(tau_a: f64, tau_b: f64, r: f64, omega: f64) -> f64 {
    gamma_sr_jet(tau_a, tau_b, r, omega).value
}

/// Map a radial first derivative `df/dR` to the Cartesian nuclear gradient on
/// atom A, with `r_vec = R_A - R_B` and `r = |r_vec|`. The gradient on atom B is
/// the negative. Returns zero for `r = 0` (onsite, even kernel has `f'(0) = 0`).
pub fn radial_to_cartesian_grad(d_dr: f64, r_vec: Vec3, r: f64) -> Vec3 {
    if r <= 0.0 {
        return Vec3::zero();
    }
    (r_vec / r) * d_dr
}

/// Map radial first/second derivatives to the Cartesian second-derivative block
/// `d^2 f / dR_{A,a} dR_{A,b}` (equal to the BB block; the AB/BA blocks are the
/// negative). `r_vec = R_A - R_B`, `r = |r_vec|`.
pub fn radial_to_cartesian_hessian(d_dr: f64, d_drr: f64, r_vec: Vec3, r: f64) -> [[f64; 3]; 3] {
    let mut h = [[0.0; 3]; 3];
    if r <= 0.0 {
        return h;
    }
    let e = (r_vec / r).to_array();
    let fp_over_r = d_dr / r;
    for a in 0..3 {
        for b in 0..3 {
            let delta = if a == b { 1.0 } else { 0.0 };
            h[a][b] = (d_drr - fp_over_r) * e[a] * e[b] + fp_over_r * delta;
        }
    }
    h
}

// ---------------------------------------------------------------------------
// Two-variable second-order hyperdual number in (R, omega).
// Fields: value and partial derivatives d/dR, d/dw, d2/dR2, d2/dRdw, d2/dw2.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Hd2 {
    v: f64,
    dr: f64,
    dw: f64,
    drr: f64,
    drw: f64,
    dww: f64,
}

impl Hd2 {
    const ZERO: Self = Self {
        v: 0.0,
        dr: 0.0,
        dw: 0.0,
        drr: 0.0,
        drw: 0.0,
        dww: 0.0,
    };

    #[inline]
    fn var_r(x: f64) -> Self {
        Self {
            v: x,
            dr: 1.0,
            ..Self::ZERO
        }
    }

    #[inline]
    fn var_omega(x: f64) -> Self {
        Self {
            v: x,
            dw: 1.0,
            ..Self::ZERO
        }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self {
            v: self.v + o.v,
            dr: self.dr + o.dr,
            dw: self.dw + o.dw,
            drr: self.drr + o.drr,
            drw: self.drw + o.drw,
            dww: self.dww + o.dww,
        }
    }

    /// Add a real constant (only the value shifts).
    #[inline]
    fn plus_const(self, c: f64) -> Self {
        Self {
            v: self.v + c,
            ..self
        }
    }

    /// Multiply by a real constant.
    #[inline]
    fn scaled(self, c: f64) -> Self {
        Self {
            v: self.v * c,
            dr: self.dr * c,
            dw: self.dw * c,
            drr: self.drr * c,
            drw: self.drw * c,
            dww: self.dww * c,
        }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            dr: self.dr * o.v + self.v * o.dr,
            dw: self.dw * o.v + self.v * o.dw,
            drr: self.drr * o.v + 2.0 * self.dr * o.dr + self.v * o.drr,
            drw: self.drw * o.v + self.dr * o.dw + self.dw * o.dr + self.v * o.drw,
            dww: self.dww * o.v + 2.0 * self.dw * o.dw + self.v * o.dww,
        }
    }

    /// Reciprocal `1 / self` (self.v must be nonzero).
    #[inline]
    fn recip(self) -> Self {
        let inv = 1.0 / self.v;
        let inv2 = inv * inv;
        let inv3 = inv2 * inv;
        Self {
            v: inv,
            dr: -self.dr * inv2,
            dw: -self.dw * inv2,
            drr: -self.drr * inv2 + 2.0 * self.dr * self.dr * inv3,
            drw: -self.drw * inv2 + 2.0 * self.dr * self.dw * inv3,
            dww: -self.dww * inv2 + 2.0 * self.dw * self.dw * inv3,
        }
    }

    #[inline]
    fn div(self, o: Self) -> Self {
        self.mul(o.recip())
    }

    /// Apply a scalar function `g` with known value/first/second derivatives
    /// `(g0, g1, g2)` at `self.v`, propagating the chain rule.
    #[inline]
    fn apply_scalar(self, g0: f64, g1: f64, g2: f64) -> Self {
        Self {
            v: g0,
            dr: g1 * self.dr,
            dw: g1 * self.dw,
            drr: g2 * self.dr * self.dr + g1 * self.drr,
            drw: g2 * self.dr * self.dw + g1 * self.drw,
            dww: g2 * self.dw * self.dw + g1 * self.dww,
        }
    }

    #[inline]
    fn sinc(self) -> Self {
        self.apply_scalar(sinc(self.v), sinc_d1(self.v), sinc_d2(self.v))
    }
}

/// `sinc(x) = sin(x)/x`, stable at `x = 0` (returns 1).
fn sinc(x: f64) -> f64 {
    if x.abs() < 1.0e-2 {
        let x2 = x * x;
        1.0 - x2 / 6.0 + x2 * x2 / 120.0 - x2 * x2 * x2 / 5040.0
    } else {
        x.sin() / x
    }
}

/// First derivative `sinc'(x) = (x cos x - sin x) / x^2`.
fn sinc_d1(x: f64) -> f64 {
    if x.abs() < 1.0e-2 {
        let x2 = x * x;
        -x / 3.0 + x * x2 / 30.0 - x * x2 * x2 / 840.0
    } else {
        (x * x.cos() - x.sin()) / (x * x)
    }
}

/// Second derivative `sinc''(x) = -sin x / x - 2 cos x / x^2 + 2 sin x / x^3`.
fn sinc_d2(x: f64) -> f64 {
    if x.abs() < 1.0e-2 {
        let x2 = x * x;
        -1.0 / 3.0 + x2 / 10.0 - x2 * x2 / 168.0
    } else {
        let s = x.sin();
        let c = x.cos();
        -s / x - 2.0 * c / (x * x) + 2.0 * s / (x * x * x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sqrt_pi() -> f64 {
        PI.sqrt()
    }

    /// High-accuracy reference: composite Simpson on the original q-integral.
    fn gamma_lr_reference(tau_a: f64, tau_b: f64, r: f64, omega: f64) -> f64 {
        if omega == 0.0 {
            return 0.0;
        }
        let ta2 = tau_a * tau_a;
        let tb2 = tau_b * tau_b;
        let pref = 2.0 * ta2 * ta2 * tb2 * tb2 / PI;
        // Integrand decays as exp(-q^2/4w^2)/q^8; cover well past both scales.
        let q_max = (12.0 * omega).max(20.0 * tau_a.max(tau_b));
        let n: usize = 400_000;
        let h = q_max / n as f64;
        let integrand = |q: f64| {
            let s = if q * r < 1.0e-12 {
                1.0
            } else {
                (q * r).sin() / (q * r)
            };
            let da = q * q + ta2;
            let db = q * q + tb2;
            s * (-(q * q) / (4.0 * omega * omega)).exp() / (da * da * db * db)
        };
        let mut acc = integrand(0.0) + integrand(q_max);
        for i in 1..n {
            let q = i as f64 * h;
            acc += if i % 2 == 1 { 4.0 } else { 2.0 } * integrand(q);
        }
        pref * acc * h / 3.0
    }

    #[test]
    fn tau_matches_hardness_closure() {
        let u = 0.47;
        let tau = tau_from_hardness(u);
        assert!((tau - (16.0 / 5.0) * u).abs() < 1e-15);
        // Closure math: the full-Coulomb self-energy of the Slater cloud is
        // 5 tau / 16 = U, recovered by the reference quadrature as w -> inf.
        let full = gamma_lr_reference(tau, tau, 0.0, 30.0);
        assert!(
            (full - 5.0 * tau / 16.0).abs() < 1e-4,
            "closure {full} vs U={u}"
        );
        // The Gauss-Hermite kernel matches the reference tightly inside the
        // physical range and to ~1e-5 at the supported upper bound, staying below
        // the full-Coulomb limit.
        let g08 = gamma_lr(tau, tau, 0.0, 0.8);
        let r08 = gamma_lr_reference(tau, tau, 0.0, 0.8);
        assert!(
            (g08 - r08).abs() < 1e-7 * (1.0 + r08.abs()),
            "GH {g08} vs ref {r08}"
        );
        let g_max = gamma_lr(tau, tau, 0.0, OMEGA_MAX_SUPPORTED);
        let r_max = gamma_lr_reference(tau, tau, 0.0, OMEGA_MAX_SUPPORTED);
        assert!(
            (g_max - r_max).abs() < 1e-5 * (1.0 + r_max.abs()),
            "edge GH {g_max} vs ref {r_max}"
        );
        assert!(g_max < 5.0 * tau / 16.0);
    }

    #[test]
    fn symmetric_in_atoms() {
        let a = gamma_lr(1.6, 1.3, 2.5, 0.3);
        let b = gamma_lr(1.3, 1.6, 2.5, 0.3);
        assert!((a - b).abs() < 1e-12);
    }

    #[test]
    fn omega_zero_value_and_slope() {
        let jet = gamma_lr_jet(1.6, 1.3, 2.5, 0.0);
        assert!(jet.value.abs() < 1e-14);
        assert!((jet.d_omega - 2.0 / sqrt_pi()).abs() < 1e-10);
        assert!(jet.d_r.abs() < 1e-12);
        assert!(jet.d_rr.abs() < 1e-12);
        assert!(jet.d_omega_omega.abs() < 1e-10);
        assert!(jet.d_r_omega.abs() < 1e-12);
    }

    #[test]
    fn small_omega_slope_limit() {
        // gamma ~ 2 w / sqrt(pi) as w -> 0, independent of R and tau.
        let w = 1e-4;
        let g = gamma_lr(1.6, 1.3, 4.0, w);
        assert!((g / w - 2.0 / sqrt_pi()).abs() < 1e-6);
    }

    #[test]
    fn value_matches_reference_quadrature() {
        for &(ta, tb, r, w) in &[
            (1.6, 1.3, 2.5, 0.3),
            (1.2, 1.2, 0.0, 0.5),
            (2.0, 0.9, 5.0, 0.2),
            (1.5, 1.5, 1.0, 0.8),
            (1.44, 1.44, 3.0, 0.8),
        ] {
            let got = gamma_lr(ta, tb, r, w);
            let want = gamma_lr_reference(ta, tb, r, w);
            assert!(
                (got - want).abs() < 1e-7 * (1.0 + want.abs()),
                "ta={ta} tb={tb} r={r} w={w}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn derivatives_match_finite_difference() {
        let (ta, tb, r, w) = (1.6, 1.3, 2.5, 0.3);
        let jet = gamma_lr_jet(ta, tb, r, w);
        let h = 1e-5;

        let gr = |rr: f64| gamma_lr(ta, tb, rr, w);
        let d_r = (gr(r + h) - gr(r - h)) / (2.0 * h);
        let d_rr = (gr(r + h) - 2.0 * gr(r) + gr(r - h)) / (h * h);
        assert!((jet.d_r - d_r).abs() < 1e-6, "d_r {} vs {}", jet.d_r, d_r);
        assert!(
            (jet.d_rr - d_rr).abs() < 1e-5,
            "d_rr {} vs {}",
            jet.d_rr,
            d_rr
        );

        let gw = |ww: f64| gamma_lr(ta, tb, r, ww);
        let d_w = (gw(w + h) - gw(w - h)) / (2.0 * h);
        let d_ww = (gw(w + h) - 2.0 * gw(w) + gw(w - h)) / (h * h);
        assert!(
            (jet.d_omega - d_w).abs() < 1e-6,
            "d_w {} vs {}",
            jet.d_omega,
            d_w
        );
        assert!(
            (jet.d_omega_omega - d_ww).abs() < 1e-5,
            "d_ww {} vs {}",
            jet.d_omega_omega,
            d_ww
        );

        let d_rw = (gamma_lr(ta, tb, r + h, w + h)
            - gamma_lr(ta, tb, r + h, w - h)
            - gamma_lr(ta, tb, r - h, w + h)
            + gamma_lr(ta, tb, r - h, w - h))
            / (4.0 * h * h);
        assert!(
            (jet.d_r_omega - d_rw).abs() < 1e-5,
            "d_rw {} vs {}",
            jet.d_r_omega,
            d_rw
        );
    }

    #[test]
    fn cartesian_gradient_is_antisymmetric() {
        let jet = gamma_lr_jet(1.6, 1.3, 2.5, 0.3);
        let r_vec = Vec3::new(1.5, -1.2, 0.8);
        let r = r_vec.norm();
        let r_unit_scaled = r_vec / r;
        let grad_a = radial_to_cartesian_grad(jet.d_r, r_vec, r);
        // grad_a should be f'(R) * (R_A - R_B)/R; grad_b is the negative.
        let expected = r_unit_scaled * jet.d_r;
        assert!((grad_a.x - expected.x).abs() < 1e-13);
        assert!((grad_a.y - expected.y).abs() < 1e-13);
        assert!((grad_a.z - expected.z).abs() < 1e-13);
    }

    #[test]
    fn monotone_increase_toward_full_coulomb() {
        let tau = tau_from_hardness(0.45);
        let mut prev = 0.0;
        for &w in &[0.1, 0.3, 0.6, 0.8, 1.0] {
            let g = gamma_lr(tau, tau, 0.0, w);
            assert!(g > prev, "gamma not increasing at w={w}: {g} <= {prev}");
            prev = g;
        }
        // Approaches U = 5 tau / 16 from below within the supported range.
        assert!(prev < 5.0 * tau / 16.0);
    }

    /// Closed form of the equal-exponent full-Coulomb Slater kernel.
    fn gamma_full_equal_ref(tau: f64, r: f64) -> f64 {
        if r < 1.0e-9 {
            return 5.0 * tau / 16.0;
        }
        let e = (-tau * r).exp();
        1.0 / r
            - e * (1.0 / r
                + 11.0 * tau / 16.0
                + 3.0 * tau * tau * r / 16.0
                + tau * tau * tau * r * r / 48.0)
    }

    fn gamma_sr_reference(tau_a: f64, tau_b: f64, r: f64, omega: f64) -> f64 {
        let ta2 = tau_a * tau_a;
        let tb2 = tau_b * tau_b;
        let pref = 2.0 * ta2 * ta2 * tb2 * tb2 / PI;
        let q_max = 25.0 * tau_a.max(tau_b);
        let n: usize = 400_000;
        let h = q_max / n as f64;
        let integrand = |q: f64| {
            let s = if q * r < 1.0e-12 {
                1.0
            } else {
                (q * r).sin() / (q * r)
            };
            let da = q * q + ta2;
            let db = q * q + tb2;
            let screen = 1.0 - (-(q * q) / (4.0 * omega * omega)).exp();
            s * screen / (da * da * db * db)
        };
        let mut acc = integrand(0.0) + integrand(q_max);
        for i in 1..n {
            let q = i as f64 * h;
            acc += if i % 2 == 1 { 4.0 } else { 2.0 } * integrand(q);
        }
        pref * acc * h / 3.0
    }

    #[test]
    fn gamma_full_matches_closed_form() {
        let tau = tau_from_hardness(0.47);
        assert!((gamma_full(tau, tau, 0.0) - 5.0 * tau / 16.0).abs() < 1e-7);
        for &r in &[0.5, 1.0, 2.5, 5.0, 9.0] {
            let got = gamma_full(tau, tau, r);
            let want = gamma_full_equal_ref(tau, r);
            assert!(
                (got - want).abs() < 1e-7 * (1.0 + want.abs()),
                "r={r}: {got} vs {want}"
            );
        }
        assert!((gamma_full(1.6, 1.3, 2.0) - gamma_full(1.3, 1.6, 2.0)).abs() < 1e-12);
    }

    #[test]
    fn gamma_full_derivatives_match_fd() {
        let (ta, tb, r) = (1.6, 1.3, 2.5);
        let jet = gamma_full_jet(ta, tb, r);
        let h = 1e-5;
        let d_r = (gamma_full(ta, tb, r + h) - gamma_full(ta, tb, r - h)) / (2.0 * h);
        assert!((jet.d_r - d_r).abs() < 1e-6, "d_r {} vs {}", jet.d_r, d_r);
        assert_eq!(jet.d_omega, 0.0);
    }

    #[test]
    fn gamma_sr_matches_reference_and_limits() {
        for &(ta, tb, r, w) in &[
            (1.6, 1.3, 2.5, 0.3),
            (1.44, 1.44, 1.0, 0.5),
            (2.0, 0.9, 4.0, 0.8),
        ] {
            let got = gamma_sr(ta, tb, r, w);
            let want = gamma_sr_reference(ta, tb, r, w);
            assert!(
                (got - want).abs() < 1e-6 * (1.0 + want.abs()),
                "ta={ta} r={r} w={w}: {got} vs {want}"
            );
        }
        let tau = tau_from_hardness(0.45);
        // omega -> 0: gamma_sr -> gamma_full (gamma_lr ~ 2 omega / sqrt(pi) -> 0).
        let sr_small = gamma_sr(tau, tau, 2.0, 1e-5);
        let full = gamma_full(tau, tau, 2.0);
        assert!((sr_small - full).abs() < 1e-4, "{sr_small} vs {full}");
        // Larger omega moves weight into the long-range channel: SR shrinks.
        let sr_big = gamma_sr(tau, tau, 2.0, OMEGA_MAX_SUPPORTED);
        assert!(sr_big.abs() < full.abs());
    }

    #[test]
    fn experimental_corrections_preset_is_the_fitted_optimum() {
        use super::experimental_corrections as ec;
        // Regression guard: these are the v0.4.4 MOR41-fit uniform-optimum values that the
        // `--experimental-corrections` flag / `experimental_corrections=True` keyword ship.
        // Changing a value here changes the shipped preset, so edit deliberately (and re-fit).
        assert_eq!(ec::OMEGA, 0.05);
        assert_eq!(ec::EXX_SHORT_RANGE, 0.0);
        assert_eq!(ec::EXX_LONG_RANGE, 1.0576);
        assert_eq!(ec::FOURTH_ORDER_C, 0.6499);
        assert_eq!(ec::ONE_CENTER_D, OneCenterDMode::DOnlyJk);

        // The preset must describe an actually-active configuration: a pure long-range
        // exchange channel (c_SR = 0 < c_LR), a resolvable omega, and a d-only onsite Fock
        // exchange. This catches a preset accidentally wired to an inert/invalid state.
        let rs = RangeSeparationOptions {
            enabled: true,
            omega: ec::OMEGA,
            exx_short_range: ec::EXX_SHORT_RANGE,
            exx_long_range: ec::EXX_LONG_RANGE,
            exchange_density: ExchangeDensity::Fluctuation,
            diagnostics: false,
        };
        assert!(rs.has_exchange());
        assert!(rs.needs_long_range());
        assert!(!rs.needs_short_range());
        assert!(ec::OMEGA > 0.0 && ec::OMEGA <= OMEGA_MAX_SUPPORTED);
        let oc = OneCenterDOptions {
            enabled: true,
            mode: ec::ONE_CENTER_D,
            diagnostics: false,
        };
        assert!(oc.is_active());
    }
}
