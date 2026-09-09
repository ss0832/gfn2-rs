// SPDX-License-Identifier: GPL-3.0-or-later
//! The shell-resolved isotropic electrostatic (IES) kernel at a wavevector:
//! `gamma_st(q) = sum_L gamma_st(L) e^{iq.L}`, with its first and second
//! derivatives in the pair vector.
//!
//! # What is summed
//!
//! `gamma_st(L)` is the Klopman-Ohno kernel between shell `s` in the home cell
//! and shell `t` in cell `L`. In three dimensions the crate splits it, exactly as
//! the SCF's `build_shell_scc_kernel` does, into
//!
//! * the on-site value `gamma_st(0)` for two shells on one atom,
//! * the `1/r` Coulomb part, Ewald summed,
//! * the leading `c_st / r^3` Klopman-Ohno tail, Ewald summed (`alphaj = 2`),
//! * the fast-decaying residual `gamma_KO - 1/r - c/r^3`, summed directly.
//!
//! Each part gets the phase `e^{iq.L}` on its real-space images; the two Ewald
//! reciprocal sums run over `G + q` instead of `G`. That is the whole
//! difference from the `q = 0` kernel: Poisson summation of `sum_L f(d+L)
//! e^{iq.L}` gives `(1/V) sum_G f^(G - q) e^{i(G-q).d}`, i.e. `(1/V) sum_G
//! f^(|G+q|) e^{-i(G+q).d}` after `G -> -G`.
//!
//! # The `G = 0` term
//!
//! At `q = 0` the Coulomb `G = 0` term diverges and is dropped (charge
//! neutrality; the `r^-3` one is replaced by the ball-truncated
//! [`crate::ko_ewald::r3_ewald_g0_e1`], the convention that made the total
//! energy splitting-independent — see `tests/physics.rs`). At `q != 0` there
//! is NOTHING to regularise: both terms are finite, `4 pi e^{-q^2/4a^2} /
//! (V q^2)` and `2 pi E1(q^2/4a^2) / V`, and they are simply the `G + q = q`
//! members of the reciprocal series. Their apparent `alpha` dependence is what
//! balances the real-space sums' — the phased kernel with them included is
//! splitting-independent to 1e-12 (measured in `q_tests`), and DROPPING them
//! leaves a splitting-dependent number. They are the non-analytic part of the
//! kernel as `q -> 0`, kept or dropped by one switch
//! ([`crate::dfpt::LongRange`]) so their effect can be measured; `Off` is a
//! diagnostic at the shipped splitting, not a second physical kernel.
//!
//! # Conventions
//!
//! The pair vector is `d = r_atom(t) - r_atom(s)`; derivatives are with
//! respect to `d`. `grad_0` / `hess_0` are the unphased (`q = 0`, `G = 0`
//! excluded) sums the `delta_ab` diagonal blocks of the force constants need.

use std::f64::consts::PI;

use crate::basis::BasisSet;
use crate::electronic::shell_hardness;
use crate::error::{Gfn2Error, Result};
use crate::kpoints::KPoint;
use crate::ko_ewald::{
    expint_e1, periodic_dimensionality, r3_ewald_g0_e1, r3_real_kernel,
    r3_real_kernel_derivative, r3_real_kernel_second_derivative, r3_self_potential,
    PeriodicDimensionality,
};
use crate::lattice::{ImageOffset, Lattice};
use crate::math::{erfc, Vec3};
use crate::model::{atom_r3_coefficient, klopman_ohno_gamma, klopman_ohno_gamma_derivatives, Gfn2PbcModel};
use crate::system::PeriodicSystem;

use super::complex::{C64, CMat};

const DIST_EPS: f64 = 1.0e-12;

/// A phased lattice sum of one radial function: value, gradient and Hessian in
/// the pair vector.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PhasedSum {
    pub value: C64,
    pub grad: [C64; 3],
    pub hess: [[C64; 3]; 3],
}

impl PhasedSum {
    pub(crate) fn zero() -> Self {
        Self {
            value: C64::zero(),
            grad: [C64::zero(); 3],
            hess: [[C64::zero(); 3]; 3],
        }
    }

    /// Add `phase * f(|dvec|)` with the radial jet `(f, f', f'')`.
    fn add_radial(&mut self, dvec: Vec3, r: f64, f: f64, f1: f64, f2: f64, phase: C64) {
        let e = [dvec.x / r, dvec.y / r, dvec.z / r];
        self.value = self.value.add(phase.scale(f));
        for a in 0..3 {
            self.grad[a] = self.grad[a].add(phase.scale(f1 * e[a]));
            for b in 0..3 {
                let delta = if a == b { 1.0 } else { 0.0 };
                let h = f2 * e[a] * e[b] + (f1 / r) * (delta - e[a] * e[b]);
                self.hess[a][b] = self.hess[a][b].add(phase.scale(h));
            }
        }
    }

    /// Add one reciprocal-space term `coeff * e^{-i k.d}`.
    fn add_reciprocal(&mut self, k: Vec3, coeff: f64, d: Vec3) {
        let phase = C64::from_angle(-k.dot(d)).scale(coeff);
        let kv = k.to_array();
        self.value = self.value.add(phase);
        for a in 0..3 {
            // d/dd_a e^{-ik.d} = -i k_a e^{-ik.d}
            self.grad[a] = self.grad[a].add(phase.mul(C64::new(0.0, -kv[a])));
            for b in 0..3 {
                self.hess[a][b] = self.hess[a][b].add(phase.scale(-kv[a] * kv[b]));
            }
        }
    }

    fn add_scaled(&mut self, rhs: &Self, scale: f64) {
        self.value = self.value.add(rhs.value.scale(scale));
        for a in 0..3 {
            self.grad[a] = self.grad[a].add(rhs.grad[a].scale(scale));
            for b in 0..3 {
                self.hess[a][b] = self.hess[a][b].add(rhs.hess[a][b].scale(scale));
            }
        }
    }
}

/// `2 pi q_frac . n` for the image offset `n`.
#[inline]
pub(crate) fn q_phase(q: KPoint, offset: ImageOffset) -> f64 {
    2.0 * PI
        * (q.fractional[0] * offset.n[0] as f64
            + q.fractional[1] * offset.n[1] as f64
            + q.fractional[2] * offset.n[2] as f64)
}

/// Cartesian wavevector of a fractional `q`.
pub(crate) fn q_cartesian(lattice: &Lattice, q: KPoint) -> Vec3 {
    let b = lattice.reciprocal_vectors_2pi();
    b[0] * q.fractional[0] + b[1] * q.fractional[1] + b[2] * q.fractional[2]
}

/// The Ewald reciprocal-lattice set for a phased sum: every `G` with
/// `|G + q| <= cutoff`, as `G + q`, flagged when `G = 0`.
///
/// Enumerated on `|G + q|` rather than `|G|` because that is the sphere an
/// `n`-fold supercell's own reciprocal lattice enumerates: its vectors are
/// exactly the primitive `G + q_j`, and the commensurate-`q` identity against
/// that supercell is the acceptance test of this module.
fn shifted_reciprocal_vectors(lattice: &Lattice, q_cart: Vec3, cutoff: f64) -> Vec<(Vec3, bool)> {
    let cutoff2 = cutoff * cutoff;
    lattice
        .reciprocal_vectors_within(cutoff + q_cart.norm(), true)
        .into_iter()
        .filter_map(|(hkl, g)| {
            let k = g + q_cart;
            let k2 = k.norm2();
            (k2 <= cutoff2 + 64.0 * f64::EPSILON * cutoff2.max(1.0))
                .then_some((k, hkl == [0, 0, 0]))
        })
        .collect()
}

/// Real-space image offsets whose translation can bring any atom pair within
/// `cutoff`.
fn image_offsets_for(lattice: &Lattice, cutoff: f64, max_pair_distance: f64) -> Vec<ImageOffset> {
    lattice.image_offsets(cutoff + max_pair_distance + 1.0e-6)
}

/// The Ewald `1/r` lattice sum at `q` for one atom pair (`d = r_b - r_a`),
/// self-excluded (`L = 0` skipped when `d = 0`).
#[allow(clippy::too_many_arguments)]
fn coulomb_ewald_at_q(
    lattice: &Lattice,
    d: Vec3,
    same_atom: bool,
    q: KPoint,
    alpha: f64,
    real_offsets: &[ImageOffset],
    recip: &[(Vec3, bool)],
    include_g0: bool,
    real_cutoff: f64,
) -> PhasedSum {
    let mut out = PhasedSum::zero();
    let c = 2.0 * alpha / PI.sqrt();
    for &offset in real_offsets {
        let dvec = d + lattice.translation(offset);
        let r = dvec.norm();
        if r <= DIST_EPS || r > real_cutoff {
            continue;
        }
        let ar = alpha * r;
        let erfcv = erfc(ar);
        let expv = (-(ar * ar)).exp();
        let f = erfcv / r;
        let f1 = -erfcv / (r * r) - c * expv / r;
        let f2 = 2.0 * erfcv / r.powi(3) + 2.0 * c * expv / (r * r) + 2.0 * c * alpha * alpha * expv;
        out.add_radial(dvec, r, f, f1, f2, C64::from_angle(q_phase(q, offset)));
    }
    let volume = lattice.volume();
    for &(k, is_g0) in recip {
        let k2 = k.norm2();
        if k2 <= DIST_EPS * DIST_EPS || (is_g0 && !include_g0) {
            continue;
        }
        let coeff = (4.0 * PI / volume) * (-k2 / (4.0 * alpha * alpha)).exp() / k2;
        out.add_reciprocal(k, coeff, d);
    }
    if same_atom {
        // The reciprocal series includes the `L = 0` image, whose smooth part
        // `erf(alpha r)/r = (2 alpha/sqrt(pi)) (1 - alpha^2 r^2 / 3 + ...)` the
        // real-space sum never adds (the site itself is excluded). Remove its
        // value AND its Hessian at `r = 0`; its gradient there is zero. Without
        // the Hessian term the same-atom entries would carry `-4 alpha^3 /
        // (3 sqrt(pi)) I`, a splitting-parameter artefact (measured: 9.4e-3
        // between alpha = 0.20 and 0.31 while value and gradient agreed to
        // 1e-12).
        out.value = out.value.sub(C64::real(2.0 * alpha / PI.sqrt()));
        let self_hessian = 4.0 * alpha.powi(3) / (3.0 * PI.sqrt());
        for a in 0..3 {
            out.hess[a][a] = out.hess[a][a].add(C64::real(self_hessian));
        }
    }
    out
}

/// The Ewald `1/r^3` lattice sum at `q` for one atom pair, unit coefficient,
/// self-excluded, with the `G = 0` conventions of [`crate::ko_ewald`].
#[allow(clippy::too_many_arguments)]
fn r3_ewald_at_q(
    lattice: &Lattice,
    d: Vec3,
    same_atom: bool,
    q: KPoint,
    alpha: f64,
    real_offsets: &[ImageOffset],
    recip: &[(Vec3, bool)],
    include_g0: bool,
    real_cutoff: f64,
    q_is_zero: bool,
) -> PhasedSum {
    let mut out = PhasedSum::zero();
    for &offset in real_offsets {
        let dvec = d + lattice.translation(offset);
        let r = dvec.norm();
        if r <= DIST_EPS || r > real_cutoff {
            continue;
        }
        out.add_radial(
            dvec,
            r,
            r3_real_kernel(r, alpha),
            r3_real_kernel_derivative(r, alpha),
            r3_real_kernel_second_derivative(r, alpha),
            C64::from_angle(q_phase(q, offset)),
        );
    }
    let volume = lattice.volume();
    for &(k, is_g0) in recip {
        let k2 = k.norm2();
        if is_g0 && q_is_zero {
            // The regularized, ball-truncated `G = 0` value (see
            // `r3_ewald_g0_e1`): a uniform constant, no derivatives.
            out.value = out
                .value
                .add(C64::real(2.0 * PI * r3_ewald_g0_e1(alpha, real_cutoff) / volume));
            continue;
        }
        if k2 <= DIST_EPS * DIST_EPS || (is_g0 && !include_g0) {
            continue;
        }
        let coeff = 2.0 * PI * expint_e1(k2 / (4.0 * alpha * alpha)) / volume;
        out.add_reciprocal(k, coeff, d);
    }
    if same_atom {
        // The smooth `L = 0` term `erf(alpha r)/r^3 - (2 alpha/sqrt(pi))
        // e^{-alpha^2 r^2}/r^2 = (2/sqrt(pi)) [2 alpha^3/3 - (2/5) alpha^5 r^2
        // + ...]`: remove its value (`r3_self_potential`) and its Hessian
        // `-(8 alpha^5 / (5 sqrt(pi))) I` at the site itself.
        out.value = out.value.add(C64::real(r3_self_potential(alpha)));
        let self_hessian = 8.0 * alpha.powi(5) / (5.0 * PI.sqrt());
        for a in 0..3 {
            out.hess[a][a] = out.hess[a][a].add(C64::real(self_hessian));
        }
    }
    out
}

/// The shell-resolved IES kernel at `q`, with derivatives.
#[derive(Clone, Debug)]
pub(crate) struct IesKernelAtQ {
    pub nshell: usize,
    pub q: KPoint,
    /// `gamma_st(q)`.
    pub value: CMat,
    /// `d gamma_st(q) / d d`, `d = r_atom(t) - r_atom(s)`; index `s * nshell + t`.
    pub grad_q: Vec<[C64; 3]>,
    /// The same at `q = 0` with `G = 0` excluded (real).
    pub grad_0: Vec<[f64; 3]>,
    pub hess_q: Vec<[[C64; 3]; 3]>,
    pub hess_0: Vec<[[f64; 3]; 3]>,
    /// Whether the `G = 0` term of the phased reciprocal sums was included.
    pub long_range_g0_included: bool,
}

impl IesKernelAtQ {
    #[inline]
    pub(crate) fn at(&self, s: usize, t: usize) -> usize {
        s * self.nshell + t
    }
}

/// Build the kernel. `include_g0` keeps the `G = 0` reciprocal terms at
/// `q != 0`; at `q = 0` they are always handled by the `q = 0` conventions.
pub(crate) fn build_ies_kernel_at_q(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    basis: &BasisSet,
    q: KPoint,
    include_g0: bool,
) -> Result<IesKernelAtQ> {
    let lattice = system.lattice.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput("the phased IES kernel needs a lattice".to_string())
    })?;
    if periodic_dimensionality(system.lattice.as_ref()) != PeriodicDimensionality::ThreeD {
        return Err(Gfn2Error::InvalidInput(
            "the phased IES kernel is implemented for fully periodic (3D) cells only; the 1D/2D \
             phased Ewald sums do not exist yet"
                .to_string(),
        ));
    }
    let params = &model.params;
    let gexp = params.required_global("alphaj")?;
    let subtract_r3 = (gexp - 2.0).abs() <= 1.0e-10;
    let nat = system.atoms.len();
    let nshell = basis.shells.len();
    let alpha = model.ewald.alpha.max(1.0e-12);
    let q_cart = q_cartesian(lattice, q);
    let q_is_zero = q
        .fractional
        .iter()
        .all(|f| (f - f.round()).abs() <= 1.0e-10);
    let include_g0 = include_g0 && !q_is_zero;
    let zero_q = KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    };

    let mut max_pair = 0.0_f64;
    for a in 0..nat {
        for b in 0..nat {
            max_pair = max_pair.max((system.atoms[b].position - system.atoms[a].position).norm());
        }
    }
    let ewald_offsets = image_offsets_for(lattice, model.ewald.real_cutoff, max_pair);
    let short_offsets = image_offsets_for(lattice, model.cutoffs.scc_short_range, max_pair);
    let recip_q = shifted_reciprocal_vectors(lattice, q_cart, model.ewald.reciprocal_cutoff);
    let recip_0 = shifted_reciprocal_vectors(lattice, Vec3::zero(), model.ewald.reciprocal_cutoff);

    // Atom-level Ewald sums, once per atom pair.
    let mut coul_q = Vec::with_capacity(nat * nat);
    let mut coul_0 = Vec::with_capacity(nat * nat);
    let mut r3_q = Vec::with_capacity(nat * nat);
    let mut r3_0 = Vec::with_capacity(nat * nat);
    for a in 0..nat {
        for b in 0..nat {
            let d = system.atoms[b].position - system.atoms[a].position;
            let same = a == b;
            coul_q.push(coulomb_ewald_at_q(
                lattice,
                d,
                same,
                q,
                alpha,
                &ewald_offsets,
                &recip_q,
                include_g0,
                model.ewald.real_cutoff,
            ));
            coul_0.push(coulomb_ewald_at_q(
                lattice,
                d,
                same,
                zero_q,
                alpha,
                &ewald_offsets,
                &recip_0,
                false,
                model.ewald.real_cutoff,
            ));
            if subtract_r3 {
                r3_q.push(r3_ewald_at_q(
                    lattice,
                    d,
                    same,
                    q,
                    alpha,
                    &ewald_offsets,
                    &recip_q,
                    include_g0,
                    model.ewald.real_cutoff,
                    q_is_zero,
                ));
                r3_0.push(r3_ewald_at_q(
                    lattice,
                    d,
                    same,
                    zero_q,
                    alpha,
                    &ewald_offsets,
                    &recip_0,
                    false,
                    model.ewald.real_cutoff,
                    true,
                ));
            }
        }
    }

    let hardness = basis
        .shells
        .iter()
        .map(|shell| shell_hardness(params, shell))
        .collect::<Result<Vec<_>>>()?;

    let mut value = CMat::zeros(nshell, nshell);
    let mut grad_q = vec![[C64::zero(); 3]; nshell * nshell];
    let mut grad_0 = vec![[0.0_f64; 3]; nshell * nshell];
    let mut hess_q = vec![[[C64::zero(); 3]; 3]; nshell * nshell];
    let mut hess_0 = vec![[[0.0_f64; 3]; 3]; nshell * nshell];
    for (s, shell_s) in basis.shells.iter().enumerate() {
        let a = shell_s.atom_index;
        for (t, shell_t) in basis.shells.iter().enumerate() {
            let b = shell_t.atom_index;
            let d = system.atoms[b].position - system.atoms[a].position;
            let c_st = if subtract_r3 {
                atom_r3_coefficient(hardness[s], hardness[t], gexp)
            } else {
                0.0
            };
            let mut total_q = PhasedSum::zero();
            let mut total_0 = PhasedSum::zero();
            if a == b {
                total_q.value = total_q
                    .value
                    .add(C64::real(klopman_ohno_gamma(hardness[s], hardness[t], 0.0, gexp)));
            }
            total_q.add_scaled(&coul_q[a * nat + b], 1.0);
            total_0.add_scaled(&coul_0[a * nat + b], 1.0);
            if subtract_r3 {
                total_q.add_scaled(&r3_q[a * nat + b], c_st);
                total_0.add_scaled(&r3_0[a * nat + b], c_st);
            }
            // The short-range residual, directly summed with phases.
            for &offset in &short_offsets {
                let dvec = d + lattice.translation(offset);
                let r = dvec.norm();
                if r <= DIST_EPS || r > model.cutoffs.scc_short_range {
                    continue;
                }
                let (g, g1, g2) = klopman_ohno_gamma_derivatives(hardness[s], hardness[t], r, gexp);
                let inv = 1.0 / r;
                let f = g - inv - c_st * inv.powi(3);
                let f1 = g1 + inv * inv + 3.0 * c_st * inv.powi(4);
                let f2 = g2 - 2.0 * inv.powi(3) - 12.0 * c_st * inv.powi(5);
                total_q.add_radial(dvec, r, f, f1, f2, C64::from_angle(q_phase(q, offset)));
                total_0.add_radial(dvec, r, f, f1, f2, C64::real(1.0));
            }
            let idx = s * nshell + t;
            value.set(s, t, total_q.value);
            grad_q[idx] = total_q.grad;
            hess_q[idx] = total_q.hess;
            for i in 0..3 {
                grad_0[idx][i] = total_0.grad[i].re;
                for j in 0..3 {
                    hess_0[idx][i][j] = total_0.hess[i][j].re;
                }
            }
        }
    }
    Ok(IesKernelAtQ {
        nshell,
        q,
        value,
        grad_q,
        grad_0,
        hess_q,
        hess_0,
        long_range_g0_included: include_g0,
    })
}
