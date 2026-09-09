// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** anisotropic-electrostatics (AES) head family of the
//! fully-analytic NN-xTB Hessian (`atom.dpol`, `atom.qpol`,
//! `global.aesdmp3`, `global.aesdmp5`, `global.aesexp`, `global.aesshift`,
//! `global.aesrmax`).
//!
//! One family of the Eq. 25 assembly in [`super::hessian_analytic`]; see that
//! module for the block decomposition and the conventions. Molecular
//! references only — the whole analytic-Hessian path is molecular, and the
//! Ewald AES path splits the same damping kernel across
//! real/reciprocal/correction sections, so a lattice is rejected outright.
//!
//! # The energy this differentiates
//!
//! The direct (molecular) AES energy of [`crate::aes::direct_aes_potentials`]
//! is, over DIRECTED short-range pairs at weight `1/2`,
//!
//! ```text
//! E_pair = sum_ij 1/2 [ f(Rbar, r; dmp3) e3_ij + f(Rbar, r; dmp5) e5_ij ]
//! e3_ij  = grad . (q_j mu_i - q_i mu_j)
//! e5_ij  = SIGN mu_i . H . mu_j + COEFF (q_i Theta_j:H + q_j Theta_i:H)
//! f      = 1/(1 + 6 rho^dmp),   rho = Rbar/r,  Rbar = (R_i + R_j)/2
//! ```
//!
//! (`SIGN` = [`AES_REAL_MUMU_SIGN`], `COEFF` = [`AES_QTHETA_COEFF`]; `grad`
//! and `H` are the first/second derivatives of `1/r`), plus the ON-SITE
//! polarization
//!
//! ```text
//! E_onsite = sum_A [ 0.01 dpol_A |mu_A|^2 + 0.01 qpol_A ||Theta_A||^2 ]
//! ```
//!
//! and the logistic damping radius that carries the three remaining globals,
//!
//! ```text
//! R_A = base_A + (rmax - base_A) s(w),  s = sigmoid,
//! w   = kexp (CN_A - vCN_A - shift),    kexp = `aesexp`, shift = `aesshift`.
//! ```
//!
//! # Derivation
//!
//! Second derivatives that vanish identically, and why:
//!
//! * `d2E/ddpol_A ddpol_B = d2E/ddpol_A dqpol_B = d2E/dqpol_A dqpol_B = 0` —
//!   `E_onsite` is exactly LINEAR in each on-site polarizability at frozen
//!   multipoles, and no other AES term reads them.
//! * `d2E/ddpol_A dg = d2E/dqpol_A dg = 0` for every damping global `g` — the
//!   on-site term carries no damping and the pair term carries no `dpol`/`qpol`.
//!   The whole `dpol`/`qpol` block of `k_frozen` is therefore ZERO; those two
//!   heads reach the Hessian only through `mix` and `a_ops`.
//! * `d2E/ddmp3 ddmp5 = 0` — `dmp3` lives only in the `e3` channel's damping and
//!   `dmp5` only in the `e5` channel's.
//! * `d2Rbar/drmax^2 = 0` — the radius is AFFINE in `rmax`
//!   (`R = base + (rmax - base) s`), so only the `rmax x {kexp, shift}` crosses
//!   survive of the radius curvature. `d2Rbar/dkexp dshift`, `d2Rbar/dkexp^2`
//!   and `d2Rbar/dshift^2` do NOT vanish and are carried explicitly.
//! * `B_th = d2E/dW dth = 0` — none of the seven heads moves the basis
//!   (`dS/dth = 0`), so there is no Pulay/`W` block.
//! * `d2E/dth dth'` picks up NO multipole chain: `q`, `mu` and `Theta` depend on
//!   `theta` only through the AO moment integrals, which these seven heads
//!   leave untouched.
//!
//! # The metric term (the expensive trap)
//!
//! "Frozen" holds `P` and `W` fixed AS MATRICES, not the CAMM multipoles. The
//! multipoles are functionals of `P` AND of the ket-centred moment integrals
//! `S`, `<mu|r-R_nu|nu>`, `<mu|(r-R_nu)(r-R_nu)|nu>`, so at frozen `P` they
//! STILL move with the geometry. Every AES parameter partial is bilinear (the
//! damping globals) or quadratic (`dpol`/`qpol`) in those multipoles, so
//! `d2E/dR_a dth|_P` picks up
//!
//! ```text
//! sum_munu P_munu sum_k V^(b)_k[atom(nu)] dm_k(mu,nu)/dR_a
//! ```
//!
//! with `V^(b)` the conjugate potentials of `sum_th J_b,th dE/dth` with respect
//! to `(q, mu, Theta)` — the same object that is `a_ops[b]` once folded against
//! `dm/dP` instead of `dm/dR`. That term belongs HERE; the caller's
//! `Tr(dP/dR_a . A^(b))` fold only covers the `dP` half. The damping radii add a
//! second geometry chain of the same kind through the coordination number.
//!
//! The moment fold, the ket-atom assignment and the `gfn2_traceless` adjoint on
//! the quadrupole potentials mirror the validated position-gradient walk
//! (`native_gradient::density_multipole_projection_derivative` together with
//! `AesPotentials::finish`) exactly.

use std::collections::HashMap;
use std::env;

use crate::aes::{AES_QTHETA_COEFF, AES_REAL_MUMU_SIGN};
use crate::coordination::CoordinationOptions;
use crate::electronic::{density_multipoles, ElectronicOptions, ElectronicResult};
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::multipole::{screened_grad_hessian, AtomicMultipole};
use crate::pairlist::for_each_directed_short_range_pair;
use crate::system::PeriodicSystem;

/// Heads this module covers.
///
/// `atom.rcov` is here because the AES damping radius is one of the only two
/// consumers of the GFN2 coordination number (the other is the H0 onsite
/// level), so the CN counting radius reaches the anisotropic electrostatics
/// even though it is not an AES parameter. It enters as a sixth radius axis;
/// see [`AX_CN`].
pub(crate) const AES_HEADS: [&str; 10] = [
    "atom.dpol",
    "atom.qpol",
    "atom.mprad",
    "atom.mpvcn",
    "atom.rcov",
    "global.aesdmp3",
    "global.aesdmp5",
    "global.aesexp",
    "global.aesshift",
    "global.aesrmax",
];

/// The five damping globals, in the `[dmp3, dmp5, kexp, shift, rmax]` slot
/// order used by every array below (and by
/// [`crate::aes::direct_aes_damping_partials_with_atom_radii`]).
const DAMPING_HEADS: [&str; 5] = [
    "global.aesdmp3",
    "global.aesdmp5",
    "global.aesexp",
    "global.aesshift",
    "global.aesrmax",
];

/// Degenerate-separation guard, matching `aes::DIST_EPS`.
const DIST_EPS: f64 = 1.0e-12;
/// Mirrors `aes::DEFAULT_AES_CN_CUTOFF`.
const DEFAULT_AES_CN_CUTOFF: f64 = 30.0;

/// Packed moment slots: `[S, x, y, z, xx, xy, yy, xz, yz, zz]`, the order of
/// `AoImageIntegralPair::moments` and of `IntegralMatrices`.
const NMOMENT: usize = 10;

// ---------------------------------------------------------------------------
// component mask (diagnostics parity with the production kernel)
// ---------------------------------------------------------------------------

/// Replica of `aes::AesComponentMask` for the `DIRECT` section.
#[derive(Clone, Copy)]
struct ComponentMask {
    qmu: bool,
    mumu: bool,
    qtheta: bool,
}

impl ComponentMask {
    const fn all() -> Self {
        Self {
            qmu: true,
            mumu: true,
            qtheta: true,
        }
    }
    const fn none() -> Self {
        Self {
            qmu: false,
            mumu: false,
            qtheta: false,
        }
    }
}

/// Same env-var contract as `aes::aes_component_mask_from_env`
/// (`GFN2_AES_DIRECT_COMPONENTS`, else `GFN2_AES_COMPONENTS`, else all on).
/// Replicated rather than shared so this family can never differentiate a
/// different kernel than the one the production partials evaluate.
fn component_mask_from_env() -> ComponentMask {
    let Ok(raw) = env::var("GFN2_AES_DIRECT_COMPONENTS")
        .or_else(|_| env::var("GFN2_AES_COMPONENTS"))
    else {
        return ComponentMask::all();
    };
    let text = raw.trim().to_ascii_lowercase();
    if text.is_empty() || text == "all" || text == "1" || text == "true" {
        return ComponentMask::all();
    }
    let mut mask = ComponentMask::none();
    if text == "none" || text == "0" || text == "false" {
        return mask;
    }
    for part in text.split(|c: char| c == ',' || c == ';' || c.is_ascii_whitespace()) {
        match part.trim() {
            "qmu" | "q-mu" | "charge-dipole" => mask.qmu = true,
            "mumu" | "mu-mu" | "dipole-dipole" => mask.mumu = true,
            "qtheta" | "q-theta" | "charge-quadrupole" => mask.qtheta = true,
            _ => {}
        }
    }
    mask
}

// ---------------------------------------------------------------------------
// damping radius jet
// ---------------------------------------------------------------------------

/// `R_A(kexp, shift, rmax; CN_A)` with every derivative this family needs.
///
/// Slot order of the parameter axes is `[kexp, shift, rmax]` — i.e. global
/// slots `2..5` shifted down by two.
#[derive(Clone, Copy, Default)]
struct RadiusJet {
    value: f64,
    /// `dR/d[kexp, shift, rmax, r0, vcn]`.
    d: [f64; N_RADIUS_AXES],
    /// `d2R/d[kexp, shift, rmax, r0, vcn]^2`.
    d2: [[f64; N_RADIUS_AXES]; N_RADIUS_AXES],
    /// `dR/dCN`.
    dcn: f64,
    /// `d2R/d[kexp, shift, rmax, r0, vcn] dCN`.
    d_dcn: [f64; N_RADIUS_AXES],
}

/// Parameter axes of [`RadiusJet`], in slot order
/// `[kexp, shift, rmax, r0, vcn, cn]`. The first three are the damping GLOBALS
/// (`global.aesexp/aesshift/aesrmax`, i.e. global slots `2..5` shifted down by
/// two); then the PER-ATOM radius heads `atom.mprad` (`r0`) and `atom.mpvcn`
/// (`vcn`); and last the COORDINATION NUMBER, which is an axis rather than a
/// parameter.
///
/// `CN` earns an axis because `atom.rcov` moves it. Treating a `rcov` tangent
/// as an effective CN tangent (see
/// [`super::hessian_analytic::RcovCnChain`]) makes every radius-mediated
/// derivative - the mixed block's damping chain, the radius curvature, the
/// crosses with `r0`/`vcn`/the damping globals - fall out of machinery that
/// already exists, instead of needing a parallel walk. Only the two terms that
/// differentiate `CN` itself rather than `R(CN)` are folded separately.
const N_RADIUS_AXES: usize = 6;
const AX_KEXP: usize = 0;
const AX_SHIFT: usize = 1;
const AX_RMAX: usize = 2;
const AX_R0: usize = 3;
const AX_VCN: usize = 4;
const AX_CN: usize = 5;

/// `R = base + (rmax - base) sigmoid(w)`, `w = kexp (CN - vCN - shift)`.
///
/// The sigmoid is evaluated as `s = 1/(1+t)` and its derivatives as
/// `s' = s(1-s)`, `s'' = s(1-s)(1-2s)`; that is algebraically the
/// `t/(1+t)^2` form of `aes::multipole_damping_radius_cn_derivatives` but stays
/// finite when `t` overflows.
fn radius_jet(
    params: &crate::params::Gfn2Parameters,
    atom_index: usize,
    z: u8,
    cn: f64,
    kexp: f64,
    shift: f64,
    rmax: f64,
) -> Result<RadiusJet> {
    let base = params.multipole_radius_for_atom(atom_index, z)?;
    let vcn = params.multipole_valence_cn_for_atom(atom_index, z)?;
    let arg = cn - vcn - shift;
    let amp = rmax - base;
    let t = (-kexp * arg).exp();
    let s = 1.0 / (1.0 + t);
    let s1 = s * (1.0 - s);
    let s2 = s1 * (1.0 - 2.0 * s);
    let mut jet = RadiusJet {
        value: base + amp * s,
        d: [amp * s1 * arg, -amp * s1 * kexp, s, 1.0 - s, 0.0, 0.0],
        d2: [[0.0; N_RADIUS_AXES]; N_RADIUS_AXES],
        dcn: amp * s1 * kexp,
        d_dcn: [
            amp * (s2 * arg * kexp + s1),
            -amp * s2 * kexp * kexp,
            s1 * kexp,
            -s1 * kexp,
            0.0,
            0.0,
        ],
    };
    // `w` is BILINEAR in (kexp, shift) and `R` is AFFINE in rmax, so the only
    // curvature entries are the ones written here; `d2R/drmax^2 = 0`.
    jet.d2[AX_KEXP][AX_KEXP] = amp * s2 * arg * arg;
    jet.d2[AX_KEXP][AX_SHIFT] = -amp * (s2 * arg * kexp + s1);
    jet.d2[AX_SHIFT][AX_KEXP] = jet.d2[AX_KEXP][AX_SHIFT];
    jet.d2[AX_SHIFT][AX_SHIFT] = amp * s2 * kexp * kexp;
    jet.d2[AX_KEXP][AX_RMAX] = s1 * arg;
    jet.d2[AX_RMAX][AX_KEXP] = jet.d2[AX_KEXP][AX_RMAX];
    jet.d2[AX_SHIFT][AX_RMAX] = -s1 * kexp;
    jet.d2[AX_RMAX][AX_SHIFT] = jet.d2[AX_SHIFT][AX_RMAX];
    // ---- the two per-atom radius axes -----------------------------------
    // IDENTITY 1: `d2R/dr0^2 = 0`. `R = r0 + (rmax - r0) s` is AFFINE in `r0`
    // (the sigmoid `s` depends on `r0` through nothing), so `dR/dr0 = 1 - s`
    // exactly and its `r0` derivative vanishes. Only the `r0 x {kexp, shift,
    // vcn}` crosses survive, and they are just `-d(s-chain)` because
    // `d amp/d r0 = -1`; `d2R/dr0 drmax = ds/dr0 = 0` likewise.
    jet.d2[AX_R0][AX_KEXP] = -s1 * arg;
    jet.d2[AX_KEXP][AX_R0] = jet.d2[AX_R0][AX_KEXP];
    jet.d2[AX_R0][AX_SHIFT] = s1 * kexp;
    jet.d2[AX_SHIFT][AX_R0] = jet.d2[AX_R0][AX_SHIFT];
    // IDENTITY 2: `d/dvcn == d/dshift` to ALL orders. `vcn` and `shift` enter
    // the model through the single combination `arg = CN - vcn - shift` and
    // through nothing else, so the two partial-derivative operators are the
    // same operator on this function. The `vcn` row/column is therefore a
    // literal copy of the `shift` row/column — including `d2R/dvcn dvcn`,
    // `d2R/dvcn dshift` and `d2R/dvcn dCN`.
    jet.d[AX_VCN] = jet.d[AX_SHIFT];
    jet.d_dcn[AX_VCN] = jet.d_dcn[AX_SHIFT];
    for other in 0..N_RADIUS_AXES {
        jet.d2[AX_VCN][other] = jet.d2[AX_SHIFT][other];
    }
    for other in 0..N_RADIUS_AXES {
        jet.d2[other][AX_VCN] = jet.d2[other][AX_SHIFT];
    }
    jet.d2[AX_VCN][AX_VCN] = jet.d2[AX_SHIFT][AX_SHIFT];
    // ---- the coordination-number axis ------------------------------------
    // IDENTITY 2 again, read the other way: `arg = CN - vcn - shift` means
    // `d/dCN == -d/dshift` as operators, so `d2R/dCN2 == d2R/dshift2` (the two
    // minus signs cancel) and `d2R/dCN dp == -d2R/dshift dp` for every other
    // axis - which is exactly the `d_dcn` row this jet already carries. So the
    // CN row of `d2` IS `d_dcn`, by definition, and the only new number is the
    // diagonal. Written LAST so the `vcn` copies above cannot clobber it.
    jet.d[AX_CN] = jet.dcn;
    jet.d_dcn[AX_CN] = jet.d2[AX_SHIFT][AX_SHIFT];
    for other in 0..N_RADIUS_AXES {
        jet.d2[AX_CN][other] = jet.d_dcn[other];
        jet.d2[other][AX_CN] = jet.d_dcn[other];
    }
    Ok(jet)
}

// ---------------------------------------------------------------------------
// damping-function jet
// ---------------------------------------------------------------------------

/// Derivatives of `f(Rbar, r; dmp) = 1/(1 + 6 (Rbar/r)^dmp)` in the three
/// variables this family differentiates: the exponent `dmp`, the mean radius
/// `Rbar` and the pair distance `r`.
#[derive(Clone, Copy, Default)]
struct DampJet {
    /// `df/d dmp`.
    f_d: f64,
    /// `df/dRbar`.
    f_r0: f64,
    /// `d2f/d dmp^2`.
    f_dd: f64,
    /// `d2f/d dmp dRbar`.
    f_dr0: f64,
    /// `d2f/dRbar^2`.
    f_r0r0: f64,
    /// `d2f/d dmp dr`.
    f_dr: f64,
    /// `d2f/dRbar dr`.
    f_r0r: f64,
}

fn damp_jet(rbar: f64, r: f64, dmp: f64) -> DampJet {
    let r_safe = r.max(DIST_EPS);
    let rho = (rbar / r_safe).max(0.0);
    if rho <= 0.0 {
        // Same degenerate guard as `aes::aes_damping_parameter_partials`.
        return DampJet::default();
    }
    let u = rho.powf(dmp);
    let den = 1.0 + 6.0 * u;
    let den2 = den * den;
    let den3 = den2 * den;
    let lg = rho.ln();
    // Exponent axis.
    let f_d = -6.0 * u * lg / den2;
    let f_dd = -6.0 * u * lg * lg / den2 + 72.0 * u * u * lg * lg / den3;
    // rho axis (chain to Rbar / r below).
    let f_rho = -6.0 * dmp * u / (rho * den2);
    let f_drho = -6.0 * u * (dmp * lg + 1.0) / (rho * den2) + 72.0 * dmp * u * u * lg / (rho * den3);
    let f_rhorho = -6.0 * dmp * (dmp - 1.0) * u / (rho * rho * den2)
        + 72.0 * dmp * dmp * u * u / (rho * rho * den3);
    // drho/dRbar = 1/r, drho/dr = -rho/r.
    DampJet {
        f_d,
        f_r0: f_rho / r_safe,
        f_dd,
        f_dr0: f_drho / r_safe,
        f_r0r0: f_rhorho / (r_safe * r_safe),
        f_dr: -f_drho * rho / r_safe,
        f_r0r: -(f_rhorho * rho + f_rho) / (r_safe * r_safe),
    }
}

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

/// The molecular branch of `aes::direct_aes_effective_cutoff`.
fn effective_cutoff_molecular(requested: f64) -> f64 {
    if requested.is_finite() && requested > 0.0 {
        requested.max(1.0e-8)
    } else {
        0.0
    }
}

/// Full symmetric 3x3 form of a packed xTB quadrupole.
#[inline]
fn full_quadrupole(q: crate::multipole::Quadrupole) -> [[f64; 3]; 3] {
    [
        [q.xx, q.xy, q.xz],
        [q.xy, q.yy, q.yz],
        [q.xz, q.yz, q.zz],
    ]
}

/// Adjoint of the CAMM projection `Theta = 1.5 Q - 0.5 Tr(Q) I` applied to the
/// packed quadrupole potential, so it can be contracted with RAW AO quadrupole
/// moments. Mirrors `aes::project_quadrupole_potentials_gfn2_raw_adjoint`.
#[inline]
fn project_quadrupole_potential(pot: &mut [f64; NMOMENT]) {
    let half_trace = 0.5 * (pot[4] + pot[6] + pot[9]);
    pot[4] = 1.5 * pot[4] - half_trace;
    pot[6] = 1.5 * pot[6] - half_trace;
    pot[9] = 1.5 * pot[9] - half_trace;
    pot[5] *= 1.5;
    pot[7] *= 1.5;
    pot[8] *= 1.5;
}

/// `(mix, a_ops, k_frozen, pot)` — the four blocks of
/// [`aes_family_blocks`].
pub(crate) type AesBlocks = (Matrix, Vec<Matrix>, Matrix, Vec<Vec<[f64; NMOMENT]>>);

/// Frozen mixed block, perturbation operators and frozen theta-theta block of
/// the AES head family.
///
/// * `tangents[b]` maps a head name to its BOUNDED output tangent along
///   Cartesian direction `b`; multiply by `scales[head]` for the physical
///   parameter tangent `J_b,th` (atom heads are `nat x 1`, globals `1 x 1`).
/// * `model` is the OVERLAID model (parameters at `p0 + s theta`) and
///   `electronic` its converged reference.
///
/// Returns `(mix, a_ops, k_frozen, pot)` with
/// `mix[a][b] = sum_th (d2 E_frozen / dR_a dth) J_b,th`,
/// `a_ops[b] = sum_th J_b,th d2 E_frozen / dP dth`,
/// `k_frozen[a][b] = sum_th,th' J_a,th (d2 E_frozen / dth dth') J_b,th'`,
/// all with `P`/`W` held fixed AS MATRICES (the responses are folded by the
/// caller), and `pot[b][A][k] = sum_th J_b,th d2 E_frozen / dM^k_A dth` — the
/// CAMM conjugate of this family's contracted first derivative, in the RAW
/// moment convention (the `gfn2_traceless` adjoint already applied), i.e. the
/// object `a_ops[b]` is built from. The `shell.exp` CROSS block folds it
/// against `dM/dzeta` instead of `dM/dP`, so it is handed out rather than
/// recomputed (see [`super::hessian_exp_family::CrossConjugate`]).
///
pub(crate) fn aes_family_blocks(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: &ElectronicOptions,
    tangents: &[HashMap<String, Matrix>],
    scales: &HashMap<String, f64>,
) -> Result<AesBlocks> {
    let _scope = crate::profile::scope("nn::hessian_aes_family");
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let nao = electronic.basis.len();
    let zero = (
        Matrix::zeros(ndim, ndim),
        vec![Matrix::zeros(nao, nao); ndim],
        Matrix::zeros(ndim, ndim),
        vec![vec![[0.0_f64; NMOMENT]; nat]; ndim],
    );
    if !options.enable_aes_scf || !AES_HEADS.iter().any(|h| scales.contains_key(*h)) {
        return Ok(zero);
    }
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "AES Hessian family: molecular references only (the periodic Ewald AES path splits \
             the damping kernel across real/reciprocal/correction sections and is not \
             differentiated here)"
                .to_string(),
        ));
    }
    if tangents.len() < ndim {
        return Err(Gfn2Error::InvalidInput(format!(
            "AES Hessian family: got {} tangent columns for {ndim} Cartesian directions",
            tangents.len()
        )));
    }

    // ---- physical parameter tangents -------------------------------------
    // Globals, in the [dmp3, dmp5, kexp, shift, rmax] slot order.
    let mut jg = vec![[0.0_f64; 5]; ndim];
    // Per-atom on-site polarizabilities, and the two per-atom RADIUS heads.
    let mut jd = vec![vec![0.0_f64; nat]; ndim];
    let mut jq = vec![vec![0.0_f64; nat]; ndim];
    let mut j_r0 = vec![vec![0.0_f64; nat]; ndim];
    let mut j_vcn = vec![vec![0.0_f64; nat]; ndim];
    for b in 0..ndim {
        for (slot, head) in DAMPING_HEADS.iter().enumerate() {
            if let (Some(t), Some(scale)) = (tangents[b].get(*head), scales.get(*head)) {
                if t.rows() == 0 || t.cols() == 0 {
                    continue;
                }
                jg[b][slot] = t[(0, 0)] * scale;
            }
        }
        for (head, dst) in [
            ("atom.dpol", &mut jd),
            ("atom.qpol", &mut jq),
            ("atom.mprad", &mut j_r0),
            ("atom.mpvcn", &mut j_vcn),
        ] {
            if let (Some(t), Some(scale)) = (tangents[b].get(head), scales.get(head)) {
                if t.rows() != nat || t.cols() == 0 {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "AES Hessian family: head {head:?} tangent is {}x{}, expected {nat}x1",
                        t.rows(),
                        t.cols()
                    )));
                }
                for a in 0..nat {
                    dst[b][a] = t[(a, 0)] * scale;
                }
            }
        }
    }
    // `atom.rcov` reaches this family through the coordination number, so its
    // tangent is gathered here but turned into an effective CN tangent below,
    // once the coordination cutoff this family uses is known.
    let j_rcov =
        super::hessian_analytic::rcov_tangent(tangents, scales, nat, ndim)?.unwrap_or_default();
    let rcov_at = |b: usize, atom: usize| -> f64 {
        j_rcov.get(b).and_then(|r| r.get(atom)).copied().unwrap_or(0.0)
    };
    let any_tangent = jg.iter().flat_map(|r| r.iter()).any(|v| *v != 0.0)
        || jd.iter().flat_map(|r| r.iter()).any(|v| *v != 0.0)
        || jq.iter().flat_map(|r| r.iter()).any(|v| *v != 0.0)
        || j_r0.iter().flat_map(|r| r.iter()).any(|v| *v != 0.0)
        || j_vcn.iter().flat_map(|r| r.iter()).any(|v| *v != 0.0)
        || !j_rcov.is_empty();
    if !any_tangent {
        return Ok(zero);
    }
    let active: Vec<usize> = (0..ndim)
        .filter(|&b| {
            jg[b].iter().any(|v| *v != 0.0)
                || jd[b].iter().any(|v| *v != 0.0)
                || jq[b].iter().any(|v| *v != 0.0)
                || j_r0[b].iter().any(|v| *v != 0.0)
                || j_vcn[b].iter().any(|v| *v != 0.0)
                || (0..nat).any(|a| rcov_at(b, a) != 0.0)
        })
        .collect();

    // ---- reference state --------------------------------------------------
    let params = &model.params;
    let damping = params.multipole_damping()?;
    let basis = &electronic.basis;
    let density = &electronic.density;
    let ints = &electronic.integrals;
    if electronic.atomic_charges.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "AES Hessian family: atomic-charge count does not match the system".to_string(),
        ));
    }
    // Recomputed from THIS `P` and THESE moment integrals so the reference is
    // bit-identical to the frozen functional's own CAMM map.
    let multipoles: Vec<AtomicMultipole> =
        density_multipoles(system, basis, ints, density, &electronic.atomic_charges)?;

    let cutoff = effective_cutoff_molecular(model.cutoffs.aes);
    let cn_cutoff = if cutoff <= 0.0 || !cutoff.is_finite() {
        0.0
    } else {
        cutoff.max(DEFAULT_AES_CN_CUTOFF)
    };
    let cn_deriv = crate::coordination::coordination_with_derivatives_and_radii(
        system,
        CoordinationOptions {
            cutoff: cn_cutoff,
            ..CoordinationOptions::default()
        },
        &crate::coordination::cn_radii_for_system(params, system)?,
    )?;
    let jets: Vec<RadiusJet> = system
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            radius_jet(
                params,
                i,
                atom.z,
                cn_deriv.cn.get(i).copied().unwrap_or(0.0),
                damping.kexp,
                damping.shift,
                damping.rmax,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    // Per-direction radius tangents and their CN derivatives.
    // rb[b][i] = sum_p J_b,p dR_i/dp; rbcn[b][i] = d(rb[b][i])/dCN_i.
    let mut rb = vec![vec![0.0_f64; nat]; ndim];
    let mut rbcn = vec![vec![0.0_f64; nat]; ndim];
    // curv[i][b] = (d2R_i/dp dq) J_b,q, so that J_a . curv[i][b] = J_a^T d2R_i J_b.
    // The radius tangent of direction `b` AT ATOM `i`. The first three axes are
    // globals (atom-independent); the last two are the per-atom radius heads,
    // so unlike before this vector genuinely depends on the atom.
    // The effective CN tangent of an `atom.rcov` direction, which is what the
    // sixth radius axis consumes.
    let rcov_chain = if j_rcov.is_empty() {
        None
    } else {
        Some(super::hessian_analytic::rcov_cn_chain(
            system,
            params,
            CoordinationOptions {
                cutoff: cn_cutoff,
                ..CoordinationOptions::default()
            },
            j_rcov.clone(),
        )?)
    };
    let dcn_at = |b: usize, atom: usize| -> f64 {
        rcov_chain
            .as_ref()
            .map(|c| c.dcn[b][atom])
            .unwrap_or(0.0)
    };
    let jv_at = |b: usize, atom: usize| -> [f64; N_RADIUS_AXES] {
        [
            jg[b][2],
            jg[b][3],
            jg[b][4],
            j_r0[b][atom],
            j_vcn[b][atom],
            dcn_at(b, atom),
        ]
    };
    let mut curv = vec![vec![[0.0_f64; N_RADIUS_AXES]; ndim]; nat];
    for i in 0..nat {
        let jet = &jets[i];
        for &b in &active {
            let jv = jv_at(b, i);
            rb[b][i] = (0..N_RADIUS_AXES).map(|p| jv[p] * jet.d[p]).sum();
            rbcn[b][i] = (0..N_RADIUS_AXES).map(|p| jv[p] * jet.d_dcn[p]).sum();
            for p in 0..N_RADIUS_AXES {
                curv[i][b][p] = (0..N_RADIUS_AXES).map(|q| jet.d2[p][q] * jv[q]).sum();
            }
        }
    }

    let mask = component_mask_from_env();
    let mut mix = Matrix::zeros(ndim, ndim);
    let mut k_frozen = Matrix::zeros(ndim, ndim);
    // Conjugate potentials of `G_b = sum_th J_b,th dE/dth` with respect to the
    // CAMM multipoles, packed in the moment-slot order.
    let mut pot = vec![vec![[0.0_f64; NMOMENT]; nat]; ndim];
    // dG_b/dCN_A, folded through the CN pair derivatives at the end.
    let mut dg_dcn = vec![vec![0.0_f64; nat]; ndim];

    // ---- pair walk --------------------------------------------------------
    let mut pairs: Vec<(usize, usize, f64, Vec3)> = Vec::new();
    for_each_directed_short_range_pair(system, cutoff, |pair| {
        // Same orientation convention as `direct_aes_potentials`.
        pairs.push((pair.i, pair.j, pair.r, -pair.dr));
        Ok(())
    })?;

    for &(i, j, r, rvec) in &pairs {
        if r <= DIST_EPS {
            continue;
        }
        let (grad, hess) = screened_grad_hessian(rvec, 0.0);
        let mi = multipoles[i];
        let mj = multipoles[j];
        let h_mu_i = hess.mul_vec(mi.dipole);
        let h_mu_j = hess.mul_vec(mj.dipole);
        let theta_i_h = mi.quadrupole.contract_hessian(hess);
        let theta_j_h = mj.quadrupole.contract_hessian(hess);

        // Channel energies, gated exactly as `accumulate_pair_with_kernels`.
        let e3 = if mask.qmu {
            mj.charge * mi.dipole.dot(grad) - mi.charge * mj.dipole.dot(grad)
        } else {
            0.0
        };
        let mut e5 = 0.0;
        if mask.mumu {
            e5 += AES_REAL_MUMU_SIGN * mi.dipole.dot(h_mu_j);
        }
        if mask.qtheta {
            e5 += AES_QTHETA_COEFF * (mi.charge * theta_j_h + mj.charge * theta_i_h);
        }

        // Cartesian derivatives of the channel energies at frozen multipoles.
        // e3 = grad . avec, so de3/dv = H avec; e5 = sum_kl H_kl B_kl, so
        // de5/dv_m = sum_kl (dH_kl/dv_m) B_kl with the closed form below.
        let avec = if mask.qmu {
            mi.dipole * mj.charge - mj.dipole * mi.charge
        } else {
            Vec3::zero()
        };
        let mut bten = [[0.0_f64; 3]; 3];
        if mask.mumu {
            let (u, v) = (mi.dipole.to_array(), mj.dipole.to_array());
            for (k, row) in bten.iter_mut().enumerate() {
                for (l, cell) in row.iter_mut().enumerate() {
                    *cell += AES_REAL_MUMU_SIGN * 0.5 * (u[k] * v[l] + v[k] * u[l]);
                }
            }
        }
        if mask.qtheta {
            let ti = full_quadrupole(mi.quadrupole);
            let tj = full_quadrupole(mj.quadrupole);
            for (k, row) in bten.iter_mut().enumerate() {
                for (l, cell) in row.iter_mut().enumerate() {
                    *cell +=
                        AES_QTHETA_COEFF * (mi.charge * tj[k][l] + mj.charge * ti[k][l]);
                }
            }
        }
        let r2 = r * r;
        let inv_r3 = 1.0 / (r2 * r);
        let inv_r5 = inv_r3 / r2;
        let inv_r7 = inv_r5 / r2;
        let va = rvec.to_array();
        let v_dot_a = rvec.dot(avec);
        let de3_dv = rvec * (3.0 * v_dot_a * inv_r5) - avec * inv_r3;
        let mut bv = [0.0_f64; 3];
        let mut vbv = 0.0;
        let mut trb = 0.0;
        for k in 0..3 {
            trb += bten[k][k];
            for l in 0..3 {
                bv[k] += bten[k][l] * va[l];
                vbv += va[k] * bten[k][l] * va[l];
            }
        }
        let de5_dv = Vec3::new(bv[0], bv[1], bv[2]) * (6.0 * inv_r5)
            + rvec * (3.0 * trb * inv_r5 - 15.0 * vbv * inv_r7);

        let rbar = 0.5 * (jets[i].value + jets[j].value);
        let jet3 = damp_jet(rbar, r, damping.dmp3);
        let jet5 = damp_jet(rbar, r, damping.dmp5);
        let u_hat = rvec * (1.0 / r);

        for &b in &active {
            let rbar_b = 0.5 * (rb[b][i] + rb[b][j]);
            // Contracted first parameter derivative of this pair's damping.
            let c3 = jg[b][0] * jet3.f_d + rbar_b * jet3.f_r0;
            let c5 = jg[b][1] * jet5.f_d + rbar_b * jet5.f_r0;

            // (1) multipole conjugate potentials: `accumulate_pair_with_kernels`
            //     with (f3, f5) replaced by the contracted damping tangents.
            if c3 != 0.0 || c5 != 0.0 {
                let w3 = 0.5 * c3;
                let w5 = 0.5 * c5;
                if mask.qmu {
                    pot[b][i][0] += w3 * (-mj.dipole.dot(grad));
                    pot[b][j][0] += w3 * mi.dipole.dot(grad);
                    let gi = grad * (w3 * mj.charge);
                    let gj = grad * (-w3 * mi.charge);
                    pot[b][i][1] += gi.x;
                    pot[b][i][2] += gi.y;
                    pot[b][i][3] += gi.z;
                    pot[b][j][1] += gj.x;
                    pot[b][j][2] += gj.y;
                    pot[b][j][3] += gj.z;
                }
                if mask.mumu {
                    let si = h_mu_j * (w5 * AES_REAL_MUMU_SIGN);
                    let sj = h_mu_i * (w5 * AES_REAL_MUMU_SIGN);
                    pot[b][i][1] += si.x;
                    pot[b][i][2] += si.y;
                    pot[b][i][3] += si.z;
                    pot[b][j][1] += sj.x;
                    pot[b][j][2] += sj.y;
                    pot[b][j][3] += sj.z;
                }
                if mask.qtheta {
                    pot[b][i][0] += w5 * AES_QTHETA_COEFF * theta_j_h;
                    pot[b][j][0] += w5 * AES_QTHETA_COEFF * theta_i_h;
                    let qi = w5 * AES_QTHETA_COEFF * mi.charge;
                    let qj = w5 * AES_QTHETA_COEFF * mj.charge;
                    for (atom, coeff) in [(j, qi), (i, qj)] {
                        pot[b][atom][4] += coeff * hess.xx;
                        pot[b][atom][5] += 2.0 * coeff * hess.xy;
                        pot[b][atom][6] += coeff * hess.yy;
                        pot[b][atom][7] += 2.0 * coeff * hess.xz;
                        pot[b][atom][8] += 2.0 * coeff * hess.yz;
                        pot[b][atom][9] += coeff * hess.zz;
                    }
                }
            }

            // (2) explicit pair geometry: the damping's own r-dependence plus
            //     the kernel's dependence on the connecting vector.
            let dc3 = jg[b][0] * jet3.f_dr + rbar_b * jet3.f_r0r;
            let dc5 = jg[b][1] * jet5.f_dr + rbar_b * jet5.f_r0r;
            let radial = 0.5 * (dc3 * e3 + dc5 * e5);
            let gi = u_hat * radial + de3_dv * (0.5 * c3) + de5_dv * (0.5 * c5);
            mix[(3 * i, b)] += gi.x;
            mix[(3 * i + 1, b)] += gi.y;
            mix[(3 * i + 2, b)] += gi.z;
            mix[(3 * j, b)] -= gi.x;
            mix[(3 * j + 1, b)] -= gi.y;
            mix[(3 * j + 2, b)] -= gi.z;

            // (3) coordination-number chain of the damping radii. Rbar AND the
            //     radius tangent Rbar_b both move with CN.
            for (atom, other) in [(i, j), (j, i)] {
                let _ = other;
                let d_rbar = 0.5 * jets[atom].dcn;
                let d_rbar_b = 0.5 * rbcn[b][atom];
                let dc3_cn = d_rbar * (jg[b][0] * jet3.f_dr0 + rbar_b * jet3.f_r0r0)
                    + jet3.f_r0 * d_rbar_b;
                let dc5_cn = d_rbar * (jg[b][1] * jet5.f_dr0 + rbar_b * jet5.f_r0r0)
                    + jet5.f_r0 * d_rbar_b;
                dg_dcn[b][atom] += 0.5 * (dc3_cn * e3 + dc5_cn * e5);
            }
        }

        // (4) frozen theta-theta fold. Only the five damping globals reach it:
        //     `dpol`/`qpol` are linear in the frozen functional.
        if e3 != 0.0 || e5 != 0.0 {
            for &a in &active {
                let rbar_a = 0.5 * (rb[a][i] + rb[a][j]);
                // `J_a` is now ATOM-DEPENDENT (the `r0`/`vcn` axes are per-atom
                // heads), so each atom's curvature must be contracted with its
                // OWN tangent — `ja_i` against `curv[i]`, `ja_j` against
                // `curv[j]`. Sharing one vector, as the globals-only version
                // could, would mix atom `j`'s radius head into atom `i`'s
                // curvature.
                let ja_i = jv_at(a, i);
                let ja_j = jv_at(a, j);
                for &b in &active {
                    let rbar_b = 0.5 * (rb[b][i] + rb[b][j]);
                    // J_a^T (d2 Rbar / dp dq) J_b.
                    let rbar_ab = 0.5
                        * ((0..N_RADIUS_AXES)
                            .map(|p| ja_i[p] * curv[i][b][p])
                            .sum::<f64>()
                            + (0..N_RADIUS_AXES)
                                .map(|p| ja_j[p] * curv[j][b][p])
                                .sum::<f64>());
                    let d3 = jg[a][0] * jg[b][0] * jet3.f_dd
                        + (jg[a][0] * rbar_b + jg[b][0] * rbar_a) * jet3.f_dr0
                        + rbar_a * rbar_b * jet3.f_r0r0
                        + rbar_ab * jet3.f_r0;
                    let d5 = jg[a][1] * jg[b][1] * jet5.f_dd
                        + (jg[a][1] * rbar_b + jg[b][1] * rbar_a) * jet5.f_dr0
                        + rbar_a * rbar_b * jet5.f_r0r0
                        + rbar_ab * jet5.f_r0;
                    let v = 0.5 * (d3 * e3 + d5 * e5);
                    if v != 0.0 {
                        k_frozen[(a, b)] += v;
                    }
                }
            }
        }
    }

    // ---- on-site polarization potentials ---------------------------------
    // `E_onsite` is linear in dpol/qpol, so it contributes nothing to
    // `k_frozen` and nothing to the explicit pair geometry; its ONLY Hessian
    // route is the multipole response (a_ops) and the moment metric (mix).
    for &b in &active {
        for a in 0..nat {
            let kd = 0.01 * jd[b][a];
            let kq = 0.01 * jq[b][a];
            if kd == 0.0 && kq == 0.0 {
                continue;
            }
            let m = multipoles[a];
            let dip = m.dipole * (2.0 * kd);
            pot[b][a][1] += dip.x;
            pot[b][a][2] += dip.y;
            pot[b][a][3] += dip.z;
            let q = m.quadrupole;
            pot[b][a][4] += 2.0 * kq * q.xx;
            pot[b][a][5] += 4.0 * kq * q.xy;
            pot[b][a][6] += 2.0 * kq * q.yy;
            pot[b][a][7] += 4.0 * kq * q.xz;
            pot[b][a][8] += 4.0 * kq * q.yz;
            pot[b][a][9] += 2.0 * kq * q.zz;
        }
    }
    // Raw-moment adjoint of the CAMM quadrupole projection, exactly as
    // `AesPotentials::finish` applies it before the density fold.
    for &b in &active {
        for a in 0..nat {
            project_quadrupole_potential(&mut pot[b][a]);
        }
    }

    // ---- coordination-number chain of the mixed block --------------------
    if dg_dcn
        .iter()
        .any(|row| row.iter().any(|v| v.abs() > 0.0))
    {
        for pair in &cn_deriv.pairs {
            if pair.i == pair.j {
                continue;
            }
            let r = pair.r_ij.norm();
            if r <= DIST_EPS {
                continue;
            }
            for &b in &active {
                let w = (dg_dcn[b][pair.i] + dg_dcn[b][pair.j]) * pair.dcn_dr;
                if w == 0.0 {
                    continue;
                }
                let g = pair.r_ij * (w / r);
                mix[(3 * pair.i, b)] -= g.x;
                mix[(3 * pair.i + 1, b)] -= g.y;
                mix[(3 * pair.i + 2, b)] -= g.z;
                mix[(3 * pair.j, b)] += g.x;
                mix[(3 * pair.j + 1, b)] += g.y;
                mix[(3 * pair.j + 2, b)] += g.z;
            }
        }
    }

    // ---- atom.rcov: the terms that differentiate CN itself ----------------
    // The sixth radius axis has already carried everything that goes through
    // `R(CN)`. What is left needs the AES CN ADJOINT against second
    // derivatives of the counting function.
    //
    // That adjoint is free: `arg = CN - vcn - shift` means `d/dCN == -d/dvcn`
    // exactly, so `dE_AES/dCN_A = -dE_AES/dvcn_A` - the partial
    // `direct_aes_damping_partials_with_atom_radii` already returns, negated.
    // (`param_grad::analytic_head_gradients` builds the first-derivative CN
    // adjoint from the same identity.)
    if let Some(chain) = &rcov_chain {
        let (_, _, d_mpvcn) = crate::aes::direct_aes_damping_partials_with_atom_radii(
            system,
            params,
            &multipoles,
            cutoff,
        )?;
        if d_mpvcn.len() != nat {
            return Err(Gfn2Error::InvalidInput(
                "AES Hessian family: damping partials do not match the atom count".to_string(),
            ));
        }
        let g_cn: Vec<f64> = d_mpvcn.iter().map(|v| -v).collect();
        for pair in &chain.pairs {
            if pair.i == pair.j {
                continue;
            }
            let gw = g_cn[pair.i] + g_cn[pair.j];
            if gw == 0.0 {
                continue;
            }
            // `sum_A g_A d2CN_A/drcov drcov'`: the theta-theta corner.
            if pair.d2f_drc2 != 0.0 {
                let c = gw * pair.d2f_drc2;
                for &a in &active {
                    let ta = chain.tangent[a][pair.i] + chain.tangent[a][pair.j];
                    if ta == 0.0 {
                        continue;
                    }
                    for &b in &active {
                        let tb = chain.tangent[b][pair.i] + chain.tangent[b][pair.j];
                        if tb != 0.0 {
                            k_frozen[(a, b)] += c * ta * tb;
                        }
                    }
                }
            }
            // `sum_A g_A d2CN_A/dR_x drcov`: the mixed block's share. Same
            // `r_ij = R_j - R_i` convention as the CN fold above.
            if pair.d2f_dr_drc != 0.0 {
                let r = pair.r_ij.norm();
                if r > DIST_EPS {
                    let u = pair.r_ij * (pair.d2f_dr_drc * gw / r);
                    for &b in &active {
                        let t = chain.tangent[b][pair.i] + chain.tangent[b][pair.j];
                        if t == 0.0 {
                            continue;
                        }
                        mix[(3 * pair.j, b)] += u.x * t;
                        mix[(3 * pair.j + 1, b)] += u.y * t;
                        mix[(3 * pair.j + 2, b)] += u.z * t;
                        mix[(3 * pair.i, b)] -= u.x * t;
                        mix[(3 * pair.i + 1, b)] -= u.y * t;
                        mix[(3 * pair.i + 2, b)] -= u.z * t;
                    }
                }
            }
        }
    }

    // ---- perturbation operators ------------------------------------------
    // The CAMM map assigns every ordered AO pair's moments to the KET atom:
    // `m_A -= P_(A-ket AO, bra AO) * moment(bra, ket)`, hence
    // `A^(b)_(nu,mu) = -sum_k V^(b)_k[atom(nu)] M_k[(mu,nu)]`.
    let moment_matrices: [&Matrix; NMOMENT] = [
        &ints.overlap,
        &ints.dipole_x,
        &ints.dipole_y,
        &ints.dipole_z,
        &ints.quad_xx,
        &ints.quad_xy,
        &ints.quad_yy,
        &ints.quad_xz,
        &ints.quad_yz,
        &ints.quad_zz,
    ];
    let mut a_ops = vec![Matrix::zeros(nao, nao); ndim];
    for &b in &active {
        let op = &mut a_ops[b];
        for nu in 0..nao {
            let v = &pot[b][basis.aos[nu].atom_index];
            if v.iter().all(|x| *x == 0.0) {
                continue;
            }
            for mu in 0..nao {
                let mut acc = 0.0;
                for (k, m) in moment_matrices.iter().enumerate() {
                    if v[k] != 0.0 {
                        acc += v[k] * m[(mu, nu)];
                    }
                }
                op[(nu, mu)] = -acc;
            }
        }
        // SYMMETRIZE. The CAMM map assigns each ordered pair to its KET atom,
        // so the walk above produces an ASYMMETRIC matrix. Every TRACE this
        // operator enters is against a symmetric matrix (`dP/dR_a`,
        // `P^(Delta_b)`), which sees only the symmetric part — but `a_ops` is
        // also the FOCK PERTURBATION that drives the parameter-direction CPHF,
        // and there it is contracted as `C_i^T A C_a` in one index order only.
        // An unsymmetrized operator therefore solves for the wrong response and
        // corrupts the theta-theta block while leaving the mixed block exact:
        // measured as a 3% error on `J^T K J` for every schema pairing an AES
        // head with another family, invisible in the AES-only acceptance test
        // because `|J K J|` is four orders below `|M J|` there. The
        // `shell.exp` family symmetrizes its own operator for the same reason.
        for m in 0..nao {
            for n in 0..m {
                let v = 0.5 * (op[(m, n)] + op[(n, m)]);
                op[(m, n)] = v;
                op[(n, m)] = v;
            }
        }
    }

    // ---- moment-metric term of the mixed block ---------------------------
    // At FROZEN P the multipoles still move with the geometry through the
    // ket-centred AO moments. Same-atom AO pairs translate rigidly
    // (`d_bra = -d_ket`), so their two contributions cancel on the one atom
    // they share and are skipped. The distance guard keeps this walk on the
    // same AO pair set the reference moment matrices were built from; a pair
    // the integral cutoff dropped contributes an identically zero moment and
    // therefore no metric derivative either.
    let integral_cutoff = if options.integral_cutoff > 0.0 {
        options.integral_cutoff
    } else {
        model.cutoffs.integral
    };
    let integral_cutoff2 = if integral_cutoff > 0.0 && integral_cutoff.is_finite() {
        integral_cutoff * integral_cutoff
    } else {
        f64::INFINITY
    };
    if !active.is_empty() {
        for mu in 0..nao {
            let am = basis.aos[mu].atom_index;
            let rmu = system.atoms[am].position;
            for nu in 0..nao {
                let an = basis.aos[nu].atom_index;
                if am == an {
                    continue;
                }
                if (system.atoms[an].position - rmu).norm2() > integral_cutoff2 {
                    continue;
                }
                let p = density[(mu, nu)];
                if p.abs() < 1.0e-18 {
                    continue;
                }
                let rnu = system.atoms[an].position;
                let (_, d_bra, d_ket) = crate::integrals::contracted_pair_with_derivatives(
                    &basis.aos[mu],
                    &basis.aos[nu],
                    rmu,
                    rnu,
                );
                for &b in &active {
                    let v = &pot[b][an];
                    let mut g_bra = Vec3::zero();
                    let mut g_ket = Vec3::zero();
                    for k in 0..NMOMENT {
                        if v[k] == 0.0 {
                            continue;
                        }
                        g_bra += d_bra[k] * v[k];
                        g_ket += d_ket[k] * v[k];
                    }
                    let g_bra = g_bra * (-p);
                    let g_ket = g_ket * (-p);
                    mix[(3 * am, b)] += g_bra.x;
                    mix[(3 * am + 1, b)] += g_bra.y;
                    mix[(3 * am + 2, b)] += g_bra.z;
                    mix[(3 * an, b)] += g_ket.x;
                    mix[(3 * an + 1, b)] += g_ket.y;
                    mix[(3 * an + 2, b)] += g_ket.z;
                }
            }
        }
    }

    Ok((mix, a_ops, k_frozen, pot))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aes::{direct_aes_damping_partials_with_atom_radii, quadrupole_norm2};
    use crate::basis::{BasisOptions, BasisSet};
    use crate::electronic::{
        integral_matrices_from_image_pairs, mulliken_analysis,
        precompute_ao_image_integral_pairs, run_electronic_core,
    };
    use crate::integrals::IntegralOptions;
    use crate::nn::calculator::{NnCalculator, NnEvaluation};
    use crate::nn::heads::HeadStack;
    use crate::nn::mace::{MaceConfig, MaceEncoder};
    use crate::nn::overlay::{build_overlaid_parameters, LearnSchema};
    use crate::nn::rng::Pcg32;
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;

    fn water() -> PeriodicSystem {
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(1.78, 0.10, -0.05),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.55, 1.70, 0.08),
                },
            ],
            None,
        )
    }

    fn tight_options() -> ElectronicOptions {
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        options
    }

    /// A nonzero-shift calculator over a RESTRICTED head schema (self-contained
    /// duplicate of `hessian_analytic::tests::restricted_calculator_with`).
    ///
    /// `magnitude` scales the randomized FINAL head layer. It has to be large:
    /// the bounded head output is `clamp(1e-4 z, +-1/2)`, so a default O(1)
    /// initialization produces parameter shifts whose Hessian correction blocks
    /// are smaller than the finite-difference noise floor.
    fn restricted_calculator_with(heads: &[&str], magnitude: f64) -> NnCalculator {
        let base = Gfn2Parameters::bundled_gfn2().unwrap();
        let mut config = MaceConfig::tiny();
        config.channels = 4;
        config.l_max = 1;
        config.layers = 1;
        config.nu_max = 2;
        let encoder = MaceEncoder::new(config).unwrap();
        let schema = LearnSchema::from_head_names(heads.iter().copied()).unwrap();
        let heads_stack = HeadStack::new(encoder.descriptor_dim(), 8, schema.head_specs()).unwrap();
        let scales = schema.denorm_scales(&base).unwrap();
        let mut rng = Pcg32::new(2026, 25);
        let mut weights = encoder.init_params(&mut rng).unwrap();
        heads_stack.init_params(&mut weights, &mut rng).unwrap();
        let names: Vec<String> = weights
            .iter()
            .map(|(n, _)| n.to_string())
            .filter(|n| n.starts_with("head.") && (n.ends_with(".w3") || n.ends_with(".b3")))
            .collect();
        for name in names {
            for v in weights.get_mut(&name).unwrap().as_mut_slice() {
                *v = rng.normal() * magnitude;
            }
        }
        NnCalculator {
            encoder,
            heads: heads_stack,
            schema,
            scales,
            weights,
            base,
            train_elements: None,
        }
    }

    /// Per-direction bounded head-output tangents `d theta / d R_b` (the `J`
    /// columns of the analytic Hessian, before the de-normalization scale).
    fn encoder_tangents(
        calc: &NnCalculator,
        eval: &NnEvaluation,
        nat: usize,
    ) -> Vec<HashMap<String, Matrix>> {
        let mut out = Vec::with_capacity(3 * nat);
        for b in 0..3 * nat {
            let mut direction = vec![Vec3::zero(); nat];
            match b % 3 {
                0 => direction[b / 3].x = 1.0,
                1 => direction[b / 3].y = 1.0,
                _ => direction[b / 3].z = 1.0,
            }
            let (radial_dot, sh_dot) = calc.encoder.leaf_tangents(&eval.graph, &direction).unwrap();
            let value_tangents = eval
                .tape
                .forward_tangent(&[
                    (eval.handles.radial_leaf, radial_dot),
                    (eval.handles.sh_leaf, sh_dot),
                ])
                .unwrap();
            let mut col: HashMap<String, Matrix> = HashMap::new();
            for (name, (node, value)) in &eval.head_nodes {
                let t = value_tangents[*node]
                    .clone()
                    .unwrap_or_else(|| Matrix::zeros(value.rows(), value.cols()));
                col.insert(name.clone(), t);
            }
            out.push(col);
        }
        out
    }

    /// Layout of the flat physical-parameter vector this test differentiates:
    /// `[dpol(nat), qpol(nat), mprad(nat), mpvcn(nat), rcov(nat), dmp3, dmp5,
    /// kexp, shift, rmax]`. The per-atom RADIUS heads sit between the on-site
    /// polarizabilities and the damping globals; the oracle and the tangent
    /// below must agree on this layout or the comparison is meaningless.
    ///
    /// `rcov` is the CN COUNTING radius rather than an AES parameter, and it is
    /// in this vector because the AES damping radius is one of the coordination
    /// number's two consumers - so the family carries it as a sixth radius axis
    /// and this test has to differentiate it like any other.
    fn partial_len(nat: usize) -> usize {
        5 * nat + 5
    }

    /// The FROZEN-functional AES parameter partials: the production analytic
    /// partials evaluated at the CAMM multipoles the FROZEN density `density`
    /// produces against the moment integrals of THIS geometry and THESE
    /// parameters. This is exactly what `param_grad::analytic_head_gradients`
    /// contributes for the nine AES heads, except that the multipoles follow
    /// the moment integrals instead of being pinned to the reference — which is
    /// what "frozen `P`, not frozen multipoles" means.
    fn frozen_aes_partials(
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        options: &ElectronicOptions,
        density: &Matrix,
    ) -> Vec<f64> {
        let nat = system.atoms.len();
        let basis = BasisSet::build(system, &model.params, BasisOptions::default()).unwrap();
        let cutoff = if options.integral_cutoff > 0.0 {
            options.integral_cutoff
        } else {
            model.cutoffs.integral
        };
        let pairs = precompute_ao_image_integral_pairs(
            system,
            &model.params,
            &basis,
            IntegralOptions {
                cutoff,
                screening_threshold: 0.0,
            },
        )
        .unwrap();
        let ints = integral_matrices_from_image_pairs(basis.len(), &pairs);
        let mull = mulliken_analysis(&basis, &ints.overlap, density).unwrap();
        let multipoles =
            density_multipoles(system, &basis, &ints, density, &mull.atomic_charges).unwrap();
        let mut out = vec![0.0_f64; partial_len(nat)];
        for a in 0..nat {
            out[a] = 0.01 * multipoles[a].dipole.norm2();
            out[nat + a] = 0.01 * quadrupole_norm2(multipoles[a].quadrupole);
        }
        let (g, d_mprad, d_mpvcn) = direct_aes_damping_partials_with_atom_radii(
            system,
            &model.params,
            &multipoles,
            model.cutoffs.aes,
        )
        .unwrap();
        for a in 0..nat {
            out[2 * nat + a] = d_mprad[a];
            out[3 * nat + a] = d_mpvcn[a];
        }
        // `dE_AES/drcov_A = sum_B (dE_AES/dCN_B) dCN_B/drcov_A`, with the AES
        // CN adjoint read off the vcn partial: `arg = CN - vcn - shift` makes
        // `d/dCN == -d/dvcn` exactly. Same identity
        // `param_grad::analytic_head_gradients` uses for the first derivative,
        // and the same coordination cutoff
        // `direct_aes_damping_partials_with_atom_radii` builds its own CN with.
        {
            let cutoff_eff = effective_cutoff_molecular(model.cutoffs.aes);
            let cn_cutoff = if cutoff_eff <= 0.0 || !cutoff_eff.is_finite() {
                0.0
            } else {
                cutoff_eff.max(DEFAULT_AES_CN_CUTOFF)
            };
            let pairs = crate::coordination::coordination_radius_derivatives(
                system,
                CoordinationOptions {
                    cutoff: cn_cutoff,
                    ..CoordinationOptions::default()
                },
                &crate::coordination::cn_radii_for_system(&model.params, system).unwrap(),
            )
            .unwrap();
            for pair in &pairs {
                if pair.i == pair.j || pair.df_drc == 0.0 {
                    continue;
                }
                let w = -(d_mpvcn[pair.i] + d_mpvcn[pair.j]) * pair.df_drc;
                out[4 * nat + pair.i] += w;
                out[4 * nat + pair.j] += w;
            }
        }
        out[5 * nat..5 * nat + 5].copy_from_slice(&g);
        out
    }

    /// Flat physical parameter tangent `J_b` in the `frozen_aes_partials`
    /// layout.
    fn flat_tangent(
        calc: &NnCalculator,
        tangents: &[HashMap<String, Matrix>],
        b: usize,
        nat: usize,
    ) -> Vec<f64> {
        let mut j = vec![0.0_f64; partial_len(nat)];
        for (block, head) in [
            (0, "atom.dpol"),
            (1, "atom.qpol"),
            (2, "atom.mprad"),
            (3, "atom.mpvcn"),
            (4, "atom.rcov"),
        ] {
            let Some(t) = tangents[b].get(head) else {
                continue;
            };
            for a in 0..nat {
                j[block * nat + a] = t[(a, 0)] * calc.scales[head];
            }
        }
        for (slot, head) in DAMPING_HEADS.iter().enumerate() {
            j[5 * nat + slot] = tangents[b][*head][(0, 0)] * calc.scales[*head];
        }
        j
    }

    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    /// Fourth-order central difference of `f` at step `h`.
    fn five_point<F: FnMut(f64) -> f64>(mut f: F, h: f64) -> f64 {
        let p2 = f(2.0 * h);
        let p1 = f(h);
        let m1 = f(-h);
        let m2 = f(-2.0 * h);
        (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / (12.0 * h)
    }

    fn max_abs(m: &Matrix) -> f64 {
        m.as_slice().iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
    }

    /// Every block of [`aes_family_blocks`] against its OWN targeted finite
    /// difference of the exact quantity it claims to be. This is a stronger
    /// gate than the end-to-end Hessian comparison: each block is isolated, so
    /// a cancellation between two wrong blocks cannot hide.
    #[test]
    fn aes_family_blocks_match_targeted_finite_differences() {
        let calc = restricted_calculator_with(&AES_HEADS, 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        assert!(
            options.enable_aes_scf,
            "this test must exercise the AES branch"
        );
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback, "fallback evaluation proves nothing");
        let baseline = run_electronic_core(&system, &template, options.clone()).unwrap();
        let delta = (eval.electronic.total_free - baseline.total_free).abs();
        assert!(
            delta > 1.0e-7,
            "AES-family shifts too small to test: {delta:.3e}"
        );

        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let tangents = encoder_tangents(&calc, &eval, nat);
        let jt: Vec<Vec<f64>> = (0..ndim)
            .map(|b| flat_tangent(&calc, &tangents, b, nat))
            .collect();
        let tangent_mag = jt
            .iter()
            .flat_map(|r| r.iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        println!("largest physical AES parameter tangent |J| = {tangent_mag:.6e}");
        assert!(
            tangent_mag > 1.0e-6,
            "encoder tangents are (near) zero — saturated heads would make every \
             block trivially correct: {tangent_mag:.3e}"
        );
        // Both head classes must actually be exercised.
        let onsite_mag = jt
            .iter()
            .flat_map(|r| r[..2 * nat].iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let damping_mag = jt
            .iter()
            .flat_map(|r| r[2 * nat..].iter())
            .fold(0.0_f64, |acc, v| acc.max(v.abs()));
        println!(
            "  on-site (dpol/qpol) |J|_max {onsite_mag:.6e}, damping globals |J|_max \
             {damping_mag:.6e}"
        );
        assert!(
            onsite_mag > 1.0e-6 && damping_mag > 1.0e-6,
            "one head class carries no tangent: on-site {onsite_mag:.3e}, damping \
             {damping_mag:.3e}"
        );

        let (mix, a_ops, k_frozen, _) = aes_family_blocks(
            &system,
            &eval.overlaid_model,
            &eval.electronic,
            &options,
            &tangents,
            &calc.scales,
        )
        .unwrap();

        let density = eval.electronic.density.clone();
        let model = eval.overlaid_model.clone();

        // ---- mix: d/dR_a [dE_frozen/dth] . J_b ---------------------------
        let mut mix_ref = Matrix::zeros(ndim, ndim);
        for a in 0..ndim {
            let column = |delta: f64| -> Vec<f64> {
                let mut moved = system.clone();
                let p = &mut moved.atoms[a / 3].position;
                match a % 3 {
                    0 => p.x += delta,
                    1 => p.y += delta,
                    _ => p.z += delta,
                }
                frozen_aes_partials(&moved, &model, &options, &density)
            };
            let h = 1.0e-3;
            let (p2, p1, m1, m2) = (column(2.0 * h), column(h), column(-h), column(-2.0 * h));
            for b in 0..ndim {
                let f = |v: &[f64]| dot(v, &jt[b]);
                mix_ref[(a, b)] = (-f(&p2) + 8.0 * f(&p1) - 8.0 * f(&m1) + f(&m2)) / (12.0 * h);
            }
        }
        let mut mix_res = 0.0_f64;
        let mut mix_at = (0, 0);
        for a in 0..ndim {
            for b in 0..ndim {
                let d = (mix[(a, b)] - mix_ref[(a, b)]).abs();
                if d > mix_res {
                    mix_res = d;
                    mix_at = (a, b);
                }
            }
        }
        let mix_mag = max_abs(&mix);
        println!(
            "AES mix block: |mix|_max {mix_mag:.6e}, max residual vs 5-point FD \
             {mix_res:.3e} at {mix_at:?} (relative {:.3e})",
            mix_res / mix_mag.max(f64::MIN_POSITIVE)
        );

        // ---- k_frozen: J_a^T (d2E/dth dth') J_b --------------------------
        let numbers: Vec<u8> = system.atoms.iter().map(|at| at.z).collect();
        let mut k_ref = Matrix::zeros(ndim, ndim);
        for b in 0..ndim {
            let along = |eps: f64| -> Vec<f64> {
                let mut outputs = eval.head_outputs.clone();
                for head in AES_HEADS.iter() {
                    let t = tangents[b][*head].clone();
                    let m = outputs.get_mut(*head).unwrap();
                    for (dst, src) in m.as_mut_slice().iter_mut().zip(t.as_slice()) {
                        *dst += eps * src;
                    }
                }
                let mut probed = model.clone();
                probed.params = build_overlaid_parameters(
                    &calc.base,
                    &numbers,
                    &calc.schema,
                    &outputs,
                    &calc.scales,
                )
                .unwrap();
                frozen_aes_partials(&system, &probed, &options, &density)
            };
            let h = 1.0e-3;
            let (p2, p1, m1, m2) = (along(2.0 * h), along(h), along(-h), along(-2.0 * h));
            for a in 0..ndim {
                let f = |v: &[f64]| dot(v, &jt[a]);
                k_ref[(a, b)] = (-f(&p2) + 8.0 * f(&p1) - 8.0 * f(&m1) + f(&m2)) / (12.0 * h);
            }
        }
        let mut k_res = 0.0_f64;
        let mut k_at = (0, 0);
        for a in 0..ndim {
            for b in 0..ndim {
                let d = (k_frozen[(a, b)] - k_ref[(a, b)]).abs();
                if d > k_res {
                    k_res = d;
                    k_at = (a, b);
                }
            }
        }
        let k_mag = max_abs(&k_frozen);
        println!(
            "AES k_frozen block: |k|_max {k_mag:.6e}, max residual vs 5-point FD \
             {k_res:.3e} at {k_at:?} (relative {:.3e})",
            k_res / k_mag.max(f64::MIN_POSITIVE)
        );

        // ---- a_ops: Tr(dP . A^(b)) against a density-direction FD --------
        // An explicit small SYMMETRIC density perturbation; the operator claims
        // `d/dlambda [sum_th J_b,th dE/dth](P + lambda dP) = Tr(dP . A^(b))`.
        let nao = eval.electronic.basis.len();
        let mut dp = Matrix::zeros(nao, nao);
        for mu in 0..nao {
            for nu in 0..=mu {
                let v = (0.7 + 2.3 * mu as f64 + 1.1 * nu as f64).sin()
                    + (0.3 + 1.9 * (mu + nu) as f64).cos();
                dp[(mu, nu)] = v;
                dp[(nu, mu)] = v;
            }
        }
        let mut a_res = 0.0_f64;
        let mut a_mag = 0.0_f64;
        let mut a_worst = 0usize;
        for b in 0..ndim {
            let analytic: f64 = a_ops[b]
                .as_slice()
                .iter()
                .zip(dp.as_slice())
                .map(|(x, y)| x * y)
                .sum();
            let reference = five_point(
                |lambda| {
                    let mut probed = density.clone();
                    for (t, s) in probed.as_mut_slice().iter_mut().zip(dp.as_slice()) {
                        *t += lambda * s;
                    }
                    dot(
                        &frozen_aes_partials(&system, &model, &options, &probed),
                        &jt[b],
                    )
                },
                1.0e-4,
            );
            let d = (analytic - reference).abs();
            if d > a_res {
                a_res = d;
                a_worst = b;
            }
            a_mag = a_mag.max(analytic.abs());
        }
        let a_block_mag = a_ops.iter().fold(0.0_f64, |acc, m| acc.max(max_abs(m)));
        println!(
            "AES a_ops block: |A|_max {a_block_mag:.6e}, |Tr(dP.A)|_max {a_mag:.6e}, \
             max residual {a_res:.3e} at direction {a_worst} (relative {:.3e})",
            a_res / a_mag.max(f64::MIN_POSITIVE)
        );

        // ---- sensitivity guards ------------------------------------------
        // A block that is itself at the FD noise floor proves nothing, so the
        // magnitudes have to dominate the residuals by many orders.
        assert!(
            mix_mag > 1.0e-9 && k_mag > 1.0e-9 && a_block_mag > 1.0e-9,
            "AES blocks are too small for this test to be meaningful: \
             mix {mix_mag:.3e}, k_frozen {k_mag:.3e}, a_ops {a_block_mag:.3e}"
        );
        assert!(
            mix_res < 1.0e-8 * mix_mag,
            "AES mix block off its finite difference by {mix_res:.3e} \
             ({:.2e} of the block magnitude {mix_mag:.3e}) at {mix_at:?}",
            mix_res / mix_mag
        );
        assert!(
            k_res < 1.0e-8 * k_mag,
            "AES k_frozen block off its finite difference by {k_res:.3e} \
             ({:.2e} of the block magnitude {k_mag:.3e}) at {k_at:?}",
            k_res / k_mag
        );
        assert!(
            a_res < 1.0e-8 * a_mag,
            "AES a_ops block off its finite difference by {a_res:.3e} \
             ({:.2e} of the contracted magnitude {a_mag:.3e}) at direction {a_worst}",
            a_res / a_mag
        );
    }

    /// The `dpol`/`qpol` heads are exactly LINEAR in the frozen functional, so
    /// their whole `k_frozen` block must be identically zero — not merely small.
    #[test]
    fn aes_onsite_heads_carry_no_frozen_curvature() {
        let calc = restricted_calculator_with(&["atom.dpol", "atom.qpol"], 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback, "fallback evaluation proves nothing");
        let tangents = encoder_tangents(&calc, &eval, system.atoms.len());
        let (mix, a_ops, k, _) = aes_family_blocks(
            &system,
            &eval.overlaid_model,
            &eval.electronic,
            &options,
            &tangents,
            &calc.scales,
        )
        .unwrap();
        assert_eq!(max_abs(&k), 0.0, "dpol/qpol produced a nonzero k_frozen");
        let a_block_mag = a_ops.iter().fold(0.0_f64, |acc, m| acc.max(max_abs(m)));
        println!(
            "on-site-only family: |mix|_max {:.6e}, |A|_max {a_block_mag:.6e}",
            max_abs(&mix)
        );
        assert!(
            max_abs(&mix) > 1.0e-9 && a_block_mag > 1.0e-9,
            "the on-site heads must still reach mix and a_ops"
        );
    }

    /// With AES disabled every block must be exactly zero (and the walk must
    /// not be entered at all).
    #[test]
    fn aes_family_blocks_are_zero_without_aes() {
        let calc = restricted_calculator_with(&AES_HEADS, 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let mut options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let tangents = encoder_tangents(&calc, &eval, system.atoms.len());
        options.enable_aes_scf = false;
        let (mix, a_ops, k, pot) = aes_family_blocks(
            &system,
            &eval.overlaid_model,
            &eval.electronic,
            &options,
            &tangents,
            &calc.scales,
        )
        .unwrap();
        assert_eq!(max_abs(&mix), 0.0);
        assert_eq!(max_abs(&k), 0.0);
        assert!(a_ops.iter().all(|m| max_abs(m) == 0.0));
        assert!(pot
            .iter()
            .all(|row| row.iter().all(|v| v.iter().all(|x| *x == 0.0))));
    }
}
