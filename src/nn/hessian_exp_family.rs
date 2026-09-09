// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** `shell.exp` (Slater exponent) head family of the
//! fully-analytic NN-xTB Hessian.
//!
//! This is the only family whose parameter MOVES THE BASIS. Every other head
//! leaves `S`, the ket-centred moments and the CAMM map alone, so their
//! `dS/dtheta` vanishes and with it the Pulay/`W` block and the parameter-side
//! overlap perturbation of the CPHF. Here none of that is true, and the family
//! therefore hands the caller FIVE blocks instead of three.
//!
//! # The first derivative being differentiated
//!
//! [`crate::nn::param_grad`]'s validated `de_dzeta` walk is, per ORDERED AO
//! pair `(mu, nu)` with `i = shell(mu)`, `j = shell(nu)`,
//!
//! ```text
//! dE/dzeta = [ P (h_pref - vbar) - W ] dS/dzeta            (T1)
//!          + P S h_pref d ln(zeta_scale)/dzeta   (mu != nu) (T2)
//!          - P sum_k V_AES^k[atom(nu)] dm^k/dzeta           (T3)
//! ```
//!
//! with `h_pref = 1/2 k zeta_scale poly (h_mu + h_nu)` the H0 prefactor,
//! `vbar = 1/2 (V_mu + V_nu)` the converged AO scalar potential (shell IES +
//! third order + the D4 charge shift) and `V_AES` the CAMM potential map. The
//! bra/ket exponent partials `dza`/`dzb` land on shell `i`/`j` respectively.
//!
//! `T1`'s `-P vbar dS/dzeta` piece is exactly `sum_v V_v dq_v/dzeta` for the
//! Mulliken shell charges `q_v = q0_v - rho_v(P, S)`, and `T3` is
//! `sum_A V_AES,A . dM_A/dzeta` for the CAMM multipoles. That is the whole
//! reason this family needs the SCC and AES response KERNELS: every other
//! family has `dq/dtheta = dM/dtheta = 0`.
//!
//! # Block by block
//!
//! Write `D_b = sum_u J_b,u d/dzeta_u` for the exponent-direction derivative
//! and, per pair, `sOp_b = D_b S`, `dlnOp_b = D_b ln(zeta_scale)`,
//! `dmOp_b^k = D_b m^k`. Then
//!
//! * **`s_ops[b] = D_b S`** 窶・one AO matrix per Cartesian direction, straight
//!   out of `contracted_pair_with_exponent_derivatives`.
//! * **`b_ops[b] = d2E/dW dtheta . J_b = -s_ops[b]`** exactly: `W` enters the
//!   frozen functional ONLY through `-Tr(W S(p))`, so its mixed second
//!   derivative is `-dS/dtheta` and nothing else. (Every other family has
//!   `B = 0`; the caller must fold `Tr(dW/dR_a . B^(b))` for this one.)
//! * **`a_ops[b] = D_b (dE/dP)`**, which has five pieces: the explicit
//!   `dH0/dzeta` (overlap chain plus the explicit `zeta_scale` factor), the
//!   `-vbar sOp_b` term from `d2q/dP dzeta`, the AES moment term, and the two
//!   KERNEL responses `-1/2 S (K dq^(b))` and `-sum_k (K_AES dM^(b))^k m^k`.
//!   The kernel term is the one the task warns about: `vbar` depends on `P`
//!   through the shell charges, and dropping it would leave the operator wrong
//!   by the full SCC-kernel fold.
//! * **`mix[a][b] = d/dR_a [ D_b E ]`** at frozen `P`, `W`. Chains: the joint
//!   exponent x position integral derivatives
//!   ([`crate::integrals::contracted_pair_with_exponent_and_position_derivatives`]),
//!   the shell-polynomial and coordination-number chains of `h_pref`, the
//!   scalar potential's explicit geometry plus its METRIC charge response
//!   `dq/dR|_P = -rho(P, dS/dR)` through the kernel, and the same two chains
//!   for the AES potential map.
//! * **`k_frozen[a][b] = D_a D_b E`**, which additionally needs the SECOND
//!   exponent derivatives of the integrals
//!   ([`crate::integrals::contracted_pair_with_second_exponent_derivatives`])
//!   and the second derivative of `ln zeta_scale`.
//!
//! What VANISHES, and why:
//!
//! * `d2 h_pref / dzeta dzeta'` beyond the `zeta_scale` factor: `k`, `poly`
//!   and the onsite levels carry no Slater exponent at all, so the whole
//!   parameter curvature of the prefactor is
//!   `h_pref (dlnOp_a dlnOp_b + D_a dlnOp_b)` with
//!   `L = ln zeta_scale` supplying both.
//! * The `poly` and CN chains carry NO exponent dependence, so they appear in
//!   `mix` but never in `k_frozen`.
//! * The third-order onsite kernel and the D4 damping constants have no
//!   `zeta` dependence except through the charges 窶・already inside the kernel
//!   `K = d2E/dq2`.
//! * `d S_mumu / d zeta = 0` (normalized diagonal), so the diagonal of
//!   `s_ops` is zero; the diagonal AES moments `d<chi|(r-A)^k|chi>/dzeta` are
//!   NOT zero and are carried.
//!
//! # Caller wiring
//!
//! `a_ops[b]` is exactly the parameter-direction FOCK derivative
//! `dF/dtheta_b` (the Fock IS `dE/dP`), complete with the kernel response to
//! the exponent-driven charge/multipole change, so the parameter CPHF is
//! driven with the perturbation PAIR
//!
//! ```text
//! cphf::solve_gamma_parameter_cphf_response(.., &[(a_ops[b], s_ops[b])])
//! ```
//!
//! one entry per Cartesian direction `b` (`s_ops[b]` in the `overlap_deriv`
//! slot the geometric solver fills with `S^x`). That solver returns the
//! ORBITAL response only; because `dS != 0` here the caller must add the
//! OCCUPIED-METRIC part itself, exactly as `cphf::gamma`'s Cartesian path
//! does 窶・`add_occupied_metric_density_response(dP, mos, occ, s_ops[b])` and
//! `add_occupied_metric_energy_weighted_response(dW, mos, occ, eps,
//! a_ops[b], s_ops[b])`. Both live in the PRIVATE `cphf::solver` module and
//! are not re-exported from `crate::cphf`, so wiring them needs one added
//! name in `src/cphf/mod.rs`'s `pub use solver::{..}` list (or an inline copy
//! of the two short MO-space folds).
//!
//! The `mix`/`k_frozen` response folds close as
//! `Tr(dP/dR_a . a_ops[b]) + Tr(dW/dR_a . b_ops[b])` and
//! `Tr(P^(Delta_b) . a_ops[a]) + Tr(W^(Delta_b) . b_ops[a])`; the `W` half is
//! new to this family (`b_ops = 0` for every other one).
//!
//! # The CROSS block `d2E/dzeta dtheta_F`, `F != shell.exp`
//!
//! `shell.exp` is the only head that MOVES THE BASIS, so it is the only head
//! that has a non-vanishing second derivative against the heads of a DIFFERENT
//! family. Each family's own `k_frozen` covers only its own heads against each
//! other, so without the block below `d2E_frozen/d(shell.exp) d(other head)`
//! would belong to nobody and be silently dropped (measured: it is worth
//! ~3e-6 on the water acceptance test, three orders above the FD floor).
//!
//! Differentiate the SAME contracted first derivative `T1 + T2 + T3` above with
//! respect to a non-`exp` head `theta_F`, at frozen `P` and `W`. Everything
//! that survives is one of four chains, and everything else vanishes:
//!
//! ```text
//! d2E/dzeta dtheta_F
//!   = P (dh_pref/dtheta_F) [ dS/dzeta + S dln(zeta_scale)/dzeta ]   (band)
//!   + sum_v (dV_v/dtheta_F) dq_v/dzeta                        (charge + D4)
//!   + sum_A,k (dV_AES^k_A/dtheta_F) dM^k_A/dzeta                     (AES)
//! ```
//!
//! * The BAND heads (`shell.lev`, `shell.kcn`, `shell.poly`, `atom.en`,
//!   `global.enscale`, the six Wolfsberg `k`) reach the exponent through
//!   `h_pref = 1/2 k zeta_scale poly (h_mu + h_nu)` and nothing else. Because
//!   `h_pref` FACTORIZES as `zeta_scale x (parameter part)`, the explicit
//!   `zeta_scale` route is just `dh_pref/dtheta_F . dln zeta_scale/dzeta` —
//!   the T2 half above — and the T1 half rides `dS/dzeta`. Both are needed;
//!   dropping either leaves the block wrong by O(1) of itself.
//! * The CHARGE heads (`atom.gam`, `shell.lpar`, `atom.gam3`, `shell.third`,
//!   `global.gam3*`, `global.alphaj`) and the D4 globals reach it ONLY through
//!   `V = dE/dq`: `q = q0 - rho(P, S)` follows the exponent, they do not. This
//!   is the same algebra as the exp family's own `dq^(a)^T K dq^(b)` fold with
//!   the exponent-direction potential tangent `K dq^(b)` replaced by the
//!   head-direction one `dV/dtheta_F`. The D4 potential is ATOM-resolved and
//!   is spread over the atom's shells exactly as `native_ao_scalar_potentials`
//!   spreads the D4 charge shift.
//! * The AES heads reach it only through `V_AES = dE/dM`; the CAMM multipoles
//!   themselves carry no AES parameter.
//! * `-W dS/dzeta` has NO `theta_F` at all (`W` is frozen), and `E_rep`
//!   carries neither `zeta` nor `P`, so the repulsion family's cross block is
//!   identically zero.
//! * The `poly` and coordination-number GEOMETRY chains of `h_pref` do not
//!   appear: they are geometry, not parameters, and their `theta_F` partials
//!   are already inside `dh_pref/dtheta_F`.
//!
//! The three conjugate objects on the right — `dh_pref/dtheta_F`, `dV/dtheta_F`
//! and `dV_AES/dtheta_F` — are exactly what each family ALREADY builds to form
//! its own `a_ops` (its `a_ops` is the same object folded against `dq/dP`,
//! `dM/dP` or `S`). They are therefore handed over in [`CrossConjugate`] rather
//! than recomputed, and the contraction is done HERE, where `dS/dzeta`,
//! `dq/dzeta`, `dM/dzeta` and the `ln zeta_scale` chain already live. Doing it
//! the other way round would mean re-exporting the exponent derivatives of
//! every AO integral into four other modules.
//!
//! The result is returned as `k_cross[a][b]`, with `a` the `shell.exp`
//! direction and `b` the other-family direction; the caller adds
//! `k_cross[a][b] + k_cross[b][a]` because `K` is symmetric and the block is
//! one off-diagonal corner of it.
//!
//! # What "frozen" means here
//!
//! `E_frozen(P, W, R, theta)` is the frozen-orbital functional with `P` and
//! `W` held fixed AS MATRICES and EVERYTHING derived from them following the
//! other two arguments: the Mulliken shell charges `q = q0 - rho(P, S(R,
//! theta))`, the scalar potential `V(q, R)`, the CAMM multipoles `M(P,
//! ints(R, theta))`, the AES potential map `V_AES(M, R)` and the
//! coordination numbers `CN(R)`. That is the same convention the other
//! families use (the charge family's overlap-metric term, the onsite
//! family's CN chain, the D4 family's `frozen_d4_partials`), and it is what
//! makes `H_ab` come out right after the response folds.
//!
//! `param_grad::analytic_head_gradients` reads `q`, `V`, `M`, `V_AES` and
//! `CN` OFF the supplied `ElectronicResult`, which is self-consistent only at
//! the reference point 窶・so a naive finite difference of
//! `frozen_energy_head_gradients` in `R` or `theta` measures a DIFFERENT
//! function (it pins those five at `R0`). The module tests therefore refresh
//! them from the frozen density at every probed point before differencing;
//! the gap between the two is printed by the acceptance test and is ~7% of
//! `|mix|_max` for water.
//!
//! # Scope
//!
//! Molecular references only (the frozen-orbital `de_dzeta` walk itself is
//! molecule-only in v0.5.0); spin-polarized references and the experimental
//! quartic charge sector are rejected with explicit errors rather than
//! approximated.

use std::collections::HashMap;

use crate::aes::{ewald_aes_potentials, AesPotentials};
use crate::basis::{BasisSet, EV_TO_HARTREE};
use crate::coordination::CoordinationOptions;
use crate::electronic::{
    h0_scaling, response_shell_scc_kernel_matrix, slater_exponent_scale,
    slater_exponent_scale_dln, ElectronicOptions, ElectronicResult,
};
use crate::error::{Gfn2Error, Result};
use crate::hessian::{
    add_d4_charge_response_kernel, add_third_order_response_kernel,
    cphf_aes_potential_derivatives, cphf_ao_scalar_potential_derivatives,
    cphf_d4_atomic_potential,
};
use crate::integrals::{
    contracted_pair_with_derivatives, contracted_pair_with_exponent_and_position_derivatives,
    contracted_pair_with_exponent_derivatives, contracted_pair_with_second_exponent_derivatives,
};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::multipole::{AtomicMultipole, Quadrupole};
use crate::native_gradient::native_ao_scalar_potentials;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;

/// The single head this family covers.
pub(crate) const EXP_HEAD: &str = "shell.exp";

/// The H0 Slater-exponent-scaling exponent. A private constant of
/// `electronic::scc_common` (and of three other modules that each keep their
/// own copy); the value is pinned against
/// [`slater_exponent_scale`]/[`slater_exponent_scale_dln`] by
/// `zeta_scale_derivatives_match_production`.
const H0_WEXP: f64 = 0.5;

const DIST_EPS: f64 = 1.0e-12;

/// Frozen blocks, perturbation operators and overlap perturbations of the
/// `shell.exp` family. See the module docs for each block's derivation.
///
/// `mix[a][b] = sum_th (d2 E_frozen/dR_a dth) J_b,th`,
/// `a_ops[b] = sum_th J_b,th d2 E_frozen/dP dth`,
/// `k_frozen[a][b] = sum_th,th' J_a,th (d2 E_frozen/dth dth') J_b,th'`,
/// `b_ops[b] = sum_th J_b,th d2 E_frozen/dW dth = -s_ops[b]`,
/// `s_ops[b] = sum_th J_b,th dS/dth`.
///
/// The caller wiring lives in [`super::hessian_analytic`]: it folds the
/// responses, drives the parameter CPHF with `s_ops`, and adds `k_cross` and
/// its transpose to the theta-theta block.
pub(crate) struct ExpFamilyBlocks {
    pub mix: Matrix,
    pub a_ops: Vec<Matrix>,
    pub k_frozen: Matrix,
    pub b_ops: Vec<Matrix>,
    pub s_ops: Vec<Matrix>,
    /// `k_cross[a][b] = sum_u,th' J_a,u (d2 E_frozen / dzeta_u dth') J_b,th'`
    /// over the heads `th'` of every OTHER family — the block that belongs to
    /// no single family because only `shell.exp` moves the basis. `a` indexes
    /// the exponent direction and `b` the other-family direction, so the
    /// caller must add BOTH `k_cross[a][b]` and `k_cross[b][a]`.
    pub k_cross: Matrix,
    /// The SCC KERNEL-RESPONSE part of `a_ops`: the fold
    /// `-1/2 S o (K dq_exp)` with `dq_exp[b] = -rho(P, s_ops[b])`, the
    /// frozen-P charge change under the exponent direction. Extracted so a
    /// caller driving the RELAXED parameter CPHF
    /// (`solve_[spin_]gamma_parameter_cphf_relaxed_response`, which adds
    /// exactly this kernel response to `-rho(P, dS)` internally) can subtract
    /// it from the perturbation (`a_ops[b] - metric_kernel_ops[b]`) without
    /// double counting, while the response FOLDS keep the full `a_ops` — the
    /// fold role genuinely needs it (`d(V o S)/dth` at fixed `P` is part of
    /// `d2E/dP dth`). The AES `u_exp` fold is NOT included: the relaxed
    /// solver's internal AES metric handling covers only the `P^m . m` half,
    /// so the explicit `P . dm/dtheta` fold must remain in the supplied `dH`.
    /// `a_ops = rest + metric_kernel_ops`, split bit-exactly.
    pub metric_kernel_ops: Vec<Matrix>,
}

/// The conjugate objects a NON-`shell.exp` family presents to the AO integrals:
/// everything its contracted first derivative `G_b = sum_th J_b,th dE/dth`
/// depends on the Slater exponents through. Each family already builds its
/// entry to form its own `a_ops`; see the module docs for the derivation and
/// for why the contraction happens in this module.
///
/// Every field is either EMPTY (the family is absent from the schema) or has
/// exactly `ndim` rows; a wrong shape is an error, never a silent drop.
#[derive(Default)]
pub(crate) struct CrossConjugate {
    /// `h_pref[b][(mu, nu)] = sum_th J_b,th d h_pref_munu / dth` for the H0
    /// band family, with `h_pref = 1/2 k zeta_scale poly (h_mu + h_nu)` the
    /// prefactor of `H0_munu = h_pref S_munu`. ZERO on the diagonal (the
    /// onsite `H0_mumu = h_mu` carries no prefactor and no exponent).
    pub h_pref: Vec<Matrix>,
    /// `v_shell[b][v] = sum_th J_b,th d2E/dq_v dth`, SHELL-resolved (the
    /// isotropic charge-kernel family).
    pub v_shell: Vec<Vec<f64>>,
    /// `v_atom[b][A] = sum_th J_b,th d2E/dq_A dth`, ATOM-resolved (the D4
    /// globals).
    pub v_atom: Vec<Vec<f64>>,
    /// `v_aes[b][A][k] = sum_th J_b,th d2E/dM^k_A dth` in the RAW moment
    /// convention (the AES family).
    pub v_aes: Vec<Vec<[f64; 10]>>,
}

impl CrossConjugate {
    /// Reject a mis-shaped conjugate loudly: a silently dropped cross block is
    /// exactly the defect this module exists to close.
    fn validate(&self, ndim: usize, nao: usize, nshell: usize, nat: usize) -> Result<()> {
        let check = |name: &str, len: usize| -> Result<bool> {
            if len == 0 {
                return Ok(false);
            }
            if len != ndim {
                return Err(Gfn2Error::InvalidInput(format!(
                    "shell.exp Hessian family: cross conjugate {name:?} has {len} \
                     directions, expected {ndim}"
                )));
            }
            Ok(true)
        };
        if check("h_pref", self.h_pref.len())?
            && self
                .h_pref
                .iter()
                .any(|m| m.rows() != nao || m.cols() != nao)
        {
            return Err(Gfn2Error::InvalidInput(format!(
                "shell.exp Hessian family: cross conjugate \"h_pref\" is not {nao}x{nao}"
            )));
        }
        if check("v_shell", self.v_shell.len())?
            && self.v_shell.iter().any(|r| r.len() != nshell)
        {
            return Err(Gfn2Error::InvalidInput(format!(
                "shell.exp Hessian family: cross conjugate \"v_shell\" is not {nshell} \
                 shells wide"
            )));
        }
        if check("v_atom", self.v_atom.len())? && self.v_atom.iter().any(|r| r.len() != nat) {
            return Err(Gfn2Error::InvalidInput(format!(
                "shell.exp Hessian family: cross conjugate \"v_atom\" is not {nat} atoms \
                 wide"
            )));
        }
        if check("v_aes", self.v_aes.len())? && self.v_aes.iter().any(|r| r.len() != nat) {
            return Err(Gfn2Error::InvalidInput(format!(
                "shell.exp Hessian family: cross conjugate \"v_aes\" is not {nat} atoms \
                 wide"
            )));
        }
        Ok(())
    }
}

/// One ordered AO pair's H0 prefactor with every chain the two derivative
/// directions need.
struct PairPrefactor {
    /// `h_pref = 1/2 k zeta_scale poly (h_mu + h_nu)`.
    h_pref: f64,
    /// `d h_pref / d R_bra` / `.. / d R_ket` (the shell-polynomial chain, the
    /// only EXPLICIT geometry the prefactor carries).
    dh_bra: Vec3,
    dh_ket: Vec3,
    /// `1/2 k zeta_scale poly` 窶・the prefactor of the coordination-number
    /// chain (`h_pref = gp (h_mu + h_nu)`), kept without a division so a
    /// vanishing level sum is harmless.
    gp: f64,
    /// `d h_mu / d CN_at(mu)` and `d h_nu / d CN_at(nu)`.
    dh_dcn_bra: f64,
    dh_dcn_ket: f64,
    /// `d ln zeta_scale / d zeta_bra`, `.. / d zeta_ket`.
    dln_a: f64,
    dln_b: f64,
    /// Second derivatives of `ln zeta_scale`.
    l_aa: f64,
    l_ab: f64,
    l_bb: f64,
}

/// `L = ln zeta_scale = W [ln 2 + 1/2 ln za + 1/2 ln zb - ln(za + zb)]`, hence
/// `L_aa = W(1/(za+zb)^2 - 1/(2 za^2))`, `L_ab = W/(za+zb)^2`.
fn zeta_scale_second_log_derivatives(za: f64, zb: f64) -> (f64, f64, f64) {
    let denom = za + zb;
    if za <= 0.0 || zb <= 0.0 || denom <= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let inv = 1.0 / (denom * denom);
    (
        H0_WEXP * (inv - 0.5 / (za * za)),
        H0_WEXP * inv,
        H0_WEXP * (inv - 0.5 / (zb * zb)),
    )
}

/// The shell polynomial `poly = f_i f_j`, `f = 1 + 0.01 p sqrt(r/rr)`, and its
/// bra/ket Cartesian gradients 窶・the molecular, home-image case of
/// `native_gradient::shell_poly_factor_derivative` (private there).
fn shell_polynomial(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    ai: usize,
    aj: usize,
    zi: u8,
    zj: u8,
    pi: Option<f64>,
    pj: Option<f64>,
) -> Result<(f64, Vec3, Vec3)> {
    let ipoly = pi.unwrap_or(0.0);
    let jpoly = pj.unwrap_or(0.0);
    if ipoly == 0.0 && jpoly == 0.0 {
        return Ok((1.0, Vec3::zero(), Vec3::zero()));
    }
    let dr = system.atoms[aj].position - system.atoms[ai].position;
    let r = dr.norm();
    if r <= DIST_EPS {
        return Ok((1.0, Vec3::zero(), Vec3::zero()));
    }
    let rr = params.poly_radius_for_atom(ai, zi)? + params.poly_radius_for_atom(aj, zj)?;
    let scaled = (r / rr).max(0.0).sqrt();
    let fi = 1.0 + 0.01 * ipoly * scaled;
    let fj = 1.0 + 0.01 * jpoly * scaled;
    let dscaled_dr = 0.5 / (rr * scaled.max(1.0e-16));
    let dpoly_dr = (0.01 * ipoly * fj + 0.01 * jpoly * fi) * dscaled_dr;
    let u = dr * (1.0 / r);
    Ok((fi * fj, u * (-dpoly_dr), u * dpoly_dr))
}

fn pair_prefactor(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
    cn: &[f64],
) -> Result<PairPrefactor> {
    let ao_mu = &basis.aos[mu];
    let ao_nu = &basis.aos[nu];
    let si = &basis.shells[ao_mu.shell_index];
    let sj = &basis.shells[ao_nu.shell_index];
    let k = h0_scaling(
        params,
        si.atom_index,
        si.z,
        sj.atom_index,
        sj.z,
        si.angular,
        sj.angular,
        si.is_valence,
        sj.is_valence,
    )?;
    let zeta_scale = slater_exponent_scale(si.slater, sj.slater);
    let (dln_a, dln_b) = slater_exponent_scale_dln(si.slater, sj.slater);
    let (l_aa, l_ab, l_bb) = zeta_scale_second_log_derivatives(si.slater, sj.slater);
    let (poly, dpoly_bra, dpoly_ket) = shell_polynomial(
        params,
        system,
        si.atom_index,
        sj.atom_index,
        si.z,
        sj.z,
        si.poly_raw,
        sj.poly_raw,
    )?;
    let dh_dcn_bra = -0.1 * ao_mu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
    let dh_dcn_ket = -0.1 * ao_nu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
    let h_mu = ao_mu.hdiag_ha + dh_dcn_bra * cn[ao_mu.atom_index];
    let h_nu = ao_nu.hdiag_ha + dh_dcn_ket * cn[ao_nu.atom_index];
    let base = 0.5 * k * (h_mu + h_nu) * zeta_scale;
    Ok(PairPrefactor {
        h_pref: base * poly,
        dh_bra: dpoly_bra * base,
        dh_ket: dpoly_ket * base,
        gp: 0.5 * k * zeta_scale * poly,
        dh_dcn_bra,
        dh_dcn_ket,
        dln_a,
        dln_b,
        l_aa,
        l_ab,
        l_bb,
    })
}

/// The `k`-th packed moment component of an AES potential map, in the
/// `[scalar, dipole xyz, quad xx xy yy xz yz zz]` order the AO moment
/// integrals use (mirrors `param_grad::aes_moment_projection_scalar`).
pub(crate) fn aes_component(a: &AesPotentials, atom: usize, k: usize) -> f64 {
    match k {
        0 => a.scalar[atom],
        1 => a.dipole[atom].x,
        2 => a.dipole[atom].y,
        3 => a.dipole[atom].z,
        4 => a.quadrupole[atom].xx,
        5 => a.quadrupole[atom].xy,
        6 => a.quadrupole[atom].yy,
        7 => a.quadrupole[atom].xz,
        8 => a.quadrupole[atom].yz,
        _ => a.quadrupole[atom].zz,
    }
}

/// Pack a raw 10-component multipole response into [`AtomicMultipole`]s, with
/// the `gfn2_traceless` projection `density_multipoles` applies before the AES
/// kernel ever sees a multipole.
fn multipoles_from_components(raw: &[[f64; 10]]) -> Vec<AtomicMultipole> {
    raw.iter()
        .map(|d| {
            AtomicMultipole::new(
                d[0],
                Vec3::new(d[1], d[2], d[3]),
                Quadrupole::new(d[4], d[5], d[6], d[7], d[8], d[9]).gfn2_traceless(),
            )
        })
        .collect()
}

/// `K_AES delta-M`: the AES energy is exactly QUADRATIC in the CAMM
/// multipoles (the damping is pure geometry), so its conjugate potential map
/// evaluated at a multipole PERTURBATION is the kernel applied to that
/// perturbation 窶・the same identity `cphf::GammaAesCphfKernel::apply` runs on
/// its transition multipoles.
pub(crate) fn aes_kernel_apply(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    raw: &[[f64; 10]],
) -> Result<AesPotentials> {
    let multipoles = multipoles_from_components(raw);
    ewald_aes_potentials(
        system,
        &model.params,
        &multipoles,
        model.ewald,
        model.pbc_electrostatics.charged_cell,
        model.cutoffs.aes,
    )
}

/// Frozen mixed / theta-theta blocks, perturbation operators and overlap
/// perturbations of the `shell.exp` family.
///
/// * `tangents[b]` maps a head name to its BOUNDED output tangent along
///   Cartesian direction `b`; `shell.exp` is laid out `(n_atoms,
///   MAX_SHELL_SLOTS)` with slot `k` addressing the atom's `k`-th shell.
///   Multiplying by `scales["shell.exp"]` gives the PHYSICAL exponent tangent
///   `J_b,u = d zeta_u / d R_b`.
/// * `model` is the OVERLAID model and `electronic` its converged reference.
/// * `cross` carries the other families' conjugate objects; pass
///   [`CrossConjugate::default`] to get the exponent-only blocks (`k_cross`
///   comes back zero).
///
/// See [`ExpFamilyBlocks`] for what each returned block means.
pub(crate) fn exp_family_blocks(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: &ElectronicOptions,
    tangents: &[HashMap<String, Matrix>],
    scales: &HashMap<String, f64>,
    cross: &CrossConjugate,
) -> Result<ExpFamilyBlocks> {
    let _scope = crate::profile::scope("nn::hessian_exp_family");
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let basis = &electronic.basis;
    let nao = basis.len();
    let nshell = basis.shells.len();
    let zero = || ExpFamilyBlocks {
        mix: Matrix::zeros(ndim, ndim),
        a_ops: vec![Matrix::zeros(nao, nao); ndim],
        k_frozen: Matrix::zeros(ndim, ndim),
        b_ops: vec![Matrix::zeros(nao, nao); ndim],
        s_ops: vec![Matrix::zeros(nao, nao); ndim],
        k_cross: Matrix::zeros(ndim, ndim),
        metric_kernel_ops: vec![Matrix::zeros(nao, nao); ndim],
    };
    let Some(&head_scale) = scales.get(EXP_HEAD) else {
        return Ok(zero());
    };
    cross.validate(ndim, nao, nshell, nat)?;
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "shell.exp Hessian family: molecular references only (the frozen-orbital \
             exponent walk it differentiates is molecule-only)"
                .to_string(),
        ));
    }
    if tangents.len() < ndim {
        return Err(Gfn2Error::InvalidInput(format!(
            "shell.exp Hessian family: got {} tangent columns for {ndim} Cartesian \
             directions",
            tangents.len()
        )));
    }
    if electronic.coordination_numbers.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "shell.exp Hessian family: coordination-number length mismatch".to_string(),
        ));
    }
    if electronic.spin_polarization_energy != 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "shell.exp Hessian family: spin-polarized references are a different frozen \
             functional and are not supported (same carve-out as the parameter \
             gradients themselves)"
                .to_string(),
        ));
    }
    // The experimental quartic sector would add a `q^4` branch to BOTH the
    // scalar potential and the charge kernel `K = d2E/dq2` this family folds
    // `dq/dzeta` through. `response_shell_scc_kernel_matrix` +
    // `add_third_order_response_kernel` do not carry it, so reject rather than
    // silently drop it 窶・the same staged refusal the charge-kernel family makes.
    if crate::electronic::fourth_order_coefficient() != 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "shell.exp Hessian family: the quartic (fourth-order) charge sector is not \
             implemented; run with the fourth-order coefficient at zero or use the \
             semi-numerical Hessian"
                .to_string(),
        ));
    }

    // ---- physical exponent tangents J_b,u -------------------------------
    let mut slot_of_shell = vec![(0usize, 0usize); nshell];
    {
        let mut per_atom = vec![0usize; nat];
        for (i, s) in basis.shells.iter().enumerate() {
            let slot = per_atom[s.atom_index];
            per_atom[s.atom_index] += 1;
            slot_of_shell[i] = (s.atom_index, slot);
        }
    }
    let mut jt = vec![vec![0.0_f64; nshell]; ndim];
    for (b, row) in jt.iter_mut().enumerate() {
        let Some(t) = tangents[b].get(EXP_HEAD) else {
            continue;
        };
        for (i, &(atom, slot)) in slot_of_shell.iter().enumerate() {
            if atom < t.rows() && slot < t.cols() {
                row[i] = t[(atom, slot)] * head_scale;
            }
        }
    }
    if jt.iter().all(|r| r.iter().all(|v| *v == 0.0)) {
        return Ok(zero());
    }

    let params = &model.params;
    let density = &electronic.density;
    let wmat = &electronic.energy_weighted_density;
    let cn = &electronic.coordination_numbers;
    let aes_on = options.enable_aes_scf;

    // ---- converged scalar potential (identical call to the de_dzeta walk)
    let d4_shift = cphf_d4_atomic_potential(system, model, electronic, options.enable_d4)?;
    let v_ao = native_ao_scalar_potentials(
        system,
        model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &d4_shift,
        model.cutoffs.scc_short_range,
    )?;

    // ---- SCC response kernel K = d2E/dq2 (gamma + third order [+ D4]) ----
    let mut kernel = response_shell_scc_kernel_matrix(system, model, basis)?;
    add_third_order_response_kernel(&mut kernel, model, electronic)?;
    add_d4_charge_response_kernel(&mut kernel, system, model, electronic, options.enable_d4)?;

    // ---- explicit geometry derivatives of the two potential maps ---------
    let dv_explicit = cphf_ao_scalar_potential_derivatives(system, model, electronic, options.enable_d4)?;
    let dvaes_explicit = if aes_on {
        Some(cphf_aes_potential_derivatives(
            system,
            model,
            &electronic.multipoles,
            1.0e-5,
        )?)
    } else {
        None
    };

    // ================= pass 1: charge / multipole responses ===============
    // Exponent-direction responses (per Cartesian direction b) and the
    // geometric METRIC responses at frozen P (per coordinate x).
    let mut s_ops = vec![Matrix::zeros(nao, nao); ndim];
    let mut ao_w = vec![vec![0.0_f64; nao]; ndim];
    let mut dq_exp = vec![vec![0.0_f64; nshell]; ndim];
    let mut dq_metric = vec![vec![0.0_f64; nshell]; ndim];
    let mut dm_exp = vec![vec![[0.0_f64; 10]; nat]; if aes_on { ndim } else { 0 }];
    let mut dm_metric = vec![vec![[0.0_f64; 10]; nat]; if aes_on { ndim } else { 0 }];
    for mu in 0..nao {
        let ao_mu = &basis.aos[mu];
        let (sh_mu, at_mu) = (ao_mu.shell_index, ao_mu.atom_index);
        let rmu = system.atoms[at_mu].position;
        for nu in 0..nao {
            let ao_nu = &basis.aos[nu];
            let (sh_nu, at_nu) = (ao_nu.shell_index, ao_nu.atom_index);
            let rnu = system.atoms[at_nu].position;
            let p = density[(mu, nu)];
            let (_, dza, dzb) =
                contracted_pair_with_exponent_derivatives(ao_mu, ao_nu, rmu, rnu);
            for b in 0..ndim {
                let (jm, jn) = (jt[b][sh_mu], jt[b][sh_nu]);
                if jm == 0.0 && jn == 0.0 {
                    continue;
                }
                let s_op = jm * dza[0] + jn * dzb[0];
                s_ops[b][(mu, nu)] = s_op;
                if p == 0.0 {
                    continue;
                }
                ao_w[b][mu] += p * s_op;
                dq_exp[b][sh_mu] -= p * s_op;
                if aes_on {
                    let slot = &mut dm_exp[b][at_nu];
                    for k in 0..10 {
                        slot[k] -= p * (jm * dza[k] + jn * dzb[k]);
                    }
                }
            }
            if p == 0.0 {
                continue;
            }
            let (_, dbra, dket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
            let sb = dbra[0].to_array();
            let sk = dket[0].to_array();
            for axis in 0..3 {
                dq_metric[3 * at_mu + axis][sh_mu] -= p * sb[axis];
                dq_metric[3 * at_nu + axis][sh_mu] -= p * sk[axis];
            }
            if aes_on {
                for k in 0..10 {
                    let cb = dbra[k].to_array();
                    let ck = dket[k].to_array();
                    for axis in 0..3 {
                        dm_metric[3 * at_mu + axis][at_nu][k] -= p * cb[axis];
                        dm_metric[3 * at_nu + axis][at_nu][k] -= p * ck[axis];
                    }
                }
            }
        }
    }

    // Kernel responses of the two charge-response families.
    let apply_kernel = |dq: &[Vec<f64>]| -> Vec<Vec<f64>> {
        dq.iter()
            .map(|col| {
                (0..nshell)
                    .map(|w| (0..nshell).map(|v| kernel[(w, v)] * col[v]).sum())
                    .collect()
            })
            .collect()
    };
    let dv_exp = apply_kernel(&dq_exp);
    let dv_metric = apply_kernel(&dq_metric);
    let (u_exp, u_metric) = if aes_on {
        let mut ue = Vec::with_capacity(ndim);
        let mut um = Vec::with_capacity(ndim);
        for b in 0..ndim {
            ue.push(aes_kernel_apply(system, model, &dm_exp[b])?);
            um.push(aes_kernel_apply(system, model, &dm_metric[b])?);
        }
        (ue, um)
    } else {
        (Vec::new(), Vec::new())
    };

    // ---- other families' charge conjugate, on ONE shell-resolved axis -----
    // `V = dE/dq` is shell-resolved for the isotropic charge kernel and
    // atom-resolved for the D4 globals; `native_ao_scalar_potentials` adds the
    // D4 shift to every AO of the atom, so the atom-resolved tangent is spread
    // over the atom's shells here in exactly the same way.
    let mut cross_v = vec![vec![0.0_f64; nshell]; ndim];
    for b in 0..ndim {
        if let Some(row) = cross.v_shell.get(b) {
            for (v, dst) in cross_v[b].iter_mut().enumerate() {
                *dst += row[v];
            }
        }
        if let Some(row) = cross.v_atom.get(b) {
            for (v, shell) in basis.shells.iter().enumerate() {
                cross_v[b][v] += row[shell.atom_index];
            }
        }
    }
    let cross_v_active = cross_v.iter().any(|r| r.iter().any(|v| *v != 0.0));
    let cross_h_pref = (cross.h_pref.len() == ndim
        && cross
            .h_pref
            .iter()
            .any(|m| m.as_slice().iter().any(|v| *v != 0.0)))
    .then_some(cross.h_pref.as_slice());
    let cross_aes_active = aes_on
        && cross.v_aes.len() == ndim
        && cross
            .v_aes
            .iter()
            .any(|r| r.iter().any(|v| v.iter().any(|x| *x != 0.0)));

    // ================= pass 2: the four assembled blocks ==================
    let mut mix = Matrix::zeros(ndim, ndim);
    let mut k_frozen = Matrix::zeros(ndim, ndim);
    let mut k_cross = Matrix::zeros(ndim, ndim);
    let mut a_ops = vec![Matrix::zeros(nao, nao); ndim];
    let mut metric_kernel_ops = vec![Matrix::zeros(nao, nao); ndim];
    let mut cn_weight = vec![vec![0.0_f64; nat]; ndim];
    // Per-direction pair scratch, reused across pairs.
    let mut s_op = vec![0.0_f64; ndim];
    let mut dln_op = vec![0.0_f64; ndim];
    let mut dm_op = vec![0.0_f64; if aes_on { ndim * 10 } else { 0 }];
    // Band cross accumulator in (shell, direction) space: the exponent side of
    // the block enters ONLY through the two shells of the pair, so aggregating
    // there and transforming once at the end keeps the walk O(nao^2 ndim)
    // instead of O(nao^2 ndim^2).
    let mut cross_band = vec![0.0_f64; if cross_h_pref.is_some() { nshell * ndim } else { 0 }];

    for mu in 0..nao {
        let ao_mu = &basis.aos[mu];
        let (sh_mu, at_mu) = (ao_mu.shell_index, ao_mu.atom_index);
        let rmu = system.atoms[at_mu].position;
        for nu in 0..nao {
            let ao_nu = &basis.aos[nu];
            let (sh_nu, at_nu) = (ao_nu.shell_index, ao_nu.atom_index);
            let rnu = system.atoms[at_nu].position;
            let p = density[(mu, nu)];
            let w = wmat[(mu, nu)];
            let diag = mu == nu;
            let joint =
                contracted_pair_with_exponent_and_position_derivatives(ao_mu, ao_nu, rmu, rnu);
            let second =
                contracted_pair_with_second_exponent_derivatives(ao_mu, ao_nu, rmu, rnu);
            let s = joint.moments[0];
            // The diagonal H0 element is the bare onsite level: no overlap
            // factor, hence no `zeta_scale` and no exponent chain at all.
            let pf = if diag {
                None
            } else {
                Some(pair_prefactor(params, system, basis, mu, nu, cn)?)
            };
            let h_tilde = pf.as_ref().map_or(0.0, |x| x.h_pref);
            let vbar = 0.5 * (v_ao[mu] + v_ao[nu]);
            let c = p * (h_tilde - vbar) - w;

            for b in 0..ndim {
                let (jm, jn) = (jt[b][sh_mu], jt[b][sh_nu]);
                s_op[b] = jm * joint.dza[0] + jn * joint.dzb[0];
                dln_op[b] = match pf.as_ref() {
                    Some(x) => jm * x.dln_a + jn * x.dln_b,
                    None => 0.0,
                };
                if aes_on {
                    for k in 0..10 {
                        dm_op[b * 10 + k] = jm * joint.dza[k] + jn * joint.dzb[k];
                    }
                }
            }

            // ---- a_ops -------------------------------------------------
            // The kernel-response pieces (the `dv_exp` SCC fold and the
            // `u_exp` AES fold) are additionally tracked in
            // `metric_kernel_ops`; see the field doc. `a + (-b)` and
            // `-(x * y)` are IEEE-exact rewrites of `a - b` and `-x * y`,
            // so `a_ops` is bit-identical to the pre-split accumulation.
            for b in 0..ndim {
                let fold_scc = -(0.5 * s * (dv_exp[b][sh_mu] + dv_exp[b][sh_nu]));
                let mut value = (h_tilde - vbar) * s_op[b] + fold_scc;
                if let Some(x) = pf.as_ref() {
                    value += s * x.h_pref * dln_op[b];
                }
                if aes_on {
                    let slice = &dm_op[b * 10..b * 10 + 10];
                    for (k, dmk) in slice.iter().enumerate() {
                        // The `u_exp` AES fold STAYS out of `metric_kernel_ops`:
                        // the relaxed parameter CPHF's internal AES metric
                        // handling covers only the `P^m . m` half — the
                        // explicit `P . dm/dtheta` half (this fold) is not
                        // derivable from `(dH, dS)` and must remain in the
                        // supplied `dH` (see
                        // `solve_spin_gamma_parameter_cphf_relaxed_response`'s
                        // LIMITATION note).
                        value -= aes_component(&electronic.aes_potential, at_nu, k) * dmk
                            + aes_component(&u_exp[b], at_nu, k) * joint.moments[k];
                    }
                }
                if value != 0.0 {
                    a_ops[b][(mu, nu)] += value;
                }
                if fold_scc != 0.0 {
                    metric_kernel_ops[b][(mu, nu)] += fold_scc;
                }
            }

            // ---- integral-chain coefficients shared by mix and k_frozen -
            // `c` multiplies the overlap chain; with AES the moment chain
            // rides along with the frozen CAMM potential.
            let mut g_aa_bra = joint.dza_dbra[0] * c;
            let mut g_aa_ket = joint.dza_dket[0] * c;
            let mut g_bb_bra = joint.dzb_dbra[0] * c;
            let mut g_bb_ket = joint.dzb_dket[0] * c;
            let mut e_aa = second.dzaa[0] * c;
            let mut e_ab = second.dzab[0] * c;
            let mut e_bb = second.dzbb[0] * c;
            if aes_on && p != 0.0 {
                for k in 0..10 {
                    let vk = p * aes_component(&electronic.aes_potential, at_nu, k);
                    if vk == 0.0 {
                        continue;
                    }
                    g_aa_bra += joint.dza_dbra[k] * (-vk);
                    g_aa_ket += joint.dza_dket[k] * (-vk);
                    g_bb_bra += joint.dzb_dbra[k] * (-vk);
                    g_bb_ket += joint.dzb_dket[k] * (-vk);
                    e_aa -= vk * second.dzaa[k];
                    e_ab -= vk * second.dzab[k];
                    e_bb -= vk * second.dzbb[k];
                }
            }

            for b in 0..ndim {
                let (jm, jn) = (jt[b][sh_mu], jt[b][sh_nu]);
                if jm != 0.0 || jn != 0.0 {
                    // mix: the joint exponent x position integral chain.
                    let gb = g_aa_bra * jm + g_bb_bra * jn;
                    let gk = g_aa_ket * jm + g_bb_ket * jn;
                    let (gba, gka) = (gb.to_array(), gk.to_array());
                    for axis in 0..3 {
                        mix[(3 * at_mu + axis, b)] += gba[axis];
                        mix[(3 * at_nu + axis, b)] += gka[axis];
                    }
                }
                if p == 0.0 {
                    continue;
                }
                let Some(x) = pf.as_ref() else { continue };
                // mix: d h_pref/dR times the overlap chain (T1), and the T2
                // block's own overlap / prefactor chains.
                let coeff = p * s_op[b];
                let wgt = p * dln_op[b];
                if coeff == 0.0 && wgt == 0.0 {
                    continue;
                }
                let gb = x.dh_bra * coeff + (joint.dbra[0] * x.h_pref + x.dh_bra * s) * wgt;
                let gk = x.dh_ket * coeff + (joint.dket[0] * x.h_pref + x.dh_ket * s) * wgt;
                let (gba, gka) = (gb.to_array(), gk.to_array());
                for axis in 0..3 {
                    mix[(3 * at_mu + axis, b)] += gba[axis];
                    mix[(3 * at_nu + axis, b)] += gka[axis];
                }
                // The coordination-number chain of the SAME two pieces, held
                // as a per-atom weight for the dense dCN/dR fold below.
                let cn_coeff = x.gp * (coeff + wgt * s);
                cn_weight[b][at_mu] += cn_coeff * x.dh_dcn_bra;
                cn_weight[b][at_nu] += cn_coeff * x.dh_dcn_ket;
            }

            // ---- k_cross, band half ------------------------------------
            // `d/dtheta_band [ P h_pref dS/dzeta + P S h_pref dln zs/dzeta ]`
            // = `P dh_pref/dtheta [ dS/dzeta + S dln zs/dzeta ]`. The bracket
            // is linear in the two shells' exponents with the coefficients
            // below, so it is accumulated in (shell, direction) space.
            if let (Some(hp), Some(x)) = (cross_h_pref, pf.as_ref()) {
                if p != 0.0 {
                    let ca = p * (joint.dza[0] + s * x.dln_a);
                    let cb = p * (joint.dzb[0] + s * x.dln_b);
                    if ca != 0.0 || cb != 0.0 {
                        let (row_mu, row_nu) = (sh_mu * ndim, sh_nu * ndim);
                        for b in 0..ndim {
                            let hpb = hp[b][(mu, nu)];
                            if hpb == 0.0 {
                                continue;
                            }
                            cross_band[row_mu + b] += ca * hpb;
                            cross_band[row_nu + b] += cb * hpb;
                        }
                    }
                }
            }

            // ---- k_frozen ----------------------------------------------
            for a in 0..ndim {
                let (jma, jna) = (jt[a][sh_mu], jt[a][sh_nu]);
                if jma == 0.0 && jna == 0.0 {
                    continue;
                }
                for b in 0..ndim {
                    let (jmb, jnb) = (jt[b][sh_mu], jt[b][sh_nu]);
                    if jmb == 0.0 && jnb == 0.0 {
                        continue;
                    }
                    // Second exponent derivatives of the overlap (and, with
                    // AES, of the ket-centred moments).
                    let mut value = jmb * (jma * e_aa + jna * e_ab)
                        + jnb * (jma * e_ab + jna * e_bb);
                    if p != 0.0 {
                        if let Some(x) = pf.as_ref() {
                            let l2 = jma * jmb * x.l_aa
                                + (jma * jnb + jna * jmb) * x.l_ab
                                + jna * jnb * x.l_bb;
                            value += p
                                * x.h_pref
                                * (dln_op[a] * s_op[b]
                                    + s_op[a] * dln_op[b]
                                    + s * dln_op[a] * dln_op[b]
                                    + s * l2);
                        }
                    }
                    if value != 0.0 {
                        k_frozen[(a, b)] += value;
                    }
                }
            }
        }
    }

    // ---- global scalar-potential folds -----------------------------------
    // `-sum_mu V_mu ao_w[b][mu]` is the whole `-P vbar dS/dzeta` piece of the
    // contracted first derivative, so its geometry derivative rides the TOTAL
    // potential derivative (explicit + kernel x metric charge response) and
    // its exponent derivative is the plain kernel sandwich
    // `dq^(a)^T K dq^(b)`.
    for x in 0..ndim {
        for b in 0..ndim {
            let mut acc = 0.0;
            for (mu, ao) in basis.aos.iter().enumerate() {
                let wgt = ao_w[b][mu];
                if wgt == 0.0 {
                    continue;
                }
                acc += wgt * (dv_explicit[x][mu] + dv_metric[x][ao.shell_index]);
            }
            mix[(x, b)] -= acc;
        }
    }
    for a in 0..ndim {
        for b in 0..ndim {
            let mut acc = 0.0;
            for v in 0..nshell {
                acc += dv_exp[a][v] * dq_exp[b][v];
            }
            k_frozen[(a, b)] += acc;
        }
    }
    // ---- global AES potential folds --------------------------------------
    if let Some(dvaes) = dvaes_explicit.as_ref() {
        for x in 0..ndim {
            for b in 0..ndim {
                let mut acc = 0.0;
                for atom in 0..nat {
                    for k in 0..10 {
                        let d = dm_exp[b][atom][k];
                        if d == 0.0 {
                            continue;
                        }
                        acc += d
                            * (aes_component(&dvaes[x], atom, k)
                                + aes_component(&u_metric[x], atom, k));
                    }
                }
                mix[(x, b)] += acc;
            }
        }
        for a in 0..ndim {
            for b in 0..ndim {
                let mut acc = 0.0;
                for atom in 0..nat {
                    for k in 0..10 {
                        let d = dm_exp[b][atom][k];
                        if d != 0.0 {
                            acc += d * aes_component(&u_exp[a], atom, k);
                        }
                    }
                }
                k_frozen[(a, b)] += acc;
            }
        }
    }

    // ---- k_cross: the remaining three chains ------------------------------
    // Band: transform the (shell, direction) accumulator with the exponent
    // tangents, once.
    if cross_h_pref.is_some() {
        for (u, jrow) in (0..nshell).map(|u| (u, u * ndim)) {
            for a in 0..ndim {
                let ja = jt[a][u];
                if ja == 0.0 {
                    continue;
                }
                for b in 0..ndim {
                    let v = cross_band[jrow + b];
                    if v != 0.0 {
                        k_cross[(a, b)] += ja * v;
                    }
                }
            }
        }
    }
    // Charge kernel + D4: `sum_v (dV_v/dtheta_F) dq_v/dzeta`. Same shape as
    // the exp x exp fold above with `K dq^(b)` replaced by `dV/dtheta_F`.
    if cross_v_active {
        for a in 0..ndim {
            for b in 0..ndim {
                let mut acc = 0.0;
                for v in 0..nshell {
                    let d = dq_exp[a][v];
                    if d != 0.0 {
                        acc += d * cross_v[b][v];
                    }
                }
                k_cross[(a, b)] += acc;
            }
        }
    }
    // AES: `sum_A,k (dV_AES^k_A/dtheta_F) dM^k_A/dzeta`, the same contraction
    // the exp x exp AES fold makes against `K_AES dM^(a)`.
    if cross_aes_active {
        for a in 0..ndim {
            for b in 0..ndim {
                let mut acc = 0.0;
                for atom in 0..nat {
                    let v = &cross.v_aes[b][atom];
                    for k in 0..10 {
                        let d = dm_exp[a][atom][k];
                        if d != 0.0 && v[k] != 0.0 {
                            acc += d * v[k];
                        }
                    }
                }
                k_cross[(a, b)] += acc;
            }
        }
    }

    // ---- dense coordination-number fold ----------------------------------
    if cn_weight.iter().any(|row| row.iter().any(|v| *v != 0.0)) {
        let deriv = crate::coordination::coordination_with_derivatives_and_radii(
            system,
            CoordinationOptions {
                cutoff: model.cutoffs.coordination,
                smooth_width: 0.0,
                steepness: 16.0,
            },
            &crate::coordination::cn_radii_for_system(&model.params, system)?,
        )?;
        let drift = deriv
            .cn
            .iter()
            .zip(cn.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if drift > 1.0e-8 {
            return Err(Gfn2Error::InvalidInput(format!(
                "shell.exp Hessian family: recomputed coordination numbers differ from \
                 the reference by {drift:.3e} (CN option mismatch)"
            )));
        }
        for pair in &deriv.pairs {
            if pair.i == pair.j {
                continue;
            }
            let r = pair.r_ij.norm();
            if r <= DIST_EPS {
                continue;
            }
            let u = (pair.r_ij * (pair.dcn_dr / r)).to_array();
            for b in 0..ndim {
                let wgt = cn_weight[b][pair.i] + cn_weight[b][pair.j];
                if wgt == 0.0 {
                    continue;
                }
                for axis in 0..3 {
                    mix[(3 * pair.j + axis, b)] += u[axis] * wgt;
                    mix[(3 * pair.i + axis, b)] -= u[axis] * wgt;
                }
            }
        }
    }

    // ---- symmetrize the perturbation operators ---------------------------
    // The AES pieces accumulate on the KET atom, so `a_ops` comes out of the
    // walk unsymmetrized. Every fold it enters is against a SYMMETRIC matrix
    // (`dP`, and the CPHF's own symmetric perturbation), so the symmetric part
    // is the whole content.
    for op in a_ops.iter_mut() {
        for m in 0..nao {
            for n in 0..m {
                let v = 0.5 * (op[(m, n)] + op[(n, m)]);
                op[(m, n)] = v;
                op[(n, m)] = v;
            }
        }
    }

    let b_ops = s_ops
        .iter()
        .map(|s| {
            let mut out = Matrix::zeros(nao, nao);
            for (dst, src) in out.as_mut_slice().iter_mut().zip(s.as_slice()) {
                *dst = -src;
            }
            out
        })
        .collect();

    Ok(ExpFamilyBlocks {
        mix,
        a_ops,
        k_frozen,
        b_ops,
        s_ops,
        k_cross,
        metric_kernel_ops,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::BasisOptions;
    use crate::electronic::{
        density_multipoles, integral_matrices_from_image_pairs, mulliken_analysis,
        precompute_ao_image_integral_pairs, run_electronic_core,
    };
    use crate::integrals::IntegralOptions;
    use crate::lattice::ImageOffset;
    use crate::native_gradient::h0_prefactor_and_derivatives;
    use crate::nn::calculator::{NnCalculator, NnEvaluation};
    use crate::nn::heads::HeadStack;
    use crate::nn::mace::{MaceConfig, MaceEncoder};
    use crate::nn::overlay::{build_overlaid_parameters, LearnSchema};
    use crate::nn::param_grad::frozen_energy_head_gradients;
    use crate::nn::rng::Pcg32;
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
    /// duplicate of `hessian_d4_family::tests::restricted_calculator_with`).
    ///
    /// `magnitude` scales the randomized FINAL head layer. It has to be large:
    /// the bounded head output is `clamp(1e-4 z, +-1/2)`, so a default O(1)
    /// initialization produces exponent shifts whose Hessian blocks sit below
    /// the finite-difference noise floor and the test proves nothing.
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

    /// Per-direction bounded head-output tangents `d theta/d R_b`.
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

    fn max_abs(m: &Matrix) -> f64 {
        m.as_slice().iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
    }

    fn dot_matrix(a: &Matrix, b: &Matrix) -> f64 {
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(x, y)| x * y)
            .sum()
    }

    /// Fourth-order central difference of `f` at step `h`.
    fn five_point<F: FnMut(f64) -> f64>(mut f: F, h: f64) -> f64 {
        let p2 = f(2.0 * h);
        let p1 = f(h);
        let m1 = f(-h);
        let m2 = f(-2.0 * h);
        (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / (12.0 * h)
    }

    /// The FROZEN-functional reference at an arbitrary `(R, theta, P, W)`.
    ///
    /// `param_grad`'s exponent walk reads its charges, scalar potential, CAMM
    /// multipoles, AES potential map and coordination numbers OFF the supplied
    /// `ElectronicResult`, which is only self-consistent at the reference
    /// point. "P and W frozen AS MATRICES" means every one of those derived
    /// quantities must FOLLOW the geometry and the parameters, so this rebuilds
    /// them from the frozen density 窶・the exact analogue of the D4 family's
    /// `frozen_d4_partials`, extended to the whole functional. The shell SCC
    /// potential and the D4 atomic potential are cleared so the walk's own
    /// length checks route them back through a recomputation at the probed
    /// point.
    fn refreshed_reference(
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        options: &ElectronicOptions,
        base: &ElectronicResult,
        density: &Matrix,
        energy_weighted: &Matrix,
    ) -> ElectronicResult {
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
        let aes_potential = if options.enable_aes_scf {
            ewald_aes_potentials(
                system,
                &model.params,
                &multipoles,
                model.ewald,
                model.pbc_electrostatics.charged_cell,
                model.cutoffs.aes,
            )
            .unwrap()
        } else {
            AesPotentials::zeros(system.atoms.len())
        };
        let cn = crate::coordination::coordination_with_derivatives_and_radii(
            system,
            CoordinationOptions {
                cutoff: model.cutoffs.coordination,
                smooth_width: 0.0,
                steepness: 16.0,
            },
            &crate::coordination::cn_radii_for_system(&model.params, system).unwrap(),
        )
        .unwrap()
        .cn;
        let mut out = base.clone();
        out.basis = basis;
        out.integrals = ints;
        out.density = density.clone();
        out.energy_weighted_density = energy_weighted.clone();
        out.shell_charges = mull.shell_charges;
        out.atomic_charges = mull.atomic_charges;
        out.multipoles = multipoles;
        out.aes_potential = aes_potential;
        out.coordination_numbers = cn;
        // Force the walk to rebuild these from the refreshed charges/geometry.
        out.shell_scc_potential = Vec::new();
        out.d4_atomic_potential = Vec::new();
        out
    }

    fn probed_model(
        calc: &NnCalculator,
        template: &Gfn2PbcModel,
        numbers: &[u8],
        outputs: &HashMap<String, Matrix>,
    ) -> Gfn2PbcModel {
        let mut model = template.clone();
        model.params =
            build_overlaid_parameters(&calc.base, numbers, &calc.schema, outputs, &calc.scales)
                .unwrap();
        model
    }

    fn shifted_outputs(
        base: &HashMap<String, Matrix>,
        tangent: &Matrix,
        eps: f64,
    ) -> HashMap<String, Matrix> {
        let mut out = base.clone();
        let m = out.get_mut(EXP_HEAD).unwrap();
        for (v, t) in m.as_mut_slice().iter_mut().zip(tangent.as_slice()) {
            *v += eps * t;
        }
        out
    }

    /// `dE_frozen/d(shell.exp head output)` at an arbitrary probed point, with
    /// every reference-derived quantity refreshed. This is the walk under test,
    /// evaluated exactly (no finite differences inside: `shell.exp` has a
    /// closed form for molecular references, so `frozen_energy_head_gradients`
    /// returns the analytic map).
    #[allow(clippy::too_many_arguments)]
    fn frozen_exp_gradient(
        calc: &NnCalculator,
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        options: &ElectronicOptions,
        outputs: &HashMap<String, Matrix>,
        base: &ElectronicResult,
        density: &Matrix,
        energy_weighted: &Matrix,
    ) -> Matrix {
        let reference =
            refreshed_reference(system, model, options, base, density, energy_weighted);
        let mut grads = frozen_energy_head_gradients(
            system,
            &calc.base,
            model,
            options,
            &reference,
            &calc.schema,
            outputs,
            &calc.scales,
            1.0e-4,
        )
        .unwrap();
        grads.remove(EXP_HEAD).unwrap()
    }

    /// The locally rebuilt H0 prefactor and `ln zeta_scale` curvature against
    /// the production routines they must agree with. Everything below stands on
    /// this: `shell_polynomial` and [`H0_WEXP`] are local copies of private
    /// constants/helpers.
    #[test]
    fn pair_prefactor_matches_production_h0_prefactor() {
        let system = water();
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params.clone());
        let options = tight_options();
        let electronic = run_electronic_core(&system, &model, options.clone()).unwrap();
        let basis = &electronic.basis;
        let cn = &electronic.coordination_numbers;
        let mut worst = 0.0_f64;
        for mu in 0..basis.len() {
            for nu in 0..basis.len() {
                if mu == nu {
                    continue;
                }
                let pf = pair_prefactor(&model.params, &system, basis, mu, nu, cn).unwrap();
                let (h, db, dk) = h0_prefactor_and_derivatives(
                    &model.params,
                    &system,
                    basis,
                    mu,
                    nu,
                    ImageOffset::origin(),
                    cn,
                )
                .unwrap();
                worst = worst
                    .max((pf.h_pref - h).abs())
                    .max((pf.dh_bra - db).norm())
                    .max((pf.dh_ket - dk).norm());
                // `gp (h_mu + h_nu) == h_pref` pins the CN-chain prefactor.
                let h_mu = basis.aos[mu].hdiag_ha
                    + pf.dh_dcn_bra * cn[basis.aos[mu].atom_index];
                let h_nu = basis.aos[nu].hdiag_ha
                    + pf.dh_dcn_ket * cn[basis.aos[nu].atom_index];
                worst = worst.max((pf.gp * (h_mu + h_nu) - h).abs());
            }
        }
        println!("pair prefactor vs production: max deviation {worst:.3e}");
        assert!(worst < 1.0e-13, "local H0 prefactor drifted by {worst:.3e}");

        // `ln zeta_scale` curvature against a central FD of the production
        // first derivatives.
        let mut curv = 0.0_f64;
        for (za, zb) in [(1.2_f64, 1.2_f64), (2.3, 0.9), (0.55, 3.1)] {
            let h = 1.0e-6;
            let (l_aa, l_ab, l_bb) = zeta_scale_second_log_derivatives(za, zb);
            let fd_aa = (slater_exponent_scale_dln(za + h, zb).0
                - slater_exponent_scale_dln(za - h, zb).0)
                / (2.0 * h);
            let fd_ab = (slater_exponent_scale_dln(za, zb + h).0
                - slater_exponent_scale_dln(za, zb - h).0)
                / (2.0 * h);
            let fd_bb = (slater_exponent_scale_dln(za, zb + h).1
                - slater_exponent_scale_dln(za, zb - h).1)
                / (2.0 * h);
            curv = curv
                .max((l_aa - fd_aa).abs())
                .max((l_ab - fd_ab).abs())
                .max((l_bb - fd_bb).abs());
        }
        println!("ln(zeta_scale) curvature vs FD: max deviation {curv:.3e}");
        assert!(curv < 1.0e-6, "zeta_scale curvature off by {curv:.3e}");
    }

    /// Every block of [`exp_family_blocks`] against its OWN targeted finite
    /// difference of the exact quantity it claims to be, at the supplied SCC
    /// term selection. Returns the five block magnitudes
    /// `[s_ops, b_ops, a_ops, mix, k_frozen]` so the caller can prove the AES
    /// branch actually moves them.
    ///
    /// Each block is isolated against its own probe, so a cancellation between
    /// two wrong blocks cannot hide. The residual gates are stated as RATIOS to
    /// the block magnitude, because the finite-difference oracles here sit at
    /// their double-precision noise floor (the probed quantity is O(1e-3) while
    /// the objects it is built from are O(1)).
    fn acceptance(options: ElectronicOptions, label: &str) -> [f64; 5] {
        let calc = restricted_calculator_with(&[EXP_HEAD], 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        assert!(!eval.used_fallback, "fallback evaluation proves nothing");
        let baseline = run_electronic_core(&system, &template, options.clone()).unwrap();
        let delta = (eval.electronic.total_free - baseline.total_free).abs();
        assert!(
            delta > 1.0e-7,
            "shell.exp shifts too small to test: {delta:.3e}"
        );
        println!("=== shell.exp family acceptance [{label}] ===");
        // The CN and shell-polynomial chains of `h_pref` only appear in `mix`;
        // make sure this reference actually carries them.
        assert!(
            eval.electronic
                .basis
                .aos
                .iter()
                .any(|a| a.kcn_raw.is_some_and(|v| v != 0.0)),
            "no CN-coupled shell in the reference: the mix block's coordination \
             chain would be untested"
        );
        assert!(
            eval.electronic
                .basis
                .shells
                .iter()
                .any(|s| s.poly_raw.is_some_and(|v| v != 0.0)),
            "no shell polynomial in the reference: the mix block's poly chain \
             would be untested"
        );

        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
        let tangents = encoder_tangents(&calc, &eval, nat);
        let tangent_mag = tangents
            .iter()
            .map(|c| max_abs(&c[EXP_HEAD]))
            .fold(0.0_f64, f64::max);
        println!("largest bounded shell.exp tangent = {tangent_mag:.6e}");
        assert!(
            tangent_mag > 1.0e-6,
            "encoder tangents are (near) zero 窶・saturated heads would make every \
             block trivially correct: {tangent_mag:.3e}"
        );

        let model = eval.overlaid_model.clone();
        let density = eval.electronic.density.clone();
        let wmat = eval.electronic.energy_weighted_density.clone();
        let nao = eval.electronic.basis.len();

        let blocks = exp_family_blocks(
            &system,
            &model,
            &eval.electronic,
            &options,
            &tangents,
            &calc.scales,
            &CrossConjugate::default(),
        )
        .unwrap();
        // A single-head schema has no other family to cross against.
        assert_eq!(max_abs(&blocks.k_cross), 0.0);

        // ---- the FD oracle must reproduce the walk at the reference point --
        {
            let refreshed = frozen_exp_gradient(
                &calc,
                &system,
                &model,
                &options,
                &eval.head_outputs,
                &eval.electronic,
                &density,
                &wmat,
            );
            let direct = frozen_energy_head_gradients(
                &system,
                &calc.base,
                &model,
                &options,
                &eval.electronic,
                &calc.schema,
                &eval.head_outputs,
                &calc.scales,
                1.0e-4,
            )
            .unwrap()
            .remove(EXP_HEAD)
            .unwrap();
            let drift = refreshed
                .as_slice()
                .iter()
                .zip(direct.as_slice())
                .fold(0.0_f64, |acc, (a, b)| acc.max((a - b).abs()));
            let mag = max_abs(&direct);
            println!(
                "FD oracle consistency at the reference point: |refreshed - converged| \
                 {drift:.3e} against |dE/dtheta|_max {mag:.6e}"
            );
            assert!(
                drift < 1.0e-9 * mag.max(1.0),
                "the refreshed reference does not reproduce the converged head gradient \
                 ({drift:.3e}); the finite-difference oracle would be measuring the \
                 wrong function"
            );
        }

        // ---- s_ops: dS/d(head output) --------------------------------------
        let mut s_res = 0.0_f64;
        let mut s_mag = 0.0_f64;
        let mut s_at = 0usize;
        for b in 0..ndim {
            let overlap_at = |eps: f64| -> Matrix {
                let outputs = shifted_outputs(&eval.head_outputs, &tangents[b][EXP_HEAD], eps);
                let probed = probed_model(&calc, &model, &numbers, &outputs);
                let basis =
                    BasisSet::build(&system, &probed.params, BasisOptions::default()).unwrap();
                let cutoff = if options.integral_cutoff > 0.0 {
                    options.integral_cutoff
                } else {
                    probed.cutoffs.integral
                };
                let pairs = precompute_ao_image_integral_pairs(
                    &system,
                    &probed.params,
                    &basis,
                    IntegralOptions {
                        cutoff,
                        screening_threshold: 0.0,
                    },
                )
                .unwrap();
                integral_matrices_from_image_pairs(basis.len(), &pairs).overlap
            };
            // 5e-4 balances the fourth-order truncation against the roundoff
            // floor of differencing an O(1) overlap: the residual below IS that
            // floor (~1e-13), not a defect of `s_ops`.
            let h = 5.0e-4;
            let (p2, p1, m1, m2) = (
                overlap_at(2.0 * h),
                overlap_at(h),
                overlap_at(-h),
                overlap_at(-2.0 * h),
            );
            for mu in 0..nao {
                for nu in 0..nao {
                    let fd = (-p2[(mu, nu)] + 8.0 * p1[(mu, nu)] - 8.0 * m1[(mu, nu)]
                        + m2[(mu, nu)])
                        / (12.0 * h);
                    let d = (blocks.s_ops[b][(mu, nu)] - fd).abs();
                    if d > s_res {
                        s_res = d;
                        s_at = b;
                    }
                }
            }
            s_mag = s_mag.max(max_abs(&blocks.s_ops[b]));
        }
        println!(
            "exp s_ops block: |dS/dtheta|_max {s_mag:.6e}, max residual vs 5-point FD \
             {s_res:.3e} at direction {s_at} (relative {:.3e})",
            s_res / s_mag.max(f64::MIN_POSITIVE)
        );

        // ---- b_ops = -s_ops exactly ---------------------------------------
        let mut b_res = 0.0_f64;
        for b in 0..ndim {
            for (x, y) in blocks.b_ops[b]
                .as_slice()
                .iter()
                .zip(blocks.s_ops[b].as_slice())
            {
                b_res = b_res.max((x + y).abs());
            }
        }
        assert_eq!(b_res, 0.0, "b_ops must be exactly -s_ops");

        // ---- b_ops against a directional FD in W ---------------------------
        let mut dw = Matrix::zeros(nao, nao);
        for mu in 0..nao {
            for nu in 0..=mu {
                let v = (1.3 + 1.7 * mu as f64 - 0.9 * nu as f64).sin()
                    + (0.4 + 2.1 * (mu * nu) as f64).cos();
                dw[(mu, nu)] = v;
                dw[(nu, mu)] = v;
            }
        }
        let mut bw_res = 0.0_f64;
        let mut bw_mag = 0.0_f64;
        let mut bw_at = 0usize;
        for b in 0..ndim {
            let analytic = dot_matrix(&blocks.b_ops[b], &dw);
            let reference = five_point(
                |lambda| {
                    let mut probed = wmat.clone();
                    for (t, s) in probed.as_mut_slice().iter_mut().zip(dw.as_slice()) {
                        *t += lambda * s;
                    }
                    dot_matrix(
                        &frozen_exp_gradient(
                            &calc,
                            &system,
                            &model,
                            &options,
                            &eval.head_outputs,
                            &eval.electronic,
                            &density,
                            &probed,
                        ),
                        &tangents[b][EXP_HEAD],
                    )
                },
                1.0e-3,
            );
            let d = (analytic - reference).abs();
            if d > bw_res {
                bw_res = d;
                bw_at = b;
            }
            bw_mag = bw_mag.max(analytic.abs());
        }
        let b_block_mag = blocks.b_ops.iter().fold(0.0_f64, |a, m| a.max(max_abs(m)));
        println!(
            "exp b_ops block: |B|_max {b_block_mag:.6e}, |Tr(dW.B)|_max {bw_mag:.6e}, \
             max residual {bw_res:.3e} at direction {bw_at} (relative {:.3e})",
            bw_res / bw_mag.max(f64::MIN_POSITIVE)
        );

        // ---- a_ops against a directional FD in P ---------------------------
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
        let mut a_at = 0usize;
        for b in 0..ndim {
            let analytic = dot_matrix(&blocks.a_ops[b], &dp);
            let reference = five_point(
                |lambda| {
                    let mut probed = density.clone();
                    for (t, s) in probed.as_mut_slice().iter_mut().zip(dp.as_slice()) {
                        *t += lambda * s;
                    }
                    dot_matrix(
                        &frozen_exp_gradient(
                            &calc,
                            &system,
                            &model,
                            &options,
                            &eval.head_outputs,
                            &eval.electronic,
                            &probed,
                            &wmat,
                        ),
                        &tangents[b][EXP_HEAD],
                    )
                },
                1.0e-3,
            );
            let d = (analytic - reference).abs();
            if d > a_res {
                a_res = d;
                a_at = b;
            }
            a_mag = a_mag.max(analytic.abs());
        }
        let a_block_mag = blocks.a_ops.iter().fold(0.0_f64, |a, m| a.max(max_abs(m)));
        println!(
            "exp a_ops block: |A|_max {a_block_mag:.6e}, |Tr(dP.A)|_max {a_mag:.6e}, \
             max residual {a_res:.3e} at direction {a_at} (relative {:.3e})",
            a_res / a_mag.max(f64::MIN_POSITIVE)
        );

        // ---- mix: d/dR_a [ dE_frozen/dth . J_b ] ---------------------------
        let mut mix_ref = Matrix::zeros(ndim, ndim);
        for a in 0..ndim {
            let column = |shift: f64| -> Matrix {
                let mut moved = system.clone();
                let p = &mut moved.atoms[a / 3].position;
                match a % 3 {
                    0 => p.x += shift,
                    1 => p.y += shift,
                    _ => p.z += shift,
                }
                frozen_exp_gradient(
                    &calc,
                    &moved,
                    &model,
                    &options,
                    &eval.head_outputs,
                    &eval.electronic,
                    &density,
                    &wmat,
                )
            };
            let h = 1.0e-3;
            let (p2, p1, m1, m2) = (column(2.0 * h), column(h), column(-h), column(-2.0 * h));
            for b in 0..ndim {
                let t = &tangents[b][EXP_HEAD];
                mix_ref[(a, b)] = (-dot_matrix(&p2, t) + 8.0 * dot_matrix(&p1, t)
                    - 8.0 * dot_matrix(&m1, t)
                    + dot_matrix(&m2, t))
                    / (12.0 * h);
            }
        }
        let mut mix_res = 0.0_f64;
        let mut mix_at = (0, 0);
        for a in 0..ndim {
            for b in 0..ndim {
                let d = (blocks.mix[(a, b)] - mix_ref[(a, b)]).abs();
                if d > mix_res {
                    mix_res = d;
                    mix_at = (a, b);
                }
            }
        }
        let mix_mag = max_abs(&blocks.mix);
        println!(
            "exp mix block: |mix|_max {mix_mag:.6e}, max residual vs 5-point FD \
             {mix_res:.3e} at {mix_at:?} (relative {:.3e})",
            mix_res / mix_mag.max(f64::MIN_POSITIVE)
        );

        // Diagnostic (NOT a gate): the same finite difference taken against a
        // STALE reference 窶・the converged charges, potentials, CAMM map and
        // coordination numbers pinned at R0 instead of following the geometry
        // at frozen P. That is what differentiating
        // `frozen_energy_head_gradients` naively would measure, and the gap is
        // the size of the metric/kernel/CN chains this block carries.
        {
            let mut stale_gap = 0.0_f64;
            for a in 0..ndim {
                let column = |shift: f64| -> Matrix {
                    let mut moved = system.clone();
                    let p = &mut moved.atoms[a / 3].position;
                    match a % 3 {
                        0 => p.x += shift,
                        1 => p.y += shift,
                        _ => p.z += shift,
                    }
                    frozen_energy_head_gradients(
                        &moved,
                        &calc.base,
                        &model,
                        &options,
                        &eval.electronic,
                        &calc.schema,
                        &eval.head_outputs,
                        &calc.scales,
                        1.0e-4,
                    )
                    .unwrap()
                    .remove(EXP_HEAD)
                    .unwrap()
                };
                let h = 1.0e-3;
                let (p2, p1, m1, m2) =
                    (column(2.0 * h), column(h), column(-h), column(-2.0 * h));
                for b in 0..ndim {
                    let t = &tangents[b][EXP_HEAD];
                    let stale = (-dot_matrix(&p2, t) + 8.0 * dot_matrix(&p1, t)
                        - 8.0 * dot_matrix(&m1, t)
                        + dot_matrix(&m2, t))
                        / (12.0 * h);
                    stale_gap = stale_gap.max((blocks.mix[(a, b)] - stale).abs());
                }
            }
            println!(
                "exp mix block: a STALE-reference finite difference would miss the \
                 block by {stale_gap:.3e} ({:.1}% of |mix|_max) 窶・the metric charge, \
                 SCC/AES kernel and CN chains",
                100.0 * stale_gap / mix_mag.max(f64::MIN_POSITIVE)
            );
        }

        // ---- k_frozen: J_a^T (d2E/dth dth') J_b ----------------------------
        let mut k_ref = Matrix::zeros(ndim, ndim);
        for b in 0..ndim {
            let along = |eps: f64| -> Matrix {
                let outputs = shifted_outputs(&eval.head_outputs, &tangents[b][EXP_HEAD], eps);
                let probed = probed_model(&calc, &model, &numbers, &outputs);
                frozen_exp_gradient(
                    &calc,
                    &system,
                    &probed,
                    &options,
                    &outputs,
                    &eval.electronic,
                    &density,
                    &wmat,
                )
            };
            let h = 1.0e-3;
            let (p2, p1, m1, m2) = (along(2.0 * h), along(h), along(-h), along(-2.0 * h));
            for a in 0..ndim {
                let t = &tangents[a][EXP_HEAD];
                k_ref[(a, b)] = (-dot_matrix(&p2, t) + 8.0 * dot_matrix(&p1, t)
                    - 8.0 * dot_matrix(&m1, t)
                    + dot_matrix(&m2, t))
                    / (12.0 * h);
            }
        }
        let mut k_res = 0.0_f64;
        let mut k_at = (0, 0);
        for a in 0..ndim {
            for b in 0..ndim {
                let d = (blocks.k_frozen[(a, b)] - k_ref[(a, b)]).abs();
                if d > k_res {
                    k_res = d;
                    k_at = (a, b);
                }
            }
        }
        let k_mag = max_abs(&blocks.k_frozen);
        let mut k_asym = 0.0_f64;
        for a in 0..ndim {
            for b in 0..ndim {
                k_asym = k_asym.max((blocks.k_frozen[(a, b)] - blocks.k_frozen[(b, a)]).abs());
            }
        }
        println!(
            "exp k_frozen block: |k|_max {k_mag:.6e}, max residual vs 5-point FD \
             {k_res:.3e} at {k_at:?} (relative {:.3e}), asymmetry {k_asym:.3e}",
            k_res / k_mag.max(f64::MIN_POSITIVE)
        );

        // ---- sensitivity guards -------------------------------------------
        // A block at its own finite-difference noise floor proves nothing, so
        // every magnitude must dominate the residual it was verified to by at
        // least five orders. The absolute floors keep a silently-zero block
        // from satisfying the ratio trivially.
        let guard = |name: &str, mag: f64, res: f64, floor: f64| {
            assert!(
                mag > floor,
                "shell.exp {name} block is too small for this test to be \
                 meaningful: {mag:.3e} (floor {floor:.3e})"
            );
            assert!(
                mag > 1.0e5 * res,
                "shell.exp {name} block ({mag:.3e}) does not dominate its own \
                 finite-difference residual ({res:.3e})"
            );
        };
        guard("s_ops", s_mag, s_res, 1.0e-6);
        guard("b_ops", bw_mag, bw_res, 1.0e-5);
        guard("a_ops", a_mag, a_res, 1.0e-5);
        guard("mix", mix_mag, mix_res, 1.0e-6);
        guard("k_frozen", k_mag, k_res, 1.0e-8);
        assert!(
            b_block_mag > 1.0e-6 && a_block_mag > 1.0e-6,
            "the operator matrices themselves are near zero: a_ops \
             {a_block_mag:.3e}, b_ops {b_block_mag:.3e}"
        );
        assert!(
            k_asym < 1.0e-8 * k_mag,
            "k_frozen is not symmetric ({k_asym:.3e} of {k_mag:.3e})"
        );
        // `s_ops` differentiates an O(1) overlap, so its residual is judged
        // against THAT scale (the task's ~1e-9 target); the ratio guard above
        // already covers the derivative's own scale.
        assert!(
            s_res < 1.0e-9,
            "s_ops off its finite difference by {s_res:.3e} (absolute, against an \
             O(1) overlap)"
        );
        assert!(
            bw_res < 1.0e-8 * bw_mag,
            "b_ops off its finite difference by {bw_res:.3e} ({:.2e} of {bw_mag:.3e}) \
             at direction {bw_at}",
            bw_res / bw_mag
        );
        assert!(
            a_res < 1.0e-8 * a_mag,
            "a_ops off its finite difference by {a_res:.3e} ({:.2e} of {a_mag:.3e}) \
             at direction {a_at}",
            a_res / a_mag
        );
        assert!(
            mix_res < 1.0e-8 * mix_mag,
            "mix off its finite difference by {mix_res:.3e} ({:.2e} of {mix_mag:.3e}) \
             at {mix_at:?}",
            mix_res / mix_mag
        );
        assert!(
            k_res < 1.0e-8 * k_mag,
            "k_frozen off its finite difference by {k_res:.3e} ({:.2e} of {k_mag:.3e}) \
             at {k_at:?}",
            k_res / k_mag
        );
        [s_mag, b_block_mag, a_block_mag, mix_mag, k_mag]
    }

    /// The full acceptance walk, run once with the AES CAMM chain and D4 live
    /// (the production term selection) and once with AES off, which exercises
    /// the family's other branch and proves the AES chain actually moves the
    /// blocks rather than being an untested no-op.
    #[test]
    fn exp_family_blocks_match_targeted_finite_differences() {
        let options = tight_options();
        assert!(
            options.enable_aes_scf && options.enable_d4,
            "the primary run must exercise the AES and D4 chains"
        );
        let with_aes = acceptance(options, "AES + D4");
        let mut plain = tight_options();
        plain.enable_aes_scf = false;
        let without_aes = acceptance(plain, "D4 only, no AES");
        let names = ["s_ops", "b_ops", "a_ops", "mix", "k_frozen"];
        // `s_ops`/`b_ops` are pure overlap derivatives and barely move; the
        // three ENERGY blocks all carry the CAMM chain explicitly.
        for slot in 2..5 {
            let (a, b) = (with_aes[slot], without_aes[slot]);
            let rel = (a - b).abs() / a.max(b).max(f64::MIN_POSITIVE);
            println!(
                "{}: |block| {a:.6e} with AES vs {b:.6e} without (relative shift \
                 {rel:.3e})",
                names[slot]
            );
            assert!(
                rel > 1.0e-3,
                "{} is insensitive to the AES CAMM chain ({a:.3e} vs {b:.3e}); the \
                 AES terms would be untested",
                names[slot]
            );
        }
    }

    /// Without the head in the schema every block is exactly zero and the walk
    /// is not entered at all (so a periodic system does not even error).
    #[test]
    fn exp_family_blocks_are_zero_without_the_head() {
        let calc = restricted_calculator_with(&["global.s8"], 300.0);
        let template = Gfn2PbcModel::new(calc.base.clone());
        let system = water();
        let options = tight_options();
        let eval = calc.evaluate(&system, &template, &options).unwrap();
        let tangents = encoder_tangents(&calc, &eval, system.atoms.len());
        let blocks = exp_family_blocks(
            &system,
            &eval.overlaid_model,
            &eval.electronic,
            &options,
            &tangents,
            &calc.scales,
            &CrossConjugate::default(),
        )
        .unwrap();
        assert_eq!(max_abs(&blocks.mix), 0.0);
        assert_eq!(max_abs(&blocks.k_frozen), 0.0);
        assert_eq!(max_abs(&blocks.k_cross), 0.0);
        assert!(blocks.a_ops.iter().all(|m| max_abs(m) == 0.0));
        assert!(blocks.b_ops.iter().all(|m| max_abs(m) == 0.0));
        assert!(blocks.s_ops.iter().all(|m| max_abs(m) == 0.0));
    }
}
