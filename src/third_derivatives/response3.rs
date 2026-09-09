// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** analytic Cartesian THIRD derivatives (`E^xyz`) of the
//! ELECTRONIC GFN2 energy terms.
//!
//! Scope of this batch
//! -------------------
//! Assembled here is the **fixed-density** electronic block: the exact third
//! derivative of the frozen-`(P, W, q)` electronic energy
//!
//! ```text
//! E_fix(R) = Tr(P H0(R))  -  Tr(W S(R))  -  sum_munu P_munu Vbar_munu S_munu(R)
//!          + 1/2 sum_ll' q_l gamma_ll'(R) q_l'
//! ```
//!
//! which is the third-derivative partner of exactly two validated analytic
//! Hessian blocks:
//!
//! | third-derivative term                  | second-derivative source                                |
//! |----------------------------------------|---------------------------------------------------------|
//! | AO pair `d^3 [P (H0 - Vbar S) - W S]`  | `hessian_pulay::accumulate_task`                          |
//! | H0 coordination-number chain           | `hessian_pulay::cn_h0_hessian_with_density`               |
//! | frozen-charge shell IES `gamma^xyz`    | `hessian::scc_shell::shell_resolved_ies_hessian_direct`   |
//!
//! The `2n+1` **response** cross terms ARE implemented
//! ([`ElectronicThirdDerivativeOptions::include_response`], SCC-only batch:
//! IES gamma + third/fourth-order onsite + the H0 CN chains) and validated
//! against the five-point FD of the full relaxed analytic Hessian at the FD
//! floor (H2 3.3e-11, water 1.8e-11 Eh/bohr^3) — see the section "2n+1 CPHF
//! response cross terms" below and [`super::cphf3`] for the derivation and
//! its convention pins. The D4 CHARGE-RESPONSE kernels are implemented on top
//! of it (`include_d4`), COMPLETE: the two-body pair term and the three-body
//! (ATM) term, the latter derived in the section "D4 three-body (ATM) charge
//! response" below. The AES
//! block is COMPLETE, in two parts both selected by
//! [`ElectronicThirdDerivativeOptions::include_aes`]: the FROZEN-MULTIPOLE
//! geometric block ([`super::aes3`], accepted against the FD of
//! `aes_frozen_multipole_hessian`) and, when `include_response` is also set,
//! the AES moment-RESPONSE cross terms ([`super::aes_response3`]: the CAMM
//! Pulay folds of the second and third moment-integral derivatives, the AES
//! kernel contracted with one and two multipole responses, the second density
//! variation against the AES response Fock, and the onsite-polarization
//! channel). With both flags the tensor is the derivative of the relaxed
//! analytic Hessian WITH AES at the FD floor (water 8.7e-10, water dimer
//! 3.3e-9 Eh/bohr^3, against a dimer SCC-only floor of 9.6e-10).
//!
//! Conventions (these are what kill this work, so they are spelled out)
//! -------------------------------------------------------------------
//! * **Molecular only, by design.** A lattice is rejected. Periodic third
//!   derivatives are permanently out of scope.
//! * **Pair functions depend only on `d = R_ket - R_bra`.** Every two-centre
//!   object here (overlap, shell polynomial, `gamma`, the CN counting function)
//!   is a function of that displacement alone, so a derivative index on the ket
//!   atom carries `+1` and one on the bra atom `-1`; the third derivative -
//!   being **odd** - flips sign if the displacement is taken backwards. The
//!   `integrals` module returns *bra* derivatives, i.e. `d/dR_bra = -d/dd`, so
//!   `dS/dd = -d_bra`, `d2S/dd2 = +h_bra_bra`, `d3S/dd3 = -ddd_bra`
//!   (`integrals_third_derivatives` documents the same alternation).
//! * **Same-atom AO pairs contribute nothing to the geometric derivative.**
//!   With `a == b` the bra and ket signs sum to zero, so
//!   `(s_bra + s_ket)^n = 0` for every `n >= 1`. They still carry the CN chain
//!   (`b` itself is non-zero), exactly as `cn_h0_hessian_with_density` treats
//!   them.
//! * **H0 prefactor split.** `H0_munu = b_munu(R) (h_mu(CN) + h_nu(CN))` with
//!   `b = 0.5 k zeta poly(R) S(R)` and `h` LINEAR in the coordination number
//!   (`dh/dCN = -0.1 kcn EV_TO_HARTREE`). The AO diagonal is
//!   `H0_mumu = h_mu(CN)` - no `b`, and only the *own* slope. The CN VALUE in
//!   `h` is `electronic.coordination_numbers`, the one the SCF built the
//!   density with; the CN DERIVATIVES are the width-0 `dexp` chain, matching
//!   `hessian_pulay::cn_h0_hessian_with_density` term for term.
//! * **Frozen scalar potential.** `Vbar_munu = 0.5 (V_mu + V_nu)` is the
//!   converged SCC + third-order AO scalar potential; it is a *constant* here,
//!   which is what makes this block the fixed-density one.
//! * **ONE eV -> Hartree constant for the CN self-energy shift.** Every path -
//!   the SCF (`electronic::scc_common::ao_hdiag_with_cn`), the Hessian
//!   (`hessian_pulay::ao_hdiag_with_cn`) and this module - converts the shift
//!   with `basis::EV_TO_HARTREE` (`= 1 / 27.211_385_05`, the legacy xtb/tblite
//!   constant the GFN2 parameters were fit against). The SCF briefly used
//!   CODATA `27.211_386_245_988` here, a 4.4e-8 RELATIVE offset in the CN slope
//!   that made this tensor and the Hessian differentiate a slightly different
//!   H0 than the SCF built; `reconstructed_h0_matches_the_scf_h0` pins the
//!   unified convention.

use crate::basis::{BasisSet, EV_TO_HARTREE};
use crate::coordination::CoordinationOptions;
use crate::electronic::{h0_scaling, ElectronicResult};
use crate::error::{Gfn2Error, Result};
use crate::integrals_third_derivatives::{cart3_index, contracted_pair_with_third_derivatives};
use crate::math::Vec3;
use crate::model::{klopman_ohno_gamma, Gfn2PbcModel};
use crate::native_gradient::native_ao_scalar_potentials;
use crate::pairlist::{for_each_directed_short_range_pair, for_each_unique_short_range_pair};
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;

use super::classical::Sink;
use super::h0_pref3::{radial_to_cartesian_third, CoordinationPairThirdDerivative};
use super::jet3::Local3;

const DIST_EPS: f64 = 1.0e-12;
/// Drop threshold shared with the analytic Hessian's chain assembly.
const TINY: f64 = 1.0e-30;
/// Density/overlap screening threshold copied from `hessian_pulay` so this
/// assembly visits exactly the pairs the analytic Hessian visits.
const DENSITY_EPS: f64 = 1.0e-18;
/// Ceiling on the `nat * (3 nat)^2` CN chain buffer (matches the classical
/// third-derivative assembly).
const MAX_CHAIN_BUFFER: usize = 200_000_000;
/// `H0` Slater-exponent scaling exponent; mirrors `hessian_pulay::H0_WEXP`.
const H0_WEXP: f64 = 0.5;
/// Largest integer-occupation deviation accepted by the electronic assembly.
const OCCUPATION_TOLERANCE: f64 = 1.0e-10;
/// Coordination-number steepness of the `dexp` H0 chain. The counting function
/// is pinned to the mctc values, so this only satisfies the option validator;
/// it is the same value `hessian_pulay` passes to `coordination_jets`.
const CN_STEEPNESS: f64 = 16.0;

/// **EXPERIMENTAL** term selection of the electronic third-derivative block.
///
/// Each flag selects a self-contained, separately validated object; the
/// combinations that would produce a silently incomplete tensor are rejected
/// with an explicit error instead (see `validate`).
#[derive(Clone, Copy, Debug)]
pub struct ElectronicThirdDerivativeOptions {
    /// `d^3 [Tr(P H0) - Tr(W S) - Tr(P Vbar S)]` at frozen `P`, `W`, `Vbar`,
    /// including the full H0 coordination-number chain.
    pub include_fixed_density: bool,
    /// `1/2 q^T d^3 gamma / dR^3 q` at frozen shell charges.
    pub include_scc_gamma: bool,
    /// `2n+1` CPHF response cross terms (**EXPERIMENTAL**, SCC-only batch:
    /// IES gamma + third/fourth-order onsite + H0 CN chains; requires the
    /// fixed-density and frozen-gamma blocks it completes). See the module
    /// section "2n+1 CPHF response cross terms" and
    /// [`crate::third_derivatives::cphf3`] for the derivation.
    pub include_response: bool,
    /// D4 charge-response cross terms (**EXPERIMENTAL**; requires
    /// [`Self::include_response`]). COMPLETE: two-body pair AND three-body
    /// (ATM) — `V^{yz}`, `K^x` and `K'` for both; see the module section
    /// "D4 three-body (ATM) charge response".
    ///
    /// CONTRACT: the reference SCF must have run with `enable_d4 = true`.
    /// `enable_d4_atm` may be either way — the three-body classes are ALWAYS
    /// assembled, because the production objects the analytic Hessian builds
    /// its D4 response from (`add_d4_charge_response_kernel`,
    /// `d4_atomic_potential_derivatives`) always carry the three-body term,
    /// and this tensor is that Hessian's derivative. What does have to match
    /// is the CLASSICAL block: whether the FROZEN-charge three-body term is
    /// in the tensor is the caller's
    /// [`super::ClassicalThirdDerivativeOptions::d4`] choice, and the analytic
    /// Hessian always includes it (`default_d4_options_from_system` has
    /// `atm_enabled = true`).
    ///
    /// Validated on water and the water dimer against the five-point FD of
    /// the relaxed analytic Hessian with D4: 1.8e-11 / 9.8e-9 Eh/bohr^3 with
    /// the three-body term on. The three-body classes additionally hold with
    /// `s9` scaled by 1e4, where any error in them is amplified by four
    /// decades while the rest of the FD floor is not (see `tests`).
    pub include_d4: bool,
    /// Anisotropic electrostatics. Molecular only, and staged exactly like
    /// the SCC sector:
    ///
    /// * WITHOUT [`Self::include_response`] this is the FROZEN-MULTIPOLE
    ///   block alone ([`super::aes3`]) — the exact third derivative of the
    ///   energy [`crate::hessian::aes_frozen_multipole_hessian`] is the second
    ///   derivative of (damped multipole kernels + damping-radius CN chain,
    ///   CAMM multipoles frozen). That is the AES analogue of
    ///   [`Self::include_fixed_density`], NOT the relaxed AES tensor.
    /// * WITH [`Self::include_response`] the AES moment-RESPONSE cross terms
    ///   ([`super::aes_response3`]) are added on top, and the total is the
    ///   exact derivative of the relaxed analytic Hessian with
    ///   `include_aes_frozen = true`.
    ///
    /// CONTRACT: the reference SCF must have run with `enable_aes_scf = true`
    /// (the converged CAMM multipoles and AES potential map are inputs). The
    /// converse is guarded too — a relaxed tensor on an AES-enabled reference
    /// without this flag is rejected rather than silently truncated.
    pub include_aes: bool,
}

impl Default for ElectronicThirdDerivativeOptions {
    fn default() -> Self {
        Self {
            include_fixed_density: true,
            include_scc_gamma: true,
            include_response: false,
            include_d4: false,
            include_aes: false,
        }
    }
}

/// Energy decomposition returned alongside the accumulated tensor, so a caller
/// can cross-check that the same terms the Hessian reports were assembled.
#[derive(Clone, Copy, Debug, Default)]
pub struct ElectronicThirdDerivativeEnergies {
    /// `Tr(P H0) - Tr(W S) - Tr(P Vbar S)` over the enumerated AO pairs.
    pub fixed_density: f64,
    /// Shell-resolved IES energy (onsite + pair) at frozen charges.
    pub scc_gamma: f64,
    /// Damped AES multipole pair energy at frozen CAMM multipoles.
    pub aes_frozen: f64,
}

impl ElectronicThirdDerivativeEnergies {
    pub fn total(&self) -> f64 {
        self.fixed_density + self.scc_gamma + self.aes_frozen
    }
}

/// **EXPERIMENTAL** electronic `E^xyz`, accumulated into the shared [`Sink`] so
/// the `dense`, `block` and `vec` output forms behave identically.
pub(crate) fn electronic_third_derivatives(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    options: ElectronicThirdDerivativeOptions,
    sink: &mut Sink,
) -> Result<ElectronicThirdDerivativeEnergies> {
    let _profile = crate::profile::scope("third_derivatives.electronic.total");
    validate(system, electronic, options)?;
    let mut energies = ElectronicThirdDerivativeEnergies::default();
    if options.include_fixed_density {
        let _profile = crate::profile::scope("third_derivatives.electronic.fixed_density");
        energies.fixed_density =
            add_fixed_density_third(system, model, electronic, options.include_d4, sink)?;
    }
    if options.include_scc_gamma {
        let _profile = crate::profile::scope("third_derivatives.electronic.scc_gamma");
        energies.scc_gamma = add_shell_ies_third(system, model, electronic, sink)?;
    }
    if options.include_response {
        add_response_third(
            system,
            model,
            electronic,
            options.include_d4,
            options.include_aes,
            sink,
        )?;
    }
    if options.include_aes {
        let _profile = crate::profile::scope("third_derivatives.electronic.aes_frozen");
        energies.aes_frozen = super::aes3::add_frozen_aes_third(system, model, electronic, sink)?;
    }
    Ok(energies)
}

// ---------------------------------------------------------------------------
// Guards
// ---------------------------------------------------------------------------

fn validate(
    system: &PeriodicSystem,
    electronic: &ElectronicResult,
    options: ElectronicThirdDerivativeOptions,
) -> Result<()> {
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "analytic third derivatives are molecular only by design (periodic third \
             derivatives are out of scope); a system with a lattice was supplied"
                .to_string(),
        ));
    }
    if options.include_response && !(options.include_fixed_density && options.include_scc_gamma) {
        return Err(Gfn2Error::InvalidInput(
            "the 2n+1 CPHF response cross terms complete the fixed-density and frozen-gamma \
             blocks; enabling include_response without both makes a tensor that is the third \
             derivative of nothing"
                .to_string(),
        ));
    }
    if options.include_d4 && !options.include_response {
        return Err(Gfn2Error::InvalidInput(
            "the electronic include_d4 flag selects the D4 CHARGE-RESPONSE cross terms, which \
             only exist as part of the 2n+1 response assembly (enable include_response); the \
             frozen-charge D4 geometry block lives in third_derivatives::classical"
                .to_string(),
        ));
    }
    if options.include_aes && electronic.multipoles.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "the frozen-multipole AES third derivatives need the converged CAMM multipoles; \
             the reference SCF must run with AES enabled"
                .to_string(),
        ));
    }
    // A relaxed tensor built on an AES-enabled reference WITHOUT include_aes
    // is silently incomplete in two ways at once (the frozen-multipole block
    // and every moment-response cross term), which is exactly the failure mode
    // this module refuses to produce quietly.
    if options.include_response && !options.include_aes && electronic.aes_pair_energy != 0.0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "the reference SCF ran with AES enabled (aes_pair_energy = {:.6e}), so the 2n+1 \
             response cross terms are incomplete without include_aes; enable include_aes or \
             supply an AES-free reference",
            electronic.aes_pair_energy
        )));
    }
    let n = electronic.basis.len();
    if electronic.occupations.len() != n || electronic.orbital_energies.len() != n {
        return Err(Gfn2Error::InvalidInput(
            "electronic third derivatives require a Gamma-point closed-shell reference".to_string(),
        ));
    }
    if electronic.density.rows() != n
        || electronic.density.cols() != n
        || electronic.energy_weighted_density.rows() != n
        || electronic.energy_weighted_density.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "electronic third-derivative density matrix shape mismatch".to_string(),
        ));
    }
    if electronic.unpaired_electrons != 0 || electronic.spin_polarization_energy != 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "electronic third derivatives are closed-shell only; open-shell / spin-polarized \
             references are out of scope"
                .to_string(),
        ));
    }
    let worst = electronic
        .occupations
        .iter()
        .fold(0.0_f64, |acc, &f| acc.max((f - f.round()).abs()));
    if worst > OCCUPATION_TOLERANCE {
        return Err(Gfn2Error::InvalidInput(format!(
            "electronic third derivatives require integer occupations; the largest deviation is \
             {worst:.3e} (tolerance {OCCUPATION_TOLERANCE:.1e})"
        )));
    }
    if electronic.coordination_numbers.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(
            "electronic third-derivative coordination-number dimension mismatch".to_string(),
        ));
    }
    if electronic.shell_charges.len() != electronic.basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "electronic third-derivative shell-charge dimension mismatch".to_string(),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Coordination-number chain data
// ---------------------------------------------------------------------------

/// Dense CN gradients / Hessians plus the sparse per-pair third-derivative
/// blocks, built from the same `dexp` counting function and the same pair
/// enumeration `hessian_pulay::cn_h0_hessian_with_density` uses.
pub(super) struct CnData {
    /// CN values (needed by the AES damping-radius chain; the H0 chain reads
    /// its reference CN from the converged electronic state instead).
    pub(super) values: Vec<f64>,
    /// `grad[atom][coord]`
    pub(super) grad: Vec<Vec<f64>>,
    /// `hess[atom][row * ndim + col]`
    pub(super) hess: Vec<Vec<f64>>,
    pairs: Vec<CoordinationPairThirdDerivative>,
}

fn cn_data(system: &PeriodicSystem, model: &Gfn2PbcModel) -> Result<CnData> {
    cn_data_with_cutoff(&model.params, system, model.cutoffs.coordination)
}

/// The CN chain of the FROZEN-AES damping radii: same `dexp` counting function
/// and steepness 16, but with `aes_frozen_multipole_hessian`'s cutoff
/// selection — cutoff-free for the molecular no-cutoff configuration,
/// `max(cutoff_aes, 30)` otherwise — so the chain differentiates exactly the
/// CN the frozen AES Hessian evaluates.
pub(super) fn cn_data_for_aes(system: &PeriodicSystem, model: &Gfn2PbcModel) -> Result<CnData> {
    let effective_cutoff = model.cutoffs.aes;
    let no_cutoff_molecule =
        system.lattice.is_none() && (effective_cutoff <= 0.0 || !effective_cutoff.is_finite());
    let cn_cutoff = if no_cutoff_molecule {
        0.0
    } else {
        effective_cutoff.max(30.0)
    };
    cn_data_with_cutoff(&model.params, system, cn_cutoff)
}

/// Fold `sum_atom w[atom] * d^3 CN_atom / dR^3` into the sink through the
/// sparse per-pair third-derivative blocks (the same walk as
/// [`CnChain::finish`]).
pub(super) fn fold_cn_third_weights(cn: &CnData, w: &[f64], sink: &mut Sink) {
    for pair in &cn.pairs {
        if pair.self_image || pair.r <= DIST_EPS {
            continue;
        }
        let weight = w[pair.i] + w[pair.j];
        if weight.abs() <= TINY {
            continue;
        }
        add_pair_third_cart(sink, &pair_slots(pair.i, pair.j), &pair.third_cart, weight);
    }
}

fn cn_data_with_cutoff(
    params: &Gfn2Parameters,
    system: &PeriodicSystem,
    cutoff: f64,
) -> Result<CnData> {
    // Overlay-aware CN radii (NN `atom.rcov`), matching the energy-path CN.
    let radii = crate::coordination::cn_radii_for_system(params, system)?;
    let third = crate::third_derivatives::h0_pref3::cn_third_derivatives_with_radii(
        system,
        CoordinationOptions {
            cutoff,
            smooth_width: 0.0,
            steepness: CN_STEEPNESS,
        },
        &radii,
    )?;
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let mut grad = vec![vec![0.0_f64; ndim]; nat];
    let mut hess = vec![vec![0.0_f64; ndim * ndim]; nat];
    for pair in &third.pairs {
        if pair.self_image || pair.r <= DIST_EPS {
            continue;
        }
        let slots = pair_slots(pair.i, pair.j);
        let u = (pair.r_ij / pair.r).to_array();
        for &atom in &[pair.i, pair.j] {
            for p in 0..6 {
                grad[atom][slots[p]] += slot_sign(p) * pair.dcn_dr * u[p % 3];
                for q in 0..6 {
                    hess[atom][slots[p] * ndim + slots[q]] +=
                        slot_sign(p) * slot_sign(q) * pair.second_cart[p % 3][q % 3];
                }
            }
        }
    }
    Ok(CnData {
        values: third.cn,
        grad,
        hess,
        pairs: third.pairs,
    })
}

/// Chain-rule accumulators of the H0 coordination-number coupling, mirroring
/// the `w_cn` / `hw` / `g2` split of [`super::classical`].
struct CnChain {
    ndim: usize,
    /// Multiplies `d^3 CN_atom / dR^3`.
    w_cn: Vec<f64>,
    /// `[atom * ndim + coord]`, multiplies the dense CN Hessian of `atom`.
    hw: Vec<f64>,
    /// `[atom * ndim * ndim + a * ndim + b]`, multiplies the CN gradient.
    g2: Vec<f64>,
}

impl CnChain {
    fn new(nat: usize, ndim: usize) -> Result<Self> {
        let g2_len = nat
            .checked_mul(ndim)
            .and_then(|v| v.checked_mul(ndim))
            .ok_or_else(|| {
                Gfn2Error::InvalidInput("electronic third-derivative CN buffer overflow".to_string())
            })?;
        if g2_len > MAX_CHAIN_BUFFER {
            return Err(Gfn2Error::InvalidInput(format!(
                "electronic third-derivative CN chain buffer needs {g2_len} doubles \
                 (nat = {nat}); the experimental assembly caps it at {MAX_CHAIN_BUFFER}"
            )));
        }
        Ok(Self {
            ndim,
            w_cn: vec![0.0; nat],
            hw: vec![0.0; nat * ndim],
            g2: vec![0.0; g2_len],
        })
    }

    /// One `f = P dh b(R) CN_atom(R)` coupling, with `b` supplied as the
    /// pair-local `Local3<3>` in `d` and `slots` mapping it onto global
    /// Cartesian indices.
    ///
    /// `f` is bilinear in `(b, CN)` because `h` is linear in `CN`, so every
    /// third partial vanishes and only `f_12 = P dh` survives among the mixed
    /// second partials. What is left of the chain rule is
    ///
    /// * `f_2 = P dh b` - weight of the sparse `d^3 CN / dR^3` blocks
    ///   (added by the caller, which also owns the `f_1 b^xyz` part through its
    ///   CN-frozen kernel),
    /// * `f_12 b^(2)` contracted against the CN GRADIENT,
    /// * `f_12 b^(1)` contracted against the CN HESSIAN.
    fn add_bilinear(&mut self, atom: usize, f12: f64, b: &Local3<3>, slots: &[usize; 6]) {
        if f12.abs() <= TINY {
            return;
        }
        let ndim = self.ndim;
        let base = atom * ndim * ndim;
        for p in 0..6 {
            let gp = slot_sign(p) * b.grad[p % 3];
            if gp != 0.0 {
                self.hw[atom * ndim + slots[p]] += f12 * gp;
            }
            for q in 0..6 {
                let hpq = slot_sign(p) * slot_sign(q) * b.hess[p % 3][q % 3];
                if hpq != 0.0 {
                    self.g2[base + slots[p] * ndim + slots[q]] += f12 * hpq;
                }
            }
        }
    }

    fn finish(&self, cn: &CnData, sink: &mut Sink) {
        let ndim = self.ndim;
        for pair in &cn.pairs {
            if pair.self_image || pair.r <= DIST_EPS {
                continue;
            }
            let weight = self.w_cn[pair.i] + self.w_cn[pair.j];
            if weight.abs() <= TINY {
                continue;
            }
            add_pair_third_cart(sink, &pair_slots(pair.i, pair.j), &pair.third_cart, weight);
        }
        for atom in 0..cn.grad.len() {
            let row = &self.hw[atom * ndim..(atom + 1) * ndim];
            if row.iter().any(|v| v.abs() > TINY) {
                sink.add_vec_mat_sym(row, &cn.hess[atom]);
            }
            let block = &self.g2[atom * ndim * ndim..(atom + 1) * ndim * ndim];
            if block.iter().any(|v| v.abs() > TINY) {
                sink.add_vec_mat_sym(&cn.grad[atom], block);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fixed-density AO block
// ---------------------------------------------------------------------------

fn add_fixed_density_third(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    include_d4: bool,
    sink: &mut Sink,
) -> Result<f64> {
    let basis = &electronic.basis;
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let cn_reference = &electronic.coordination_numbers;
    // Frozen AO scalar potential: the converged shell SCC potential plus the
    // third-order shell potential, exactly what `direct_pulay_hessian` folds
    // into its overlap coefficient — plus, for a D4-response tensor, the D4
    // atomic potential shift (its `v_D4 . m^{xyz}` fold rides the same
    // `-(P Vbar + W) S^{xyz}` walk).
    let d4_shift =
        crate::hessian::cphf_d4_atomic_potential(system, model, electronic, include_d4)?;
    let ao_scalar_potential = native_ao_scalar_potentials(
        system,
        model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &d4_shift,
        model.cutoffs.scc_short_range,
    )?;
    let cn = cn_data(system, model)?;
    let mut chain = CnChain::new(nat, ndim)?;
    let ao_by_atom = ao_indices_by_atom(nat, basis)?;
    let mut energy = 0.0;

    // Same-atom AO pairs: no geometric derivative survives (the bra and ket
    // signs cancel at every order), but they do carry the CN coupling.
    for atom in 0..nat {
        for &mu in &ao_by_atom[atom] {
            for &nu in &ao_by_atom[atom] {
                let p = electronic.density[(mu, nu)];
                let w = electronic.energy_weighted_density[(mu, nu)];
                if p.abs().max(w.abs()) <= DENSITY_EPS {
                    continue;
                }
                let s = electronic.integrals.overlap[(mu, nu)];
                let vbar = 0.5 * (ao_scalar_potential[mu] + ao_scalar_potential[nu]);
                if mu == nu {
                    // H0_mumu = h_mu(CN_atom): no `b`, and only the own slope.
                    energy += p * ao_hdiag_with_cn(basis, mu, cn_reference)?
                        - (p * vbar + w) * s;
                    chain.w_cn[atom] += p * cn_hdiag_slope(basis, mu);
                    continue;
                }
                // poly == 1 at zero separation, so b = 0.5 k zeta S.
                let b_value = h0_pair_prefactor(&model.params, basis, mu, nu)? * s;
                let hsum = ao_hdiag_with_cn(basis, mu, cn_reference)?
                    + ao_hdiag_with_cn(basis, nu, cn_reference)?;
                energy += p * b_value * hsum - (p * vbar + w) * s;
                chain.w_cn[atom] += p
                    * b_value
                    * (cn_hdiag_slope(basis, mu) + cn_hdiag_slope(basis, nu));
            }
        }
    }

    // Two-centre AO pairs. `for_each_directed_short_range_pair` visits both
    // orderings, exactly as `hessian_pulay::pulay_tasks` does.
    let mut pair_energy = 0.0;
    for_each_directed_short_range_pair(system, model.cutoffs.integral, |atom_pair| {
        let a = atom_pair.i;
        let b = atom_pair.j;
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position;
        let d = rnu - rmu;
        let slots = pair_slots(a, b);
        for &mu in &ao_by_atom[a] {
            for &nu in &ao_by_atom[b] {
                let p = electronic.density[(mu, nu)];
                let w = electronic.energy_weighted_density[(mu, nu)];
                if p.abs().max(w.abs()) <= DENSITY_EPS {
                    continue;
                }
                let (moments, d_bra, dd_bra, ddd_bra) =
                    contracted_pair_with_third_derivatives(&basis.aos[mu], &basis.aos[nu], rmu, rnu);
                if moments.iter().map(|x| x.abs()).fold(0.0, f64::max) <= DENSITY_EPS {
                    continue;
                }
                let overlap = overlap_local3(&moments, &d_bra, &dd_bra, &ddd_bra);
                let poly = shell_poly_local3(&model.params, basis, mu, nu, d)?;
                let pref = h0_pair_prefactor(&model.params, basis, mu, nu)?;
                let hsum = ao_hdiag_with_cn(basis, mu, cn_reference)?
                    + ao_hdiag_with_cn(basis, nu, cn_reference)?;
                let vbar = 0.5 * (ao_scalar_potential[mu] + ao_scalar_potential[nu]);
                // b(d) = 0.5 k zeta poly(d) S(d); the CN-frozen kernel is
                // P b hsum - (P Vbar + W) S.
                let b_local = poly.mul(&overlap).scale(pref);
                let kernel = b_local.scale(p * hsum).sub(&overlap.scale(p * vbar + w));
                pair_energy += kernel.value;
                add_pair_third_local(sink, &slots, &kernel, 1.0);
                let dmu = cn_hdiag_slope(basis, mu);
                let dnu = cn_hdiag_slope(basis, nu);
                if dmu.abs() > TINY {
                    chain.w_cn[a] += p * b_local.value * dmu;
                    chain.add_bilinear(a, p * dmu, &b_local, &slots);
                }
                if dnu.abs() > TINY {
                    chain.w_cn[b] += p * b_local.value * dnu;
                    chain.add_bilinear(b, p * dnu, &b_local, &slots);
                }
            }
        }
        Ok(())
    })?;
    chain.finish(&cn, sink);
    Ok(energy + pair_energy)
}

/// `S(d)` with `d = R_ket - R_bra`, rebuilt from the bra-referenced integral
/// derivatives: `d/dR_bra = -d/dd`, so the odd orders flip sign.
fn overlap_local3(
    moments: &[f64; 10],
    d_bra: &[Vec3; 10],
    dd_bra: &[[[f64; 3]; 3]; 10],
    ddd_bra: &[[f64; 10]; 10],
) -> Local3<3> {
    let mut out = Local3::<3>::constant(moments[0]);
    let g = d_bra[0].to_array();
    for x in 0..3 {
        out.grad[x] = -g[x];
        for y in 0..3 {
            out.hess[x][y] = dd_bra[0][x][y];
            for z in 0..3 {
                out.third[x][y][z] = -ddd_bra[0][cart3_index(x, y, z)];
            }
        }
    }
    out
}

/// GFN2 shell polynomial `(1 + 0.01 p_i sqrt(r/rr)) (1 + 0.01 p_j sqrt(r/rr))`
/// as a function of `d`, one order above
/// `hessian_pulay::shell_poly_factor_second`.
fn shell_poly_local3(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
    d: Vec3,
) -> Result<Local3<3>> {
    let si = basis.shell_of_ao(mu);
    let sj = basis.shell_of_ao(nu);
    let ipoly = si.poly_raw.unwrap_or(0.0);
    let jpoly = sj.poly_raw.unwrap_or(0.0);
    if ipoly == 0.0 && jpoly == 0.0 {
        return Ok(Local3::constant(1.0));
    }
    if d.norm() <= DIST_EPS {
        return Ok(Local3::constant(1.0));
    }
    let rr = params.poly_radius_for_atom(si.atom_index, si.z)?
        + params.poly_radius_for_atom(sj.atom_index, sj.z)?;
    if rr <= DIST_EPS {
        return Ok(Local3::constant(1.0));
    }
    let dx = Local3::<3>::var(0, d.x);
    let dy = Local3::<3>::var(1, d.y);
    let dz = Local3::<3>::var(2, d.z);
    let rl = dx.mul(&dx).add(&dy.mul(&dy)).add(&dz.mul(&dz)).sqrt();
    let scaled = rl.scale(1.0 / rr).sqrt();
    let fi = scaled.scale(0.01 * ipoly).add_const(1.0);
    let fj = scaled.scale(0.01 * jpoly).add_const(1.0);
    Ok(fi.mul(&fj))
}

/// `0.5 k_ll' zeta_scale`, the geometry-independent part of the H0 pair
/// prefactor (`hessian_pulay::h0_prefactor_second` calls the same helpers).
fn h0_pair_prefactor(
    params: &Gfn2Parameters,
    basis: &BasisSet,
    mu: usize,
    nu: usize,
) -> Result<f64> {
    let si = basis.shell_of_ao(mu);
    let sj = basis.shell_of_ao(nu);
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
    Ok(0.5 * k * slater_exponent_scale(si.slater, sj.slater))
}

fn slater_exponent_scale(za: f64, zb: f64) -> f64 {
    let denom = za + zb;
    if za <= 0.0 || zb <= 0.0 || denom <= 0.0 {
        return 1.0;
    }
    (2.0 * (za * zb).sqrt() / denom).powf(H0_WEXP)
}

/// `hdiag(CN)`, identical to `hessian_pulay::ao_hdiag_with_cn`.
fn ao_hdiag_with_cn(basis: &BasisSet, ao: usize, cn: &[f64]) -> Result<f64> {
    let atom = basis.aos[ao].atom_index;
    if atom >= cn.len() {
        return Err(Gfn2Error::InvalidInput(
            "coordination-number vector length mismatch in the electronic third derivative"
                .to_string(),
        ));
    }
    Ok(basis.aos[ao].hdiag_ha + cn_hdiag_slope_raw(basis.aos[ao].kcn_raw) * cn[atom])
}

/// `d hdiag / d CN`, identical to `hessian_pulay::cn_hdiag_derivative`.
fn cn_hdiag_slope(basis: &BasisSet, ao: usize) -> f64 {
    cn_hdiag_slope_raw(basis.aos[ao].kcn_raw)
}

fn cn_hdiag_slope_raw(kcn_raw: Option<f64>) -> f64 {
    -0.1 * kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE
}

pub(super) fn ao_indices_by_atom(natoms: usize, basis: &BasisSet) -> Result<Vec<Vec<usize>>> {
    let mut out = vec![Vec::new(); natoms];
    for (idx, ao) in basis.aos.iter().enumerate() {
        if ao.atom_index >= natoms {
            return Err(Gfn2Error::InvalidInput(format!(
                "AO {idx} refers to atom {} but the system has {natoms} atoms",
                ao.atom_index
            )));
        }
        out[ao.atom_index].push(idx);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Frozen-charge shell IES
// ---------------------------------------------------------------------------

fn add_shell_ies_third(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    sink: &mut Sink,
) -> Result<f64> {
    let basis = &electronic.basis;
    let nat = system.atoms.len();
    let charges = &electronic.shell_charges;
    let gexp = model.params.required_global("alphaj")?;
    let hardness = basis
        .shells
        .iter()
        .map(|shell| shell_hardness(&model.params, shell.atom_index, shell.z, shell.lpar_raw))
        .collect::<Result<Vec<_>>>()?;
    // Onsite block: geometry independent at frozen charges, energy only.
    let mut energy = 0.0;
    for (i, si) in basis.shells.iter().enumerate() {
        for (j, sj) in basis.shells.iter().enumerate() {
            if si.atom_index == sj.atom_index {
                energy += 0.5
                    * charges[i]
                    * charges[j]
                    * klopman_ohno_gamma(hardness[i], hardness[j], 0.0, gexp);
            }
        }
    }
    let mut shells_by_atom = vec![Vec::new(); nat];
    for (idx, shell) in basis.shells.iter().enumerate() {
        if shell.atom_index < nat {
            shells_by_atom[shell.atom_index].push(idx);
        }
    }
    for_each_unique_short_range_pair(system, model.cutoffs.scc_short_range, |pair| {
        let mut d1 = 0.0;
        let mut d2 = 0.0;
        let mut d3 = 0.0;
        for &ish in &shells_by_atom[pair.i] {
            for &jsh in &shells_by_atom[pair.j] {
                let qq = charges[ish] * charges[jsh];
                if qq.abs() <= TINY {
                    continue;
                }
                let g = klopman_ohno_gamma_local3(hardness[ish], hardness[jsh], pair.r, gexp);
                energy += qq * g.value;
                d1 += qq * g.grad[0];
                d2 += qq * g.hess[0][0];
                d3 += qq * g.third[0][0][0];
            }
        }
        if pair.i == pair.j || pair.r <= DIST_EPS {
            return Ok(());
        }
        if d1.abs().max(d2.abs()).max(d3.abs()) <= TINY {
            return Ok(());
        }
        let third_cart = radial_to_cartesian_third(d1, d2, d3, pair.dr, pair.r);
        add_pair_third_cart(sink, &pair_slots(pair.i, pair.j), &third_cart, 1.0);
        Ok(())
    })?;
    Ok(energy)
}

fn shell_hardness(
    params: &Gfn2Parameters,
    atom_index: usize,
    z: u8,
    lpar_raw: Option<f64>,
) -> Result<f64> {
    let angular_offset = 0.1 * lpar_raw.unwrap_or(0.0);
    Ok(params.element_for_atom(atom_index, z)?.gam * (1.0 + angular_offset))
}

/// `(r^gexp + fav^-gexp)^(-1/gexp)` with all three radial derivatives. Orders
/// zero to two reproduce `model::klopman_ohno_gamma_derivatives`.
fn klopman_ohno_gamma_local3(eta_a: f64, eta_b: f64, r: f64, gexp: f64) -> Local3<1> {
    let fav = 0.5 * (eta_a + eta_b);
    if r <= DIST_EPS {
        return Local3::constant(klopman_ohno_gamma(eta_a, eta_b, 0.0, gexp));
    }
    Local3::<1>::var(0, r)
        .powf(gexp)
        .add_const(fav.powf(-gexp))
        .powf(-1.0 / gexp)
}

// ---------------------------------------------------------------------------
// Local pair helpers
// ---------------------------------------------------------------------------

/// Global Cartesian slots of a two-centre pair: bra atom first, ket atom
/// second.
pub(super) fn pair_slots(i: usize, j: usize) -> [usize; 6] {
    [3 * i, 3 * i + 1, 3 * i + 2, 3 * j, 3 * j + 1, 3 * j + 2]
}

/// Chain sign of local slot `p`: `-1` on the bra atom, `+1` on the ket atom,
/// because every pair object here depends on `d = R_ket - R_bra` only.
#[inline]
pub(super) fn slot_sign(p: usize) -> f64 {
    if p < 3 {
        -1.0
    } else {
        1.0
    }
}

/// Deposit `scale * d^3 F / dd^3` given as the packed Cartesian
/// [`cart3_index`] tensor of a two-centre pair.
///
/// The two atoms must be distinct: with `a == b` the six slots collide and the
/// sorted-triple enumeration would lose the multiplicities. That is exactly the
/// case whose contribution vanishes identically (`(s_bra + s_ket)^3 = 0`), so
/// callers skip it.
fn add_pair_third_cart(sink: &mut Sink, slots: &[usize; 6], packed: &[f64; 10], scale: f64) {
    for p in 0..6 {
        for q in p..6 {
            for r in q..6 {
                let v = scale
                    * slot_sign(p)
                    * slot_sign(q)
                    * slot_sign(r)
                    * packed[cart3_index(p % 3, q % 3, r % 3)];
                if v != 0.0 {
                    sink.add_sym(slots[p], slots[q], slots[r], v);
                }
            }
        }
    }
}

/// [`add_pair_third_cart`] for a kernel carried as a `Local3<3>` in `d`.
pub(super) fn add_pair_third_local(
    sink: &mut Sink,
    slots: &[usize; 6],
    kernel: &Local3<3>,
    scale: f64,
) {
    let mut packed = [0.0_f64; 10];
    for x in 0..3 {
        for y in x..3 {
            for z in y..3 {
                packed[cart3_index(x, y, z)] = kernel.third[x][y][z];
            }
        }
    }
    add_pair_third_cart(sink, slots, &packed, scale);
}

// ---------------------------------------------------------------------------
// 2n+1 CPHF response cross terms
// ---------------------------------------------------------------------------
//
// The derivation and every convention pin live in
// [`crate::third_derivatives::cphf3`]. The term catalog implemented below,
// with `d^x` the orbital and `m^x` the metric shell-charge responses,
// `dq^x = d^x + m^x`, `K = d2E/dq2`, `K' = d3E/dq3` (diagonal), `gamma^x` /
// `gamma^{yz}` the explicit IES kernel geometry derivatives, `U^x` the full
// first-order MO rotations and `Lambda^x` the multiplier responses:
//
// * L_RRR completion (the fixed-density T0 block freezes q entirely; these
//   are the metric-charge chains it leaves out):
//   M1 sum_cyc (gamma^{yz} q) . m^x        M2 sum_cyc (gamma^x q) . m^{yz}
//   M3 sum_cyc m^y^T gamma^x m^z           M4 sum_cyc (K m^z) . m^{xy}
//   M5 K'[m^a, m^b, m^c]
// * T1 = sum_cyc [ Tr(dP^x A^{yz}) - Tr(dW^x S^{yz}) ] with the explicit
//   second Fock derivative A^{yz} split into the AO pair walk
//   (`b(R)(h_mu+h_nu)` with its CN chains, `-(dP Vbar + dW) S^{yz}`) plus
//   shell-space folds ((gamma^{yz}q + K m^{yz} + gamma^y m^z + gamma^z m^y
//   + K' o m^y o m^z) . d^x, (gamma^y q + K m^y) . n^{x,z} + (y<->z)) where
//   n^{x,y} = -rho(dP^x, S^y).
// * T2-CC = sum_cyc [ Tr(d2P^{yz} A^x) - eps-fold + d^y^T gamma^x d^z
//   + K'[d^y, d^z, m^x] + (K d^y) . n^{z,x} + (K d^z) . n^{y,x} ]
//   with A^x = h_eff^x + fold(K m^x, S) (see `Cphf3Context::h_eff_deriv`).
// * T2-CLambda = sum over the 6 role assignments of
//   -sum_ij Lambda^z_ij [(U^y^T S^x_MO)_ij + (S^x_MO U^y)_ij] (occ block).
// * T3 = K'[d^a, d^b, d^c] + sum_cyc (K d^x) . D^{yz}
//   - sum_cyc Lambda^x-fold(U^y, U^z), D^{yz} = -rho(d2P^{yz}, S).
//
// Completeness cross-check baked into the catalog: the four K' classes
// {mmm, dmm (T1), ddm (T2), ddd (T3)} with their cyclic multiplicities
// assemble exactly K'[dq, dq, dq], and the K-bilinear classes assemble
// exactly sum_cyc K[dq^x, d2q^{yz}] with the full second charge variation
// d2q^{yz} = D^{yz} + n^{y,z} + n^{z,y} + m^{yz} — nothing is missing and
// nothing is counted twice.
//
// The AES sector is the same skeleton over TEN-component "charges" (the CAMM
// multipoles) with a kernel that is bilinear rather than cubic, so its K'
// classes are identically zero. Its catalog — and the exact list of pieces
// that ride in for free on `A^x` and `dW^x` once the context runs AES-enabled
// — lives in [`super::aes_response3`].

use crate::linalg::Matrix;
use crate::third_derivatives::cphf3::{mat_mul, mo_transform, Cphf3Context};

/// Symmetric coordinate-pair pack (`y <= z`).
#[inline]
pub(super) fn sym_pack(y: usize, z: usize) -> usize {
    let (a, b) = if y <= z { (y, z) } else { (z, y) };
    b * (b + 1) / 2 + a
}

/// Role-split accumulator `R[x][sym(y,z)]` for every class of the form
/// `sum_cyc T(x; y, z)` with `T` symmetric in `(y, z)`. The final pass adds
/// `R[a][bc] + R[b][ac] + R[c][ab]` per canonical triple — the positional
/// cyclic sum, correct for repeated indices too (an `(a, a, b)` entry must
/// count `T(a; a, b)` twice, which naive per-assignment `add_sym` writes get
/// wrong).
pub(super) struct RoleSplit {
    npack: usize,
    data: Vec<f64>,
}

impl RoleSplit {
    fn new(ndim: usize) -> Self {
        let npack = ndim * (ndim + 1) / 2;
        Self {
            npack,
            data: vec![0.0; ndim * npack],
        }
    }
    #[inline]
    pub(super) fn add(&mut self, x: usize, y: usize, z: usize, v: f64) {
        if v != 0.0 {
            self.data[x * self.npack + sym_pack(y, z)] += v;
        }
    }
    /// [`Self::add`] with the `(y, z)` pair already packed by [`sym_pack`].
    ///
    /// For accumulators that were built in packed order (the ATM charge
    /// response aggregates its local-slot blocks per ATOM, keyed by
    /// `sym_pack`, so the `x` contraction can happen once after the triple
    /// walk instead of inside it).
    #[inline]
    fn add_packed(&mut self, x: usize, yz: usize, v: f64) {
        if v != 0.0 {
            self.data[x * self.npack + yz] += v;
        }
    }
    #[inline]
    fn get(&self, x: usize, y: usize, z: usize) -> f64 {
        self.data[x * self.npack + sym_pack(y, z)]
    }
}

/// Dense shell-space kernel geometry derivatives: `gamma^x` as one
/// `nsh x nsh` matrix per coordinate, plus the `(gamma^{yz} q)` table.
struct GammaGeometry {
    nsh: usize,
    /// `gx[x][l * nsh + lp]`
    gx: Vec<Vec<f64>>,
    /// `t2[sym(y,z) * nsh + l] = (gamma^{yz} q)_l`
    t2: Vec<f64>,
}

fn gamma_geometry(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
) -> Result<GammaGeometry> {
    let basis = &electronic.basis;
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let nsh = basis.shells.len();
    let npack = ndim * (ndim + 1) / 2;
    let q = &electronic.shell_charges;
    let gexp = model.params.required_global("alphaj")?;
    let hardness = basis
        .shells
        .iter()
        .map(|shell| shell_hardness(&model.params, shell.atom_index, shell.z, shell.lpar_raw))
        .collect::<Result<Vec<_>>>()?;
    let mut shells_by_atom = vec![Vec::new(); nat];
    for (idx, shell) in basis.shells.iter().enumerate() {
        shells_by_atom[shell.atom_index].push(idx);
    }
    let mut gx = vec![vec![0.0_f64; nsh * nsh]; ndim];
    let mut t2 = vec![0.0_f64; npack * nsh];
    for_each_unique_short_range_pair(system, model.cutoffs.scc_short_range, |pair| {
        if pair.i == pair.j || pair.r <= DIST_EPS {
            return Ok(());
        }
        let slots = pair_slots(pair.i, pair.j);
        let u = (pair.dr / pair.r).to_array();
        for &ish in &shells_by_atom[pair.i] {
            for &jsh in &shells_by_atom[pair.j] {
                let g = klopman_ohno_gamma_local3(hardness[ish], hardness[jsh], pair.r, gexp);
                let d1 = g.grad[0];
                let d2 = g.hess[0][0];
                if d1.abs().max(d2.abs()) <= TINY {
                    continue;
                }
                for p in 0..6 {
                    let sp = slot_sign(p);
                    let dp = sp * d1 * u[p % 3];
                    if dp != 0.0 {
                        gx[slots[p]][ish * nsh + jsh] += dp;
                        gx[slots[p]][jsh * nsh + ish] += dp;
                    }
                    for pq in p..6 {
                        let sq = slot_sign(pq);
                        let ua = u[p % 3];
                        let ub = u[pq % 3];
                        let delta = if p % 3 == pq % 3 { 1.0 } else { 0.0 };
                        let h = sp * sq * (d2 * ua * ub + d1 * (delta - ua * ub) / pair.r);
                        if h != 0.0 {
                            let idx = sym_pack(slots[p], slots[pq]) * nsh;
                            t2[idx + ish] += q[jsh] * h;
                            t2[idx + jsh] += q[ish] * h;
                        }
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(GammaGeometry { nsh, gx, t2 })
}

impl GammaGeometry {
    fn apply(&self, x: usize, v: &[f64]) -> Vec<f64> {
        let nsh = self.nsh;
        let m = &self.gx[x];
        let mut out = vec![0.0_f64; nsh];
        for l in 0..nsh {
            let mut acc = 0.0;
            for lp in 0..nsh {
                acc += m[l * nsh + lp] * v[lp];
            }
            out[l] = acc;
        }
        out
    }
    fn t2_slice(&self, y: usize, z: usize) -> &[f64] {
        let idx = sym_pack(y, z) * self.nsh;
        &self.t2[idx..idx + self.nsh]
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// The 2n+1 response cross terms of the electronic `E^xyz` (SCC-only batch:
/// IES gamma + third/fourth-order onsite + H0 CN chains; D4 and AES stay
/// behind their staged errors).
pub(crate) fn add_response_third(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    include_d4: bool,
    include_aes: bool,
    sink: &mut Sink,
) -> Result<()> {
    let _profile = crate::profile::scope("third_derivatives.electronic.response");
    let ctx = Cphf3Context::build(system, model, electronic, include_d4, include_aes)?;
    let basis = &electronic.basis;
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let nsh = basis.shells.len();
    let nao = basis.len();
    let q = &electronic.shell_charges;
    let overlap = &electronic.integrals.overlap;
    let density = &electronic.density;

    // ---- shell-space ingredients ------------------------------------------
    let d_orb: Vec<Vec<f64>> = (0..ndim)
        .map(|x| {
            ctx.dq_total[x]
                .iter()
                .zip(ctx.m_metric[x].iter())
                .map(|(dq, m)| dq - m)
                .collect()
        })
        .collect();
    let kernel_apply = |v: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0_f64; nsh];
        for l in 0..nsh {
            let mut acc = 0.0;
            for lp in 0..nsh {
                acc += ctx.kernel[(l, lp)] * v[lp];
            }
            out[l] = acc;
        }
        out
    };
    let kd: Vec<Vec<f64>> = (0..ndim).map(|x| kernel_apply(&d_orb[x])).collect();
    let km: Vec<Vec<f64>> = (0..ndim).map(|x| kernel_apply(&ctx.m_metric[x])).collect();
    // K'_l = 2 Gamma_l + 6 gamma4 q_l (the same per-shell Gamma the response
    // kernel's diagonal uses).
    let c4 = crate::electronic::fourth_order_coefficient();
    let mut kprime = vec![0.0_f64; nsh];
    for (idx, shell) in basis.shells.iter().enumerate() {
        let gamma = crate::hessian::third_order_shell_gamma_hessian(
            &model.params,
            shell.atom_index,
            shell.z,
            shell.angular,
        )?;
        kprime[idx] = 2.0 * gamma;
        if c4 != 0.0 {
            let g4 = crate::electronic::fourth_order_shell_gamma(&model.params, shell, c4)?;
            kprime[idx] += 6.0 * g4 * q[idx];
        }
    }
    let gamma_geo = gamma_geometry(system, model, electronic)?;
    let gq: Vec<Vec<f64>> = (0..ndim).map(|x| gamma_geo.apply(x, q)).collect();
    // gamma^y m^z and gamma^x d^z tables (ndim^2 shell vectors).
    let gm: Vec<Vec<f64>> = (0..ndim * ndim)
        .map(|yz| gamma_geo.apply(yz / ndim, &ctx.m_metric[yz % ndim]))
        .collect();
    let gd: Vec<Vec<f64>> = (0..ndim * ndim)
        .map(|yz| gamma_geo.apply(yz / ndim, &d_orb[yz % ndim]))
        .collect();

    // ---- AO walk: T1 geometric part, m2 and n tables ----------------------
    let npack = ndim * (ndim + 1) / 2;
    let mut role = RoleSplit::new(ndim);
    let mut m2 = vec![0.0_f64; npack * nsh];
    // n[x][y * nsh + l] = -rho_l(dP^x, S^y)
    let mut n_tab = vec![0.0_f64; ndim * ndim * nsh];
    // The frozen scalar shift the T1 kernel folds against S^{yz}: the context
    // already built EXACTLY the production potential (SCC + third-order
    // [+ the D4 atomic shift when include_d4]), which is what makes the
    // `v . n^{x,yz}`-class terms D4-complete for free.
    let ao_scalar_potential = ctx.ao_potential.clone();
    let cn = cn_data(system, model)?;
    let ao_by_atom = ao_indices_by_atom(nat, basis)?;
    let cn_reference = &electronic.coordination_numbers;
    // Per-response CN-Hessian weights: sum over pairs of dP^x * slope * b.
    let mut w2 = vec![0.0_f64; ndim * nat];

    // Same-atom blocks: only the CN chain survives.
    for atom in 0..nat {
        for &mu in &ao_by_atom[atom] {
            for &nu in &ao_by_atom[atom] {
                let weight = if mu == nu {
                    cn_hdiag_slope(basis, mu)
                } else {
                    h0_pair_prefactor(&model.params, basis, mu, nu)?
                        * electronic.integrals.overlap[(mu, nu)]
                        * (cn_hdiag_slope(basis, mu) + cn_hdiag_slope(basis, nu))
                };
                if weight.abs() <= TINY {
                    continue;
                }
                for x in 0..ndim {
                    let dp = ctx.dp[x][(mu, nu)];
                    if dp.abs() > DENSITY_EPS {
                        w2[x * nat + atom] += dp * weight;
                    }
                }
            }
        }
    }

    for_each_directed_short_range_pair(system, model.cutoffs.integral, |atom_pair| {
        let a = atom_pair.i;
        let b = atom_pair.j;
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position;
        let d = rnu - rmu;
        let slots = pair_slots(a, b);
        for &mu in &ao_by_atom[a] {
            for &nu in &ao_by_atom[b] {
                let p_ref = density[(mu, nu)];
                let (moments, d_bra, dd_bra, ddd_bra) = contracted_pair_with_third_derivatives(
                    &basis.aos[mu],
                    &basis.aos[nu],
                    rmu,
                    rnu,
                );
                if moments.iter().map(|x| x.abs()).fold(0.0, f64::max) <= DENSITY_EPS {
                    continue;
                }
                let ovl = overlap_local3(&moments, &d_bra, &dd_bra, &ddd_bra);
                let poly = shell_poly_local3(&model.params, basis, mu, nu, d)?;
                let pref = h0_pair_prefactor(&model.params, basis, mu, nu)?;
                let hsum = ao_hdiag_with_cn(basis, mu, cn_reference)?
                    + ao_hdiag_with_cn(basis, nu, cn_reference)?;
                let vbar = 0.5 * (ao_scalar_potential[mu] + ao_scalar_potential[nu]);
                let b_local = poly.mul(&ovl).scale(pref);
                let slope_mu = cn_hdiag_slope(basis, mu);
                let slope_nu = cn_hdiag_slope(basis, nu);
                let shell_mu = basis.aos[mu].shell_index;
                // m2 (P against S^{yz}) and, per response x, the T1 kernel.
                for p in 0..6 {
                    let sp = slot_sign(p);
                    for pq in p..6 {
                        let sq = slot_sign(pq);
                        let s_h = sp * sq * ovl.hess[p % 3][pq % 3];
                        if s_h != 0.0 && p_ref.abs() > DENSITY_EPS {
                            m2[sym_pack(slots[p], slots[pq]) * nsh + shell_mu] -= p_ref * s_h;
                        }
                    }
                }
                for x in 0..ndim {
                    let dp = ctx.dp[x][(mu, nu)];
                    let dw = ctx.dw[x][(mu, nu)];
                    if dp.abs().max(dw.abs()) <= DENSITY_EPS {
                        continue;
                    }
                    // n^{x,y}: dP^x against S^y (all six local slots).
                    for p in 0..6 {
                        let sg = slot_sign(p) * ovl.grad[p % 3];
                        if sg != 0.0 && dp.abs() > DENSITY_EPS {
                            n_tab[(x * ndim + slots[p]) * nsh + shell_mu] -= dp * sg;
                        }
                    }
                    // T1 geometric kernel: dP^x [b hsum]^{yz} - (dP^x vbar +
                    // dW^x) S^{yz}, local (y, z) blocks.
                    let cb = dp * hsum;
                    let cs = dp * vbar + dw;
                    for p in 0..6 {
                        let sp = slot_sign(p);
                        for pq in p..6 {
                            let sq = slot_sign(pq);
                            let v = sp
                                * sq
                                * (cb * b_local.hess[p % 3][pq % 3]
                                    - cs * ovl.hess[p % 3][pq % 3]);
                            role.add(x, slots[p], slots[pq], v);
                        }
                    }
                    // CN chain, mixed: dP^x slope * b^y (local) x dCN^z (dense).
                    let f_mu = dp * slope_mu;
                    let f_nu = dp * slope_nu;
                    if f_mu.abs() > TINY || f_nu.abs() > TINY {
                        for p in 0..6 {
                            let bg = slot_sign(p) * b_local.grad[p % 3];
                            if bg == 0.0 {
                                continue;
                            }
                            for z in 0..ndim {
                                let dcn = f_mu * cn.grad[a][z] + f_nu * cn.grad[b][z];
                                if dcn != 0.0 {
                                    // A^{yz} carries b^y dh^z + b^z dh^y. An
                                    // off-diagonal unordered pair assembles
                                    // from its two loop orderings; the
                                    // diagonal (z == this slot) has only ONE
                                    // ordering, so it carries the factor 2
                                    // explicitly. Losing this factor was the
                                    // assembly's ONLY defect (4.1e-4 on H2,
                                    // found by least-squares class
                                    // decomposition of the FD residual).
                                    let diag = if z == slots[p] { 2.0 } else { 1.0 };
                                    role.add(x, slots[p], z, diag * bg * dcn);
                                }
                            }
                        }
                        // CN chain, dense-dense: dP^x slope * b * d2CN.
                        w2[x * nat + a] += f_mu * b_local.value;
                        w2[x * nat + b] += f_nu * b_local.value;
                    }
                }
            }
        }
        Ok(())
    })?;
    // Fold the accumulated CN-Hessian weights.
    for x in 0..ndim {
        for atom in 0..nat {
            let w = w2[x * nat + atom];
            if w.abs() <= TINY {
                continue;
            }
            let h = &cn.hess[atom];
            for y in 0..ndim {
                for z in y..ndim {
                    let v = w * h[y * ndim + z];
                    role.add(x, y, z, v);
                }
            }
        }
    }

    // ---- T1 shell folds + L_RRR completion (M1..M4) -----------------------
    let m2_slice = |y: usize, z: usize| -> &[f64] {
        let idx = sym_pack(y, z) * nsh;
        &m2[idx..idx + nsh]
    };
    let n_slice = |x: usize, y: usize| -> &[f64] {
        let idx = (x * ndim + y) * nsh;
        &n_tab[idx..idx + nsh]
    };
    let mut scratch = vec![0.0_f64; nsh];
    for y in 0..ndim {
        for z in y..ndim {
            let t2 = gamma_geo.t2_slice(y, z);
            let m2yz = m2_slice(y, z);
            let km2yz = kernel_apply(m2yz);
            // (gamma^{yz} q + K m^{yz} + gamma^y m^z + gamma^z m^y
            //  + K' o m^y o m^z) — the d^x fold vector of A^{yz}.
            for l in 0..nsh {
                scratch[l] = t2[l]
                    + km2yz[l]
                    + gm[y * ndim + z][l]
                    + gm[z * ndim + y][l]
                    + kprime[l] * ctx.m_metric[y][l] * ctx.m_metric[z][l];
            }
            for x in 0..ndim {
                // T1 shell folds.
                let mut v = dot(&scratch, &d_orb[x])
                    + dot(&gq[y], n_slice(x, z))
                    + dot(&gq[z], n_slice(x, y))
                    + dot(&km[z], n_slice(x, y))
                    + dot(&km[y], n_slice(x, z));
                // L_RRR completion M1..M4 (metric-only chains).
                v += dot(t2, &ctx.m_metric[x]) // M1
                    + dot(&gq[x], m2yz) // M2
                    + dot(&gm[x * ndim + z], &ctx.m_metric[y]) // M3
                    + dot(&km[x], m2yz); // M4
                role.add(x, y, z, v);
            }
        }
    }

    // ---- D4 charge-response cross terms (pair-only stage) ------------------
    // E_D4 depends on the density ONLY through the Mulliken atomic charges,
    // so every response class reduces to atom-aggregated versions of the
    // shell tables above plus three pair-walk geometry objects:
    //   * V^{yz}_A = d^3 E_D4 / dq_A dy dz   (contracted with dq^x_A),
    //   * K^x_AB   = d^3 E_D4 / dq_A dq_B dx (contracted with dq^y_A dq^z_B),
    //   * K'_ABC   = d^3 E_D4 / dq^3         (three response vectors).
    // The K-folds against the SECOND charge variations (D/n/m2) and the
    // A^x / A^{yz} kernel folds are D4-complete automatically because
    // `ctx.kernel` carries the D4 charge-response block and `ctx.ao_potential`
    // the D4 atomic shift when `include_d4` is set. The V^x cross classes use
    // the production analytic `d^2 E_D4 / dq dR`.
    let d4_kp3 = if include_d4 {
        let atom_of_shell: Vec<usize> =
            basis.shells.iter().map(|s| s.atom_index).collect();
        let agg = |v: &[f64]| -> Vec<f64> {
            let mut o = vec![0.0_f64; nat];
            for (l, &a) in atom_of_shell.iter().enumerate() {
                o[a] += v[l];
            }
            o
        };
        let dq_at: Vec<Vec<f64>> = (0..ndim).map(|x| agg(&ctx.dq_total[x])).collect();
        // n^{x,y} and m2^{yz} aggregated onto atoms.
        let mut n_at = vec![0.0_f64; ndim * ndim * nat];
        for x in 0..ndim {
            for y in 0..ndim {
                let s = n_slice(x, y);
                for (l, &a) in atom_of_shell.iter().enumerate() {
                    n_at[(x * ndim + y) * nat + a] += s[l];
                }
            }
        }
        let mut m2_at = vec![0.0_f64; npack * nat];
        for p in 0..npack {
            let s = &m2[p * nsh..(p + 1) * nsh];
            for (l, &a) in atom_of_shell.iter().enumerate() {
                m2_at[p * nat + a] += s[l];
            }
        }
        // V^x cross classes: (V^y . n^{x,z}) + (V^z . n^{x,y}) [the D4 analog
        // of (gamma^y q) . n^{x,z}] and V^x . m2^{yz} [the M2 analog].
        let v1 = crate::hessian::d4_atomic_potential_derivatives(system, model, electronic)?;
        for y in 0..ndim {
            for z in y..ndim {
                let m2s = &m2_at[sym_pack(y, z) * nat..(sym_pack(y, z) + 1) * nat];
                for x in 0..ndim {
                    let mut v = 0.0;
                    for a in 0..nat {
                        v += v1[y][a] * n_at[(x * ndim + z) * nat + a]
                            + v1[z][a] * n_at[(x * ndim + y) * nat + a]
                            + v1[x][a] * m2s[a];
                    }
                    role.add(x, y, z, v);
                }
            }
        }
        // Pair walk: covCN chains + charge-extended C6 partials.
        let mut d4_opts = crate::dispersion::default_d4_options_from_system(system);
        d4_opts.enabled = true;
        d4_opts.native_reference_enabled = true;
        let covcn = super::classical::d4_coordination_third(system, d4_opts)?;
        let charges = &electronic.atomic_charges;
        let a1 = model.params.required_global("a1")?;
        let a2 = model.params.required_global("a2")?;
        let s8 = model.params.required_global("s8")?;
        let sw = if d4_opts.cutoff <= 0.0
            || !d4_opts.cutoff.is_finite()
            || d4_opts.cutoff_smoothing <= 0.0
        {
            None
        } else {
            Some(crate::cutoff::SmoothCutoff::new(
                d4_opts.cutoff,
                d4_opts.cutoff_smoothing.max(0.0),
            )?)
        };
        let mut kp3_ab = vec![0.0_f64; ndim * ndim * nat];
        let mut kp3_dense = vec![0.0_f64; nat * nat * nat];
        // dense-CN accumulators of the V-fold: w_c2[x][atom] (x d2CN) and
        // w_cc[x][b * nat + c] (x dCN_b (x) dCN_c).
        let mut w_c2 = vec![0.0_f64; ndim * nat];
        let mut w_cc = vec![0.0_f64; ndim * nat * nat];
        for pair in crate::pairlist::unique_short_range_pairs(system, d4_opts.cutoff)? {
            if pair.i == pair.j || pair.r <= DIST_EPS {
                continue;
            }
            let (i, j) = (pair.i, pair.j);
            let r4r2_i = crate::d4_reference::d4_r4r2_atom(system.atoms[i].z)?;
            let r4r2_j = crate::d4_reference::d4_r4r2_atom(system.atoms[j].z)?;
            let r2r4 = (r4r2_i * r4r2_j).sqrt().max(0.5);
            let c8_scale = 3.0 * r2r4 * r2r4;
            let r0 = a1 * c8_scale.sqrt() + a2;
            // Radial factor G(r) (value / dr / dr^2, switch included) via the
            // SAME kernel expression tree the classical block uses, with a
            // unit C6.
            let r_var = Local3::<1>::var(0, pair.r);
            let switch_r = match sw {
                Some(s) => {
                    let v = super::classical::smooth_switch_local3(s, pair.r, &r_var);
                    if v.value <= 0.0 {
                        continue;
                    }
                    Some(v)
                }
                None => None,
            };
            let unit_c6 = crate::d4_reference::D4C6CnThirdDerivatives {
                c6: 1.0,
                ..Default::default()
            };
            let radial = super::classical::d4_pair_kernel(
                &r_var,
                &Local3::<1>::constant(0.0),
                &Local3::<1>::constant(0.0),
                &unit_c6,
                s8,
                r0,
                c8_scale,
                switch_r.as_ref(),
            );
            let (g0, g1, g2v) = (radial.value, radial.grad[0], radial.hess[0][0]);
            let wi = crate::d4_reference::d4_reference_weights3(
                system.atoms[i].z,
                charges[i],
                covcn.values[i],
            )?;
            let wj = crate::d4_reference::d4_reference_weights3(
                system.atoms[j].z,
                charges[j],
                covcn.values[j],
            )?;
            let ni = crate::d4_reference::d4_reference_count(system.atoms[i].z);
            let nj = crate::d4_reference::d4_reference_count(system.atoms[j].z);
            // C6 mixed partials: (nq_i, ncn_i) on center i, (nq_j, ncn_j) on j.
            let wsel = |w: &crate::d4_reference::D4ReferenceWeight3,
                        nq: usize,
                        ncn: usize|
             -> f64 {
                match (nq, ncn) {
                    (0, 0) => w.w,
                    (1, 0) => w.dq,
                    (2, 0) => w.dq2,
                    (3, 0) => w.dq3,
                    (0, 1) => w.dcn,
                    (0, 2) => w.dcn2,
                    (1, 1) => w.dq_dcn,
                    (2, 1) => w.dq2_dcn,
                    (1, 2) => w.dq_dcn2,
                    _ => f64::NAN,
                }
            };
            let c6p = |qi: usize, cni_o: usize, qj: usize, cnj_o: usize| -> f64 {
                let mut acc = 0.0;
                for ir in 1..=ni {
                    let a = wsel(&wi[ir], qi, cni_o);
                    if a == 0.0 {
                        continue;
                    }
                    for jr in 1..=nj {
                        acc += a
                            * wsel(&wj[jr], qj, cnj_o)
                            * crate::d4_reference::d4_reference_c6(
                                system.atoms[i].z,
                                ir,
                                system.atoms[j].z,
                                jr,
                            );
                    }
                }
                acc
            };
            let u = ((system.atoms[j].position - system.atoms[i].position) / pair.r).to_array();
            let slots = pair_slots(i, j);
            let centers = [i, j];
            // ---- V-fold: sum_A dq^x_A * d3E/dq_A dy dz --------------------
            for (ci, &a_at) in centers.iter().enumerate() {
                let one_q = |cn_on: Option<usize>, cn2: Option<(usize, usize)>| -> f64 {
                    let (qi, qj) = if ci == 0 { (1, 0) } else { (0, 1) };
                    let (mut cni_o, mut cnj_o) = (0usize, 0usize);
                    if let Some(b) = cn_on {
                        if b == 0 {
                            cni_o += 1;
                        } else {
                            cnj_o += 1;
                        }
                    }
                    if let Some((b, c)) = cn2 {
                        for s in [b, c] {
                            if s == 0 {
                                cni_o += 1;
                            } else {
                                cnj_o += 1;
                            }
                        }
                    }
                    c6p(qi, cni_o, qj, cnj_o)
                };
                let p0 = one_q(None, None);
                let p1r = g1 * p0;
                let p2rr = g2v * p0;
                let p1c = [g0 * one_q(Some(0), None), g0 * one_q(Some(1), None)];
                let p2rc = [g1 * one_q(Some(0), None), g1 * one_q(Some(1), None)];
                let p2cc = [
                    [g0 * one_q(None, Some((0, 0))), g0 * one_q(None, Some((0, 1)))],
                    [g0 * one_q(None, Some((1, 0))), g0 * one_q(None, Some((1, 1)))],
                ];
                for x in 0..ndim {
                    let w = dq_at[x][a_at];
                    if w.abs() <= TINY {
                        continue;
                    }
                    // local (r) x local (r)
                    for p in 0..6 {
                        let sp = slot_sign(p) * u[p % 3];
                        for pq in p..6 {
                            let sq = slot_sign(pq) * u[pq % 3];
                            let delta = if p % 3 == pq % 3 { 1.0 } else { 0.0 };
                            let d2r = slot_sign(p) * slot_sign(pq) * (delta - u[p % 3] * u[pq % 3])
                                / pair.r;
                            role.add(
                                x,
                                slots[p],
                                slots[pq],
                                w * (p2rr * sp * sq + p1r * d2r),
                            );
                        }
                    }
                    // local (r) x dense (CN), both orderings covered by the
                    // full dense sweep; the diagonal carries its explicit 2.
                    for p in 0..6 {
                        let sp = slot_sign(p) * u[p % 3];
                        if sp == 0.0 {
                            continue;
                        }
                        for (cb, &b_at) in centers.iter().enumerate() {
                            let coef = w * p2rc[cb] * sp;
                            if coef.abs() <= TINY {
                                continue;
                            }
                            for z in 0..ndim {
                                let g = covcn.grad[b_at][z];
                                if g != 0.0 {
                                    let diag = if z == slots[p] { 2.0 } else { 1.0 };
                                    role.add(x, slots[p], z, diag * coef * g);
                                }
                            }
                        }
                    }
                    // dense x dense weights (folded after the walk).
                    for (cb, &b_at) in centers.iter().enumerate() {
                        w_c2[x * nat + b_at] += w * p1c[cb];
                        for (cc, &c_at) in centers.iter().enumerate() {
                            w_cc[(x * nat + b_at) * nat + c_at] += w * p2cc[cb][cc];
                        }
                    }
                }
            }
            // ---- K-fold: dq^y_A K^x_AB dq^z_B ----------------------------
            // K^x = d(r)-part (local) + covCN-part (dense).
            let q1r = [
                [g1 * c6p(2, 0, 0, 0), g1 * c6p(1, 0, 1, 0)],
                [g1 * c6p(1, 0, 1, 0), g1 * c6p(0, 0, 2, 0)],
            ];
            let q1c: [[[f64; 2]; 2]; 2] = [
                [
                    [g0 * c6p(2, 1, 0, 0), g0 * c6p(2, 0, 0, 1)],
                    [g0 * c6p(1, 1, 1, 0), g0 * c6p(1, 0, 1, 1)],
                ],
                [
                    [g0 * c6p(1, 1, 1, 0), g0 * c6p(1, 0, 1, 1)],
                    [g0 * c6p(0, 1, 2, 0), g0 * c6p(0, 0, 2, 1)],
                ],
            ];
            for y in 0..ndim {
                let dy = [dq_at[y][i], dq_at[y][j]];
                if dy[0].abs().max(dy[1].abs()) <= TINY {
                    continue;
                }
                for z in y..ndim {
                    let dz = [dq_at[z][i], dq_at[z][j]];
                    // The role entry is the unordered {y,z} value
                    // dq^y K dq^z; K is symmetric in (A,B), so the plain
                    // product suffices for both orderings.
                    let mut qq = [[0.0_f64; 2]; 2];
                    let mut any = false;
                    for a in 0..2 {
                        for b in 0..2 {
                            qq[a][b] = dy[a] * dz[b];
                            if qq[a][b] != 0.0 {
                                any = true;
                            }
                        }
                    }
                    if !any {
                        continue;
                    }
                    // local x
                    for p in 0..6 {
                        let sp = slot_sign(p) * u[p % 3];
                        if sp == 0.0 {
                            continue;
                        }
                        let mut v = 0.0;
                        for a in 0..2 {
                            for b in 0..2 {
                                v += qq[a][b] * q1r[a][b] * sp;
                            }
                        }
                        role.add(slots[p], y, z, v);
                    }
                    // dense x via covCN gradients
                    for (cg, &g_at) in centers.iter().enumerate() {
                        let mut coef = 0.0;
                        for a in 0..2 {
                            for b in 0..2 {
                                coef += qq[a][b] * q1c[a][b][cg];
                            }
                        }
                        if coef.abs() <= TINY {
                            continue;
                        }
                        for x in 0..ndim {
                            let g = covcn.grad[g_at][x];
                            if g != 0.0 {
                                role.add(x, y, z, coef * g);
                            }
                        }
                    }
                }
            }
            // ---- K' dense atom tensor ------------------------------------
            let p3 = [
                g0 * c6p(3, 0, 0, 0),
                g0 * c6p(2, 0, 1, 0),
                g0 * c6p(1, 0, 2, 0),
                g0 * c6p(0, 0, 3, 0),
            ];
            for (na, &aa) in centers.iter().enumerate() {
                for (nb, &ab) in centers.iter().enumerate() {
                    for (nc, &ac) in centers.iter().enumerate() {
                        // p3 is indexed by how many of the three charge slots
                        // hit center j; partial derivatives commute, so the
                        // ordered fill is automatically symmetric.
                        let nj_count = na + nb + nc;
                        kp3_dense[(aa * nat + ab) * nat + ac] += p3[nj_count];
                    }
                }
            }
        }
        // Three-body (ATM) charge response, sharing the accumulators the pair
        // walk just filled: its dense-CN V-folds land in `w_c2` / `w_cc` and
        // its third charge derivative in `kp3_dense`, all folded below.
        add_d4_atm_charge_response(
            system,
            model,
            electronic,
            d4_opts,
            &covcn,
            &dq_at,
            &mut role,
            &mut w_c2,
            &mut w_cc,
            &mut kp3_dense,
        )?;
        // Fold the dense-CN V-fold accumulators.
        for x in 0..ndim {
            for b_at in 0..nat {
                let w = w_c2[x * nat + b_at];
                if w.abs() > TINY {
                    let h = &covcn.hess[b_at];
                    for y in 0..ndim {
                        for z in y..ndim {
                            role.add(x, y, z, w * h[y * ndim + z]);
                        }
                    }
                }
                for c_at in 0..nat {
                    let w2v = w_cc[(x * nat + b_at) * nat + c_at];
                    if w2v.abs() <= TINY {
                        continue;
                    }
                    let gb = &covcn.grad[b_at];
                    let gc = &covcn.grad[c_at];
                    // The accumulator holds ORDERED (b, c) weights of the
                    // symmetric d2C6/dCN_b dCN_c, so with the ordered double
                    // loop over (b_at, c_at) each unordered {y, z} entry
                    // takes the single product and the diagonal needs no
                    // extra factor.
                    for y in 0..ndim {
                        if gb[y] == 0.0 {
                            continue;
                        }
                        for z in y..ndim {
                            role.add(x, y, z, w2v * gb[y] * gc[z]);
                        }
                    }
                }
            }
        }
        // Pre-contract K' for the final pass: t[(a, b)][C] =
        // sum_AB kp3[A][B][C] dq^a_A dq^b_B.
        for a in 0..ndim {
            for b in 0..ndim {
                for big_a in 0..nat {
                    let da = dq_at[a][big_a];
                    if da.abs() <= TINY {
                        continue;
                    }
                    for big_b in 0..nat {
                        let db = dq_at[b][big_b];
                        if db.abs() <= TINY {
                            continue;
                        }
                        let base = (big_a * nat + big_b) * nat;
                        let dst = (a * ndim + b) * nat;
                        for big_c in 0..nat {
                            kp3_ab[dst + big_c] += kp3_dense[base + big_c] * da * db;
                        }
                    }
                }
            }
        }
        Some((dq_at, kp3_ab))
    } else {
        None
    };

    // ---- dense MO machinery ------------------------------------------------
    let nocc = ctx.occupied.len();
    let nmo = ctx.mos.cols();
    // Occupied-column blocks of U^x and the MO responses C^x (occ columns).
    let pu: Vec<Matrix> = (0..ndim)
        .map(|x| {
            let mut m = Matrix::zeros(nmo, nocc);
            for (col, &i) in ctx.occupied.iter().enumerate() {
                for p in 0..nmo {
                    m[(p, col)] = ctx.u[x][(p, i)];
                }
            }
            m
        })
        .collect();
    // A^x_MO = MO transform of (h_eff^x - fold(K m^x, S) [+ F_AES[M^x]]).
    //
    // With an AES-enabled reference the AES-induced response Fock joins the
    // charge-kernel fold. Two halves ride in on one matrix ON PURPOSE, because
    // both are contracted with the SAME `Tr(d2P^{yz} .)` under the SAME role
    // assignment (see `aes_response3`'s class table):
    //   * F_AES[m_metric^x] is the AES half of the EXPLICIT Fock derivative
    //     (the metric multipole response induces an AES potential exactly as
    //     the metric charge response induces `K m^x`), completing class (VI);
    //   * F_AES[d_orb^x] is the AES `L_CCC` term `2 Q[Delta^{yz}, delta^x]`,
    //     the analogue of the SCC `(K d^x) . D^{yz}` fold below.
    // Their sum is the stored total-response Fock, so no split is needed.
    let a_mo: Vec<Matrix> = (0..ndim)
        .map(|x| {
            let mut a = ctx.h_eff_deriv[x].clone();
            for (mu, ao_mu) in basis.aos.iter().enumerate() {
                for nu in 0..nao {
                    let ao_nu = &basis.aos[nu];
                    let fold = 0.5
                        * (km[x][ao_mu.shell_index] + km[x][ao_nu.shell_index])
                        * overlap[(mu, nu)];
                    a[(mu, nu)] -= fold;
                }
            }
            if let Some(focks) = ctx.aes_response_focks.as_ref() {
                for mu in 0..nao {
                    for nu in 0..nao {
                        a[(mu, nu)] += focks[x][(mu, nu)];
                    }
                }
            }
            mo_transform(&ctx.mos, &a)
        })
        .collect();
    // AO responses of the occupied MO columns and their S-products, for the
    // D^{yz} shell traces.
    let cx_occ: Vec<Matrix> = (0..ndim)
        .map(|x| {
            let full = mat_mul(&ctx.mos, &ctx.u[x]);
            let mut m = Matrix::zeros(nao, nocc);
            for (col, &i) in ctx.occupied.iter().enumerate() {
                for mu in 0..nao {
                    m[(mu, col)] = full[(mu, i)];
                }
            }
            m
        })
        .collect();
    let s_cx: Vec<Matrix> = (0..ndim).map(|x| mat_mul(overlap, &cx_occ[x])).collect();
    let occ_n: Vec<f64> = ctx.occupied.iter().map(|&i| ctx.occupations[i]).collect();
    let occ_ne: Vec<f64> = ctx
        .occupied
        .iter()
        .map(|&i| ctx.occupations[i] * ctx.eps[i])
        .collect();
    // trace2(M, w; y, z) = sum_i w_i [(PU^y^T M PU^z)_ii + (PU^z^T M PU^y)_ii]
    let trace2 = |m: &Matrix, w: &[f64], y: usize, z: usize| -> f64 {
        let my = mat_mul(m, &pu[z]);
        let mz = mat_mul(m, &pu[y]);
        let mut acc = 0.0;
        for col in 0..nocc {
            let mut t1 = 0.0;
            let mut t2v = 0.0;
            for p in 0..nmo {
                t1 += pu[y][(p, col)] * my[(p, col)];
                t2v += pu[z][(p, col)] * mz[(p, col)];
            }
            acc += w[col] * (t1 + t2v);
        }
        acc
    };
    // D^{yz}_l = -rho_l(d2P^{yz}, S).
    let d2q = |y: usize, z: usize| -> Vec<f64> {
        let mut out = vec![0.0_f64; nsh];
        for col in 0..nocc {
            let n_i = occ_n[col];
            for mu in 0..nao {
                let l = basis.aos[mu].shell_index;
                out[l] -= n_i
                    * (cx_occ[y][(mu, col)] * s_cx[z][(mu, col)]
                        + cx_occ[z][(mu, col)] * s_cx[y][(mu, col)]);
            }
        }
        out
    };
    // Lambda-folds. lam_fold(x; B) = -sum_ij Lambda^x_ij B_ij over the
    // occupied block of B (MO indices mapped through ctx.occupied).
    let lam_fold = |x: usize, bmat: &Matrix| -> f64 {
        let mut acc = 0.0;
        for (ii, &i) in ctx.occupied.iter().enumerate() {
            for (jj, &j) in ctx.occupied.iter().enumerate() {
                acc -= ctx.lambda_resp[x][(ii, jj)] * bmat[(i, j)];
            }
        }
        acc
    };

    for y in 0..ndim {
        for z in y..ndim {
            let dq2 = d2q(y, z);
            // U^y^T U^z + U^z^T U^y (for the T3 Lambda fold; S_MO = I).
            let uyz = {
                let mut m = mat_mul_transposed(&ctx.u[y], &ctx.u[z]);
                let m2m = mat_mul_transposed(&ctx.u[z], &ctx.u[y]);
                for p in 0..nmo {
                    for r in 0..nmo {
                        m[(p, r)] += m2m[(p, r)];
                    }
                }
                m
            };
            for x in 0..ndim {
                let mut v = 0.0;
                // T2-CC.
                v += trace2(&a_mo[x], &occ_n, y, z) - trace2(&ctx.s_mo[x], &occ_ne, y, z);
                v += dot(&d_orb[y], &gd[x * ndim + z]);
                for l in 0..nsh {
                    v += kprime[l] * d_orb[y][l] * d_orb[z][l] * ctx.m_metric[x][l];
                }
                v += dot(&kd[y], n_slice(z, x)) + dot(&kd[z], n_slice(y, x));
                // T3: charge-kernel second-variation fold and Lambda fold.
                v += dot(&kd[x], &dq2);
                v += lam_fold(x, &uyz);
                role.add(x, y, z, v);
            }
        }
    }

    // ---- AES moment-response cross terms ----------------------------------
    if include_aes {
        super::aes_response3::add_aes_response_third(
            system, model, electronic, &ctx, &mut role, sink,
        )?;
    }

    // ---- final combination pass -------------------------------------------
    for a in 0..ndim {
        for b in a..ndim {
            for c in b..ndim {
                let mut v = role.get(a, b, c) + role.get(b, a, c) + role.get(c, a, b);
                // Fully symmetric single terms: K'[m,m,m] and K'[d,d,d].
                for l in 0..nsh {
                    v += kprime[l]
                        * (ctx.m_metric[a][l] * ctx.m_metric[b][l] * ctx.m_metric[c][l]
                            + d_orb[a][l] * d_orb[b][l] * d_orb[c][l]);
                }
                // D4 K' triple contraction (pre-contracted over two response
                // slots; the tensor is fully symmetric, so the slot
                // assignment is arbitrary). The FULL dq = d + m enters, which
                // realizes all four {mmm, dmm, ddm, ddd} classes at once.
                if let Some((dq_at, kp3_ab)) = &d4_kp3 {
                    let base = (a * ndim + b) * nat;
                    let mut kv = 0.0;
                    for big_c in 0..nat {
                        kv += kp3_ab[base + big_c] * dq_at[c][big_c];
                    }
                    v += kv;
                }
                // T2-CLambda: all six role assignments (x explicit; y carries
                // C^y; z carries Lambda^z).
                for (x, y, z) in [
                    (a, b, c),
                    (a, c, b),
                    (b, a, c),
                    (b, c, a),
                    (c, a, b),
                    (c, b, a),
                ] {
                    let sy = &ctx.s_mo[x];
                    // B = U^y^T S^x_MO + S^x_MO U^y
                    let mut bmat = mat_mul_transposed(&ctx.u[y], sy);
                    let sb = mat_mul(sy, &ctx.u[y]);
                    for p in 0..nmo {
                        for r in 0..nmo {
                            bmat[(p, r)] += sb[(p, r)];
                        }
                    }
                    v += lam_fold(z, &bmat);
                }
                sink.add_sym(a, b, c, v);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// D4 three-body (ATM) charge response
// ---------------------------------------------------------------------------
//
// The three-body energy of one triple is
//
//     E_T = W(R_ij, R_ik, R_jk) * C9,      C9 = sqrt(C6_ij C6_ik C6_jk)
//
// with `W` the s9-scaled angular x damping x cutoff-switch factor (PURELY
// geometric) and `C9` the ONLY charge-dependent factor. Every ATM
// charge-response class is therefore `W^(geometry) x (a charge / covCN
// derivative of C9)` — the pair section's structure with `C6 -> C9` and the
// two-center six-slot pair walk replaced by the three-center nine-slot triple
// walk. The class decomposition, in the `role.add(x; y, z)` convention:
//
// * **V-fold** `sum_A dq^x_A d^3E/dq_A dy dz`, split by how many of `(y, z)`
//   act through the DENSE covCN chain:
//   `W_{,yz} C9_{,qA}` (local x local), `W_{,y} C9_{,qA cnB}` (local x dense,
//   both orderings — the `y == z` diagonal therefore carries the explicit
//   factor 2 the pair section documents), `W C9_{,qA cnB cnC}` (dense x
//   dense) and `W C9_{,qA cnB}` against the covCN HESSIAN.
// * **K-fold** `dq^y_A [d^3E/dq_A dq_B dx] dq^z_B`, with the geometry index
//   either local (`W_{,x} C9_{,qA qB}`) or dense (`W C9_{,qA qB cnG}`).
// * **K'** `d^3E/dq_A dq_B dq_C = W C9_{,qA qB qC}`, which rides into the pair
//   section's `kp3_dense` accumulator and needs no fold of its own.
//
// Classes that need NOTHING here, and why: the `V^x` cross terms
// (`v1 . n^{x,z}`, `v1 . m2^{yz}`) already carry ATM because the production
// `hessian::d4_atomic_potential_derivatives` differentiates the three-body
// potential too; the K-folds against the second charge variations and the
// `A^x` / `A^{yz}` kernel folds already carry ATM because
// `add_d4_charge_response_kernel` builds `d^2E_D4/dq^2` with the three-body
// term included. Both are the SAME production objects the analytic Hessian
// uses, which is what makes this tensor its exact derivative.
//
// COST: the triple walk deposits ONLY into accumulators indexed by the
// triple's own three atoms and nine slots — there is no loop over atoms or
// over the `3N` coordinates inside it — so the per-triple work is O(1) and
// every `ndim`-sized contraction happens once, after the walk. The walk
// itself is the usual O(N^3) triple walk.

/// Slot of one center's C6 weight partial `(nq, ncn)` inside a
/// [`D4_PAIR_PARTIAL_STRIDE`] block.
///
/// [`D4_CENTER_PARTIAL_NONE`] marks the combinations the third-order reference
/// weights deliberately do not carry — the pure third covCN derivative, whose
/// chain belongs to the FROZEN-charge block in [`super::classical`]. It is
/// only ever reachable from a third derivative whose three indices are ALL
/// coordination numbers, and no class assembled here has one.
#[inline]
fn d4_center_partial(nq: usize, ncn: usize) -> usize {
    match (nq, ncn) {
        (0, 0) => 0,
        (1, 0) => 1,
        (2, 0) => 2,
        (3, 0) => 3,
        (0, 1) => 4,
        (1, 1) => 5,
        (2, 1) => 6,
        (0, 2) => 7,
        (1, 2) => 8,
        _ => D4_CENTER_PARTIAL_NONE,
    }
}

const D4_CENTER_PARTIAL_COUNT: usize = 9;
const D4_CENTER_PARTIAL_NONE: usize = D4_CENTER_PARTIAL_COUNT;
const D4_PAIR_PARTIAL_STRIDE: usize = D4_CENTER_PARTIAL_COUNT * D4_CENTER_PARTIAL_COUNT;

/// The `(nq, ncn)` center partials [`D4ReferenceWeight3`] carries, in slot
/// order.
const D4_CENTER_PARTIALS: [(usize, usize); D4_CENTER_PARTIAL_COUNT] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (0, 1),
    (1, 1),
    (2, 1),
    (0, 2),
    (1, 2),
];

/// `d^(nq+ncn) w / dq^nq dCN^ncn` of one reference weight. The weight
/// FACTORIZES as `gwk(CN) zeta(q)`, so every mixed partial is a plain product
/// and [`crate::d4_reference::D4ReferenceWeight3`] stores them directly.
#[inline]
fn d4_weight_partial(w: &crate::d4_reference::D4ReferenceWeight3, nq: usize, ncn: usize) -> f64 {
    match (nq, ncn) {
        (0, 0) => w.w,
        (1, 0) => w.dq,
        (2, 0) => w.dq2,
        (3, 0) => w.dq3,
        (0, 1) => w.dcn,
        (1, 1) => w.dq_dcn,
        (2, 1) => w.dq2_dcn,
        (0, 2) => w.dcn2,
        (1, 2) => w.dq_dcn2,
        _ => 0.0,
    }
}

/// All mixed `(q, covCN)` partials of `C6_ab` up to total order three, for
/// every ORDERED pair of atoms: `out[(a * nat + b) * D4_PAIR_PARTIAL_STRIDE +
/// slot_a * D4_CENTER_PARTIAL_COUNT + slot_b]`.
///
/// Built once per assembly (the triple walk then only reads it), from the same
/// [`crate::d4_reference::d4_reference_weights3`] factorization the pair
/// section's `c6p` closure contracts.
fn d4_pair_c6_partials(zs: &[u8], charges: &[f64], covcn: &[f64]) -> Result<Vec<f64>> {
    let nat = zs.len();
    if charges.len() != nat || covcn.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "D4 ATM charge-response partial table dimension mismatch".to_string(),
        ));
    }
    // Per-atom, per-reference table of the nine center partials.
    let mut center: Vec<Vec<[f64; D4_CENTER_PARTIAL_COUNT]>> = Vec::with_capacity(nat);
    for a in 0..nat {
        let weights = crate::d4_reference::d4_reference_weights3(zs[a], charges[a], covcn[a])?;
        let nref = crate::d4_reference::d4_reference_count(zs[a]);
        let mut rows = vec![[0.0_f64; D4_CENTER_PARTIAL_COUNT]; nref + 1];
        for (ir, row) in rows.iter_mut().enumerate().skip(1) {
            for (slot, &(nq, ncn)) in D4_CENTER_PARTIALS.iter().enumerate() {
                row[slot] = d4_weight_partial(&weights[ir], nq, ncn);
            }
        }
        center.push(rows);
    }
    let order: [usize; D4_CENTER_PARTIAL_COUNT] =
        std::array::from_fn(|slot| D4_CENTER_PARTIALS[slot].0 + D4_CENTER_PARTIALS[slot].1);
    let mut out = vec![0.0_f64; nat * nat * D4_PAIR_PARTIAL_STRIDE];
    for a in 0..nat {
        for b in 0..nat {
            if a == b {
                continue;
            }
            let base = (a * nat + b) * D4_PAIR_PARTIAL_STRIDE;
            for ir in 1..center[a].len() {
                for jr in 1..center[b].len() {
                    let c6 = crate::d4_reference::d4_reference_c6(zs[a], ir, zs[b], jr);
                    if c6 == 0.0 {
                        continue;
                    }
                    for sa in 0..D4_CENTER_PARTIAL_COUNT {
                        let wa = center[a][ir][sa];
                        if wa == 0.0 {
                            continue;
                        }
                        let wac6 = wa * c6;
                        for sb in 0..D4_CENTER_PARTIAL_COUNT {
                            if order[sa] + order[sb] > 3 {
                                continue;
                            }
                            out[base + sa * D4_CENTER_PARTIAL_COUNT + sb] +=
                                wac6 * center[b][jr][sb];
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Third-order jet of `C9 = sqrt(C6_ij C6_ik C6_jk)` in the six variables
/// `(q_i, q_j, q_k, covCN_i, covCN_j, covCN_k)` — charges at indices `0..3`,
/// coordination numbers at `3..6`.
///
/// Entries whose three indices are ALL coordination numbers are left `NaN` ON
/// PURPOSE: they would need the pure third covCN derivative of the reference
/// weight, which [`crate::d4_reference::D4ReferenceWeight3`] deliberately does
/// not carry (that chain is the frozen-charge block's). Every class assembled
/// from this jet has at least one charge index, so a `NaN` reaching the tensor
/// means a class was misrouted rather than silently truncated.
struct AtmC9Jet {
    value: f64,
    grad: [f64; 6],
    hess: [[f64; 6]; 6],
    third: [[[f64; 6]; 6]; 6],
}

/// Build [`AtmC9Jet`] for one triple from the ordered-pair partial table.
///
/// `C9` is a product of three pair `C6`s under a square root, so the jet comes
/// from the LOG derivatives: with `L = ln C9 = 1/2 sum_S ln S` over the three
/// pair `C6`s,
///
/// ```text
/// C9_v    = C9 L_v
/// C9_vw   = C9 (L_vw + L_v L_w)
/// C9_vwu  = C9 (L_vwu + L_vw L_u + L_vu L_w + L_wu L_v + L_v L_w L_u)
/// L_v     = 1/2 sum_S S_v / S
/// L_vw    = 1/2 sum_S (S_vw / S - S_v S_w / S^2)
/// L_vwu   = 1/2 sum_S (S_vwu / S - (S_vw S_u + S_vu S_w + S_wu S_v) / S^2
///                      + 2 S_v S_w S_u / S^3)
/// ```
///
/// Each `S` depends on only FOUR of the six variables (its own two centers),
/// so a derivative index on the third center kills it outright.
///
/// `None` when any pair `C6` is non-positive — the same skip the production
/// three-body kernels apply to `root.value <= TINY`.
fn atm_c9_jet(centers: [usize; 3], nat: usize, partials: &[f64]) -> Option<AtmC9Jet> {
    /// Local center indices of the three pair `C6`s (`ij`, `ik`, `jk`).
    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    let sderiv = |s: usize, vars: &[usize]| -> f64 {
        let (ca, cb) = PAIRS[s];
        let (mut nqa, mut ncna, mut nqb, mut ncnb) = (0usize, 0usize, 0usize, 0usize);
        for &v in vars {
            let center = v % 3;
            let is_cn = v >= 3;
            if center == ca {
                if is_cn {
                    ncna += 1;
                } else {
                    nqa += 1;
                }
            } else if center == cb {
                if is_cn {
                    ncnb += 1;
                } else {
                    nqb += 1;
                }
            } else {
                return 0.0;
            }
        }
        let (sa, sb) = (d4_center_partial(nqa, ncna), d4_center_partial(nqb, ncnb));
        if sa == D4_CENTER_PARTIAL_NONE || sb == D4_CENTER_PARTIAL_NONE {
            // Only reachable from an all-covCN third derivative; poison it so
            // a misrouted class is loud instead of quietly truncated.
            return f64::NAN;
        }
        partials[(centers[ca] * nat + centers[cb]) * D4_PAIR_PARTIAL_STRIDE
            + sa * D4_CENTER_PARTIAL_COUNT
            + sb]
    };
    let mut inv = [0.0_f64; 3];
    let mut product = 1.0_f64;
    for (s, slot) in inv.iter_mut().enumerate() {
        let v = sderiv(s, &[]);
        if !(v > 0.0) || !v.is_finite() {
            return None;
        }
        *slot = 1.0 / v;
        product *= v;
    }
    let value = product.sqrt();
    // First and second derivatives of each pair C6 in the six variables.
    let mut d1 = [[0.0_f64; 6]; 3];
    let mut d2 = [[[0.0_f64; 6]; 6]; 3];
    for s in 0..3 {
        for v in 0..6 {
            d1[s][v] = sderiv(s, &[v]);
            for w in v..6 {
                let t = sderiv(s, &[v, w]);
                d2[s][v][w] = t;
                d2[s][w][v] = t;
            }
        }
    }
    let mut l1 = [0.0_f64; 6];
    for (v, slot) in l1.iter_mut().enumerate() {
        let mut acc = 0.0;
        for s in 0..3 {
            acc += d1[s][v] * inv[s];
        }
        *slot = 0.5 * acc;
    }
    let mut l2 = [[0.0_f64; 6]; 6];
    for v in 0..6 {
        for w in v..6 {
            let mut acc = 0.0;
            for s in 0..3 {
                acc += d2[s][v][w] * inv[s] - d1[s][v] * d1[s][w] * inv[s] * inv[s];
            }
            l2[v][w] = 0.5 * acc;
            l2[w][v] = l2[v][w];
        }
    }
    let mut grad = [0.0_f64; 6];
    for (v, slot) in grad.iter_mut().enumerate() {
        *slot = value * l1[v];
    }
    let mut hess = [[0.0_f64; 6]; 6];
    for v in 0..6 {
        for w in v..6 {
            let t = value * (l2[v][w] + l1[v] * l1[w]);
            hess[v][w] = t;
            hess[w][v] = t;
        }
    }
    let mut third = [[[f64::NAN; 6]; 6]; 6];
    for v in 0..6 {
        for w in v..6 {
            for u in w..6 {
                if v >= 3 && w >= 3 && u >= 3 {
                    // Pure covCN: needs the third CN derivative of the
                    // reference weight, which is the frozen-charge block's
                    // chain. Left NaN (see the type doc).
                    continue;
                }
                let mut acc = 0.0;
                for s in 0..3 {
                    let s3 = sderiv(s, &[v, w, u]);
                    let i1 = inv[s];
                    let i2 = i1 * i1;
                    acc += s3 * i1
                        - (d2[s][v][w] * d1[s][u]
                            + d2[s][v][u] * d1[s][w]
                            + d2[s][w][u] * d1[s][v])
                            * i2
                        + 2.0 * d1[s][v] * d1[s][w] * d1[s][u] * i2 * i1;
                }
                let t = value
                    * (0.5 * acc
                        + l2[v][w] * l1[u]
                        + l2[v][u] * l1[w]
                        + l2[w][u] * l1[v]
                        + l1[v] * l1[w] * l1[u]);
                for (p, q, r) in [
                    (v, w, u),
                    (v, u, w),
                    (w, v, u),
                    (w, u, v),
                    (u, v, w),
                    (u, w, v),
                ] {
                    third[p][q][r] = t;
                }
            }
        }
    }
    Some(AtmC9Jet {
        value,
        grad,
        hess,
        third,
    })
}

/// Cartesian slots of a triple, atom `i` first.
fn triple_slots(i: usize, j: usize, k: usize) -> [usize; 9] {
    [
        3 * i,
        3 * i + 1,
        3 * i + 2,
        3 * j,
        3 * j + 1,
        3 * j + 2,
        3 * k,
        3 * k + 1,
        3 * k + 2,
    ]
}

/// The V-, K- and K'-classes of the DFT-D4 THREE-BODY (ATM) charge response;
/// see the section comment above for the class decomposition.
///
/// Shares the pair section's accumulators wherever the fold is identical
/// (`w_c2` against the covCN Hessian, `w_cc` against the covCN gradient pair,
/// `kp3_dense` for the third charge derivative), so no dense object is folded
/// twice.
#[allow(clippy::too_many_arguments)]
fn add_d4_atm_charge_response(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    d4: crate::dispersion::D4Options,
    covcn: &super::classical::CnThirdData,
    dq_at: &[Vec<f64>],
    role: &mut RoleSplit,
    w_c2: &mut [f64],
    w_cc: &mut [f64],
    kp3_dense: &mut [f64],
) -> Result<()> {
    use crate::cutoff::{all_center_neighbors, SmoothCutoff};
    let _profile = crate::profile::scope("third_derivatives.electronic.response.d4_atm");
    let s9 = model.params.required_global("s9")?;
    let nat = system.atoms.len();
    if s9.abs() <= 1.0e-16 || nat < 3 || !d4.atm_enabled {
        return Ok(());
    }
    let ndim = 3 * nat;
    let npack = ndim * (ndim + 1) / 2;
    let local_len = nat.checked_mul(npack).ok_or_else(|| {
        Gfn2Error::InvalidInput("D4 ATM charge-response buffer overflow".to_string())
    })?;
    if local_len > MAX_CHAIN_BUFFER {
        return Err(Gfn2Error::InvalidInput(format!(
            "the D4 three-body charge response needs {local_len} doubles for its per-atom \
             slot-pair accumulator (nat = {nat}); the experimental assembly caps it at \
             {MAX_CHAIN_BUFFER}"
        )));
    }
    let zs: Vec<u8> = system.atoms.iter().map(|atom| atom.z).collect();
    let partials = d4_pair_c6_partials(&zs, &electronic.atomic_charges, &covcn.values)?;

    // Accumulators, all indexed by ATOM (and, for the local blocks, by the
    // global Cartesian slot) so the triple walk never touches a 3N loop.
    // v_loc[A][sym_pack(y, z)]      W_{,yz} C9_{,qA}
    let mut v_loc = vec![0.0_f64; local_len];
    // v_ld[(A, B)][y]               W_{,y} C9_{,qA cnB}
    let mut v_ld = vec![0.0_f64; nat * nat * ndim];
    // v_cc[(A, B, C)]               W C9_{,qA cnB cnC}
    let mut v_cc = vec![0.0_f64; nat * nat * nat];
    // v_h[(A, B)]                   W C9_{,qA cnB}  (against the covCN Hessian)
    let mut v_h = vec![0.0_f64; nat * nat];
    // k_loc[(A, B)][x]              W_{,x} C9_{,qA qB}
    let mut k_loc = vec![0.0_f64; nat * nat * ndim];
    // k_cn[(A, B, G)]               W C9_{,qA qB cnG}
    let mut k_cn = vec![0.0_f64; nat * nat * nat];

    // ---- triple walk (the enumeration of `classical::add_d4_atm_third`) ----
    let cutoff = crate::hessian::d4_atm_hessian_cutoff(d4.atm_cutoff);
    let no_cutoff_molecule = cutoff <= 0.0 || !cutoff.is_finite();
    let smoothing = d4.atm_smoothing.max(0.0);
    let sw = if no_cutoff_molecule || smoothing <= 0.0 {
        None
    } else {
        Some(SmoothCutoff::new(cutoff, smoothing)?)
    };
    let cutoff2 = if no_cutoff_molecule {
        f64::INFINITY
    } else {
        cutoff * cutoff
    };
    let a1 = model.params.required_global("a1")?;
    let a2 = model.params.required_global("a2")?;
    let alp3 = d4.atm_damping_exponent / 3.0;
    let all_neigh = all_center_neighbors(system, cutoff)?;
    let mut r0_pair = vec![0.0_f64; nat * nat];
    for i in 0..nat {
        let ri = crate::d4_reference::d4_r4r2_atom(zs[i])?;
        for j in 0..nat {
            let rj = crate::d4_reference::d4_r4r2_atom(zs[j])?;
            r0_pair[i * nat + j] = a1 * (3.0 * ri * rj).sqrt() + a2;
        }
    }
    for i in 0..nat {
        let mut neigh = Vec::new();
        for n in &all_neigh[i] {
            if n.r2 > cutoff2 || n.r2 <= DIST_EPS * DIST_EPS {
                continue;
            }
            if sw.map(|s| s.value(n.r)).unwrap_or(1.0) <= 0.0 {
                continue;
            }
            neigh.push(*n);
        }
        for a_idx in 0..neigh.len() {
            let n_j = neigh[a_idx];
            for n_k in neigh.iter().skip(a_idx + 1) {
                if n_j.atom == n_k.atom {
                    continue;
                }
                let vjk = n_k.dr - n_j.dr;
                let r2jk = vjk.norm2();
                if r2jk > cutoff2 || r2jk <= DIST_EPS * DIST_EPS {
                    continue;
                }
                let rjk = r2jk.sqrt();
                if sw.map(|s| s.value(rjk)).unwrap_or(1.0) <= 0.0 {
                    continue;
                }
                let (j, k) = (n_j.atom, n_k.atom);
                // W: the whole geometric factor. Evaluated with the SAME
                // expression tree the frozen-charge block differentiates, but
                // in the THREE-wide internal space of the triple's distances
                // (39 doubles per op instead of the nine-wide Cartesian
                // space's 819), then composed onto the nine Cartesian slots
                // through the closed-form distance chain. Only the value,
                // gradient and Hessian of W are ever needed: the third
                // derivative of the ATM energy that this block assembles
                // always spends at least one index on a charge.
                let (pi, pj, pk) = (
                    system.atoms[i].position,
                    system.atoms[j].position,
                    system.atoms[k].position,
                );
                let rij_int = Local3::<3>::var(0, n_j.r);
                let rik_int = Local3::<3>::var(1, n_k.r);
                let rjk_int = Local3::<3>::var(2, rjk);
                let smooth_int = sw.map(|s| {
                    super::classical::smooth_switch_local3(s, n_j.r, &rij_int)
                        .mul(&super::classical::smooth_switch_local3(s, n_k.r, &rik_int))
                        .mul(&super::classical::smooth_switch_local3(s, rjk, &rjk_int))
                });
                let w_int = super::classical::d4_atm_distance_factor(
                    s9,
                    alp3,
                    r0_pair[i * nat + j],
                    r0_pair[i * nat + k],
                    r0_pair[j * nat + k],
                    &rij_int,
                    &rik_int,
                    &rjk_int,
                    smooth_int.as_ref(),
                );
                // Screen on the INTERNAL jet, before paying for the Cartesian
                // composition or the C9 jet: the distance -> Cartesian chain is
                // linear in W's internal derivatives, so a triple the damping
                // has crushed here contributes nothing there either.
                if w_int.value.abs() <= TINY
                    && w_int.grad.iter().all(|v| v.abs() <= TINY)
                    && w_int.hess.iter().flatten().all(|v| v.abs() <= TINY)
                {
                    continue;
                }
                let c9 = match atm_c9_jet([i, j, k], nat, &partials) {
                    Some(jet) => jet,
                    None => continue,
                };
                // The same `root.value <= TINY` skip the production three-body
                // kernels apply (`classical::add_d4_atm_third`,
                // `hessian::cphf_gamma::add_d4_atm_charge_energy`).
                if c9.value <= TINY {
                    continue;
                }
                let w = super::classical::compose_distance_hess(
                    &w_int,
                    &[
                        &super::classical::distance_cart2::<9>(pi, pj, 0, 3),
                        &super::classical::distance_cart2::<9>(pi, pk, 0, 6),
                        &super::classical::distance_cart2::<9>(pj, pk, 3, 6),
                    ],
                );
                let slots = triple_slots(i, j, k);
                let cen = [i, j, k];
                // ---- V-fold -------------------------------------------------
                for (a, &aa) in cen.iter().enumerate() {
                    let fq = c9.grad[a];
                    if fq != 0.0 {
                        let base = aa * npack;
                        for p in 0..9 {
                            for q in p..9 {
                                let v = w.hess[p][q] * fq;
                                if v != 0.0 {
                                    v_loc[base + sym_pack(slots[p], slots[q])] += v;
                                }
                            }
                        }
                    }
                    for (b, &bb) in cen.iter().enumerate() {
                        let fqc = c9.hess[a][3 + b];
                        if fqc != 0.0 {
                            let dst = (aa * nat + bb) * ndim;
                            for p in 0..9 {
                                let g = w.grad[p];
                                if g != 0.0 {
                                    v_ld[dst + slots[p]] += g * fqc;
                                }
                            }
                            v_h[aa * nat + bb] += w.value * fqc;
                        }
                        for (c, &cc) in cen.iter().enumerate() {
                            let fqcc = c9.third[a][3 + b][3 + c];
                            if fqcc != 0.0 {
                                v_cc[(aa * nat + bb) * nat + cc] += w.value * fqcc;
                            }
                        }
                    }
                }
                // ---- K-fold and K' -----------------------------------------
                for (a, &aa) in cen.iter().enumerate() {
                    for (b, &bb) in cen.iter().enumerate() {
                        let fqq = c9.hess[a][b];
                        if fqq != 0.0 {
                            let dst = (aa * nat + bb) * ndim;
                            for p in 0..9 {
                                let g = w.grad[p];
                                if g != 0.0 {
                                    k_loc[dst + slots[p]] += g * fqq;
                                }
                            }
                        }
                        for (g, &gg) in cen.iter().enumerate() {
                            let fqqc = c9.third[a][b][3 + g];
                            if fqqc != 0.0 {
                                k_cn[(aa * nat + bb) * nat + gg] += w.value * fqqc;
                            }
                            let fqqq = c9.third[a][b][g];
                            if fqqq != 0.0 {
                                kp3_dense[(aa * nat + bb) * nat + gg] += w.value * fqqq;
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- folds (each dense object contracted exactly once) -----------------
    // V, local x local: sum_A dq^x_A v_loc[A][yz].
    for aa in 0..nat {
        let base = aa * npack;
        for yz in 0..npack {
            let v = v_loc[base + yz];
            if v == 0.0 {
                continue;
            }
            for (x, dq) in dq_at.iter().enumerate() {
                let w = dq[aa];
                if w != 0.0 {
                    role.add_packed(x, yz, w * v);
                }
            }
        }
    }
    // V, local x dense: contract the charge-response index first, then sweep
    // the symmetric (y, z) pair — writing BOTH orderings, which is what makes
    // the `y == z` diagonal carry its factor 2 automatically.
    let mut ld_x = vec![0.0_f64; ndim * nat * ndim];
    // Only atom pairs a triple actually touched carry a row; for a
    // cutoff-limited system that is O(N) of the N^2 candidates, and skipping
    // the rest keeps this contraction off the dense `ndim^2 nat^2` worst case.
    let ld_rows: Vec<(usize, usize)> = (0..nat * nat)
        .filter(|ab| v_ld[ab * ndim..(ab + 1) * ndim].iter().any(|v| *v != 0.0))
        .map(|ab| (ab / nat, ab % nat))
        .collect();
    for &(aa, bb) in &ld_rows {
        let src = (aa * nat + bb) * ndim;
        for (x, dq) in dq_at.iter().enumerate() {
            let wa = dq[aa];
            if wa == 0.0 {
                continue;
            }
            let dst = (x * nat + bb) * ndim;
            for y in 0..ndim {
                let v = v_ld[src + y];
                if v != 0.0 {
                    ld_x[dst + y] += wa * v;
                }
            }
        }
    }
    for x in 0..ndim {
        for bb in 0..nat {
            let row = &ld_x[(x * nat + bb) * ndim..(x * nat + bb + 1) * ndim];
            if row.iter().all(|v| v.abs() <= TINY) {
                continue;
            }
            let g = &covcn.grad[bb];
            for y in 0..ndim {
                for z in y..ndim {
                    let v = row[y] * g[z] + row[z] * g[y];
                    role.add(x, y, z, v);
                }
            }
        }
    }
    // V, dense x dense and covCN Hessian: into the pair section's own
    // accumulators, whose folds run right after this call.
    for (x, dq) in dq_at.iter().enumerate() {
        for aa in 0..nat {
            let wa = dq[aa];
            if wa == 0.0 {
                continue;
            }
            for bb in 0..nat {
                let h = v_h[aa * nat + bb];
                if h != 0.0 {
                    w_c2[x * nat + bb] += wa * h;
                }
                let src = (aa * nat + bb) * nat;
                let dst = (x * nat + bb) * nat;
                for cc in 0..nat {
                    let v = v_cc[src + cc];
                    if v != 0.0 {
                        w_cc[dst + cc] += wa * v;
                    }
                }
            }
        }
    }
    // K: fold the covCN part of K^x into the local part, then contract the two
    // charge-response slots.
    for ab in 0..nat * nat {
        for gg in 0..nat {
            let c = k_cn[ab * nat + gg];
            if c == 0.0 {
                continue;
            }
            let g = &covcn.grad[gg];
            for x in 0..ndim {
                if g[x] != 0.0 {
                    k_loc[ab * ndim + x] += c * g[x];
                }
            }
        }
    }
    if k_loc.iter().all(|v| *v == 0.0) {
        // No triple deposited a second charge derivative (every one damped
        // out, or fewer than three atoms in range): the two contractions below
        // are the most expensive part of this block, so do not run them empty.
        return Ok(());
    }
    // mid[(x, A)][z] = sum_B K^x_AB dq^z_B
    let mut mid = vec![0.0_f64; ndim * nat * ndim];
    for aa in 0..nat {
        for bb in 0..nat {
            let src = (aa * nat + bb) * ndim;
            for x in 0..ndim {
                let k = k_loc[src + x];
                if k == 0.0 {
                    continue;
                }
                let dst = (x * nat + aa) * ndim;
                for (z, dq) in dq_at.iter().enumerate() {
                    let d = dq[bb];
                    if d != 0.0 {
                        mid[dst + z] += k * d;
                    }
                }
            }
        }
    }
    for x in 0..ndim {
        for y in 0..ndim {
            for z in y..ndim {
                let mut v = 0.0;
                for (aa, dq) in dq_at[y].iter().enumerate() {
                    if *dq != 0.0 {
                        v += dq * mid[(x * nat + aa) * ndim + z];
                    }
                }
                role.add(x, y, z, v);
            }
        }
    }
    Ok(())
}

/// `A^T B`.
fn mat_mul_transposed(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = Matrix::zeros(a.cols(), b.cols());
    for k in 0..a.rows() {
        for i in 0..a.cols() {
            let av = a[(k, i)];
            if av == 0.0 {
                continue;
            }
            for j in 0..b.cols() {
                out[(i, j)] += av * b[(k, j)];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
