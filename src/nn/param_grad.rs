// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB parameter derivatives via the frozen-orbital
//! energy functional.
//!
//! At an SCC fixed point the total (Mermin) energy is variational in the
//! orbitals, so the derivative with respect to any Hamiltonian parameter `p`
//! is the partial derivative at FIXED molecular-orbital coefficients and
//! occupations:
//!
//! `dE/dp = d/dp [ E_rep(p) + Tr(P H0(p)) + E_IES(q(P, S(p)); p) + E_3rd
//!          + E_AES(M(P, ints(p)); p) + E_D4(q; p) - Tr(W S(p)) ]`
//!
//! The `-Tr(W dS/dp)` Pulay-type term accounts for the orthonormality
//! response when `p` moves the basis (Slater-exponent shifts); every other
//! term re-evaluates the standard energy expressions with the converged
//! density held fixed. Central finite differences of this functional over
//! the BOUNDED HEAD-OUTPUT space (through
//! [`crate::nn::overlay::build_overlaid_parameters`]) give exactly the
//! adjoint seeds `dE/d(head output)` that the training loop feeds into
//! [`crate::nn::tape::Tape::backward`], with the full-SCF finite difference
//! as the validation oracle (they agree by the variational principle).
//!
//! Scope: molecular AND periodic Gamma references (closed-shell, or xtb-style
//! open-shell UHF; spin-polarized references are a different functional and
//! are rejected). Periodic support is what makes NN-xTB FORCES work under
//! PBC: the encoder already enumerates periodic image edges, and the
//! parameter-response half of `dE/dR = [fixed-p gradient] + (dp/dR)^T dE/dp`
//! needs this functional's `dE/dp` on the periodic energy expression. The
//! periodic terms are assembled exactly as the production periodic SCC does
//! (image-resolved Gamma H0 and CAMM map, Ewald IES/AES, periodic D4 and
//! repulsion). k-point references are out of scope.

use crate::basis::{BasisOptions, BasisSet};
use crate::dispersion::{default_d4_options_from_system, D4SelfConsistent};
use crate::electronic::{
    build_h0_gamma_with_cn_from_image_pairs, build_h0_with_cn, density_multipoles,
    integral_matrices_from_image_pairs, mulliken_analysis,
    mulliken_and_multipoles_from_image_pairs, precompute_ao_image_integral_pairs,
    third_order_energy, AoImageIntegralPair, ElectronicOptions, ElectronicResult,
};
use crate::error::{Gfn2Error, Result};
use crate::integrals::IntegralOptions;
use crate::linalg::Matrix;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::shell_resolved_ies_gradient_stress;
use crate::nn::overlay::{build_overlaid_parameters, LearnSchema};
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;
use std::collections::HashMap;

fn trace_product(a: &Matrix, b: &Matrix) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| x * y)
        .sum()
}

/// The frozen-orbital total energy of `model`'s parameters evaluated with the
/// converged reference density/energy-weighted density. At the reference
/// parameters this reproduces `reference.total_internal` (asserted by the
/// tests); away from them its derivative is the exact relaxed `dE/dp`.
pub fn frozen_orbital_energy(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: &ElectronicOptions,
    reference: &ElectronicResult,
) -> Result<f64> {
    frozen_orbital_energy_cached(system, model, options, reference, None)
}

/// Geometry- and Slater-exponent-dependent AO integral data shared by every
/// parameter probe of one geometry: the image-resolved AO pair list and the
/// AO matrices assembled from it.
///
/// Reuse is VALID only when the model's Slater exponents equal those this was
/// built with (every non-`exp` parameter probe): the AO integrals depend on
/// geometry and exponents alone, and skipping their reconstruction is the
/// dominant saving of the training FD loop. The PAIR list is what the
/// periodic branch needs (the Gamma H0 prefactors and the CAMM moment map are
/// per-image quantities that the summed matrices cannot reconstruct).
pub struct FrozenIntegralCache {
    pairs: Vec<AoImageIntegralPair>,
    ints: crate::integrals::IntegralMatrices,
}

impl FrozenIntegralCache {
    /// Build the cache for `basis` (which must have been built from `model`'s
    /// current parameters).
    ///
    /// The AO image cutoff MUST be the one the reference SCC used, or the
    /// functional's overlap differs from the reference's and its Mulliken
    /// populations stop summing to the reference electron count. Under PBC
    /// that is not a small numerical detail: a cell that is neutral only to
    /// ~1e-5 is rejected outright by the Ewald IES. `options.integral_cutoff`
    /// wins when positive, exactly as in `electronic_pulay_gradient_stress`.
    pub fn build(
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        options: &ElectronicOptions,
        basis: &BasisSet,
    ) -> Result<Self> {
        let cutoff = if options.integral_cutoff > 0.0 {
            options.integral_cutoff
        } else {
            model.cutoffs.integral
        };
        let pairs = precompute_ao_image_integral_pairs(
            system,
            &model.params,
            basis,
            IntegralOptions {
                cutoff,
                screening_threshold: 0.0,
            },
        )?;
        let ints = integral_matrices_from_image_pairs(basis.len(), &pairs);
        Ok(Self { pairs, ints })
    }

    /// A copy of this cache with only the H0 prefactors recomputed for
    /// `model`'s parameters.
    ///
    /// This is what makes the PERIODIC probe loop affordable. The pair list's
    /// contracted Gaussian moments (and therefore the summed AO matrices)
    /// depend on geometry and Slater exponents alone, so a probe that leaves
    /// the exponents alone only has to refresh the parameter-dependent
    /// `h0_prefactor` scalar — the field whose staleness previously forced a
    /// full rebuild (and silently zeroed `global.ks` and friends when the
    /// pairs were reused wholesale). The refreshed prefactors come out of the
    /// same routine on the same overlap values, so the result is BIT-IDENTICAL
    /// to a full rebuild; only the moment integrals are skipped.
    fn with_refreshed_h0_prefactors(
        &self,
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        basis: &BasisSet,
    ) -> Result<Self> {
        let mut pairs = self.pairs.clone();
        crate::electronic::refresh_h0_prefactors(&mut pairs, &model.params, system, basis)?;
        Ok(Self {
            pairs,
            ints: self.ints.clone(),
        })
    }
}

/// Frozen-functional terms a given parameter probe provably cannot move,
/// precomputed once at the reference head outputs and substituted BIT-FOR-BIT
/// in place of recomputing them.
///
/// The Ewald AES and the D4 dispersion dominate the PERIODIC probe loop
/// (measured: ~55% and ~21% of `frozen_orbital_energy` CPU on an 8-atom cell)
/// yet depend on only a handful of the learnable parameters:
///
/// * AES reads `atom.dpol`, `atom.qpol` and the five `aes*` damping globals,
///   plus the CAMM multipoles (which move only with `shell.exp`);
/// * D4 reads `global.a1/a2/s8/s9` plus the Mulliken charges (again only
///   `shell.exp`).
///
/// Substituting the SAME `f64` both branches of a central difference would
/// have computed keeps `(E+ - E-)` bit-identical, so this is a pure saving —
/// see `frozen_term_reuse_is_bit_identical_for_every_head`, which checks the
/// substitution against a full recomputation for every head of the schema.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrozenTermReuse {
    pub aes: Option<f64>,
    pub d4: Option<f64>,
}

/// [`frozen_orbital_energy`] with an optional precomputed [`FrozenIntegralCache`].
pub fn frozen_orbital_energy_cached(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: &ElectronicOptions,
    reference: &ElectronicResult,
    reuse_integrals: Option<&FrozenIntegralCache>,
) -> Result<f64> {
    frozen_orbital_energy_reusing(
        system,
        model,
        options,
        reference,
        reuse_integrals,
        FrozenTermReuse::default(),
    )
}

/// [`frozen_orbital_energy_cached`] that may additionally substitute
/// precomputed values for terms the caller knows the probe cannot move (see
/// [`FrozenTermReuse`]).
pub fn frozen_orbital_energy_reusing(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: &ElectronicOptions,
    reference: &ElectronicResult,
    reuse_integrals: Option<&FrozenIntegralCache>,
    reuse_terms: FrozenTermReuse,
) -> Result<f64> {
    Ok(
        frozen_orbital_energy_parts(system, model, options, reference, reuse_integrals, reuse_terms)?
            .total,
    )
}

/// The frozen-orbital total plus the two terms [`FrozenTermReuse`] can carry
/// forward, so the probe loop can harvest them from the reference evaluation
/// through exactly the code path a probe would have run.
struct FrozenEnergyParts {
    total: f64,
    aes: f64,
    d4: f64,
}

fn frozen_orbital_energy_parts(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: &ElectronicOptions,
    reference: &ElectronicResult,
    reuse_integrals: Option<&FrozenIntegralCache>,
    reuse_terms: FrozenTermReuse,
) -> Result<FrozenEnergyParts> {
    let _scope = crate::profile::scope("nn::frozen_energy");
    // Periodic (Gamma) references are supported: every term below either has
    // an explicitly periodic implementation (Ewald IES, Ewald AES, periodic
    // D4 and repulsion) or is assembled from the IMAGE-RESOLVED AO pair list
    // (Gamma H0 and the Mulliken/CAMM map), matching the production periodic
    // energy path term for term. k-point references are not: the frozen
    // functional is defined on the Gamma real density this consumes.
    if system.lattice.is_some()
        && options
            .kpoint_grid
            .is_some_and(|g| g.iter().product::<usize>() > 1)
    {
        return Err(Gfn2Error::InvalidInput(
            "frozen-orbital parameter derivatives need a Gamma reference (k-point NN-xTB \
             parameter gradients are not implemented)"
                .to_string(),
        ));
    }
    // Open-shell (xtb-style UHF) references are fine: the density and
    // energy-weighted density are spin-summed and the Mermin functional is
    // stationary in the orbitals at fixed (alpha/beta) occupations, so the
    // same frozen-orbital derivative applies (validated by the open-shell
    // variational test below). Spin-POLARIZED references (GFN2-spin) are a
    // different functional and are not supported here.
    if reference.spin_polarization_energy != 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "frozen-orbital parameter derivatives do not support spin-polarized references"
                .to_string(),
        ));
    }
    let basis = {
        let _s = crate::profile::scope("nn::frozen_basis");
        BasisSet::build(system, &model.params, BasisOptions::default())?
    };
    if basis.len() != reference.basis.len() {
        return Err(Gfn2Error::InvalidInput(
            "frozen-orbital energy: basis dimension changed under the overlay".to_string(),
        ));
    }
    let periodic = system.lattice.is_some();
    let owned_cache;
    // The cached PAIR list is only reusable for quantities that depend on
    // geometry and Slater exponents alone. An `AoImageIntegralPair` also
    // carries its H0 PREFACTOR (`k * zeta_scale * poly * S`), which every
    // Wolfsberg global, `shell.poly` and `atom.en` probe moves — so the
    // periodic branch, which assembles H0 from the pairs, cannot take them at
    // face value. Reusing them wholesale silently zeroed those gradient
    // classes under PBC (`global.ks` came out 0 against a true -5.7e-1).
    // Rebuilding the whole list was the conservative fix; REFRESHING just the
    // prefactors is the exact one, and skips the contracted Gaussian moments
    // that dominate the rebuild.
    // The molecular branch is immune: `build_h0_with_cn` recomputes the
    // prefactors from `model.params` and only consumes the overlap matrix.
    let cache = match reuse_integrals {
        Some(cached) if !periodic => cached,
        Some(cached) => {
            let _s = crate::profile::scope("nn::frozen_h0_prefactor_refresh");
            owned_cache = cached.with_refreshed_h0_prefactors(system, model, &basis)?;
            &owned_cache
        }
        None => {
            let _s = crate::profile::scope("nn::frozen_integral_cache");
            owned_cache = FrozenIntegralCache::build(system, model, options, &basis)?;
            &owned_cache
        }
    };
    let ints = &cache.ints;
    // Coordination numbers of THIS functional evaluation. The CN is an
    // EXPLICIT function of (R, counting radii) — not a variational quantity —
    // so a probe that shifts the per-atom counting radii (`atom.rcov`,
    // present as an overlay on `model.params`) must see the CN recomputed
    // from ITS radii for the frozen derivative to carry the H0 chain. With no
    // radius overlay the reference vector is reused untouched (and a
    // zero-shift radius overlay recomputes the SAME numbers through the SAME
    // builder the SCC used, bit-identically).
    let cn_storage;
    let coordination: &[f64] = match model.params.atom_overlay.as_ref() {
        Some(o) if !o.per_atom_cn_radius.is_empty() => {
            let _s = crate::profile::scope("nn::frozen_cn_recompute");
            let cn_cutoff =
                crate::electronic::effective_coordination_cutoff(system, options, model);
            cn_storage = if options.enable_cn_hamiltonian || options.enable_d4 {
                crate::coordination::coordination_numbers_with_options_and_radii(
                    system,
                    crate::coordination::CoordinationOptions {
                        cutoff: cn_cutoff,
                        smooth_width: options.coordination_smoothing.max(0.0),
                        ..crate::coordination::CoordinationOptions::default()
                    },
                    &crate::coordination::cn_radii_for_system(&model.params, system)?,
                )?
            } else {
                vec![0.0; system.atoms.len()]
            };
            &cn_storage
        }
        _ => &reference.coordination_numbers,
    };
    // Periodic Gamma H0 must be assembled per IMAGE PAIR: the Wolfsberg
    // prefactor's poly factor depends on the translated pair distance, which
    // the image-summed overlap matrix has already contracted away.
    let h0_scope = crate::profile::scope("nn::frozen_h0");
    let h0 = if periodic {
        build_h0_gamma_with_cn_from_image_pairs(&basis, &cache.pairs, Some(coordination))?
    } else {
        build_h0_with_cn(
            &model.params,
            system,
            &basis,
            &ints.overlap,
            Some(coordination),
        )?
    };
    drop(h0_scope);
    let density = &reference.density;
    let band = trace_product(density, &h0);
    // Pulay orthonormality response: -Tr(W (S(p) - S(p0))). The S(p0) part
    // makes the functional equal the production total at the reference point;
    // it is constant in p and drops out of every derivative.
    let pulay = -(trace_product(&reference.energy_weighted_density, &ints.overlap)
        - trace_product(
            &reference.energy_weighted_density,
            &reference.integrals.overlap,
        ));
    // The periodic Mulliken populations and the CAMM moment map are also
    // per-image quantities (the ket-centred moments carry the translation),
    // so the periodic branch takes the same image-pair route the production
    // periodic SCC uses.
    let mulliken_scope = crate::profile::scope("nn::frozen_mulliken");
    let (mull, periodic_multipoles) = if periodic {
        let (m, mp) =
            mulliken_and_multipoles_from_image_pairs(system, &basis, &cache.pairs, density)?;
        (m, Some(mp))
    } else {
        (mulliken_analysis(&basis, &ints.overlap, density)?, None)
    };
    drop(mulliken_scope);
    // A parameter probe that moves the BASIS (`shell.exp`) changes
    // `Tr(P S(p))` at fixed `P`, so the frozen Mulliken charges of a probed
    // parameter set are non-neutral by ~1e-5 — a Mulliken/basis artifact, not
    // physics. A 3D/2D cell rejects that outright, so the periodic branch
    // switches to the uniform neutralizing background, exactly as the CPHF
    // response assembly does for its (identically non-neutral) response shell
    // charges. The background energy is quadratic in the residual charge, so
    // it vanishes at the reference point and contributes nothing to `dE/dp`.
    let mut background_model;
    let ies_model = if periodic
        && model.pbc_electrostatics.charged_cell == crate::model::ChargedCellTreatment::Reject
    {
        background_model = model.clone();
        background_model.pbc_electrostatics.charged_cell =
            crate::model::ChargedCellTreatment::UniformNeutralizingBackground;
        &background_model
    } else {
        model
    };
    let ies = {
        let _s = crate::profile::scope("nn::frozen_ies");
        shell_resolved_ies_gradient_stress(
            system,
            ies_model,
            &basis,
            &mull.shell_charges,
            model.cutoffs.scc_short_range,
        )?
        .energy
    };
    let e3 = third_order_energy(&model.params, &basis, &mull.shell_charges)?;
    let aes_scope = crate::profile::scope("nn::frozen_aes");
    let aes = if let Some(cached) = reuse_terms.aes {
        cached
    } else if options.enable_aes_scf {
        let multipoles = match periodic_multipoles {
            Some(mp) => mp,
            None => density_multipoles(system, &basis, ints, density, &mull.atomic_charges)?,
        };
        crate::aes::ewald_aes_potentials(
            system,
            &model.params,
            &multipoles,
            model.ewald,
            // Same neutralizing-background reasoning as the IES above: a
            // basis-moving probe leaves the CAMM monopoles slightly
            // non-neutral.
            ies_model.pbc_electrostatics.charged_cell,
            model.cutoffs.aes,
        )?
        .energy
    } else {
        0.0
    };
    drop(aes_scope);
    let d4_scope = crate::profile::scope("nn::frozen_d4");
    let d4 = if let Some(cached) = reuse_terms.d4 {
        cached
    } else if options.enable_d4 {
        let mut d4_opts = default_d4_options_from_system(system);
        d4_opts.enabled = true;
        d4_opts.atm_enabled = options.enable_d4_atm;
        d4_opts.native_reference_enabled = true;
        D4SelfConsistent::new(d4_opts)
            .energy_and_potential_with_cn(
                system,
                &model.params,
                &mull.atomic_charges,
                &reference.coordination_numbers,
            )?
            .energy
    } else {
        0.0
    };
    drop(d4_scope);
    let rep = {
        let _s = crate::profile::scope("nn::frozen_repulsion");
        model.repulsion_energy(system)?
    };
    Ok(FrozenEnergyParts {
        total: rep + band + pulay + ies + e3 + aes + d4,
        aes,
        d4,
    })
}

/// Does a shift of `head` reach the Ewald AES term?
///
/// AES reads the CAMM multipoles (which move only when the BASIS moves, i.e.
/// `shell.exp`), the on-site polarizabilities `atom.dpol`/`atom.qpol`, and the
/// five damping globals of `Gfn2Parameters::multipole_damping`. Nothing else
/// in the learnable schema reaches it.
fn head_moves_aes(head: &str) -> bool {
    matches!(
        head,
        "shell.exp"
            | "atom.dpol"
            | "atom.qpol"
            // The AES damping radii are a logistic in (CN - vcn) with base
            // `mprad`, and the damping CN itself counts with the `rcov`
            // radii — all three radius heads reach the AES energy (the AES
            // term recomputes its CN, radii and damping from `model.params`,
            // so the probe's overlay flows through automatically once the
            // reuse gate lets it re-evaluate).
            | "atom.rcov"
            | "atom.mprad"
            | "atom.mpvcn"
            | "global.aesdmp3"
            | "global.aesdmp5"
            | "global.aesexp"
            | "global.aesshift"
            | "global.aesrmax"
    )
}

/// Does a shift of `head` reach the D4 dispersion term?
///
/// D4 is evaluated at the frozen Mulliken charges (basis-dependent, hence
/// `shell.exp`) and the reference coordination numbers; the only learnable
/// parameters it reads are the four damping/scaling globals.
fn head_moves_d4(head: &str) -> bool {
    matches!(
        head,
        "shell.exp" | "global.a1" | "global.a2" | "global.s8" | "global.s9"
    )
}

/// Central-difference gradients of the frozen-orbital energy with respect to
/// every head output, in bounded head-output units 窶・exactly the adjoint
/// seeds for the encoder/head tape. `head_outputs` are the CURRENT bounded
/// outputs; `step` is the FD step in the same units (1e-4 is a good default:
/// the bounded range is order 1).
#[allow(clippy::too_many_arguments)]
pub fn frozen_energy_head_gradients(
    system: &PeriodicSystem,
    base: &Gfn2Parameters,
    template: &Gfn2PbcModel,
    options: &ElectronicOptions,
    reference: &ElectronicResult,
    schema: &LearnSchema,
    head_outputs: &HashMap<String, Matrix>,
    scales: &HashMap<String, f64>,
    step: f64,
) -> Result<HashMap<String, Matrix>> {
    let _scope = crate::profile::scope("nn::frozen_head_gradients");
    if !(step.is_finite() && step > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "frozen_energy_head_gradients: step must be positive".to_string(),
        ));
    }
    let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
    // AO integrals depend only on geometry and Slater exponents. Every head
    // other than `shell.exp` leaves the exponents at their current overlaid
    // values, so the integral data computed ONCE at the current outputs is
    // exact for those probes 窶・the dominant cost drops out of the loop.
    let (current_ints, reference_parts) = {
        let overlaid = build_overlaid_parameters(base, &numbers, schema, head_outputs, scales)?;
        let basis = BasisSet::build(system, &overlaid, BasisOptions::default())?;
        let mut cache_model = template.clone();
        cache_model.params = overlaid;
        let cache = FrozenIntegralCache::build(system, &cache_model, options, &basis)?;
        // The AES/D4 terms a probe that cannot reach them would recompute
        // IDENTICALLY, harvested through the very same code path.
        let parts = frozen_orbital_energy_parts(
            system,
            &cache_model,
            options,
            reference,
            Some(&cache),
            FrozenTermReuse::default(),
        )?;
        (cache, parts)
    };
    let eval = |outputs: &HashMap<String, Matrix>, head: &str| -> Result<f64> {
        let overlaid = build_overlaid_parameters(base, &numbers, schema, outputs, scales)?;
        let model = Gfn2PbcModel::with_params(template, overlaid);
        // A basis-moving probe invalidates the whole cache (moments AND the
        // terms built on the resulting charges/multipoles); every other probe
        // keeps the moments, refreshes the H0 prefactors, and carries the
        // untouched AES/D4 terms across bit-for-bit.
        let exp_probe = head == "shell.exp";
        let reuse = if exp_probe { None } else { Some(&current_ints) };
        let terms = if exp_probe {
            FrozenTermReuse::default()
        } else {
            FrozenTermReuse {
                aes: (!head_moves_aes(head)).then_some(reference_parts.aes),
                d4: (!head_moves_d4(head)).then_some(reference_parts.d4),
            }
        };
        frozen_orbital_energy_reusing(system, &model, options, reference, reuse, terms)
    };
    // Analytic closed forms cover every class for MOLECULAR references. They
    // are written against the direct (non-Ewald) kernels and the untranslated
    // AO pair walk, so a periodic reference routes every head back to the
    // frozen-orbital FD path instead 窶・correct, and the same carve-out the
    // AES damping globals already had. Periodic NN-xTB forces therefore work
    // but cost one frozen-energy pair of evaluations per head component;
    // periodic closed forms are a performance item, not a correctness one.
    let analytic = if system.lattice.is_some() {
        HashMap::new()
    } else {
        let _s = crate::profile::scope("nn::analytic_head_gradients");
        analytic_head_gradients(
            system, base, template, options, reference, schema, head_outputs, scales,
        )?
    };
    // The remaining probes are independent single-point evaluations;
    // parallelize over every (head, component) pair. Determinism: each probe
    // writes its own indexed slot (no accumulation-order dependence).
    let mut probe_list: Vec<(String, usize)> = Vec::new();
    let mut names: Vec<&String> = head_outputs.keys().collect();
    names.sort();
    for name in names {
        if analytic.contains_key(name.as_str()) {
            continue;
        }
        for idx in 0..head_outputs[name].as_slice().len() {
            probe_list.push((name.clone(), idx));
        }
    }
    use rayon::prelude::*;
    let probe_scope = crate::profile::scope("nn::fd_probes");
    let derivatives: Vec<Result<f64>> = probe_list
        .par_iter()
        .map(|(name, idx)| {
            // Two independent clones on purpose: displacing one copy by
            // `+step` and then by `-2*step` would evaluate at
            // `(x + step) - 2*step`, which is NOT bit-identical to `x - step`
            // and would skew the central difference. `name` came out of
            // `head_outputs.keys()`, so both lookups are infallible.
            let mut plus = head_outputs.clone();
            plus.get_mut(name)
                .expect("probe names are head_outputs keys")
                .as_mut_slice()[*idx] += step;
            let ep = eval(&plus, name)?;
            let mut minus = head_outputs.clone();
            minus
                .get_mut(name)
                .expect("probe names are head_outputs keys")
                .as_mut_slice()[*idx] -= step;
            let em = eval(&minus, name)?;
            Ok((ep - em) / (2.0 * step))
        })
        .collect();
    drop(probe_scope);
    let mut grads: HashMap<String, Matrix> = head_outputs
        .iter()
        .map(|(name, values)| (name.clone(), Matrix::zeros(values.rows(), values.cols())))
        .collect();
    for ((name, idx), value) in probe_list.into_iter().zip(derivatives) {
        // `grads` was just built from the same `head_outputs` keys `probe_list`
        // was drawn from.
        grads
            .get_mut(&name)
            .expect("probe names are head_outputs keys")
            .as_mut_slice()[idx] = value?;
    }
    for (name, matrix) in analytic {
        grads.insert(name, matrix);
    }
    Ok(grads)
}

/// Analytic `dE/d(head output)` for the parameter classes with closed forms
/// at the frozen reference (P, W, q and multipoles are all unchanged because
/// none of these parameters move the basis):
///
/// * `atom.gam`, `shell.lpar` 窶・the shell-resolved IES is exactly
///   `1/2 sum_st q_s q_t gamma(fav_st)` with the Klopman-Ohno
///   `gamma = (r^g + fav^-g)^(-1/g)`, so
///   `dE/d eta_u = 1/2 q_u sum_t q_t * d gamma/d fav` (with
///   `d gamma/d fav = fav^(-g-1) a^(-1/g-1)`, and 1 at r = 0), chained by
///   `d eta/d gam = 1 + 0.1 lpar` / `d eta/d lpar = 0.1 gam`. The
///   experimental quartic term's `gamma4 = C kappa^2/eta` chain is included
///   when the coefficient is active.
/// * `atom.gam3` 窶・`E3 = kappa q^3/3` with `kappa = 0.1 gam3_raw scale_l`;
///   plus the quartic `kappa` chain.
/// * `atom.repa`, `atom.repb` 窶・pair closed forms of
///   `Z_eff exp(-sqrt(a_i a_j) r^k)/r`.
/// * `atom.dpol`, `atom.qpol` 窶・on-site AES polarization,
///   `0.01 |mu|^2` and `0.01 ||theta||^2`.
/// * `shell.lev`, `shell.kcn`, `shell.poly` 窶・band contractions
///   `Tr(P dH0/dp)` through the H0 prefactor
///   `0.5 k zeta_scale poly (h_i + h_j) S` (and the bare diagonal).
/// * `shell.third` 窶・the `K_{a,l}` multiplier of the third-order kernel,
///   `dE3/dK = 0.1 gam3_raw scale_l q^3/3` (plus the quartic chain).
/// * `global.ks/kp/kd/ksd/kpd/kdiff/enscale` 窶・the same band contraction with
///   the Wolfsberg factor of `electronic::h0_scaling` differentiated.
/// * `global.kexp` 窶・the repulsion exponent, `E_pair (-alpha r^kexp ln r)`.
/// * `global.gam3s/gam3p/gam3d1/gam3d2` 窶・the per-l third-order scalings.
/// * `global.a1/a2/s8/s9` 窶・D4, via
///   [`crate::dispersion::D4SelfConsistent::global_parameter_partials`].
/// * `global.aesdmp3/aesdmp5/aesexp/aesshift/aesrmax` 窶・the AES damping
///   constants, via `crate::aes::direct_aes_damping_parameter_partials`
///   (molecular references only; see below).
/// * `global.alphaj` 窶・the Klopman-Ohno exponent of the IES kernel.
///
/// Every global outside that list 窶・and, for periodic references, the five AES
/// damping constants 窶・is simply absent from the returned map, which routes it
/// back to the finite-difference path.
#[allow(clippy::too_many_arguments)]
fn analytic_head_gradients(
    system: &PeriodicSystem,
    base: &Gfn2Parameters,
    template: &Gfn2PbcModel,
    options: &ElectronicOptions,
    reference: &ElectronicResult,
    schema: &LearnSchema,
    head_outputs: &HashMap<String, Matrix>,
    scales: &HashMap<String, f64>,
) -> Result<HashMap<String, Matrix>> {
    use crate::basis::EV_TO_HARTREE;
    use crate::electronic::{h0_scaling, shell_hardness, slater_exponent_scale};
    use crate::nn::overlay::MAX_SHELL_SLOTS;

    let nat = system.atoms.len();
    let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
    let overlaid = build_overlaid_parameters(base, &numbers, schema, head_outputs, scales)?;
    let params = &overlaid;
    let basis = &reference.basis;
    let q = &reference.shell_charges;
    let cn = &reference.coordination_numbers;
    let density = &reference.density;
    let gexp = params.required_global("alphaj")?;
    let c4 = crate::electronic::fourth_order_coefficient();
    let nshell = basis.shells.len();

    // ---- per-shell eta partials of the IES (+ quartic) ------------------
    // dE/d eta_u = 1/2 q_u sum_t q_t D(u, t)
    let etas: Vec<f64> = basis
        .shells
        .iter()
        .map(|s| shell_hardness(params, s))
        .collect::<Result<Vec<_>>>()?;
    let cutoff = template.cutoffs.scc_short_range;
    let mut de_deta = vec![0.0_f64; nshell];
    // dE/d(alphaj): the same ordered shell-pair sum, through the Klopman-Ohno
    // exponent g. On-site terms (r = 0, gamma = fav) are g-independent, and the
    // quartic gamma4 = C kappa^2/eta carries no g, so this is the whole chain.
    let mut de_dalphaj = 0.0_f64;
    let ies_scope = crate::profile::scope("nn::analytic_ies");
    for u in 0..nshell {
        let mut acc = 0.0;
        for t in 0..nshell {
            let same_atom = basis.shells[u].atom_index == basis.shells[t].atom_index;
            let r = if same_atom {
                0.0
            } else {
                (system.atoms[basis.shells[u].atom_index].position
                    - system.atoms[basis.shells[t].atom_index].position)
                    .norm()
            };
            if !same_atom && cutoff > 0.0 && cutoff.is_finite() && r > cutoff {
                continue;
            }
            let dgamma_dfav = if r <= 1.0e-12 {
                1.0
            } else {
                let fav = 0.5 * (etas[u] + etas[t]);
                let rg = r.powf(gexp);
                let fg = fav.powf(-gexp);
                let a = rg + fg;
                let gamma = a.powf(-1.0 / gexp);
                let da_dg = rg * r.ln() - fg * fav.ln();
                de_dalphaj += 0.5
                    * q[u]
                    * q[t]
                    * gamma
                    * (a.ln() / (gexp * gexp) - da_dg / (gexp * a));
                fav.powf(-gexp - 1.0) * a.powf(-1.0 / gexp - 1.0)
            };
            acc += q[t] * dgamma_dfav;
        }
        de_deta[u] = 0.5 * q[u] * acc;
    }
    drop(ies_scope);
    // Quartic chain: E4 = 1/4 (c4 kappa^2 / eta) q^4.
    let mut kappa = vec![0.0_f64; nshell];
    for (i, shell) in basis.shells.iter().enumerate() {
        kappa[i] = crate::electronic::third_order_shell_gamma(
            params,
            shell.atom_index,
            shell.z,
            shell.angular,
        )?;
    }
    if c4 != 0.0 {
        for u in 0..nshell {
            if etas[u].abs() > 1.0e-12 {
                de_deta[u] += -0.25 * c4 * kappa[u] * kappa[u] / (etas[u] * etas[u])
                    * q[u].powi(4);
            }
        }
    }

    // ---- band contractions for lev / kcn / poly / en --------------------
    let mut de_dlev = vec![0.0_f64; nshell];
    let mut de_dkcn = vec![0.0_f64; nshell];
    let mut de_dpoly = vec![0.0_f64; nshell];
    // dE/dEN_a: the enscale factor of the valence-valence Wolfsberg scaling,
    // en_poly = 1 + 0.01 enscale den (1 + enscale4 den), den = (EN_a-EN_b)^2.
    let mut de_den = vec![0.0_f64; nat];
    // dE/d(arad_a): the H0 shell polynomial's PAIR RADIUS. `atom.arad` reaches
    // nothing else in the model — every `poly_radius_for_atom` consumer in the
    // tree is a `shell_poly_factor*` — so this band walk is its whole content.
    let mut de_darad = vec![0.0_f64; nat];
    // dE/d(CN_a) of the FROZEN functional — the adjoint `atom.rcov` rides.
    // The coordination number reaches the frozen energy through exactly two
    // places: the H0 onsite level `h = hdiag - 0.1 kcn CN eV` (accumulated in
    // the band walk below) and the AES damping radius (added with the AES
    // block). D4 is NOT one of them: it keeps its own frozen covCN radii by
    // design, so `atom.rcov` never reaches it.
    let mut de_dcn = vec![0.0_f64; nat];
    // Wolfsberg scalings, in the WOLFSBERG_KEYS order.
    let mut de_dk = [0.0_f64; 6];
    let mut de_denscale = 0.0_f64;
    let en_scale = 0.01 * params.required_global("enscale")?;
    let en_scale4 = params.global("enscale4", 0.0);
    let overlap = &reference.integrals.overlap;
    let n = basis.len();
    let band_scope = crate::profile::scope("nn::analytic_band");
    for mu in 0..n {
        for nu in 0..n {
            let p = density[(mu, nu)];
            if p.abs() < 1.0e-18 {
                continue;
            }
            let ao_mu = &basis.aos[mu];
            let ao_nu = &basis.aos[nu];
            let sh_mu = ao_mu.shell_index;
            let sh_nu = ao_nu.shell_index;
            if mu == nu {
                de_dlev[sh_mu] += p * EV_TO_HARTREE;
                de_dkcn[sh_mu] +=
                    p * (-0.1) * cn[ao_mu.atom_index] * EV_TO_HARTREE;
                de_dcn[ao_mu.atom_index] +=
                    p * (-0.1) * ao_mu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
                continue;
            }
            let s = overlap[(mu, nu)];
            if s.abs() < 1.0e-18 {
                continue;
            }
            let si = &basis.shells[sh_mu];
            let sj = &basis.shells[sh_nu];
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
            let zeta = slater_exponent_scale(si.slater, sj.slater);
            // poly factor and its shell partials (mirrors
            // shell_poly_factor_derivative for the molecular case).
            // `dpoly_drr` is the PAIR RADIUS partial (learnable `atom.arad`):
            // `rr = arad_i + arad_j` and `s = sqrt(r/rr)`, so
            // `ds/drr = -s/(2 rr)` and `dpoly/drr = (dpoly/ds)(ds/drr)`. Both
            // atoms of the pair get the same partial because `d rr/d arad = 1`
            // for each.
            let (poly, dpoly_di, dpoly_dj, dpoly_drr) = if si.atom_index == sj.atom_index {
                (1.0, 0.0, 0.0, 0.0)
            } else {
                let r = (system.atoms[sj.atom_index].position
                    - system.atoms[si.atom_index].position)
                    .norm();
                let rr = params.poly_radius_for_atom(si.atom_index, si.z)?
                    + params.poly_radius_for_atom(sj.atom_index, sj.z)?;
                let scaled = (r / rr).max(0.0).sqrt();
                let a_i = 0.01 * si.poly_raw.unwrap_or(0.0);
                let a_j = 0.01 * sj.poly_raw.unwrap_or(0.0);
                let fi = 1.0 + a_i * scaled;
                let fj = 1.0 + a_j * scaled;
                let dpoly_ds = a_i * fj + a_j * fi;
                (
                    fi * fj,
                    0.01 * scaled * fj,
                    0.01 * scaled * fi,
                    dpoly_ds * (-0.5 * scaled / rr),
                )
            };
            let base_pref = 0.5 * k * zeta * poly;
            let h_mu = ao_mu.hdiag_ha
                - 0.1 * ao_mu.kcn_raw.unwrap_or(0.0) * cn[ao_mu.atom_index] * EV_TO_HARTREE;
            let h_nu = ao_nu.hdiag_ha
                - 0.1 * ao_nu.kcn_raw.unwrap_or(0.0) * cn[ao_nu.atom_index] * EV_TO_HARTREE;
            let w = p * s;
            de_dlev[sh_mu] += w * base_pref * EV_TO_HARTREE;
            de_dlev[sh_nu] += w * base_pref * EV_TO_HARTREE;
            de_dkcn[sh_mu] +=
                w * base_pref * (-0.1) * cn[ao_mu.atom_index] * EV_TO_HARTREE;
            de_dkcn[sh_nu] +=
                w * base_pref * (-0.1) * cn[ao_nu.atom_index] * EV_TO_HARTREE;
            de_dcn[ao_mu.atom_index] +=
                w * base_pref * (-0.1) * ao_mu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
            de_dcn[ao_nu.atom_index] +=
                w * base_pref * (-0.1) * ao_nu.kcn_raw.unwrap_or(0.0) * EV_TO_HARTREE;
            let h_sum = h_mu + h_nu;
            de_dpoly[sh_mu] += w * 0.5 * k * zeta * dpoly_di * h_sum;
            de_dpoly[sh_nu] += w * 0.5 * k * zeta * dpoly_dj * h_sum;
            if dpoly_drr != 0.0 {
                let d_rr = w * 0.5 * k * zeta * dpoly_drr * h_sum;
                de_darad[si.atom_index] += d_rr;
                de_darad[sj.atom_index] += d_rr;
            }
            // dE/dK = sum_pairs (P S) 0.5 (dk/dK) zeta poly (h_i + h_j): the
            // band prefactor with the Wolfsberg factor differentiated. The
            // diagonal (mu == nu) carries no k, hence no global contribution.
            let dk_pref = w * 0.5 * zeta * poly * h_sum;
            // EN / enscale chain (valence-valence only; same-atom pairs and
            // equal-EN pairs have den = 0 and drop out of both).
            let mut en_poly = 1.0;
            if si.is_valence && sj.is_valence {
                let en_i = params.pauling_en_for_atom(si.atom_index, si.z)?;
                let en_j = params.pauling_en_for_atom(sj.atom_index, sj.z)?;
                let diff = en_i - en_j;
                let den = diff * diff;
                en_poly = 1.0 + en_scale * den * (1.0 + en_scale4 * den);
                if en_poly.abs() > 1.0e-8 {
                    if si.atom_index != sj.atom_index {
                        let d_en_poly = en_scale * (1.0 + 2.0 * en_scale4 * den) * 2.0 * diff;
                        let contrib = dk_pref * k / en_poly * d_en_poly;
                        de_den[si.atom_index] += contrib;
                        de_den[sj.atom_index] -= contrib;
                    }
                    // d(en_poly)/d(enscale) = 0.01 den (1 + enscale4 den);
                    // enscale4 is a separate, non-learnable global.
                    de_denscale +=
                        dk_pref * k / en_poly * 0.01 * den * (1.0 + en_scale4 * den);
                }
            }
            let dk = wolfsberg_k_partials(
                params,
                si.z,
                sj.z,
                si.angular,
                sj.angular,
                si.is_valence,
                sj.is_valence,
                en_poly,
            );
            for (acc, d) in de_dk.iter_mut().zip(dk.iter()) {
                *acc += dk_pref * d;
            }
        }
    }
    drop(band_scope);
    // Baseline-None couplings stay None in the overlay: their head outputs
    // have no effect, so their analytic gradient is zero.
    for (i, shell) in basis.shells.iter().enumerate() {
        if shell.kcn_raw.is_none() {
            de_dkcn[i] = 0.0;
        }
        if shell.poly_raw.is_none() {
            de_dpoly[i] = 0.0;
        }
    }

    // ---- Slater exponents (shell.exp): the basis-moving derivative ------
    // The frozen functional's zeta dependence enters through the AO
    // integrals (S and the ket-centred moments) and the explicit
    // `slater_exponent_scale` factor of the H0 prefactor. Per ordered AO
    // pair the chain mirrors the validated position-gradient Pulay walk
    // (`electronic_pulay_gradient_stress`) with `d/d zeta` in place of
    // `d/dR`:
    //   dE += [P (h_pref - scalar_shift) - W] dS/dzeta
    //       + P S h_pref d ln zeta_scale/d zeta          (off-diagonal only)
    //       - P proj_AES(dM/dzeta)                        (ket-atom CAMM map)
    // Molecular references only (the frozen functional itself is
    // molecule-only in v0.5.0).
    let de_dzeta: Vec<f64> = {
        let _s = crate::profile::scope("nn::analytic_zeta");
        let mut de_dzeta = vec![0.0_f64; nshell];
        // AO scalar potential: shell SCC (+ third-order) potential plus the
        // D4 charge shift 窶・the same fold the native gradient uses. AES is
        // handled by its own moment projection below.
        let d4_shift = if options.enable_d4 {
            if reference.d4_atomic_potential.len() == nat {
                reference.d4_atomic_potential.clone()
            } else {
                let mut d4_opts = default_d4_options_from_system(system);
                d4_opts.enabled = true;
                d4_opts.atm_enabled = options.enable_d4_atm;
                d4_opts.native_reference_enabled = true;
                D4SelfConsistent::new(d4_opts)
                    .energy_and_potential_with_cn(
                        system,
                        params,
                        &reference.atomic_charges,
                        cn,
                    )?
                    .atomic_potential
            }
        } else {
            vec![0.0; nat]
        };
        let model = Gfn2PbcModel::with_params(template, overlaid.clone());
        let ao_scalar_potential = crate::native_gradient::native_ao_scalar_potentials(
            system,
            &model,
            basis,
            q,
            Some(&reference.shell_scc_potential),
            &d4_shift,
            template.cutoffs.scc_short_range,
        )?;
        let aes_pot = if options.enable_aes_scf {
            Some(&reference.aes_potential)
        } else {
            None
        };
        let w_matrix = &reference.energy_weighted_density;
        for mu in 0..n {
            let rmu = system.atoms[basis.aos[mu].atom_index].position;
            for nu in 0..n {
                let p = density[(mu, nu)];
                let w = w_matrix[(mu, nu)];
                if p.abs().max(w.abs()) < 1.0e-18 {
                    continue;
                }
                let rnu = system.atoms[basis.aos[nu].atom_index].position;
                let (moments, dza, dzb) =
                    crate::integrals::contracted_pair_with_exponent_derivatives(
                        &basis.aos[mu],
                        &basis.aos[nu],
                        rmu,
                        rnu,
                    );
                let sh_mu = basis.aos[mu].shell_index;
                let sh_nu = basis.aos[nu].shell_index;
                let diagonal_self = mu == nu;
                let (h_pref, _, _) = crate::native_gradient::h0_prefactor_and_derivatives(
                    params,
                    system,
                    basis,
                    mu,
                    nu,
                    crate::lattice::ImageOffset::origin(),
                    cn,
                )?;
                let h_overlap_coeff = if diagonal_self { 0.0 } else { h_pref };
                let scalar_shift =
                    0.5 * (ao_scalar_potential[mu] + ao_scalar_potential[nu]);
                let overlap_coeff = p * (h_overlap_coeff - scalar_shift) - w;
                let mut e_bra = overlap_coeff * dza[0];
                let mut e_ket = overlap_coeff * dzb[0];
                if !diagonal_self {
                    // Explicit zeta_scale factor of the H0 prefactor.
                    let (dln_a, dln_b) = crate::electronic::slater_exponent_scale_dln(
                        basis.shells[sh_mu].slater,
                        basis.shells[sh_nu].slater,
                    );
                    let band = p * moments[0] * h_pref;
                    e_bra += band * dln_a;
                    e_ket += band * dln_b;
                }
                if let Some(aes) = aes_pot {
                    let b_atom = basis.aos[nu].atom_index;
                    e_bra -= p * aes_moment_projection_scalar(aes, b_atom, &dza);
                    e_ket -= p * aes_moment_projection_scalar(aes, b_atom, &dzb);
                }
                de_dzeta[sh_mu] += e_bra;
                de_dzeta[sh_nu] += e_ket;
            }
        }
        de_dzeta
    };

    // ---- global scalings -------------------------------------------------
    let mut de_dglobal: HashMap<&'static str, f64> = HashMap::new();
    for (key, value) in WOLFSBERG_KEYS.iter().zip(de_dk.iter()) {
        de_dglobal.insert(key, *value);
    }
    de_dglobal.insert("enscale", de_denscale);
    de_dglobal.insert("alphaj", de_dalphaj);

    // Repulsion `Z_eff exp(-alpha r^kexp)/r`:
    // `dE/dkexp = sum_pairs E_pair (-alpha r^kexp ln r)` over the UNIQUE pairs
    // that route through `kexp`. When the parameter file carries `kexplight`
    // (bundled GFN2 does), Z <= 2 pairs use that separate, non-learnable global
    // and contribute nothing here.
    {
        let kexp = params.required_global("kexp")?;
        let light = params.required_global("kexplight").is_ok();
        let rep_cutoff = template.cutoffs.repulsion;
        let mut acc = 0.0;
        for a in 0..nat {
            for b in (a + 1)..nat {
                if light && numbers[a] <= 2 && numbers[b] <= 2 {
                    continue;
                }
                let r = (system.atoms[b].position - system.atoms[a].position).norm();
                if r <= 1.0e-12 || (rep_cutoff > 0.0 && rep_cutoff.is_finite() && r > rep_cutoff) {
                    continue;
                }
                let ea = params.element_for_atom(a, numbers[a])?;
                let eb = params.element_for_atom(b, numbers[b])?;
                let alpha = (ea.repa * eb.repa).sqrt();
                let rk = r.powf(kexp);
                let e_pair = ea.repb * eb.repb * (-alpha * rk).exp() / r;
                acc += e_pair * (-alpha * rk * r.ln());
            }
        }
        de_dglobal.insert("kexp", acc);
    }

    // Third order: `kappa = 0.1 gam3_raw scale_l K_{a,l}`, `E3 = kappa q^3/3`
    // (plus the quartic chain), with `scale_l` the per-l global below.
    {
        let mut acc: HashMap<&'static str, f64> = HashMap::new();
        for (i, shell) in basis.shells.iter().enumerate() {
            let elem = params.element_for_atom(shell.atom_index, shell.z)?;
            let dkappa = elem.gam3_model() * elem.third_order_scale_for(shell.angular);
            let mut v = dkappa * q[i].powi(3) / 3.0;
            if c4 != 0.0 && etas[i].abs() > 1.0e-12 {
                v += 0.25 * c4 * 2.0 * kappa[i] * dkappa / etas[i] * q[i].powi(4);
            }
            *acc.entry(third_order_global_key(shell.z, shell.angular))
                .or_insert(0.0) += v;
        }
        for key in THIRD_ORDER_KEYS {
            de_dglobal.insert(key, acc.get(key).copied().unwrap_or(0.0));
        }
    }

    // D4 `[a1, a2, s8, s9]` at the frozen Mulliken charges and reference CN,
    // through the same entry `frozen_orbital_energy` evaluates.
    if options.enable_d4 {
        let mut d4_opts = default_d4_options_from_system(system);
        d4_opts.enabled = true;
        d4_opts.atm_enabled = options.enable_d4_atm;
        d4_opts.native_reference_enabled = true;
        let partials = D4SelfConsistent::new(d4_opts).global_parameter_partials(
            system,
            params,
            &reference.atomic_charges,
        )?;
        for (key, value) in D4_KEYS.iter().zip(partials.iter()) {
            de_dglobal.insert(key, *value);
        }
    } else {
        for key in D4_KEYS {
            de_dglobal.insert(key, 0.0);
        }
    }

    // AES damping constants. Only the DIRECT (molecular) kernel is
    // differentiated: the Ewald AES path splits the same damping across
    // real/reciprocal/correction sections, so periodic references keep these
    // five on the frozen-orbital FD path by omission here. (The frozen
    // functional itself is molecule-only in v0.5.0, so this is a guard, not a
    // supported mode.)
    // The two PER-ATOM AES radius heads ride the same walk as the five damping
    // globals (`atom.mprad` = R0, `atom.mpvcn` = the damping valence CN); like
    // them they are molecular-only and stay zero when AES is off.
    let mut de_dmprad = vec![0.0_f64; nat];
    let mut de_dmpvcn = vec![0.0_f64; nat];
    let aes_radius_analytic = options.enable_aes_scf && system.lattice.is_none();
    if !options.enable_aes_scf {
        for key in AES_DAMPING_KEYS {
            de_dglobal.insert(key, 0.0);
        }
    } else if system.lattice.is_none() {
        let (partials, d_mprad, d_mpvcn) =
            crate::aes::direct_aes_damping_partials_with_atom_radii(
                system,
                params,
                &reference.multipoles,
                template.cutoffs.aes,
            )?;
        for (key, value) in AES_DAMPING_KEYS.iter().zip(partials.iter()) {
            de_dglobal.insert(key, *value);
        }
        // The AES half of the CN adjoint. `dR/dCN = -dR/dvCN` exactly: the
        // damping radius sees `CN - vCN - shift` and nothing else, so the two
        // partials differ only in sign — which means the per-atom `mpvcn`
        // partial already computed IS the AES CN adjoint, negated. No second
        // walk, and no new entry point on the AES side.
        for a in 0..nat {
            de_dcn[a] -= d_mpvcn[a];
        }
        de_dmprad = d_mprad;
        de_dmpvcn = d_mpvcn;
    }
    // ---- atom.rcov: the CN adjoint against dCN/d(rcov) --------------------
    // `CN_A = sum_B f(r_AB, rcov_A + rcov_B)`, and `d rc/d rcov = 1` for both
    // atoms of a pair, so each pair hands the SAME partial to both of its
    // atoms weighted by the pair's summed CN adjoint.
    let mut de_drcov = vec![0.0_f64; nat];
    {
        let radius_pairs = crate::coordination::coordination_radius_derivatives(
            system,
            crate::coordination::CoordinationOptions {
                cutoff: template.cutoffs.coordination,
                smooth_width: 0.0,
                steepness: 16.0,
            },
            &crate::coordination::cn_radii_for_system(params, system)?,
        )?;
        for pair in &radius_pairs {
            let weight = de_dcn[pair.i] + de_dcn[pair.j];
            if weight == 0.0 || pair.df_drc == 0.0 {
                continue;
            }
            if pair.i == pair.j {
                // A periodic self-image contributes its (already doubled)
                // partial to the single atom once.
                de_drcov[pair.i] += de_dcn[pair.i] * pair.df_drc;
            } else {
                de_drcov[pair.i] += weight * pair.df_drc;
                de_drcov[pair.j] += weight * pair.df_drc;
            }
        }
    }

    // ---- assemble the head-output matrices ------------------------------
    let mut out = HashMap::new();
    for g in &schema.globals {
        // A global outside the closed forms above stays on the FD path.
        let Some(&value) = de_dglobal.get(g.as_str()) else {
            continue;
        };
        let name = format!("global.{g}");
        let scale = *scales
            .get(&name)
            .ok_or_else(|| Gfn2Error::InvalidInput(format!("missing scale for {name:?}")))?;
        let mut m = Matrix::zeros(1, 1);
        m[(0, 0)] = value * scale;
        out.insert(name, m);
    }
    let shell_slot = |atom: usize, slot: usize| -> Option<usize> {
        let mut count = 0usize;
        for (i, s) in basis.shells.iter().enumerate() {
            if s.atom_index == atom {
                if count == slot {
                    return Some(i);
                }
                count += 1;
            }
        }
        None
    };

    // atom-wise heads
    for &key in &schema.atomwise {
        // The four RADIUS classes have no analytic closed form yet: leave
        // them OUT of the analytic map, which routes them to the frozen-FD
        // probe path (the same carve-out every head takes on a periodic
        // reference). Their chains — recomputed CN, poly scaling, AES
        // damping — are exact there; see the variational radius probes.
        {
            use crate::nn::overlay::AtomWiseKey as K;
            // All four radius heads now have closed forms. The two AES ones
            // need the AES damping walk above to have run (molecular, AES on);
            // `atom.rcov`'s AES half needs the same, so it takes the same gate
            // whenever AES is enabled at all.
            if matches!(key, K::Mprad | K::Mpvcn | K::Rcov)
                && options.enable_aes_scf
                && !aes_radius_analytic
            {
                continue;
            }
        }
        let name = format!("atom.{}", key.name());
        let scale = *scales.get(&name).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!("missing scale for {name:?}"))
        })?;
        let mut m = Matrix::zeros(nat, 1);
        for a in 0..nat {
            let elem = params.element_for_atom(a, numbers[a])?;
            let value = match key {
                crate::nn::overlay::AtomWiseKey::Gam => {
                    let mut acc = 0.0;
                    for (i, s) in basis.shells.iter().enumerate() {
                        if s.atom_index == a {
                            acc += de_deta[i] * (1.0 + 0.1 * s.lpar_raw.unwrap_or(0.0));
                        }
                    }
                    acc
                }
                crate::nn::overlay::AtomWiseKey::Gam3 => {
                    let mut acc = 0.0;
                    for (i, s) in basis.shells.iter().enumerate() {
                        if s.atom_index != a {
                            continue;
                        }
                        // kappa = 0.1 * gam3_raw * scale_l * K_{a,l}
                        let scale_l = third_order_scale(params, s.z, s.angular)?;
                        let dkappa = 0.1 * scale_l * elem.third_order_scale_for(s.angular);
                        acc += dkappa * q[i].powi(3) / 3.0;
                        if c4 != 0.0 && etas[i].abs() > 1.0e-12 {
                            acc += 0.25 * c4 * 2.0 * kappa[i] * dkappa / etas[i]
                                * q[i].powi(4);
                        }
                    }
                    acc
                }
                crate::nn::overlay::AtomWiseKey::Repa
                | crate::nn::overlay::AtomWiseKey::Repb => {
                    let mut acc = 0.0;
                    let rep_cutoff = template.cutoffs.repulsion;
                    for b in 0..nat {
                        if b == a {
                            continue;
                        }
                        let r = (system.atoms[b].position - system.atoms[a].position).norm();
                        if rep_cutoff > 0.0 && rep_cutoff.is_finite() && r > rep_cutoff {
                            continue;
                        }
                        let eb = params.element_for_atom(b, numbers[b])?;
                        let alpha = (elem.repa * eb.repa).sqrt();
                        let zeff = elem.repb * eb.repb;
                        let kexp = if numbers[a] <= 2 && numbers[b] <= 2 {
                            params
                                .required_global("kexplight")
                                .or_else(|_| params.required_global("kexp"))?
                        } else {
                            params.required_global("kexp")?
                        };
                        let e_pair = zeff * (-alpha * r.powf(kexp)).exp() / r;
                        match key {
                            crate::nn::overlay::AtomWiseKey::Repa => {
                                if alpha > 1.0e-12 {
                                    acc += e_pair
                                        * (-r.powf(kexp))
                                        * (eb.repa / (2.0 * alpha));
                                }
                            }
                            _ => {
                                if elem.repb.abs() > 1.0e-12 {
                                    acc += e_pair / elem.repb;
                                }
                            }
                        }
                    }
                    acc
                }
                crate::nn::overlay::AtomWiseKey::Dpol => {
                    if options.enable_aes_scf {
                        0.01 * reference.multipoles[a].dipole.norm2()
                    } else {
                        0.0
                    }
                }
                crate::nn::overlay::AtomWiseKey::Qpol => {
                    if options.enable_aes_scf {
                        0.01 * crate::aes::quadrupole_norm2(reference.multipoles[a].quadrupole)
                    } else {
                        0.0
                    }
                }
                crate::nn::overlay::AtomWiseKey::En => de_den[a],
                crate::nn::overlay::AtomWiseKey::Arad => de_darad[a],
                crate::nn::overlay::AtomWiseKey::Mprad => de_dmprad[a],
                crate::nn::overlay::AtomWiseKey::Mpvcn => de_dmpvcn[a],
                crate::nn::overlay::AtomWiseKey::Rcov => de_drcov[a],
            };
            m[(a, 0)] = value * scale;
        }
        out.insert(name, m);
    }
    // shell-wise heads (lev, kcn, poly, lpar, third, exp 窶・all analytic)
    for &key in &schema.shellwise {
        let name = format!("shell.{}", key.name());
        let scale = *scales.get(&name).ok_or_else(|| {
            Gfn2Error::InvalidInput(format!("missing scale for {name:?}"))
        })?;
        let mut m = Matrix::zeros(nat, MAX_SHELL_SLOTS);
        for a in 0..nat {
            for slot in 0..MAX_SHELL_SLOTS {
                let Some(i) = shell_slot(a, slot) else {
                    continue;
                };
                let value = match key {
                    crate::nn::overlay::ShellWiseKey::Lev => de_dlev[i],
                    crate::nn::overlay::ShellWiseKey::Kcn => de_dkcn[i],
                    crate::nn::overlay::ShellWiseKey::Poly => de_dpoly[i],
                    crate::nn::overlay::ShellWiseKey::Lpar => {
                        if basis.shells[i].lpar_raw.is_some() {
                            let gam = params.element_for_atom(a, numbers[a])?.gam;
                            de_deta[i] * 0.1 * gam
                        } else {
                            0.0
                        }
                    }
                    crate::nn::overlay::ShellWiseKey::Third => {
                        // kappa = 0.1 gam3_raw scale_l K_{a,l}:
                        // dE3/dK = (kappa/K) q^3/3, plus the quartic chain.
                        let s = &basis.shells[i];
                        let scale_l = third_order_scale(params, s.z, s.angular)?;
                        let elem = params.element_for_atom(a, numbers[a])?;
                        let dkappa = 0.1 * elem.gam3_raw * scale_l;
                        let mut v = dkappa * q[i].powi(3) / 3.0;
                        if c4 != 0.0 && etas[i].abs() > 1.0e-12 {
                            v += 0.25 * c4 * 2.0 * kappa[i] * dkappa / etas[i] * q[i].powi(4);
                        }
                        v
                    }
                    crate::nn::overlay::ShellWiseKey::Exp => de_dzeta[i],
                };
                m[(a, slot)] = value * scale;
            }
        }
        out.insert(name, m);
    }
    Ok(out)
}

/// Learnable global keys, in the order their partials are accumulated.
pub(crate) const WOLFSBERG_KEYS: [&str; 6] = ["ks", "kp", "kd", "ksd", "kpd", "kdiff"];
const THIRD_ORDER_KEYS: [&str; 4] = ["gam3s", "gam3p", "gam3d1", "gam3d2"];
const D4_KEYS: [&str; 4] = ["a1", "a2", "s8", "s9"];
const AES_DAMPING_KEYS: [&str; 5] = ["aesdmp3", "aesdmp5", "aesexp", "aesshift", "aesrmax"];

/// The per-l third-order global key selected by
/// `electronic::third_order_shell_gamma` (`gfn2_kind(z) == 2` are the d-block
/// rows Sc-Zn, Y-Cd and La-Hg).
pub(crate) fn third_order_global_key(z: u8, l: crate::params::AngularMomentum) -> &'static str {
    use crate::params::AngularMomentum::*;
    match l {
        S => "gam3s",
        P => "gam3p",
        D | F | G => {
            if matches!(z, 21..=30 | 39..=48 | 57..=80) {
                "gam3d2"
            } else {
                "gam3d1"
            }
        }
    }
}

/// The per-l third-order global scaling (`gam3s`/`gam3p`/`gam3d1`/`gam3d2`),
/// mirroring `electronic::third_order_shell_gamma` without needing the
/// element's own gam3 value.
pub(crate) fn third_order_scale(
    params: &Gfn2Parameters,
    z: u8,
    l: crate::params::AngularMomentum,
) -> Result<f64> {
    params.required_global(third_order_global_key(z, l))
}

/// Scalar AES CAMM projection: the ket-atom potentials contracted with a
/// zeta-derivative 10-moment vector (the scalar mirror of the position
/// gradient's `density_multipole_projection_derivative`).
fn aes_moment_projection_scalar(
    aes: &crate::aes::AesPotentials,
    atom: usize,
    d: &[f64; 10],
) -> f64 {
    let dip = aes.dipole[atom];
    let q = aes.quadrupole[atom];
    d[0] * aes.scalar[atom]
        + d[1] * dip.x
        + d[2] * dip.y
        + d[3] * dip.z
        + d[4] * q.xx
        + d[5] * q.xy
        + d[6] * q.yy
        + d[7] * q.xz
        + d[8] * q.yz
        + d[9] * q.zz
}

/// `dk/d(global)` of `electronic::h0_scaling` for one AO pair, in the
/// [`WOLFSBERG_KEYS`] order. `en_poly` is the pair's electronegativity factor
/// (unused, and passed as 1, outside the valence-valence branch, which is the
/// only one carrying `en_poly` and the `$pairpar` scaling).
#[allow(clippy::too_many_arguments)]
pub(crate) fn wolfsberg_k_partials(
    params: &Gfn2Parameters,
    za: u8,
    zb: u8,
    la: crate::params::AngularMomentum,
    lb: crate::params::AngularMomentum,
    val_a: bool,
    val_b: bool,
    en_poly: f64,
) -> [f64; 6] {
    use crate::params::AngularMomentum::*;
    // `angular_k`: S -> ks, P -> kp, D/F/G -> kd.
    let slot = |l: crate::params::AngularMomentum| match l {
        S => 0usize,
        P => 1,
        D | F | G => 2,
    };
    let mut out = [0.0_f64; 6];
    match (val_a, val_b) {
        (true, true) => {
            let f = en_poly * params.pair_scaling(za, zb);
            match (la, lb) {
                (S, D) | (D, S) => out[3] += f,
                (P, D) | (D, P) => out[4] += f,
                // 0.5 (k_la + k_lb): an (S,S) pair lands 1.0 on ks.
                _ => {
                    out[slot(la)] += 0.5 * f;
                    out[slot(lb)] += 0.5 * f;
                }
            }
        }
        // kdiff alone.
        (false, false) => out[5] += 1.0,
        // 0.5 (valence_k_scale(l, l) + kdiff) = 0.5 (k_l + kdiff).
        (false, true) => {
            out[5] += 0.5;
            out[slot(lb)] += 0.5;
        }
        (true, false) => {
            out[5] += 0.5;
            out[slot(la)] += 0.5;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::run_electronic_core;
    use crate::math::Vec3;
    use crate::system::Atom;

    fn water() -> PeriodicSystem {
        let b = 1.8897259886_f64;
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 8,
                    position: Vec3::new(0.0, -0.0024138852 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.7620624543 * b, 0.5872069426 * b, 0.0),
                },
            ],
            None,
        )
    }

    #[test]
    fn open_shell_frozen_gradient_matches_full_scf_fd() {
        // Free oxygen atom, uhf = 2 (the W4-11 atomization species case):
        // the frozen-orbital derivative must still equal the full re-converged
        // SCF finite difference (spin-summed open-shell occupations).
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let template = Gfn2PbcModel::new(params.clone());
        let system = PeriodicSystem::new(
            vec![Atom {
                z: 8,
                position: Vec3::new(0.0, 0.0, 0.0),
            }],
            None,
        );
        let numbers = vec![8u8];
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        options.unpaired_electrons = Some(2);
        let schema = LearnSchema::default_v050();
        let scales = schema.denorm_scales(&params).unwrap();
        let mut outputs = HashMap::new();
        for spec in schema.head_specs() {
            let rows = match spec.kind {
                crate::nn::heads::HeadKind::AtomWise => 1,
                crate::nn::heads::HeadKind::Global => 1,
            };
            outputs.insert(spec.name.clone(), Matrix::zeros(rows, spec.n_out));
        }
        let reference = run_electronic_core(&system, &template, options.clone()).unwrap();
        let grads = frozen_energy_head_gradients(
            &system,
            &params,
            &template,
            &options,
            &reference,
            &schema,
            &outputs,
            &scales,
            1.0e-4,
        )
        .unwrap();
        let scf_total = |outputs: &HashMap<String, Matrix>| -> f64 {
            let overlaid =
                build_overlaid_parameters(&params, &numbers, &schema, outputs, &scales).unwrap();
            let model = Gfn2PbcModel::with_params(&template, overlaid);
            let mut o = options.clone();
            o.initial_atomic_charges = Some(reference.atomic_charges.clone());
            o.initial_shell_charges = Some(reference.shell_charges.clone());
            run_electronic_core(&system, &model, o).unwrap().total_free
        };
        let fd_step = 1.0e-4;
        for (name, idx) in [("atom.gam", 0usize), ("shell.lev", 1), ("shell.exp", 0)] {
            let frozen_grad = grads[name].as_slice()[idx];
            let mut plus = outputs.clone();
            plus.get_mut(name).unwrap().as_mut_slice()[idx] += fd_step;
            let mut minus = outputs.clone();
            minus.get_mut(name).unwrap().as_mut_slice()[idx] -= fd_step;
            let full_fd = (scf_total(&plus) - scf_total(&minus)) / (2.0 * fd_step);
            assert!(
                (frozen_grad - full_fd).abs() < 5.0e-7 * (1.0 + full_fd.abs()),
                "{name}[{idx}] (O atom, uhf=2): frozen {frozen_grad:.10e} vs full FD {full_fd:.10e}"
            );
        }
    }

    /// The probe-loop reuse (cached image pairs with refreshed H0 prefactors,
    /// plus the carried-over AES/D4 terms) must be BIT-IDENTICAL to a full
    /// rebuild for every head the reuse claims not to reach — on a PERIODIC
    /// reference, where the cache is what makes the loop affordable.
    ///
    /// This is the self-check on [`head_moves_aes`]/[`head_moves_d4`]: a head
    /// wrongly declared harmless shows up here as a differing bit pattern long
    /// before it can silently bias a gradient class.
    #[test]
    fn frozen_term_reuse_is_bit_identical_for_every_head() {
        let a = 6.0 * 1.8897259886_f64;
        let lattice = crate::lattice::Lattice::new(
            crate::math::Mat3::from_columns(
                Vec3::new(a, 0.0, 0.0),
                Vec3::new(0.0, a, 0.0),
                Vec3::new(0.0, 0.0, a),
            ),
            [true, true, true],
        )
        .unwrap();
        let system = PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(1.4, 0.0, 0.0),
                },
                Atom {
                    z: 8,
                    position: Vec3::new(0.3, 3.1, 0.4),
                },
            ],
            Some(lattice),
        );
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let template = Gfn2PbcModel::new(params.clone());
        let numbers: Vec<u8> = system.atoms.iter().map(|at| at.z).collect();
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        options.integral_cutoff = 16.0;
        let schema = LearnSchema::default_v050();
        let scales = schema.denorm_scales(&params).unwrap();
        // Non-zero base outputs: the reuse must hold away from the baseline.
        let mut outputs = HashMap::new();
        let mut seed = 0.317_f64;
        for spec in schema.head_specs() {
            let rows = match spec.kind {
                crate::nn::heads::HeadKind::AtomWise => system.atoms.len(),
                crate::nn::heads::HeadKind::Global => 1,
            };
            let mut m = Matrix::zeros(rows, spec.n_out);
            for v in m.as_mut_slice() {
                // Bounded pseudo-random in +-0.02: large enough that the
                // derivative is taken away from the all-zero baseline, small
                // enough to stay inside the overlay's physical floors.
                seed = (seed * 7.717 + 0.311).fract();
                *v = 0.04 * (seed - 0.5);
            }
            outputs.insert(spec.name.clone(), m);
        }
        let reference = run_electronic_core(&system, &template, options.clone()).unwrap();

        let overlaid =
            build_overlaid_parameters(&params, &numbers, &schema, &outputs, &scales).unwrap();
        let basis = BasisSet::build(&system, &overlaid, BasisOptions::default()).unwrap();
        let mut cache_model = template.clone();
        cache_model.params = overlaid;
        let cache = FrozenIntegralCache::build(&system, &cache_model, &options, &basis).unwrap();
        let base_parts = frozen_orbital_energy_parts(
            &system,
            &cache_model,
            &options,
            &reference,
            Some(&cache),
            FrozenTermReuse::default(),
        )
        .unwrap();

        let step = 1.0e-4;
        for spec in schema.head_specs() {
            let head = spec.name.as_str();
            if head == "shell.exp" {
                continue; // basis-moving: the cache is deliberately bypassed
            }
            let mut probed = outputs.clone();
            probed.get_mut(head).unwrap().as_mut_slice()[0] += step;
            let mut model = template.clone();
            model.params =
                build_overlaid_parameters(&params, &numbers, &schema, &probed, &scales).unwrap();
            let full = frozen_orbital_energy_reusing(
                &system,
                &model,
                &options,
                &reference,
                None,
                FrozenTermReuse::default(),
            )
            .unwrap();
            let reused = frozen_orbital_energy_reusing(
                &system,
                &model,
                &options,
                &reference,
                Some(&cache),
                FrozenTermReuse {
                    aes: (!head_moves_aes(head)).then_some(base_parts.aes),
                    d4: (!head_moves_d4(head)).then_some(base_parts.d4),
                },
            )
            .unwrap();
            assert_eq!(
                full.to_bits(),
                reused.to_bits(),
                "head {head:?}: reuse gave {reused:.17e}, full rebuild {full:.17e} \
                 (delta {:.3e})",
                reused - full
            );
        }
    }

    #[test]
    fn frozen_energy_reproduces_converged_total() {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let system = water();
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        let reference = run_electronic_core(&system, &model, options.clone()).unwrap();
        let frozen = frozen_orbital_energy(&system, &model, &options, &reference).unwrap();
        let diff = (frozen - reference.total_internal).abs();
        assert!(
            diff < 1.0e-9,
            "frozen functional off the converged total by {diff:.3e} \
             ({frozen:.12} vs {:.12})",
            reference.total_internal
        );
    }

    /// The frozen functional must reproduce the converged total AT A
    /// RADIUS-SHIFTED reference too: the CN, the H0 polynomial scaling and
    /// the AES damping all read the per-atom radius overlay, and any
    /// consumption site still on the element tables shows up here as a
    /// baseline-level inconsistency (which the variational probes then see
    /// as a wrong derivative for every head whose FD interacts with it).
    #[test]
    fn frozen_energy_reproduces_converged_total_with_radius_overlay() {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let template = Gfn2PbcModel::new(params.clone());
        let system = water();
        let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        let schema = LearnSchema::default_v050();
        let scales = schema.denorm_scales(&params).unwrap();
        let mut outputs = HashMap::new();
        for spec in schema.head_specs() {
            let rows = match spec.kind {
                crate::nn::heads::HeadKind::AtomWise => numbers.len(),
                crate::nn::heads::HeadKind::Global => 1,
            };
            let mut m = Matrix::zeros(rows, spec.n_out);
            // ONLY the radius heads move, and by different amounts per atom,
            // so the inconsistency cannot hide in a symmetric cancellation.
            if matches!(
                spec.name.as_str(),
                "atom.rcov" | "atom.arad" | "atom.mprad" | "atom.mpvcn"
            ) {
                for (j, v) in m.as_mut_slice().iter_mut().enumerate() {
                    *v = 0.05 * ((j + 1) as f64).sin();
                }
            }
            outputs.insert(spec.name.clone(), m);
        }
        let overlaid =
            build_overlaid_parameters(&params, &numbers, &schema, &outputs, &scales).unwrap();
        let model = Gfn2PbcModel::with_params(&template, overlaid);
        let reference = run_electronic_core(&system, &model, options.clone()).unwrap();
        let parts =
            frozen_orbital_energy_parts(&system, &model, &options, &reference, None, FrozenTermReuse::default())
                .unwrap();
        let diff = (parts.total - reference.total_internal).abs();
        println!(
            "[radius overlay] frozen {:.12} vs converged {:.12} (diff {diff:.3e}); \
             aes {:.12} vs {:.12}; d4 {:.12} vs {:.12}",
            parts.total,
            reference.total_internal,
            parts.aes,
            reference.aes_energy,
            parts.d4,
            reference.d4_energy,
        );
        assert!(
            diff < 1.0e-9,
            "frozen functional off the radius-shifted converged total by {diff:.3e}"
        );
    }

    /// Frozen-orbital `dE/d(head output)` beside the FD of the FULLY
    /// RE-CONVERGED SCC total, one `(analytic, full_scf_fd)` pair per probe.
    /// The base outputs are non-zero so the derivative is taken away from the
    /// baseline (all-zero outputs are a special point).
    fn variational_probe_pairs(
        system: &PeriodicSystem,
        probes: &[(&str, usize)],
    ) -> Vec<(f64, f64)> {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let template = Gfn2PbcModel::new(params.clone());
        let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
        let mut options = ElectronicOptions::default();
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        let schema = LearnSchema::default_v050();
        let scales = schema.denorm_scales(&params).unwrap();
        let mut outputs = HashMap::new();
        for (i, spec) in schema.head_specs().iter().enumerate() {
            let rows = match spec.kind {
                crate::nn::heads::HeadKind::AtomWise => numbers.len(),
                crate::nn::heads::HeadKind::Global => 1,
            };
            let mut m = Matrix::zeros(rows, spec.n_out);
            for (j, v) in m.as_mut_slice().iter_mut().enumerate() {
                *v = 0.02 * ((i + 1) as f64).sin() * ((j + 3) as f64).cos();
            }
            outputs.insert(spec.name.clone(), m);
        }
        let overlaid =
            build_overlaid_parameters(&params, &numbers, &schema, &outputs, &scales).unwrap();
        let model = Gfn2PbcModel::with_params(&template, overlaid);
        let reference = run_electronic_core(system, &model, options.clone()).unwrap();
        let grads = frozen_energy_head_gradients(
            system,
            &params,
            &template,
            &options,
            &reference,
            &schema,
            &outputs,
            &scales,
            1.0e-4,
        )
        .unwrap();
        let scf_total = |outputs: &HashMap<String, Matrix>| -> f64 {
            let overlaid =
                build_overlaid_parameters(&params, &numbers, &schema, outputs, &scales).unwrap();
            let model = Gfn2PbcModel::with_params(&template, overlaid);
            let mut o = options.clone();
            o.initial_atomic_charges = Some(reference.atomic_charges.clone());
            o.initial_shell_charges = Some(reference.shell_charges.clone());
            run_electronic_core(system, &model, o).unwrap().total_internal
        };
        let fd_step = 1.0e-4;
        probes
            .iter()
            .map(|(name, idx)| {
                let frozen_grad = grads[*name].as_slice()[*idx];
                let mut plus = outputs.clone();
                plus.get_mut(*name).unwrap().as_mut_slice()[*idx] += fd_step;
                let mut minus = outputs.clone();
                minus.get_mut(*name).unwrap().as_mut_slice()[*idx] -= fd_step;
                (
                    frozen_grad,
                    (scf_total(&plus) - scf_total(&minus)) / (2.0 * fd_step),
                )
            })
            .collect()
    }

    fn assert_variational(system: &PeriodicSystem, probes: &[(&str, usize)], label: &str) {
        // Print EVERY pair before asserting, so one failure does not hide the
        // pattern across the remaining probes (the pattern is the diagnosis).
        let pairs = variational_probe_pairs(system, probes);
        let mut failed = Vec::new();
        for ((name, idx), (frozen, full_fd)) in probes.iter().zip(&pairs) {
            let bad = (frozen - full_fd).abs() >= 2.0e-7 * (1.0 + full_fd.abs());
            println!(
                "[var] {label} {name}[{idx}]: frozen {frozen:.10e} vs FD {full_fd:.10e}{}",
                if bad { "  <-- FAIL" } else { "" }
            );
            if bad {
                failed.push(format!("{name}[{idx}]"));
            }
        }
        assert!(
            failed.is_empty(),
            "{label}: variational mismatch on {failed:?}"
        );
    }

    /// Which heads `head_gradient_matches_full_scf_finite_difference` probes,
    /// hoisted so `variational_probes_cover_every_head` can assert the list
    /// stays complete as the schema grows.
    ///
    /// This is the coverage that matters most in the crate, because of how this
    /// class of defect presents: a head whose derivative reads a frozen table
    /// instead of the overlay-aware accessor produces an **identically zero**
    /// gradient, and nothing else in the suite notices. `global.ks` really did
    /// read `0.0` against a true `-0.5687` once, and the periodic image-pair
    /// cache reintroduced the same failure later for a different set of heads.
    /// The full-SCF finite difference is the only oracle that catches it,
    /// so every head has to be in this list.
    const VARIATIONAL_PROBES: &[(&str, usize)] = &[
            // analytic classes (one probe each; the full-SCF FD is the oracle
            // for the closed forms)
            ("atom.gam", 0usize),
            ("atom.gam3", 1),
            ("atom.repa", 2),
            ("atom.repb", 0),
            ("atom.dpol", 0),
            ("atom.qpol", 0),
            // per-atom electronegativity (H0 enscale chain): O and one H
            ("atom.en", 0),
            ("atom.en", 2),
            // the four RADIUS classes (frozen-FD probe route). rcov drives
            // the H0 CN chain (recomputed CN inside the frozen functional)
            // AND the AES damping CN; arad the H0 polynomial scaling; mprad
            // and mpvcn the AES damping logistic. O and one H each for the
            // two with distinct chains.
            ("atom.rcov", 0),
            ("atom.rcov", 1),
            ("atom.arad", 0),
            ("atom.mprad", 0),
            ("atom.mpvcn", 0),
            ("shell.lev", 1),
            ("shell.kcn", 0),
            ("shell.poly", 1),
            ("shell.lpar", 0),
            // K_{a,l} third-order multiplier: probe the O s-shell (idx 0) and
            // an H shell (idx 1 = O p-shell slot; H rows come via idx 4+).
            ("shell.third", 0),
            ("shell.third", 1),
            // every global (one probe each); all 22 are analytic for a
            // molecular reference
            ("global.ks", 0),
            ("global.kp", 0),
            ("global.kd", 0),
            ("global.ksd", 0),
            ("global.kpd", 0),
            ("global.kdiff", 0),
            ("global.enscale", 0),
            ("global.kexp", 0),
            ("global.gam3s", 0),
            ("global.gam3p", 0),
            ("global.gam3d1", 0),
            ("global.gam3d2", 0),
            ("global.aesdmp3", 0),
            ("global.aesdmp5", 0),
            ("global.aesexp", 0),
            ("global.aesshift", 0),
            ("global.aesrmax", 0),
            ("global.a1", 0),
            ("global.a2", 0),
            ("global.s8", 0),
            ("global.s9", 0),
            ("global.alphaj", 0),
            // Slater exponents (now analytic: the basis-moving derivative):
            // O s, O p and the first H s shell.
            ("shell.exp", 0),
            ("shell.exp", 1),
            ("shell.exp", 4),
    ];

    #[test]
    fn head_gradient_matches_full_scf_finite_difference() {
        // Variational check: frozen-orbital dE/d(head output) must equal the
        // FD of the FULLY RE-CONVERGED SCC total energy, for one component of
        // every analytic class plus the remaining frozen-FD one.
        assert_variational(&water(), VARIATIONAL_PROBES, "H2O");
    }

    /// Every head of the shipped schema must appear in [`VARIATIONAL_PROBES`].
    ///
    /// Without this, extending `LearnSchema` silently opts the new head out of
    /// the only check that can see a frozen-table/accessor mistake — the class
    /// of bug whose signature is a gradient that is exactly zero rather than
    /// merely wrong.
    #[test]
    fn variational_probes_cover_every_head() {
        let probed: std::collections::BTreeSet<&str> =
            VARIATIONAL_PROBES.iter().map(|(name, _)| *name).collect();
        let missing: Vec<String> = crate::nn::overlay::LearnSchema::default_v050()
            .head_specs()
            .iter()
            .map(|spec| spec.name.clone())
            .filter(|name| !probed.contains(name.as_str()))
            .collect();
        assert!(
            missing.is_empty(),
            "these heads have no full-SCF variational probe, so a zero or wrong \
             analytic dE/dp for them would go undetected: {missing:?}"
        );
        // And nothing stale: a probe naming a head the schema dropped would
        // fail at run time inside `assert_variational` with a less obvious
        // message than this one.
        let known: std::collections::BTreeSet<String> =
            crate::nn::overlay::LearnSchema::default_v050()
                .head_specs()
                .iter()
                .map(|spec| spec.name.clone())
                .collect();
        let unknown: Vec<&str> = probed
            .iter()
            .copied()
            .filter(|name| !known.contains(*name))
            .collect();
        assert!(unknown.is_empty(), "probes name heads not in the schema: {unknown:?}");
    }

    #[test]
    fn d_shell_global_gradients_match_full_scf_fd() {
        // Water carries no d shell, so `kd`/`ksd`/`kpd`/`gam3d1`/`gam3d2` are
        // identically zero there and the probe above cannot see them. H2S2
        // makes all four Wolfsberg d branches and the kind-1 third-order
        // scaling non-zero; CuH covers the kind-2 one (Zn and beyond drop the
        // d shell in GFN2, so a group-11 metal is the smallest kind-2 probe).
        //
        // `kdiff` has no reachable branch under GFN2 at all: no element carries
        // two shells of the same angular momentum, so `is_valence` is always
        // true and the non-valence arms of `h0_scaling` are never taken. Its
        // exactly-zero gradient is the correct answer, not a missing term.
        let b = 1.8897259886_f64;
        let probes = [
            ("global.kd", 0usize),
            ("global.ksd", 0),
            ("global.kpd", 0),
            ("global.gam3d1", 0),
            ("global.gam3d2", 0),
            ("global.ks", 0),
            ("global.enscale", 0),
            ("global.alphaj", 0),
            // K_{a,l} of a d shell (atom 0, slot 2)
            ("shell.third", 2),
            // Slater exponent of a d shell (atom 0, slot 2): the analytic
            // basis-moving derivative through solid-harmonic d AOs.
            ("shell.exp", 2),
        ];
        let h2s2 = PeriodicSystem::new(
            vec![
                Atom {
                    z: 16,
                    position: Vec3::zero(),
                },
                Atom {
                    z: 16,
                    position: Vec3::new(2.055 * b, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(-0.1844 * b, 1.3293 * b, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(2.2394 * b, 0.0, 1.3293 * b),
                },
            ],
            None,
        );
        assert_variational(&h2s2, &probes, "H2S2");
        let cuh = PeriodicSystem::new(
            vec![
                Atom {
                    z: 29,
                    position: Vec3::zero(),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 0.0, 1.463 * b),
                },
            ],
            None,
        );
        assert_variational(&cuh, &probes, "CuH");
    }
}
