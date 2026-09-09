// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** NN-xTB TD-GFN2 excited-state gradients.
//!
//! The excited-state energy on the NN PES is `E*(R) = E_0(p(R), R) + omega(p(R), R)`,
//! so the exact gradient has the same two-term structure as the ground state:
//!
//! `dE*/dR = [dE*/dR at fixed p] + (dp/dR)^T (dE_0/dp + d omega/dp)`
//!
//! The first term is the validated fixed-parameter TD-GFN2 gradient evaluated
//! on the OVERLAID model; `dE_0/dp` is the frozen-orbital functional's
//! `dE/d(head output)` (`nn::param_grad`). The new piece is `d omega/dp`.
//!
//! **Why omega needs its own treatment.** The frozen-ORBITAL trick does not
//! apply to `omega`: the TDA eigenvalue is not stationary with respect to
//! orbital rotations, so its parameter derivative genuinely contains orbital
//! relaxation. What it *is* stationary in are the TDA AMPLITUDES (it is a
//! Rayleigh quotient of the TDA matrix `A(p)`), so
//!
//! `d omega/dp = t^T (dA/dp) t`  at the normalized reference amplitudes `t`.
//!
//! That identity is exploited here as a FROZEN-AMPLITUDE finite difference:
//! each probe re-converges the SCC at the shifted parameters — orbital
//! relaxation included, which is the part that must not be frozen — rebuilds
//! the TDA matrix, and contracts it with the REFERENCE amplitudes. No TDA
//! diagonalization is needed per probe, and freezing `t` is what tracks the
//! same excited state across the probe (a re-diagonalization would silently
//! follow a state crossing and produce a derivative of the wrong state).
//!
//! MO phases are aligned to the reference orbitals before the contraction:
//! the diagonal `sum t^2 (eps_a - eps_i)` is phase-blind, but the coupling
//! term `(sum_ia t_ia q_ia)^2` is not, and an eigensolver sign flip on a
//! single orbital would otherwise inject a spurious O(1) FD error.
//!
//! Scope: closed-shell molecular Gamma references (the fixed-parameter TD
//! gradient's own domain).

use crate::electronic::{run_electronic_core, ElectronicOptions, ElectronicResult};
use crate::error::{Gfn2Error, Result};
use crate::linalg::{lowdin_solve_generalized, Matrix};
use crate::model::Gfn2PbcModel;
use crate::nn::overlay::{build_overlaid_parameters, LearnSchema};
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;
use crate::TdaOptions;
use std::collections::HashMap;

/// `omega` of ONE state at frozen amplitudes: the Rayleigh quotient
/// `t^T A(p) t / t^T t` of the closed-shell TDA matrix built from
/// `electronic`, with the occupied-virtual pair space and MO phases taken
/// from `reference_mos`.
///
/// `amplitudes` are in the `CphfSpace::from_occupations` pair order, i.e.
/// exactly what `solve_tda_from_electronic_with_amplitudes` returns.
pub(crate) fn frozen_amplitude_excitation_energy(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    reference_mos: &Matrix,
    amplitudes: &[f64],
    options: TdaOptions,
) -> Result<f64> {
    let basis = &electronic.basis;
    let overlap = &electronic.integrals.overlap;
    let eig = lowdin_solve_generalized(&electronic.fock, overlap, options.davidson_tol.max(1.0e-12))?;
    let mos = phase_aligned_mos(&eig.vectors, reference_mos, overlap)?;
    let space = crate::cphf::CphfSpace::from_occupations(&electronic.occupations)?;
    if amplitudes.len() != space.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "frozen-amplitude omega: {} amplitudes for {} occupied-virtual pairs (the probe \
             changed the occupation pattern)",
            amplitudes.len(),
            space.len()
        )));
    }
    let gaps = crate::tda::orbital_gaps_for_space(&space, &eig.values)?;
    let shell_scc_kernel =
        crate::electronic::response_shell_scc_kernel_matrix(system, model, basis)?;
    let (transition, coupling) = match options.spin_adaptation.closed_shell_channel()? {
        crate::tda::ClosedShellSpinChannel::Singlet => (
            Some(crate::cphf::transition_shell_charges(
                basis,
                &mos,
                &electronic.occupations,
                overlap,
            )?),
            2.0_f64,
        ),
        crate::tda::ClosedShellSpinChannel::Triplet => (None, 0.0_f64),
    };
    let sigma = crate::tda::closed_shell_tda_sigma_vectors_precomputed(
        &shell_scc_kernel,
        &gaps,
        transition.as_deref(),
        coupling,
        std::slice::from_ref(&amplitudes.to_vec()),
    )?
    .remove(0);
    let num: f64 = amplitudes.iter().zip(sigma.iter()).map(|(t, s)| t * s).sum();
    let den: f64 = amplitudes.iter().map(|t| t * t).sum();
    if den <= 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "frozen-amplitude omega: zero amplitude vector".to_string(),
        ));
    }
    Ok(num / den)
}

/// Sign-align each column of `mos` with the corresponding reference orbital
/// under the metric `overlap` (`<ref_p|S|probe_p> < 0` flips the column).
fn phase_aligned_mos(mos: &Matrix, reference: &Matrix, overlap: &Matrix) -> Result<Matrix> {
    let n = mos.rows();
    if reference.rows() != n || reference.cols() != mos.cols() || overlap.rows() != n {
        return Err(Gfn2Error::InvalidInput(
            "frozen-amplitude omega: MO/overlap shape mismatch".to_string(),
        ));
    }
    let mut out = mos.clone();
    for p in 0..mos.cols() {
        let mut acc = 0.0;
        for mu in 0..n {
            let r = reference[(mu, p)];
            if r == 0.0 {
                continue;
            }
            let mut sc = 0.0;
            for nu in 0..n {
                sc += overlap[(mu, nu)] * mos[(nu, p)];
            }
            acc += r * sc;
        }
        if acc < 0.0 {
            for mu in 0..n {
                out[(mu, p)] = -out[(mu, p)];
            }
        }
    }
    Ok(out)
}

/// `d omega/d(head output)` for one excited state, by central finite
/// differences of [`frozen_amplitude_excitation_energy`] over the bounded
/// head-output space. Every probe re-converges the SCC (orbital relaxation is
/// part of the derivative) warm-started from the reference charges.
#[allow(clippy::too_many_arguments)]
pub fn excitation_head_gradients(
    system: &PeriodicSystem,
    base: &Gfn2Parameters,
    template: &Gfn2PbcModel,
    options: &ElectronicOptions,
    reference: &ElectronicResult,
    schema: &LearnSchema,
    head_outputs: &HashMap<String, Matrix>,
    scales: &HashMap<String, f64>,
    amplitudes: &[f64],
    tda_options: TdaOptions,
    step: f64,
) -> Result<HashMap<String, Matrix>> {
    if !(step.is_finite() && step > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "excitation_head_gradients: step must be positive".to_string(),
        ));
    }
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "NN-xTB excited-state gradients are molecular-only (the fixed-parameter TD-GFN2 \
             gradient's own domain)"
                .to_string(),
        ));
    }
    let numbers: Vec<u8> = system.atoms.iter().map(|a| a.z).collect();
    // Reference MOs define the phase convention every probe is aligned to.
    let reference_mos = lowdin_solve_generalized(
        &reference.fock,
        &reference.integrals.overlap,
        tda_options.davidson_tol.max(1.0e-12),
    )?
    .vectors;
    let omega_at = |outputs: &HashMap<String, Matrix>| -> Result<f64> {
        let overlaid = build_overlaid_parameters(base, &numbers, schema, outputs, scales)?;
        let model = Gfn2PbcModel::with_params(template, overlaid);
        let mut o = options.clone();
        o.initial_atomic_charges = Some(reference.atomic_charges.clone());
        o.initial_shell_charges = Some(reference.shell_charges.clone());
        let probed = run_electronic_core(system, &model, o)?;
        if !probed.converged {
            return Err(Gfn2Error::InvalidInput(
                "excitation_head_gradients: a probe SCC did not converge".to_string(),
            ));
        }
        frozen_amplitude_excitation_energy(
            system,
            &model,
            &probed,
            &reference_mos,
            amplitudes,
            tda_options,
        )
    };
    // Probe list in a deterministic order (the map iteration order is not).
    let mut names: Vec<&String> = head_outputs.keys().collect();
    names.sort();
    let mut probes: Vec<(String, usize)> = Vec::new();
    for name in names {
        for idx in 0..head_outputs[name].as_slice().len() {
            probes.push((name.clone(), idx));
        }
    }
    use rayon::prelude::*;
    let derivatives: Vec<Result<f64>> = probes
        .par_iter()
        .map(|(name, idx)| {
            let mut plus = head_outputs.clone();
            plus.get_mut(name).unwrap().as_mut_slice()[*idx] += step;
            let wp = omega_at(&plus)?;
            let mut minus = head_outputs.clone();
            minus.get_mut(name).unwrap().as_mut_slice()[*idx] -= step;
            let wm = omega_at(&minus)?;
            Ok((wp - wm) / (2.0 * step))
        })
        .collect();
    let mut grads: HashMap<String, Matrix> = head_outputs
        .iter()
        .map(|(name, values)| (name.clone(), Matrix::zeros(values.rows(), values.cols())))
        .collect();
    for ((name, idx), value) in probes.into_iter().zip(derivatives) {
        grads.get_mut(&name).unwrap().as_mut_slice()[idx] = value?;
    }
    Ok(grads)
}
