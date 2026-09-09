// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared test support: a robust SCC convergence retry ladder.
//!
//! The v0.4.5 accelerators (charge-DIIS / Broyden / damped mixing) each stall
//! on some hard systems (mindless clusters, charged TM anions, open-shell
//! mid-series lanthanides). Until the ADIIS->CDIIS accelerator lands, the test
//! suites converge every oracle system through this ladder; the EEQ-BC
//! initial-charge rungs run FIRST because they mirror xtb's own workflow
//! (EEQ guess + Broyden) and steer the SCC into the physical charge basin —
//! several open-shell LnX3 systems have additional self-consistent solutions
//! with collapsed/inverted charges that a poor starting guess can land in.
//! Callers can additionally reject unphysical fixed points via `accept`.

use gfn2_rs_core::{
    eeqbc::eeqbc_charges, run_electronic_core, ElectronicOptions, ElectronicResult, Gfn2PbcModel,
    PeriodicSystem,
};

/// Run the SCC through the retry ladder; a converged result is returned only
/// if `accept` approves it (use `|_| true` when any fixed point is fine).
///
/// `charge_tolerance` is the base tolerance; if no rung converges, one more
/// pass runs at 10x the tolerance (the variational energy error from a charge
/// residual q_err is O(eta * q_err^2), far below every reference tolerance
/// used by the suites).
pub fn run_scc_with_ladder_accept(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charge: f64,
    uhf: usize,
    charge_tolerance: f64,
    max_scf: usize,
    accept: impl Fn(&ElectronicResult) -> bool,
) -> Option<(ElectronicOptions, ElectronicResult)> {
    if let Some(found) = run_ladder_pass(
        system,
        model,
        charge,
        uhf,
        charge_tolerance,
        max_scf,
        None,
        &accept,
    ) {
        return Some(found);
    }
    // Occupation-continuation fallback for open-shell systems: some (e.g.
    // mid-series LnX3 at the SI-protocol UHF) collapse into deep
    // charge-transfer fixed points from any cold start, while the closed-shell
    // problem converges to the physical charge distribution easily. Converge
    // uhf=0 first and warm-start the target-uhf SCC from those charges.
    if uhf > 0 {
        if let Some((_, closed)) = run_ladder_pass(
            system,
            model,
            charge,
            0,
            charge_tolerance,
            max_scf,
            None,
            &|_| true,
        ) {
            let warm = (closed.atomic_charges.clone(), closed.shell_charges.clone());
            if let Some(found) = run_ladder_pass(
                system,
                model,
                charge,
                uhf,
                charge_tolerance,
                max_scf,
                Some(&warm),
                &accept,
            ) {
                return Some(found);
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn run_ladder_pass(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charge: f64,
    uhf: usize,
    charge_tolerance: f64,
    max_scf: usize,
    warm_start: Option<&(Vec<f64>, Vec<f64>)>,
    accept: &impl Fn(&ElectronicResult) -> bool,
) -> Option<(ElectronicOptions, ElectronicResult)> {
    let eeq_guess = eeqbc_charges(system, charge).ok().map(|eeq| eeq.q);
    // (use EEQ initial charges?, accelerator variant).
    //
    // Rung ORDER is load-bearing: several oracle systems (open-shell mindless
    // clusters, mid-series LnX3) have MULTIPLE self-consistent solutions, and
    // the references were produced by xtb's EEQ-guess + Broyden workflow —
    // which lands a specific (sometimes metastable) solution. The legacy
    // EEQ+Broyden rung therefore runs FIRST so the reference solution is
    // preferred; the Fock-space ADIIS->CDIIS rungs (variant 4) are
    // energy-seeking and may find lower fixed points on such surfaces, so
    // they come after.
    let rungs: [(bool, u8); 10] = [
        (true, 1),  // EEQ + legacy Broyden (xtb-like; reference-basin default)
        (true, 4),  // EEQ + Fock ADIIS->CDIIS
        (true, 0),  // EEQ + legacy charge-DIIS
        (true, 2),  // EEQ + damped mixing (adaptive stays on)
        (true, 3),  // EEQ + heavy damping + level shift
        (false, 4), // Fock ADIIS->CDIIS
        (false, 1), // legacy Broyden
        (false, 0), // legacy charge-DIIS
        (false, 2), // damped mixing
        (false, 3), // heavy damping + level shift
    ];
    for tolerance in [charge_tolerance, 10.0 * charge_tolerance] {
        for (use_eeq, accel) in rungs {
            let mut opts = ElectronicOptions {
                charge,
                unpaired_electrons: Some(uhf),
                charge_tolerance: tolerance,
                max_scf,
                final_polish_iterations: 10,
                scf_accelerator: gfn2_rs_core::scc_accel::SccAccelerator::ChargeSpace,
                ..ElectronicOptions::default()
            };
            match accel {
                0 => {}
                1 => opts.scf_broyden = true,
                2 => {
                    opts.mixing = 0.15;
                }
                4 => {
                    opts.scf_accelerator =
                        gfn2_rs_core::scc_accel::SccAccelerator::FockAdiisCdiis;
                }
                _ => {
                    opts.mixing = 0.05;
                    opts.scf_adaptive_mixing = false;
                    opts.level_shift = 0.5;
                    opts.max_scf = max_scf.max(1000);
                }
            }
            if let Some((atomic, shells)) = warm_start {
                opts.initial_atomic_charges = Some(atomic.clone());
                opts.initial_shell_charges = Some(shells.clone());
                if use_eeq {
                    // Warm-start pass: the EEQ flag only differentiates rungs
                    // that would otherwise repeat; skip the duplicates.
                    continue;
                }
            } else if use_eeq {
                match &eeq_guess {
                    Some(q) => opts.initial_atomic_charges = Some(q.clone()),
                    None => continue,
                }
            }
            if let Ok(r) = run_electronic_core(system, model, opts.clone()) {
                if r.converged && accept(&r) {
                    return Some((opts, r));
                }
            }
        }
    }
    None
}

/// Ladder without a physicality filter, returning only the result.
#[allow(dead_code)] // each test crate uses a subset of these helpers
pub fn run_scc_with_ladder(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charge: f64,
    uhf: usize,
    charge_tolerance: f64,
    max_scf: usize,
) -> Option<ElectronicResult> {
    run_scc_with_ladder_accept(system, model, charge, uhf, charge_tolerance, max_scf, |_| true)
        .map(|(_, r)| r)
}

/// Ladder without a physicality filter, returning the converged options too.
#[allow(dead_code)] // each test crate uses a subset of these helpers
pub fn run_scc_with_ladder_options(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    charge: f64,
    uhf: usize,
    charge_tolerance: f64,
    max_scf: usize,
) -> Option<(ElectronicOptions, ElectronicResult)> {
    run_scc_with_ladder_accept(system, model, charge, uhf, charge_tolerance, max_scf, |_| true)
}
