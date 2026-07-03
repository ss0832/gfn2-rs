// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal spin-projection diagnostics for spin-polarized GFN2 workflows.

use crate::electronic::ElectronicResult;
use crate::error::{Gfn2Error, Result};
use crate::linalg::{lowdin_solve_generalized, Matrix};
use crate::spin::{apply_spin_polarization_fock, spin_polarization_state, SpinPolarizationOptions};

#[derive(Clone, Copy, Debug)]
pub struct SpinProjectionOptions {
    pub spin_weight: f64,
}

impl Default for SpinProjectionOptions {
    fn default() -> Self {
        Self { spin_weight: 0.0 }
    }
}

#[derive(Clone, Debug)]
pub struct SpinProjectionResult {
    pub n_alpha: f64,
    pub n_beta: f64,
    pub s2_expected: f64,
    pub s2_actual: f64,
    pub delta_s2: f64,
    pub projection_energy: f64,
}

pub fn compute_spin_projection(
    overlap: &Matrix,
    alpha_mos: &Matrix,
    beta_mos: &Matrix,
    alpha_occ: &[f64],
    beta_occ: &[f64],
    options: SpinProjectionOptions,
) -> Result<SpinProjectionResult> {
    if alpha_mos.rows() != overlap.rows()
        || beta_mos.rows() != overlap.rows()
        || overlap.rows() != overlap.cols()
        || alpha_mos.cols() != alpha_occ.len()
        || beta_mos.cols() != beta_occ.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "spin-projection matrix dimension mismatch".to_string(),
        ));
    }
    let n_alpha = alpha_occ.iter().sum::<f64>();
    let n_beta = beta_occ.iter().sum::<f64>();
    let spin = 0.5 * (n_alpha - n_beta).abs();
    let s2_expected = spin * (spin + 1.0);
    let mut sab2 = 0.0_f64;
    for (i, &oi) in alpha_occ.iter().enumerate() {
        if oi <= 1.0e-10 {
            continue;
        }
        for (j, &oj) in beta_occ.iter().enumerate() {
            if oj <= 1.0e-10 {
                continue;
            }
            let weight = oi.min(1.0) * oj.min(1.0);
            let sij = mo_overlap_element(alpha_mos, beta_mos, overlap, i, j);
            sab2 += weight * sij * sij;
        }
    }
    let delta_s2 = n_beta - sab2;
    let s2_actual = s2_expected + delta_s2;
    let projection_energy = -options.spin_weight * delta_s2;
    Ok(SpinProjectionResult {
        n_alpha,
        n_beta,
        s2_expected,
        s2_actual,
        delta_s2,
        projection_energy,
    })
}

pub fn compute_spin_projection_from_electronic(
    electronic: &ElectronicResult,
    spin_polarization: &SpinPolarizationOptions,
    options: SpinProjectionOptions,
    eigen_tolerance: f64,
) -> Result<SpinProjectionResult> {
    let (alpha_fock, beta_fock) = if spin_polarization.enabled {
        let spin_state = spin_polarization_state(
            &electronic.basis,
            &spin_polarization.parameters,
            &electronic.spin_shell_magnetizations,
        )?;
        apply_spin_polarization_fock(
            &electronic.basis,
            &electronic.integrals.overlap,
            &electronic.fock,
            &spin_state.shell_potentials,
        )?
    } else {
        (electronic.fock.clone(), electronic.fock.clone())
    };
    let alpha = lowdin_solve_generalized(
        &alpha_fock,
        &electronic.integrals.overlap,
        eigen_tolerance.max(1.0e-12),
    )?;
    let beta = lowdin_solve_generalized(
        &beta_fock,
        &electronic.integrals.overlap,
        eigen_tolerance.max(1.0e-12),
    )?;
    compute_spin_projection(
        &electronic.integrals.overlap,
        &alpha.vectors,
        &beta.vectors,
        &electronic.alpha_occupations,
        &electronic.beta_occupations,
        options,
    )
}

fn mo_overlap_element(
    alpha_mos: &Matrix,
    beta_mos: &Matrix,
    overlap: &Matrix,
    alpha_col: usize,
    beta_col: usize,
) -> f64 {
    let n = overlap.rows();
    let mut value = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            value += alpha_mos[(mu, alpha_col)] * overlap[(mu, nu)] * beta_mos[(nu, beta_col)];
        }
    }
    value
}
