// SPDX-License-Identifier: GPL-3.0-or-later
//! Closed-shell TD-GFN2 response kernel: the singlet/triplet sigma-vector
//! products built from Mulliken transition shell charges and the shell-resolved
//! SCC kernel.

use crate::basis::BasisSet;
use crate::cphf::{transition_shell_charges, CphfSpace};
use crate::error::{Gfn2Error, Result};
use crate::linalg::{matrix_vector_product, Matrix};

use super::{dot, orbital_gaps_for_space};

pub fn tda_sigma_vectors(
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    mos: &Matrix,
    orbital_energies: &[f64],
    occupations: &[f64],
    overlap: &Matrix,
    vectors: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let space = CphfSpace::from_occupations(occupations)?;
    let orbital_gaps = orbital_gaps_for_space(&space, orbital_energies)?;
    let transition = transition_shell_charges(basis, mos, occupations, overlap)?;
    closed_shell_tda_sigma_vectors_precomputed(
        shell_scc_kernel,
        &orbital_gaps,
        Some(&transition),
        2.0,
        vectors,
    )
}

pub fn tda_triplet_sigma_vectors(
    orbital_energies: &[f64],
    occupations: &[f64],
    vectors: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let space = CphfSpace::from_occupations(occupations)?;
    let orbital_gaps = orbital_gaps_for_space(&space, orbital_energies)?;
    closed_shell_tda_sigma_vectors_precomputed(
        &Matrix::zeros(0, 0),
        &orbital_gaps,
        None,
        0.0,
        vectors,
    )
}

// pub(crate) for the module split
pub(crate) fn closed_shell_tda_sigma_vectors_precomputed(
    shell_scc_kernel: &Matrix,
    orbital_gaps: &[f64],
    transition: Option<&[Vec<f64>]>,
    coupling_scale: f64,
    vectors: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>> {
    let _p = crate::profile::scope("td_gfn2.gamma.sigma_vectors");
    if let Some(transition) = transition {
        if transition.len() != orbital_gaps.len() {
            return Err(Gfn2Error::InvalidInput(
                "TDA transition-charge dimension mismatch".to_string(),
            ));
        }
        if shell_scc_kernel.rows() != shell_scc_kernel.cols() {
            return Err(Gfn2Error::InvalidInput(
                "TDA SCC kernel must be square".to_string(),
            ));
        }
        for qia in transition {
            if qia.len() != shell_scc_kernel.rows() {
                return Err(Gfn2Error::InvalidInput(
                    "TDA transition-charge/kernel shell dimension mismatch".to_string(),
                ));
            }
        }
    } else if coupling_scale != 0.0 {
        return Err(Gfn2Error::InvalidInput(
            "TDA SCC coupling requested without transition charges".to_string(),
        ));
    }

    let mut out = Vec::with_capacity(vectors.len());
    for vector in vectors {
        if vector.len() != orbital_gaps.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "TDA trial vector has length {}, expected {}",
                vector.len(),
                orbital_gaps.len()
            )));
        }
        let mut sigma = orbital_gaps
            .iter()
            .zip(vector.iter())
            .map(|(&gap, &u)| gap * u)
            .collect::<Vec<_>>();
        if coupling_scale != 0.0 {
            let transition = transition.expect("transition checked above");
            let mut induced_shell_charges = vec![0.0_f64; shell_scc_kernel.rows()];
            for (qia, &u) in transition.iter().zip(vector.iter()) {
                if u == 0.0 {
                    continue;
                }
                for (shell, &q) in qia.iter().enumerate() {
                    induced_shell_charges[shell] += q * u;
                }
            }
            let shell_potential = matrix_vector_product(shell_scc_kernel, &induced_shell_charges)?;
            for (row, qia) in transition.iter().enumerate() {
                sigma[row] += coupling_scale * dot(qia, &shell_potential);
            }
        }
        out.push(sigma);
    }
    Ok(out)
}
