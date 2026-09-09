// SPDX-License-Identifier: GPL-3.0-or-later
//! Bloch (k-point) CPHF response machinery: complex AO-derivative and RHS
//! builders, the k-resolved solves, and the band-response Hessian forms.

use crate::aes::ewald_aes_potentials;
use crate::basis::BasisSet;
use crate::electronic::{
    KPointAoResponse, KPointAoResponsePoint, KPointGradientBands, KScfBand, KScfPoint,
};
use crate::error::{Gfn2Error, Result};
use crate::integrals::{contracted_pair_bound, contracted_pair_with_derivatives};
use crate::kpoints::KPoint;
use crate::lattice::ImageOffset;
use crate::linalg::{matrix_vector_product, Matrix};
use crate::math::Vec3;
use crate::multipole::AtomicMultipole;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;

use super::gamma::{accumulate_moments_on_atom, aes_response_charged_cell};
use super::rhs_gamma::{
    ao_derivative_tasks, ao_derivative_worker_count, bloch_aes_fock_pair_projection_derivative,
    combine_bloch_ao_derivative_partials, combine_rhs_partials, zero_bloch_ao_derivative_matrices,
    zero_rhs_vectors,
};
use super::solver::{
    apply_scc_coupling_matrix_from_transition, build_dense_cphf_operator, solve_cphf_dense,
    solve_cphf_preconditioned, solve_dense_linear_system,
};
use super::{
    accumulate_pair_multipoles_on_atom, add_multipole_vectors, bloch_aes_fock_pair_from_moments,
    build_aes_cphf_pairs, component, fermi_dirac_occupation_derivative,
    finalize_transition_multipoles, h0_cn_derivative_coefficients, h0_prefactor_and_derivatives,
    symmetrize_real_matrix, weight_difference_quotient, weighted_energy_difference_quotient,
    zero_multipoles, AesCphfPair, AoDerivativeOptions, AoDerivativeTask, BlochAesCphfKernel,
    BlochAoDerivativeMatrices, BlochCartesianCphfHessianResult, CphfDerivativePotential,
    CphfOptions, CphfSolution,
};

#[derive(Clone, Debug)]
// pub(crate) for the module split
pub(crate) struct BlochCphfProblem<'a> {
    pub(crate) basis: &'a BasisSet,
    pub(crate) shell_scc_kernel: &'a Matrix,
    pub(crate) points: Vec<BlochCphfPoint>,
    pub(crate) diagonal: Vec<f64>,
    pub(crate) transition_shell_charges: Vec<Vec<f64>>,
    pub(crate) labels: Vec<BlochCphfLabel>,
}

#[derive(Clone, Debug)]
// pub(crate) for the module split
pub(crate) struct BlochCphfPoint {
    pub(crate) point: KScfPoint,
}

#[derive(Clone, Copy, Debug)]
// pub(crate) for the module split
pub(crate) struct BlochCphfLabel {
    pub(crate) point: usize,
    pub(crate) occupied: usize,
    pub(crate) virtual_orbital: usize,
    /// Which of the TWO real directions this amplitude spans.
    ///
    /// A Hermitian occupied -> virtual response block at one k is spanned by
    /// two real directions per `(i, a)` pair,
    ///
    /// ```text
    /// R+_ia = |a><i| + |i><a|            (imaginary = false)
    /// R-_ia = i( |a><i| - |i><a| )       (imaginary = true)
    /// ```
    ///
    /// and BOTH are needed: carrying only `R+` is a Ritz restriction of the
    /// exact CPHF quadratic form, which leaves the Hessian too stiff by a
    /// positive-semidefinite Gram matrix built from `Im <i|(dF_k - eps_i dS_k)|a>`.
    /// At a time-reversal-invariant k that imaginary part vanishes identically,
    /// which is why the defect is invisible on all-TRIM meshes.
    ///
    /// The overall sign of the `R-` channel is unobservable; what matters is
    /// that every site uses the SAME `R-` operator. This file fixes it as
    /// `G'_{mu,nu} = i( conj(c_i[mu]) c_a[nu] - conj(c_a[mu]) c_i[nu] )` in the
    /// file-wide `stored = conj(natural)` coefficient convention, so that the
    /// projection of any Hermitian `M` onto the channel is `-Im <i|M|a>` where
    /// the `R+` projection is `Re <i|M|a>`.
    pub(crate) imaginary: bool,
}

impl<'a> BlochCphfProblem<'a> {
    // pub(crate) for the module split
    pub(crate) fn build(
        basis: &'a BasisSet,
        shell_scc_kernel: &'a Matrix,
        bands: KPointGradientBands,
    ) -> Result<Self> {
        let nshell = basis.shells.len();
        if shell_scc_kernel.rows() != nshell || shell_scc_kernel.cols() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF SCC kernel shape does not match basis shells".to_string(),
            ));
        }
        if bands.beta.is_some() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF Hessian response is currently implemented for closed-shell k-point references only"
                    .to_string(),
            ));
        }
        Self::build_channel(basis, shell_scc_kernel, bands.closed_or_common, 2.0)
    }

    /// Build the per-k occ-virt problem for ONE set of bands with a given
    /// filled-band occupation.
    ///
    /// `build` is this with the closed-shell occupation 2 and the whole
    /// `KPointGradientBands`; the spin-polarized Bloch CPHF
    /// (`super::spin_bloch`) calls it once per channel with occupation 1 and
    /// couples the two problems itself.
    pub(crate) fn build_channel(
        basis: &'a BasisSet,
        shell_scc_kernel: &'a Matrix,
        channel_points: Vec<KScfPoint>,
        filled_occupation: f64,
    ) -> Result<Self> {
        let nshell = basis.shells.len();
        if shell_scc_kernel.rows() != nshell || shell_scc_kernel.cols() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF SCC kernel shape does not match basis shells".to_string(),
            ));
        }
        let mut points = Vec::with_capacity(channel_points.len());
        let mut diagonal = Vec::new();
        let mut transitions = Vec::new();
        let mut labels = Vec::new();
        for point in channel_points {
            append_bloch_cphf_point(
                basis,
                &mut points,
                &mut diagonal,
                &mut transitions,
                &mut labels,
                point,
                filled_occupation,
            )?;
        }
        if diagonal.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF requires at least one occupied-virtual band pair".to_string(),
            ));
        }
        Ok(Self {
            basis,
            shell_scc_kernel,
            points,
            diagonal,
            transition_shell_charges: transitions,
            labels,
        })
    }

    /// Build a problem holding only the per-k band data (no occ-virt labels,
    /// diagonal gaps or transition charges).  Used by the finite-temperature
    /// (Mermin) Bloch response, which works in the full band-pair space and so
    /// needs neither the occ-virt amplitude structure nor the integer-occupation
    /// guard that [`build`](Self::build) enforces for the strict T=0 path.
    fn build_density_only(
        basis: &'a BasisSet,
        shell_scc_kernel: &'a Matrix,
        bands: KPointGradientBands,
    ) -> Result<Self> {
        let nshell = basis.shells.len();
        if shell_scc_kernel.rows() != nshell || shell_scc_kernel.cols() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF SCC kernel shape does not match basis shells".to_string(),
            ));
        }
        if bands.beta.is_some() {
            return Err(Gfn2Error::InvalidInput(
                "finite-temperature Bloch CPHF response is implemented for closed-shell k-point references only"
                    .to_string(),
            ));
        }
        let points = bands
            .closed_or_common
            .into_iter()
            .map(|point| BlochCphfPoint { point })
            .collect::<Vec<_>>();
        if points.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "finite-temperature Bloch CPHF response requires at least one k-point".to_string(),
            ));
        }
        Ok(Self {
            basis,
            shell_scc_kernel,
            points,
            diagonal: Vec::new(),
            transition_shell_charges: Vec::new(),
            labels: Vec::new(),
        })
    }

    // pub(crate) for the module split
    pub(crate) fn len(&self) -> usize {
        self.diagonal.len()
    }

    // pub(crate) for the module split
    pub(crate) fn sigma(
        &self,
        aes_kernel: Option<&BlochAesCphfKernel<'_>>,
        amplitudes: &[f64],
    ) -> Result<Vec<f64>> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "Bloch CPHF vector has length {}, expected {}",
                amplitudes.len(),
                self.len()
            )));
        }
        let mut out = self
            .diagonal
            .iter()
            .zip(amplitudes.iter())
            .map(|(&gap, &u)| gap * u)
            .collect::<Vec<_>>();
        let coupling = apply_scc_coupling_matrix_from_transition(
            self.shell_scc_kernel,
            &self.transition_shell_charges,
            amplitudes,
        )?;
        for (dst, add) in out.iter_mut().zip(coupling.iter()) {
            *dst += *add;
        }
        if let Some(kernel) = aes_kernel {
            let coupling = kernel.apply(self, amplitudes)?;
            let aes_scale = if std::env::var("GFN2_DIAG_BLOCH_AES_KERNEL_SIGN_FLIP").is_ok() {
                -1.0
            } else if std::env::var("GFN2_DIAG_BLOCH_AES_KERNEL_HALF").is_ok() {
                0.5
            } else if std::env::var("GFN2_DIAG_BLOCH_AES_KERNEL_DOUBLE").is_ok() {
                2.0
            } else {
                1.0
            };
            for (dst, add) in out.iter_mut().zip(coupling.iter()) {
                *dst += aes_scale * *add;
            }
        }
        Ok(out)
    }
}

fn append_bloch_cphf_point(
    basis: &BasisSet,
    points: &mut Vec<BlochCphfPoint>,
    diagonal: &mut Vec<f64>,
    transitions: &mut Vec<Vec<f64>>,
    labels: &mut Vec<BlochCphfLabel>,
    point: KScfPoint,
    // Occupation a FILLED band carries: 2 for a closed-shell reference, 1 for
    // one channel of a spin-polarized one. Everything downstream of this guard
    // (`bloch_response_density`, `bloch_response_shell_charges`,
    // `add_bloch_occupied_metric_response`) already reads the band occupations
    // themselves, so the occupation convention is the ONLY closed-shell
    // assumption in the per-k build.
    filled_occupation: f64,
) -> Result<()> {
    let point_index = points.len();
    let mut occupied = Vec::new();
    let mut virtuals = Vec::new();
    for (band_idx, band) in point.bands.iter().enumerate() {
        let integer = band.occupation.abs() <= 1.0e-8
            || (band.occupation - filled_occupation).abs() <= 1.0e-8;
        if !integer {
            return Err(Gfn2Error::InvalidInput(format!(
                "Bloch CPHF response requires integer band occupations (0 or \
                 {filled_occupation}); disable electronic temperature"
            )));
        }
        if band.occupation > 1.0e-8 {
            occupied.push(band_idx);
        } else {
            virtuals.push(band_idx);
        }
    }
    // Deliberate, checked economy: at a k-point whose response is provably real
    // the `R-` partner solves to exactly zero, so it is not pushed at all. See
    // `bloch_point_response_is_real` for the two conditions that are verified
    // before the channel is dropped.
    let real_only = bloch_point_response_is_real(&point);
    for &i in &occupied {
        for &a in &virtuals {
            let gap = point.bands[a].energy - point.bands[i].energy;
            if gap <= 1.0e-12 {
                continue;
            }
            for imaginary in [false, true] {
                if imaginary && real_only {
                    continue;
                }
                let mut q = bloch_transition_shell_charge(basis, &point, i, a, imaginary)?;
                let scale = point.kpoint.weight.sqrt();
                for value in &mut q {
                    *value *= scale;
                }
                // Both channels of a pair share the SAME orbital-energy gap:
                // the CPHF diagonal is `eps_a - eps_i` for either direction.
                diagonal.push(gap);
                transitions.push(q);
                labels.push(BlochCphfLabel {
                    point: point_index,
                    occupied: i,
                    virtual_orbital: a,
                    imaginary,
                });
            }
        }
    }
    points.push(BlochCphfPoint { point });
    Ok(())
}

/// `true` when the `R-` (imaginary) response channel at this k-point is
/// identically zero, so it can be left out of the label set.
///
/// Two independent conditions are required, and BOTH are checked here rather
/// than assumed:
///
/// 1. the k-point is time-reversal invariant (every fractional component is 0
///    or 1/2), so every Bloch phase `e^{ikT}` is `+-1` and `H(k)`, `S(k)` and
///    every Bloch AO derivative matrix are REAL symmetric; and
/// 2. the band coefficients the eigensolver actually returned are real.
///
/// Under both, every `R-` projection `-Im <i|M|a>` and every `R-` transition
/// charge is exactly zero, the channel decouples from `R+`, and its amplitude
/// is zero for every perturbation — dropping it changes nothing. A
/// complex-phased band at a TRIM k fails condition 2 and keeps its `R-`
/// partner, so the economy can never silently lose a live channel.
fn bloch_point_response_is_real(point: &KScfPoint) -> bool {
    let trim = point
        .kpoint
        .fractional
        .iter()
        .all(|value| (2.0 * value - (2.0 * value).round()).abs() <= 1.0e-10);
    if !trim {
        return false;
    }
    point.bands.iter().all(|band| {
        band.coeff_im
            .iter()
            .all(|value| value.abs() <= 1.0e-10)
    })
}

pub(crate) fn solve_bloch_cartesian_cphf_hessian_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    bands: KPointGradientBands,
    coordination_numbers: &[f64],
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
) -> Result<BlochCartesianCphfHessianResult> {
    let _profile = crate::profile::scope("cphf.bloch_cartesian.total");
    let ndim = 3 * system.atoms.len();
    derivative_potential.validate(system, basis)?;
    let problem = BlochCphfProblem::build(basis, shell_scc_kernel, bands)?;
    let aes_kernel = if std::env::var("GFN2_DIAG_NO_BLOCH_AES_KERNEL").is_err() {
        if let Some(aes_options) = derivative_potential.aes_response {
            let _profile = crate::profile::scope("cphf.bloch_cartesian.aes_transition_kernel");
            Some(BlochAesCphfKernel::build(
                system,
                params,
                &problem,
                ao_derivative_options,
                aes_options,
            )?)
        } else {
            None
        }
    } else {
        None
    };
    let mut rhs_vectors = {
        let _profile = crate::profile::scope("cphf.bloch_cartesian.derivative_rhs");
        bloch_cartesian_cphf_rhs_vectors(
            system,
            params,
            coordination_numbers,
            ao_derivative_options,
            derivative_potential,
            &problem,
        )?
    };
    if rhs_vectors.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF RHS coordinate count mismatch".to_string(),
        ));
    }
    let derivative_matrices = {
        let _profile = crate::profile::scope("cphf.bloch_cartesian.derivative_matrices");
        bloch_cartesian_ao_derivative_matrices(
            system,
            params,
            coordination_numbers,
            ao_derivative_options,
            derivative_potential,
            &problem,
        )?
    };
    if derivative_matrices.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch AO derivative coordinate count mismatch".to_string(),
        ));
    }
    add_bloch_metric_scc_rhs(&mut rhs_vectors, &problem, &derivative_matrices, 1.0)?;
    // Bloch metric-AES RHS is ON by default: the occ-occ metric density's AES
    // potential is a genuine source term in the CPHF equation (the k-point
    // analogue of the metric-SCC RHS above), and with the AES dV RHS term it
    // makes the FD response satisfy the CPHF equation to ~1e-11.  Disable for
    // diagnostics with GFN2_DIAG_NO_BLOCH_METRIC_AES_RHS.
    if let Some(kernel) = aes_kernel.as_ref() {
        if std::env::var("GFN2_DIAG_NO_BLOCH_METRIC_AES_RHS").is_err() {
            add_bloch_metric_aes_rhs(&mut rhs_vectors, &problem, &derivative_matrices, kernel)?;
        }
    }
    let mut solutions = Vec::with_capacity(ndim);
    let mut converged = true;
    let mut max_residual_norm = 0.0_f64;
    {
        let _profile = crate::profile::scope("cphf.bloch_cartesian.solve_columns");
        let mut total_iterations = 0usize;
        let dense_operator = if std::env::var("GFN2_DIAG_BLOCH_CPHF_DENSE_SOLVE").is_ok() {
            Some(build_dense_cphf_operator(problem.len(), |u| {
                problem.sigma(aes_kernel.as_ref(), u)
            })?)
        } else {
            None
        };
        for rhs in &rhs_vectors {
            let solution = if let Some(operator) = dense_operator.as_ref() {
                solve_cphf_dense(operator, rhs)?
            } else {
                // Jacobi-preconditioned CG with the per-k band gaps as the
                // dominant diagonal (mirrors the Gamma path).
                solve_cphf_preconditioned(
                    |u| problem.sigma(aes_kernel.as_ref(), u),
                    rhs,
                    &problem.diagonal,
                    cphf_options.tol,
                    cphf_options.max_iter,
                )?
            };
            total_iterations += solution.iterations;
            converged &= solution.converged;
            max_residual_norm = max_residual_norm.max(solution.residual_norm);
            solutions.push(solution);
        }
        crate::profile::event("cphf.bloch_cartesian_total_iterations", total_iterations);
    }
    let mut ao_responses = {
        let _profile = crate::profile::scope("cphf.bloch_cartesian.response_densities");
        let mut out = Vec::with_capacity(ndim);
        for (coord, solution) in solutions.iter().enumerate() {
            let mut response = bloch_response_density(&problem, &solution.amplitudes)?;
            if std::env::var("GFN2_DIAG_BLOCH_RESPONSE_ORBITAL_ONLY").is_err() {
                add_bloch_occupied_metric_response(
                    &mut response,
                    &problem,
                    &derivative_matrices[coord],
                )?;
            }
            out.push(response);
        }
        out
    };
    // The orbital/metric SPLIT of the shell-charge response: `orbital` from the
    // CPHF amplitudes alone, `metric` as the remainder of the total. Only
    // `hessian::tests` reads them, as the arbiter that separates the two
    // contributions against their own finite differences - see the field-level
    // note on `BlochCartesianCphfHessianResult`.
    let orbital_shell_charge_responses = solutions
        .iter()
        .map(|solution| bloch_response_shell_charges(&problem, &solution.amplitudes))
        .collect::<Result<Vec<_>>>()?;
    let full_shell_charge_responses = ao_responses
        .iter()
        .zip(derivative_matrices.iter())
        .map(|(response, derivatives)| {
            bloch_response_shell_charges_from_response(&problem, response, derivatives)
        })
        .collect::<Result<Vec<_>>>()?;
    let metric_shell_charge_responses = full_shell_charge_responses
        .iter()
        .zip(orbital_shell_charge_responses.iter())
        .map(|(full, orbital)| {
            full.iter()
                .zip(orbital.iter())
                .map(|(&f, &o)| f - o)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let shell_charge_responses = full_shell_charge_responses.clone();
    let aes_multipole_responses = if let Some(kernel) = aes_kernel.as_ref() {
        solutions
            .iter()
            .map(|solution| kernel.induced_response_multipoles(&solution.amplitudes))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    // Induced-SCC-potential (charge-response) contribution to the Bloch energy-weighted
    // density, the k-point analogue of the Gamma `response_fock` dW term. Without it the
    // Bloch relaxed Hessian over-disperses the k-dependence.
    for (response, shell_response) in ao_responses.iter_mut().zip(shell_charge_responses.iter()) {
        add_bloch_response_fock_energy_weighted(response, &problem, shell_response)?;
    }
    if let Some(kernel) = aes_kernel.as_ref() {
        if std::env::var("GFN2_DIAG_NO_BLOCH_AES_DW").is_err() {
            let dw_full_dm = std::env::var("GFN2_DIAG_BLOCH_AES_DW_SPLIT_DM").is_err();
            for (coord, response) in ao_responses.iter_mut().enumerate() {
                let multipoles = if std::env::var("GFN2_DIAG_BLOCH_AES_DW_ORBITAL_DM").is_ok() {
                    aes_multipole_responses[coord].clone()
                } else if dw_full_dm {
                    // Uniform full-delta-P multipole response, matching the
                    // assembly AES cross: the FULL response density (orbital +
                    // occ-occ metric) times the moments, plus the explicit
                    // moment-integral derivative.  bloch_metric_aes_multipoles
                    // computes exactly density*moments + explicit, so feeding it
                    // the full ao_response (instead of just the metric piece)
                    // yields the consistent uniform response and avoids the
                    // orbital/metric weight-convention mismatch that over-
                    // disperses the Bloch AES Hessian.
                    bloch_metric_aes_multipoles(
                        system,
                        &problem,
                        &kernel.pairs,
                        coord,
                        &*response,
                        &derivative_matrices[coord],
                    )?
                } else {
                    let mut metric_response = KPointAoResponse {
                        points: problem
                            .points
                            .iter()
                            .map(|point| KPointAoResponsePoint {
                                kpoint: point.point.kpoint,
                                density_re: Matrix::zeros(problem.basis.len(), problem.basis.len()),
                                density_im: Matrix::zeros(problem.basis.len(), problem.basis.len()),
                                spin_density_re: Matrix::zeros(
                                    problem.basis.len(),
                                    problem.basis.len(),
                                ),
                                spin_density_im: Matrix::zeros(
                                    problem.basis.len(),
                                    problem.basis.len(),
                                ),
                                energy_weighted_re: Matrix::zeros(
                                    problem.basis.len(),
                                    problem.basis.len(),
                                ),
                                energy_weighted_im: Matrix::zeros(
                                    problem.basis.len(),
                                    problem.basis.len(),
                                ),
                            })
                            .collect(),
                    };
                    add_bloch_occupied_metric_response(
                        &mut metric_response,
                        &problem,
                        &derivative_matrices[coord],
                    )?;
                    let metric = bloch_metric_aes_multipoles(
                        system,
                        &problem,
                        &kernel.pairs,
                        coord,
                        &metric_response,
                        &derivative_matrices[coord],
                    )?;
                    add_multipole_vectors(&aes_multipole_responses[coord], &metric)?
                };
                add_bloch_aes_response_fock_energy_weighted(
                    response,
                    &problem,
                    kernel,
                    &multipoles,
                )?;
            }
        }
    }
    let band_response_hessian =
        assemble_bloch_band_response_hessian(&ao_responses, &derivative_matrices)?;
    let rhs_response_hessian =
        assemble_bloch_hessian_response_from_rhs(&problem, &rhs_vectors, &solutions)?;
    let labels = problem.labels.clone();
    Ok(BlochCartesianCphfHessianResult {
        ao_responses,
        shell_charge_responses,
        orbital_shell_charge_responses,
        metric_shell_charge_responses,
        aes_multipole_responses,
        band_response_hessian,
        rhs_response_hessian,
        solutions,
        labels,
        converged,
        max_residual_norm,
    })
}

/// Result of the finite-temperature (Mermin) non-Gamma Bloch CPHF Hessian
/// response.  Mirrors the integer [`BlochCartesianCphfHessianResult`] fields that
/// [`crate::hessian::bloch_cphf_response_hessian`] consumes, so the same assembly
/// contracts both the integer and the fractional-occupation responses.
pub(crate) struct BlochFiniteTemperatureCphfResult {
    pub(crate) ao_responses: Vec<KPointAoResponse>,
    pub(crate) shell_charge_responses: Vec<Vec<f64>>,
    pub(crate) aes_multipole_responses: Vec<Vec<AtomicMultipole>>,
    pub(crate) converged: bool,
    pub(crate) max_residual_norm: f64,
}

/// Complex MO transform `(C^dagger M C)` of an AO matrix `M = m_re + i m_im` over
/// the bands at one k-point.  Element-for-element identical to repeated
/// [`bloch_complex_mo_matrix_element`] calls, but evaluates the whole
/// `norb x norb` block in `O(n^3)` instead of `O(n^4)`.
fn bloch_full_mo_transform(
    m_re: &Matrix,
    m_im: &Matrix,
    bands: &[KScfBand],
) -> Result<(Matrix, Matrix)> {
    let norb = bands.len();
    let mut out_re = Matrix::zeros(norb, norb);
    let mut out_im = Matrix::zeros(norb, norb);
    for s in 0..norb {
        let (mc_re, mc_im) =
            bloch_complex_matvec(m_re, m_im, &bands[s].coeff_re, &bands[s].coeff_im)?;
        for (r, band_r) in bands.iter().enumerate() {
            let mut acc_re = 0.0_f64;
            let mut acc_im = 0.0_f64;
            for mu in 0..mc_re.len() {
                // conj(C_r[mu]) * (M C_s)[mu]
                acc_re += band_r.coeff_re[mu] * mc_re[mu] + band_r.coeff_im[mu] * mc_im[mu];
                acc_im += band_r.coeff_re[mu] * mc_im[mu] - band_r.coeff_im[mu] * mc_re[mu];
            }
            out_re[(r, s)] = acc_re;
            out_im[(r, s)] = acc_im;
        }
    }
    Ok((out_re, out_im))
}

/// Per-k induced isotropic-SCC Fock blocks `F(k)[mu,nu] = -0.5 (v_mu + v_nu) S(k)[mu,nu]`
/// for a real shell potential `v` -- the k-point analogue of
/// [`scalar_response_fock_matrix`].
fn bloch_induced_scc_fock_blocks(
    problem: &BlochCphfProblem<'_>,
    shell_potential: &[f64],
) -> Vec<(Matrix, Matrix)> {
    let n = problem.basis.len();
    problem
        .points
        .iter()
        .map(|point| {
            let overlap = &point.point.matrices.overlap;
            let mut re = Matrix::zeros(n, n);
            let mut im = Matrix::zeros(n, n);
            for mu in 0..n {
                let v_mu = shell_potential[problem.basis.aos[mu].shell_index];
                for nu in 0..n {
                    let v_nu = shell_potential[problem.basis.aos[nu].shell_index];
                    let coeff = -0.5 * (v_mu + v_nu);
                    re[(mu, nu)] = coeff * overlap.re[(mu, nu)];
                    im[(mu, nu)] = coeff * overlap.im[(mu, nu)];
                }
            }
            (re, im)
        })
        .collect()
}

/// Assemble the single-k Mermin AO density (and, if requested, energy-weighted)
/// response from the precomputed MO-basis Fock/overlap responses, the
/// orbital-energy response `eps_x` and the occupation response `focc_x` (which
/// already carries the global chemical-potential shift).  Complex generalisation
/// of [`finite_temperature_response_matrix`] /
/// [`finite_temperature_energy_weighted_response_matrix`]: the difference
/// quotients are real, only `F~_rs`, `S~_rs` and the resulting `D_rs` are complex,
/// and `D` is Hermitian (`D_sr = conj(D_rs)`).
#[allow(clippy::too_many_arguments)]
fn bloch_finite_temperature_density_point(
    point: &KScfPoint,
    f_mo_re: &Matrix,
    f_mo_im: &Matrix,
    s_mo_re: &Matrix,
    s_mo_im: &Matrix,
    eps_x: &[f64],
    focc_x: &[f64],
    kt: f64,
    want_energy_weighted: bool,
) -> Result<KPointAoResponsePoint> {
    let bands = &point.bands;
    let norb = bands.len();
    let n = if norb > 0 { bands[0].coeff_re.len() } else { 0 };
    let mut density_re = Matrix::zeros(n, n);
    let mut density_im = Matrix::zeros(n, n);
    let mut ew_re = Matrix::zeros(n, n);
    let mut ew_im = Matrix::zeros(n, n);
    for r in 0..norb {
        let e_r = bands[r].energy;
        let f_r = bands[r].occupation;
        let s_rr = s_mo_re[(r, r)];
        let d_rr = focc_x[r] - f_r * s_rr;
        add_complex_mo_outer_with_complex_coeff(
            &mut density_re,
            &mut density_im,
            &bands[r],
            &bands[r],
            d_rr,
            0.0,
        )?;
        if want_energy_weighted {
            let g_r = f_r * e_r;
            let g_x_r = focc_x[r] * e_r + f_r * eps_x[r];
            let dw_rr = g_x_r - g_r * s_rr;
            add_complex_mo_outer_with_complex_coeff(
                &mut ew_re, &mut ew_im, &bands[r], &bands[r], dw_rr, 0.0,
            )?;
        }
        for s in (r + 1)..norb {
            let e_s = bands[s].energy;
            let f_s = bands[s].occupation;
            let f_mid = 0.5 * (f_r + f_s);
            let e_mid = 0.5 * (e_r + e_s);
            let fprime_mid = fermi_dirac_occupation_derivative(f_mid, kt);
            let f_re = f_mo_re[(r, s)];
            let f_im = f_mo_im[(r, s)];
            let s_re = s_mo_re[(r, s)];
            let s_im = s_mo_im[(r, s)];
            let q_f = weight_difference_quotient(f_r, f_s, e_r, e_s, fprime_mid);
            let q_fe =
                weighted_energy_difference_quotient(f_r, f_s, e_r, e_s, fprime_mid * e_mid + f_mid);
            let d_re = q_f * f_re - q_fe * s_re;
            let d_im = q_f * f_im - q_fe * s_im;
            // The stored object is `D = conj(P)`, and
            // `add_complex_mo_outer_with_complex_coeff(.., r, s, c)` adds
            // `c * conj(c_r[mu]) c_s[nu]`. Writing `P = C rho C^dagger` and
            // conjugating, the coefficient that multiplies `conj(c_r) (x) c_s`
            // in `D` is `rho_sr = conj(rho_rs)` for a Hermitian `rho` - NOT
            // `rho_rs`, which is what `f_mo`/`s_mo` hold. The conjugate was
            // missing here, which flipped the sign of the imaginary channel of
            // the response density. At a time-reversal-invariant k that channel
            // is identically zero, so the whole defect was invisible on every
            // mesh whose points are all 0 or 1/2 - which is every mesh the
            // k-point Hessian tests used.
            add_complex_mo_outer_with_complex_coeff(
                &mut density_re,
                &mut density_im,
                &bands[r],
                &bands[s],
                d_re,
                -d_im,
            )?;
            add_complex_mo_outer_with_complex_coeff(
                &mut density_re,
                &mut density_im,
                &bands[s],
                &bands[r],
                d_re,
                d_im,
            )?;
            if want_energy_weighted {
                let g_r = f_r * e_r;
                let g_s = f_s * e_s;
                let q_g =
                    weight_difference_quotient(g_r, g_s, e_r, e_s, fprime_mid * e_mid + f_mid);
                let q_ge = weighted_energy_difference_quotient(
                    g_r,
                    g_s,
                    e_r,
                    e_s,
                    fprime_mid * e_mid * e_mid + 2.0 * f_mid * e_mid,
                );
                let dw_re = q_g * f_re - q_ge * s_re;
                let dw_im = q_g * f_im - q_ge * s_im;
                // Same conjugation as the density block above.
                add_complex_mo_outer_with_complex_coeff(
                    &mut ew_re, &mut ew_im, &bands[r], &bands[s], dw_re, -dw_im,
                )?;
                add_complex_mo_outer_with_complex_coeff(
                    &mut ew_re, &mut ew_im, &bands[s], &bands[r], dw_re, dw_im,
                )?;
            }
        }
    }
    Ok(KPointAoResponsePoint {
        kpoint: point.kpoint,
        density_re,
        density_im,
        spin_density_re: Matrix::zeros(n, n),
        spin_density_im: Matrix::zeros(n, n),
        energy_weighted_re: ew_re,
        energy_weighted_im: ew_im,
    })
}

/// Build the finite-temperature Mermin AO response across the whole k-mesh for a
/// given per-k complex Fock derivative and overlap derivative.  The
/// chemical-potential response `mu^x` is solved globally over the mesh so that the
/// particle number is conserved (`sum_k w_k sum_p f^x_{kp} = 0`); this is the one
/// piece that couples the otherwise independent k-points.
#[allow(clippy::too_many_arguments)]
fn bloch_finite_temperature_ao_response(
    problem: &BlochCphfProblem<'_>,
    fock_blocks: &[(Matrix, Matrix)],
    overlap_blocks: &[(Matrix, Matrix)],
    focc_deriv: &[Vec<f64>],
    sum_w_focc_deriv: f64,
    kt: f64,
    want_energy_weighted: bool,
) -> Result<KPointAoResponse> {
    let npoints = problem.points.len();
    let mut f_mo = Vec::with_capacity(npoints);
    let mut s_mo = Vec::with_capacity(npoints);
    let mut eps_x = Vec::with_capacity(npoints);
    let mut mu_x_num = 0.0_f64;
    for (k, point) in problem.points.iter().enumerate() {
        let bands = &point.point.bands;
        let (f_re, f_im) = bloch_full_mo_transform(&fock_blocks[k].0, &fock_blocks[k].1, bands)?;
        let (sd_re, sd_im) =
            bloch_full_mo_transform(&overlap_blocks[k].0, &overlap_blocks[k].1, bands)?;
        let w = point.point.kpoint.weight;
        let mut ex = vec![0.0_f64; bands.len()];
        for (p, band) in bands.iter().enumerate() {
            ex[p] = f_re[(p, p)] - band.energy * sd_re[(p, p)];
            mu_x_num += w * focc_deriv[k][p] * ex[p];
        }
        f_mo.push((f_re, f_im));
        s_mo.push((sd_re, sd_im));
        eps_x.push(ex);
    }
    let mu_x = if sum_w_focc_deriv.abs() > 1.0e-300 {
        mu_x_num / sum_w_focc_deriv
    } else {
        0.0
    };
    let mut points = Vec::with_capacity(npoints);
    for (k, point) in problem.points.iter().enumerate() {
        let bands = &point.point.bands;
        let focc_x: Vec<f64> = (0..bands.len())
            .map(|p| focc_deriv[k][p] * (eps_x[k][p] - mu_x))
            .collect();
        points.push(bloch_finite_temperature_density_point(
            &point.point,
            &f_mo[k].0,
            &f_mo[k].1,
            &s_mo[k].0,
            &s_mo[k].1,
            &eps_x[k],
            &focc_x,
            kt,
            want_energy_weighted,
        )?);
    }
    Ok(KPointAoResponse { points })
}

/// Self-consistent finite-temperature (Mermin) non-Gamma Bloch CPHF Hessian
/// response.  The k-point analogue of [`solve_gamma_finite_temperature_cphf_response`]:
/// the per-k complex Mermin density-matrix response is solved with a global
/// chemical-potential shift, and the induced isotropic SCC (+third-order +D4)
/// potential is converged via the small dense `(I - A_q) dq = source` system
/// (geometry-fixed `A_q`, built once).  Returns the per-coordinate per-k AO
/// density and energy-weighted-density responses that
/// [`crate::hessian::bloch_cphf_response_hessian`] contracts -- the same assembly
/// used by the integer-occupation Bloch path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_bloch_finite_temperature_cphf_response(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    bands: KPointGradientBands,
    coordination_numbers: &[f64],
    electronic_temperature: f64,
    ao_derivative_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
) -> Result<BlochFiniteTemperatureCphfResult> {
    let _profile = crate::profile::scope("cphf.bloch_finite_temperature.total");
    let kt = electronic_temperature * crate::occupations::BOLTZMANN_HARTREE_PER_KELVIN;
    if !(kt > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "finite-temperature Bloch CPHF requires a positive electronic temperature".to_string(),
        ));
    }
    let ndim = 3 * system.atoms.len();
    derivative_potential.validate(system, basis)?;
    let problem = BlochCphfProblem::build_density_only(basis, shell_scc_kernel, bands)?;
    let npoints = problem.points.len();
    let n = basis.len();
    let nshell = basis.shells.len();
    // Geometry-fixed per-k Fermi-Dirac occupation derivatives and the global
    // particle-number normaliser `sum_k w_k sum_p f'_{kp}`.
    let mut focc_deriv = Vec::with_capacity(npoints);
    let mut sum_w_focc_deriv = 0.0_f64;
    for point in &problem.points {
        let w = point.point.kpoint.weight;
        let mut fd = Vec::with_capacity(point.point.bands.len());
        for band in &point.point.bands {
            let d = fermi_dirac_occupation_derivative(band.occupation, kt);
            sum_w_focc_deriv += w * d;
            fd.push(d);
        }
        focc_deriv.push(fd);
    }
    let derivative_matrices = bloch_cartesian_ao_derivative_matrices(
        system,
        params,
        coordination_numbers,
        ao_derivative_options,
        derivative_potential,
        &problem,
    )?;
    if derivative_matrices.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch finite-temperature AO derivative coordinate count mismatch".to_string(),
        ));
    }
    let zero_overlap_blocks: Vec<(Matrix, Matrix)> = (0..npoints)
        .map(|_| (Matrix::zeros(n, n), Matrix::zeros(n, n)))
        .collect();
    let zero_derivs: Vec<BlochAoDerivativeMatrices> = (0..npoints)
        .map(|_| BlochAoDerivativeMatrices {
            h0_deriv_re: Matrix::zeros(n, n),
            h0_deriv_im: Matrix::zeros(n, n),
            overlap_deriv_re: Matrix::zeros(n, n),
            overlap_deriv_im: Matrix::zeros(n, n),
        })
        .collect();
    // Geometry-fixed isotropic-charge coupling A_q: column j is the weighted
    // Mulliken shell-charge response generated by a unit shell-charge perturbation
    // fed through the SCC kernel and the complex Mermin susceptibility (with the
    // global chemical-potential shift).  Reused for every coordinate.
    let mut coupling = Matrix::zeros(nshell, nshell);
    for j in 0..nshell {
        let mut unit = vec![0.0_f64; nshell];
        unit[j] = 1.0;
        let potential = matrix_vector_product(shell_scc_kernel, &unit)?;
        let fock_blocks = bloch_induced_scc_fock_blocks(&problem, &potential);
        let response = bloch_finite_temperature_ao_response(
            &problem,
            &fock_blocks,
            &zero_overlap_blocks,
            &focc_deriv,
            sum_w_focc_deriv,
            kt,
            false,
        )?;
        let col = bloch_response_shell_charges_from_response(&problem, &response, &zero_derivs)?;
        for s in 0..nshell {
            coupling[(s, j)] = col[s];
        }
    }
    let mut system_matrix = Matrix::zeros(nshell, nshell);
    for i in 0..nshell {
        for j in 0..nshell {
            system_matrix[(i, j)] = if i == j { 1.0 } else { 0.0 } - coupling[(i, j)];
        }
    }
    let mut ao_responses = Vec::with_capacity(ndim);
    let mut shell_charge_responses = Vec::with_capacity(ndim);
    let mut max_residual_norm = 0.0_f64;
    for col in 0..ndim {
        let explicit_blocks: Vec<(Matrix, Matrix)> = (0..npoints)
            .map(|k| {
                (
                    derivative_matrices[col][k].h0_deriv_re.clone(),
                    derivative_matrices[col][k].h0_deriv_im.clone(),
                )
            })
            .collect();
        let overlap_blocks: Vec<(Matrix, Matrix)> = (0..npoints)
            .map(|k| {
                (
                    derivative_matrices[col][k].overlap_deriv_re.clone(),
                    derivative_matrices[col][k].overlap_deriv_im.clone(),
                )
            })
            .collect();
        // Bare response (no induced isotropic potential) -> source shell charges.
        let bare = bloch_finite_temperature_ao_response(
            &problem,
            &explicit_blocks,
            &overlap_blocks,
            &focc_deriv,
            sum_w_focc_deriv,
            kt,
            false,
        )?;
        let source =
            bloch_response_shell_charges_from_response(&problem, &bare, &derivative_matrices[col])?;
        let dq = solve_dense_linear_system(&system_matrix, &source)?;
        let check = matrix_vector_product(&system_matrix, &dq)?;
        let resid = check
            .iter()
            .zip(source.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        max_residual_norm = max_residual_norm.max(resid);
        // Self-consistent total Fock response = explicit + induced isotropic SCC.
        let potential = matrix_vector_product(shell_scc_kernel, &dq)?;
        let induced = bloch_induced_scc_fock_blocks(&problem, &potential);
        let total_blocks: Vec<(Matrix, Matrix)> = (0..npoints)
            .map(|k| {
                let mut re = explicit_blocks[k].0.clone();
                let mut im = explicit_blocks[k].1.clone();
                for mu in 0..n {
                    for nu in 0..n {
                        re[(mu, nu)] += induced[k].0[(mu, nu)];
                        im[(mu, nu)] += induced[k].1[(mu, nu)];
                    }
                }
                (re, im)
            })
            .collect();
        let response = bloch_finite_temperature_ao_response(
            &problem,
            &total_blocks,
            &overlap_blocks,
            &focc_deriv,
            sum_w_focc_deriv,
            kt,
            true,
        )?;
        let full_charges = bloch_response_shell_charges_from_response(
            &problem,
            &response,
            &derivative_matrices[col],
        )?;
        ao_responses.push(response);
        shell_charge_responses.push(full_charges);
    }
    crate::profile::event("cphf.bloch_finite_temperature_kpoints", npoints);
    Ok(BlochFiniteTemperatureCphfResult {
        ao_responses,
        shell_charge_responses,
        aes_multipole_responses: Vec::new(),
        converged: max_residual_norm.is_finite()
            && max_residual_norm < cphf_options.tol.max(1.0e-6),
        max_residual_norm,
    })
}

fn assemble_bloch_hessian_response_from_rhs(
    problem: &BlochCphfProblem<'_>,
    rhs_vectors: &[Vec<f64>],
    solutions: &[CphfSolution],
) -> Result<Matrix> {
    let ndim = rhs_vectors.len();
    if solutions.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF RHS/solution coordinate count mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(ndim, ndim);
    for row in 0..ndim {
        if rhs_vectors[row].len() != problem.len() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF RHS vector length mismatch".to_string(),
            ));
        }
        for col in 0..ndim {
            if solutions[col].amplitudes.len() != problem.len() {
                return Err(Gfn2Error::InvalidInput(
                    "Bloch CPHF solution vector length mismatch".to_string(),
                ));
            }
            let mut value = 0.0;
            for (pair_idx, label) in problem.labels.iter().enumerate() {
                let point = &problem.points[label.point].point;
                let occ = point.bands[label.occupied].occupation;
                let virt = point.bands[label.virtual_orbital].occupation;
                let occ_factor = if std::env::var("GFN2_DIAG_BLOCH_RHS_RESPONSE_NO_OCCDIFF").is_ok()
                {
                    1.0
                } else {
                    occ - virt
                };
                value +=
                    occ_factor * solutions[col].amplitudes[pair_idx] * rhs_vectors[row][pair_idx];
            }
            let mut scale = if std::env::var("GFN2_DIAG_BLOCH_RHS_RESPONSE_HALF").is_ok() {
                -1.0
            } else {
                -2.0
            };
            if std::env::var("GFN2_DIAG_BLOCH_RHS_RESPONSE_SIGN_FLIP").is_ok() {
                scale = -scale;
            }
            out[(row, col)] = scale * value;
        }
    }
    symmetrize_real_matrix(&mut out);
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn bloch_cartesian_cphf_rhs_vectors(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) -> Result<Vec<Vec<f64>>> {
    let ndim = 3 * system.atoms.len();
    let npairs = problem.len();
    let cutoff = options.cutoff;
    if system.lattice.is_none() || !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF RHS derivatives require a periodic system and a positive integral cutoff"
                .to_string(),
        ));
    }
    let tasks = ao_derivative_tasks(system, problem.basis, cutoff)?;
    crate::profile::event("cphf.bloch_cartesian_rhs_ao_tasks", tasks.len());
    let workers = ao_derivative_worker_count(tasks.len());
    crate::profile::event("cphf.bloch_cartesian_rhs_workers", workers);
    if workers <= 1 {
        let mut rhs = zero_rhs_vectors(ndim, npairs);
        for &task in &tasks {
            accumulate_bloch_cphf_rhs_task(
                &mut rhs,
                system,
                params,
                coordination_numbers,
                options,
                derivative_potential,
                problem,
                task,
            )?;
        }
        return Ok(rhs);
    }

    let chunk_size = (tasks.len() + workers - 1) / workers;
    // rayon's persistent pool (see `defaults::map_chunks`).
    let partials = crate::defaults::map_chunks(
        &tasks,
        chunk_size,
        |chunk| -> Result<Vec<Vec<f64>>> {
            let mut local = zero_rhs_vectors(ndim, npairs);
            for &task in chunk {
                accumulate_bloch_cphf_rhs_task(
                    &mut local,
                    system,
                    params,
                    coordination_numbers,
                    options,
                    derivative_potential,
                    problem,
                    task,
                )?;
            }
            Ok(local)
        },
    )
    .into_iter()
    .collect::<Result<Vec<_>>>()?;
    Ok(combine_rhs_partials(ndim, npairs, partials))
}

// pub(crate) for the module split
pub(crate) fn bloch_cartesian_ao_derivative_matrices(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) -> Result<Vec<Vec<BlochAoDerivativeMatrices>>> {
    let ndim = 3 * system.atoms.len();
    let n = problem.basis.len();
    let npoints = problem.points.len();
    let cutoff = options.cutoff;
    if system.lattice.is_none() || !(cutoff.is_finite() && cutoff > 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "Bloch AO derivative matrices require a periodic system and a positive integral cutoff"
                .to_string(),
        ));
    }
    let tasks = ao_derivative_tasks(system, problem.basis, cutoff)?;
    crate::profile::event("cphf.bloch_cartesian_ao_tasks", tasks.len());
    let workers = ao_derivative_worker_count(tasks.len());
    crate::profile::event("cphf.bloch_cartesian_ao_workers", workers);

    let mut out = if workers <= 1 {
        let mut out = zero_bloch_ao_derivative_matrices(ndim, npoints, n);
        for &task in &tasks {
            accumulate_bloch_ao_derivative_task(
                &mut out,
                system,
                params,
                coordination_numbers,
                options,
                derivative_potential,
                problem,
                task,
            )?;
        }
        out
    } else {
        let chunk_size = (tasks.len() + workers - 1) / workers;
        // rayon's persistent pool (see `defaults::map_chunks`).
        let partials = crate::defaults::map_chunks(
            &tasks,
            chunk_size,
            |chunk| -> Result<Vec<Vec<BlochAoDerivativeMatrices>>> {
                let mut local = zero_bloch_ao_derivative_matrices(ndim, npoints, n);
                for &task in chunk {
                    accumulate_bloch_ao_derivative_task(
                        &mut local,
                        system,
                        params,
                        coordination_numbers,
                        options,
                        derivative_potential,
                        problem,
                        task,
                    )?;
                }
                Ok(local)
            },
        )
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        combine_bloch_ao_derivative_partials(ndim, npoints, n, partials)
    };

    for coord in &mut out {
        for matrices in coord {
            hermitize_complex_matrix_pair(
                &mut matrices.overlap_deriv_re,
                &mut matrices.overlap_deriv_im,
            )?;
            hermitize_complex_matrix_pair(&mut matrices.h0_deriv_re, &mut matrices.h0_deriv_im)?;
        }
    }
    Ok(out)
}

fn accumulate_bloch_cphf_rhs_task(
    rhs: &mut [Vec<f64>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
    task: AoDerivativeTask,
) -> Result<()> {
    let screening = options.screening_threshold.max(0.0);
    let basis = problem.basis;
    let ao_mu = &basis.aos[task.mu];
    let ao_nu = &basis.aos[task.nu];
    let bra_atom = ao_mu.atom_index;
    let ket_atom = ao_nu.atom_index;
    let rmu = system.atoms[bra_atom].position;
    let rnu = system.atoms[ket_atom].position + task.translation;
    if options.cutoff > 0.0 && (rnu - rmu).norm2() > options.cutoff * options.cutoff {
        return Ok(());
    }
    if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
        return Ok(());
    }
    let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
        params,
        system,
        basis,
        task.mu,
        task.nu,
        task.offset,
        coordination_numbers,
    )?;
    let diagonal_self = task.mu == task.nu && task.offset == ImageOffset::origin();
    let scalar_shift = derivative_potential.scalar_shift(task.mu, task.nu);
    let reverse = if derivative_potential.aes_potential.is_some() {
        Some(contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu))
    } else {
        None
    };
    let (aes_bra, aes_ket) = if let Some(aes) = derivative_potential.aes_potential {
        let (_, d_rev_bra, d_rev_ket) = reverse.as_ref().expect("reverse AES derivatives");
        (
            bloch_aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_bra, &d_rev_ket),
            bloch_aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_ket, &d_rev_bra),
        )
    } else {
        (Vec3::zero(), Vec3::zero())
    };
    add_bloch_rhs_center_derivative(
        rhs,
        bra_atom,
        task.mu,
        task.nu,
        task.offset,
        h_pref,
        moments[0],
        d_bra[0],
        dhpref_bra,
        scalar_shift,
        aes_bra,
        diagonal_self,
        problem,
    );
    add_bloch_rhs_center_derivative(
        rhs,
        ket_atom,
        task.mu,
        task.nu,
        task.offset,
        h_pref,
        moments[0],
        d_ket[0],
        dhpref_ket,
        scalar_shift,
        aes_ket,
        diagonal_self,
        problem,
    );
    add_all_coordinate_bloch_scalar_derivative_rhs(
        rhs,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        problem,
    );
    add_all_coordinate_bloch_cn_h0_derivative_rhs(
        rhs,
        system,
        params,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        problem,
    )?;
    add_all_coordinate_bloch_aes_potential_derivative_rhs(
        rhs,
        task.mu,
        task.nu,
        task.offset,
        moments,
        reverse
            .as_ref()
            .map(|(reverse_moments, _, _)| *reverse_moments)
            .unwrap_or_else(|| {
                let (reverse_moments, _, _) =
                    contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
                reverse_moments
            }),
        bra_atom,
        ket_atom,
        derivative_potential,
        problem,
    );
    Ok(())
}

fn accumulate_bloch_ao_derivative_task(
    out: &mut [Vec<BlochAoDerivativeMatrices>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    coordination_numbers: &[f64],
    options: AoDerivativeOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
    task: AoDerivativeTask,
) -> Result<()> {
    let screening = options.screening_threshold.max(0.0);
    let basis = problem.basis;
    let ao_mu = &basis.aos[task.mu];
    let ao_nu = &basis.aos[task.nu];
    let bra_atom = ao_mu.atom_index;
    let ket_atom = ao_nu.atom_index;
    let rmu = system.atoms[bra_atom].position;
    let rnu = system.atoms[ket_atom].position + task.translation;
    if options.cutoff > 0.0 && (rnu - rmu).norm2() > options.cutoff * options.cutoff {
        return Ok(());
    }
    if screening > 0.0 && contracted_pair_bound(ao_mu, ao_nu, rmu, rnu, 2) < screening {
        return Ok(());
    }
    let (moments, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
    if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) < 1.0e-18 {
        return Ok(());
    }
    let (h_pref, dhpref_bra, dhpref_ket) = h0_prefactor_and_derivatives(
        params,
        system,
        basis,
        task.mu,
        task.nu,
        task.offset,
        coordination_numbers,
    )?;
    let diagonal_self = task.mu == task.nu && task.offset == ImageOffset::origin();
    let scalar_shift = derivative_potential.scalar_shift(task.mu, task.nu);
    let reverse = if derivative_potential.aes_potential.is_some() {
        Some(contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu))
    } else {
        None
    };
    let (aes_bra, aes_ket) = if let Some(aes) = derivative_potential.aes_potential {
        let (_, d_rev_bra, d_rev_ket) = reverse.as_ref().expect("reverse AES derivatives");
        (
            bloch_aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_bra, &d_rev_ket),
            bloch_aes_fock_pair_projection_derivative(aes, bra_atom, ket_atom, &d_ket, &d_rev_bra),
        )
    } else {
        (Vec3::zero(), Vec3::zero())
    };
    add_bloch_derivative_center(
        out,
        bra_atom,
        task.mu,
        task.nu,
        task.offset,
        h_pref,
        moments[0],
        d_bra[0],
        dhpref_bra,
        scalar_shift,
        aes_bra,
        diagonal_self,
        problem,
    );
    add_bloch_derivative_center(
        out,
        ket_atom,
        task.mu,
        task.nu,
        task.offset,
        h_pref,
        moments[0],
        d_ket[0],
        dhpref_ket,
        scalar_shift,
        aes_ket,
        diagonal_self,
        problem,
    );
    add_all_coordinate_bloch_scalar_derivative_matrices(
        out,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        problem,
    );
    add_all_coordinate_bloch_cn_h0_derivative_matrices(
        out,
        system,
        params,
        task.mu,
        task.nu,
        task.offset,
        moments[0],
        derivative_potential,
        problem,
    )?;
    add_all_coordinate_bloch_aes_potential_derivative_matrices(
        out,
        task.mu,
        task.nu,
        task.offset,
        moments,
        reverse
            .as_ref()
            .map(|(reverse_moments, _, _)| *reverse_moments)
            .unwrap_or_else(|| {
                let (reverse_moments, _, _) =
                    contracted_pair_with_derivatives(ao_nu, ao_mu, rnu, rmu);
                reverse_moments
            }),
        bra_atom,
        ket_atom,
        derivative_potential,
        problem,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_bloch_rhs_center_derivative(
    rhs: &mut [Vec<f64>],
    atom: usize,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    h_pref: f64,
    overlap: f64,
    ds_vec: Vec3,
    dhpref_vec: Vec3,
    scalar_shift: f64,
    aes_deriv_vec: Vec3,
    diagonal_self: bool,
    problem: &BlochCphfProblem<'_>,
) {
    let ds = ds_vec.to_array();
    let dhpref = dhpref_vec.to_array();
    for axis in 0..3 {
        let coord = 3 * atom + axis;
        let dh = if diagonal_self {
            h_pref * ds[axis]
        } else {
            h_pref * ds[axis] + overlap * dhpref[axis]
        };
        let fock_deriv = dh - scalar_shift * ds[axis] - component(aes_deriv_vec, axis);
        if ds[axis].abs().max(fock_deriv.abs()) <= 1.0e-30 {
            continue;
        }
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let phase = bloch_phase(point.kpoint, offset);
            let mo = bloch_sym_mo_pair_factor(
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
                mu,
                nu,
                phase.cos(),
                phase.sin(),
                label.imaginary,
            );
            let scale = point.kpoint.weight.sqrt();
            rhs[coord][pair_idx] +=
                scale * mo * (-fock_deriv + point.bands[label.occupied].energy * ds[axis]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_bloch_derivative_center(
    out: &mut [Vec<BlochAoDerivativeMatrices>],
    atom: usize,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    h_pref: f64,
    overlap: f64,
    ds_vec: Vec3,
    dhpref_vec: Vec3,
    scalar_shift: f64,
    aes_deriv_vec: Vec3,
    diagonal_self: bool,
    problem: &BlochCphfProblem<'_>,
) {
    let ds = ds_vec.to_array();
    let dhpref = dhpref_vec.to_array();
    for axis in 0..3 {
        let coord = 3 * atom + axis;
        let dh = if diagonal_self {
            h_pref * ds[axis]
        } else {
            h_pref * ds[axis] + overlap * dhpref[axis]
        };
        let fock_deriv = dh - scalar_shift * ds[axis] - component(aes_deriv_vec, axis);
        if ds[axis].abs().max(fock_deriv.abs()) <= 1.0e-30 {
            continue;
        }
        for (point_idx, point) in problem.points.iter().enumerate() {
            let phase = bloch_phase(point.point.kpoint, offset);
            let cp = phase.cos();
            let sp = phase.sin();
            let matrices = &mut out[coord][point_idx];
            matrices.overlap_deriv_re[(mu, nu)] += ds[axis] * cp;
            matrices.overlap_deriv_im[(mu, nu)] += ds[axis] * sp;
            matrices.h0_deriv_re[(mu, nu)] += fock_deriv * cp;
            matrices.h0_deriv_im[(mu, nu)] += fock_deriv * sp;
        }
    }
}

fn add_all_coordinate_bloch_scalar_derivative_rhs(
    rhs: &mut [Vec<f64>],
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) {
    if overlap.abs() <= 1.0e-30
        || derivative_potential
            .ao_scalar_potential_derivatives
            .is_none()
    {
        return;
    }
    for (coord, rhs_coord) in rhs.iter_mut().enumerate() {
        let dscalar = derivative_potential.scalar_shift_derivative(coord, mu, nu);
        if dscalar.abs() <= 1.0e-30 {
            continue;
        }
        let rhs_factor = dscalar * overlap;
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let phase = bloch_phase(point.kpoint, offset);
            let mo = bloch_sym_mo_pair_factor(
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
                mu,
                nu,
                phase.cos(),
                phase.sin(),
                label.imaginary,
            );
            rhs_coord[pair_idx] += point.kpoint.weight.sqrt() * mo * rhs_factor;
        }
    }
}

fn add_all_coordinate_bloch_scalar_derivative_matrices(
    out: &mut [Vec<BlochAoDerivativeMatrices>],
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) {
    if overlap.abs() <= 1.0e-30
        || derivative_potential
            .ao_scalar_potential_derivatives
            .is_none()
    {
        return;
    }
    for (coord, matrices_at_coord) in out.iter_mut().enumerate() {
        let dscalar = derivative_potential.scalar_shift_derivative(coord, mu, nu);
        if dscalar.abs() <= 1.0e-30 {
            continue;
        }
        let fock_deriv = -dscalar * overlap;
        for (point_idx, point) in problem.points.iter().enumerate() {
            let phase = bloch_phase(point.point.kpoint, offset);
            let cp = phase.cos();
            let sp = phase.sin();
            let matrices = &mut matrices_at_coord[point_idx];
            matrices.h0_deriv_re[(mu, nu)] += fock_deriv * cp;
            matrices.h0_deriv_im[(mu, nu)] += fock_deriv * sp;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_bloch_cn_h0_derivative_rhs(
    rhs: &mut [Vec<f64>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) -> Result<()> {
    if overlap.abs() <= 1.0e-30 || derivative_potential.cn_h0_derivatives.is_none() {
        return Ok(());
    }
    let basis = problem.basis;
    let atom_mu = basis.aos[mu].atom_index;
    let atom_nu = basis.aos[nu].atom_index;
    let (coeff_mu, coeff_nu) =
        h0_cn_derivative_coefficients(params, system, basis, mu, nu, offset)?;
    if coeff_mu.abs().max(coeff_nu.abs()) <= 1.0e-30 {
        return Ok(());
    }
    for (coord, rhs_coord) in rhs.iter_mut().enumerate() {
        let dh0 = overlap
            * (coeff_mu * derivative_potential.cn_derivative(coord, atom_mu)
                + coeff_nu * derivative_potential.cn_derivative(coord, atom_nu));
        if dh0.abs() <= 1.0e-30 {
            continue;
        }
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let phase = bloch_phase(point.kpoint, offset);
            let mo = bloch_sym_mo_pair_factor(
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
                mu,
                nu,
                phase.cos(),
                phase.sin(),
                label.imaginary,
            );
            rhs_coord[pair_idx] += point.kpoint.weight.sqrt() * mo * (-dh0);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_bloch_cn_h0_derivative_matrices(
    out: &mut [Vec<BlochAoDerivativeMatrices>],
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    overlap: f64,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) -> Result<()> {
    if overlap.abs() <= 1.0e-30 || derivative_potential.cn_h0_derivatives.is_none() {
        return Ok(());
    }
    let basis = problem.basis;
    let atom_mu = basis.aos[mu].atom_index;
    let atom_nu = basis.aos[nu].atom_index;
    let (coeff_mu, coeff_nu) =
        h0_cn_derivative_coefficients(params, system, basis, mu, nu, offset)?;
    if coeff_mu.abs().max(coeff_nu.abs()) <= 1.0e-30 {
        return Ok(());
    }
    for (coord, matrices_at_coord) in out.iter_mut().enumerate() {
        let dh0 = overlap
            * (coeff_mu * derivative_potential.cn_derivative(coord, atom_mu)
                + coeff_nu * derivative_potential.cn_derivative(coord, atom_nu));
        if dh0.abs() <= 1.0e-30 {
            continue;
        }
        for (point_idx, point) in problem.points.iter().enumerate() {
            let phase = bloch_phase(point.point.kpoint, offset);
            let cp = phase.cos();
            let sp = phase.sin();
            let matrices = &mut matrices_at_coord[point_idx];
            matrices.h0_deriv_re[(mu, nu)] += dh0 * cp;
            matrices.h0_deriv_im[(mu, nu)] += dh0 * sp;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_bloch_aes_potential_derivative_rhs(
    rhs: &mut [Vec<f64>],
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    moments: [f64; 10],
    reverse_moments: [f64; 10],
    bra_atom: usize,
    ket_atom: usize,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) {
    let Some(aes_derivatives) = derivative_potential.aes_potential_derivatives else {
        return;
    };
    // AES explicit-potential-derivative (dV/dR on the ground density) is ON by
    // default in the CPHF RHS; disable with GFN2_DIAG_NO_BLOCH_AES_DV[_RHS].
    if std::env::var("GFN2_DIAG_NO_BLOCH_AES_DV").is_ok()
        || std::env::var("GFN2_DIAG_NO_BLOCH_AES_DV_RHS").is_ok()
    {
        return;
    }
    for (coord, rhs_coord) in rhs.iter_mut().enumerate() {
        let pair = AesCphfPair {
            mu,
            nu,
            bra_atom,
            ket_atom,
            offset,
            moments,
            reverse_moments,
        };
        let scale = if std::env::var("GFN2_DIAG_BLOCH_AES_DV_HALF").is_ok() {
            0.5
        } else if std::env::var("GFN2_DIAG_BLOCH_AES_DV_DOUBLE").is_ok() {
            2.0
        } else {
            1.0
        };
        let mut fock_deriv =
            -scale * bloch_aes_fock_pair_from_moments(&aes_derivatives[coord], &pair);
        if std::env::var("GFN2_DIAG_BLOCH_AES_DV_SIGN_FLIP").is_ok() {
            fock_deriv = -fock_deriv;
        }
        if fock_deriv.abs() <= 1.0e-30 {
            continue;
        }
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let phase = bloch_phase(point.kpoint, offset);
            let mo = bloch_sym_mo_pair_factor(
                &point.bands[label.occupied],
                &point.bands[label.virtual_orbital],
                mu,
                nu,
                phase.cos(),
                phase.sin(),
                label.imaginary,
            );
            rhs_coord[pair_idx] += point.kpoint.weight.sqrt() * mo * (-fock_deriv);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_all_coordinate_bloch_aes_potential_derivative_matrices(
    out: &mut [Vec<BlochAoDerivativeMatrices>],
    mu: usize,
    nu: usize,
    offset: ImageOffset,
    moments: [f64; 10],
    reverse_moments: [f64; 10],
    bra_atom: usize,
    ket_atom: usize,
    derivative_potential: CphfDerivativePotential<'_>,
    problem: &BlochCphfProblem<'_>,
) {
    let Some(aes_derivatives) = derivative_potential.aes_potential_derivatives else {
        return;
    };
    // AES explicit-potential-derivative in the CPHF derivative matrices is ON by
    // default; disable with GFN2_DIAG_NO_BLOCH_AES_DV[_MAT].
    if std::env::var("GFN2_DIAG_NO_BLOCH_AES_DV").is_ok()
        || std::env::var("GFN2_DIAG_NO_BLOCH_AES_DV_MAT").is_ok()
    {
        return;
    }
    for (coord, matrices_at_coord) in out.iter_mut().enumerate() {
        let pair = AesCphfPair {
            mu,
            nu,
            bra_atom,
            ket_atom,
            offset,
            moments,
            reverse_moments,
        };
        let scale = if std::env::var("GFN2_DIAG_BLOCH_AES_DV_HALF").is_ok() {
            0.5
        } else if std::env::var("GFN2_DIAG_BLOCH_AES_DV_DOUBLE").is_ok() {
            2.0
        } else {
            1.0
        };
        let mut fock_deriv =
            -scale * bloch_aes_fock_pair_from_moments(&aes_derivatives[coord], &pair);
        if std::env::var("GFN2_DIAG_BLOCH_AES_DV_SIGN_FLIP").is_ok() {
            fock_deriv = -fock_deriv;
        }
        if fock_deriv.abs() <= 1.0e-30 {
            continue;
        }
        for (point_idx, point) in problem.points.iter().enumerate() {
            let phase = bloch_phase(point.point.kpoint, offset);
            let cp = phase.cos();
            let sp = phase.sin();
            let matrices = &mut matrices_at_coord[point_idx];
            matrices.h0_deriv_re[(mu, nu)] += fock_deriv * cp;
            matrices.h0_deriv_im[(mu, nu)] += fock_deriv * sp;
        }
    }
}

// pub(crate) for the module split
pub(crate) fn hermitize_complex_matrix_pair(re: &mut Matrix, im: &mut Matrix) -> Result<()> {
    if re.rows() != re.cols() || im.rows() != im.cols() || re.rows() != im.rows() {
        return Err(Gfn2Error::InvalidInput(
            "complex derivative matrix Hermitian symmetrization shape mismatch".to_string(),
        ));
    }
    let n = re.rows();
    for i in 0..n {
        im[(i, i)] = 0.0;
        for j in (i + 1)..n {
            let r = 0.5 * (re[(i, j)] + re[(j, i)]);
            let z = 0.5 * (im[(i, j)] - im[(j, i)]);
            re[(i, j)] = r;
            re[(j, i)] = r;
            im[(i, j)] = z;
            im[(j, i)] = -z;
        }
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn bloch_response_density(
    problem: &BlochCphfProblem<'_>,
    amplitudes: &[f64],
) -> Result<KPointAoResponse> {
    if amplitudes.len() != problem.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF response vector length mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    let mut response_points = problem
        .points
        .iter()
        .map(|point| KPointAoResponsePoint {
            kpoint: point.point.kpoint,
            density_re: Matrix::zeros(n, n),
            density_im: Matrix::zeros(n, n),
            spin_density_re: Matrix::zeros(n, n),
            spin_density_im: Matrix::zeros(n, n),
            energy_weighted_re: Matrix::zeros(n, n),
            energy_weighted_im: Matrix::zeros(n, n),
        })
        .collect::<Vec<_>>();
    for (pair_idx, label) in problem.labels.iter().enumerate() {
        let point = &problem.points[label.point].point;
        let target = response_points.get_mut(label.point).ok_or_else(|| {
            Gfn2Error::InvalidInput("Bloch CPHF response point index is out of range".to_string())
        })?;
        let weight_sqrt = point.kpoint.weight.sqrt();
        let coeff = if weight_sqrt > 1.0e-14 {
            amplitudes[pair_idx] / weight_sqrt
        } else {
            amplitudes[pair_idx]
        };
        let occupied = &point.bands[label.occupied];
        let virtual_orbital = &point.bands[label.virtual_orbital];
        let occ_diff = occupied.occupation - virtual_orbital.occupation;
        let weighted_energy = if std::env::var("GFN2_DIAG_BLOCH_RESPONSE_W_AVG_ENERGY").is_ok() {
            0.5 * (occupied.energy + virtual_orbital.energy)
        } else {
            occupied.energy
        };
        let scale = occ_diff * coeff;
        if label.imaginary {
            // `R-`: i( |a><i| - |i><a| ). In the file-wide `stored =
            // conj(natural)` convention `add_complex_mo_outer_with_complex_coeff`
            // adds `c * conj(c_r[mu]) c_s[nu]`, so the antisymmetric pair with a
            // PURELY IMAGINARY coefficient is the Hermitian partner of the `R+`
            // symmetric outer product below.
            add_complex_mo_outer_with_complex_coeff(
                &mut target.density_re,
                &mut target.density_im,
                occupied,
                virtual_orbital,
                0.0,
                scale,
            )?;
            add_complex_mo_outer_with_complex_coeff(
                &mut target.density_re,
                &mut target.density_im,
                virtual_orbital,
                occupied,
                0.0,
                -scale,
            )?;
            add_complex_mo_outer_with_complex_coeff(
                &mut target.energy_weighted_re,
                &mut target.energy_weighted_im,
                occupied,
                virtual_orbital,
                0.0,
                scale * weighted_energy,
            )?;
            add_complex_mo_outer_with_complex_coeff(
                &mut target.energy_weighted_re,
                &mut target.energy_weighted_im,
                virtual_orbital,
                occupied,
                0.0,
                -scale * weighted_energy,
            )?;
        } else {
            add_complex_symmetric_mo_outer(
                &mut target.density_re,
                &mut target.density_im,
                occupied,
                virtual_orbital,
                scale,
            )?;
            add_complex_symmetric_mo_outer(
                &mut target.energy_weighted_re,
                &mut target.energy_weighted_im,
                occupied,
                virtual_orbital,
                scale * weighted_energy,
            )?;
        }
    }
    Ok(KPointAoResponse {
        points: response_points,
    })
}

// pub(crate) for the module split
pub(crate) fn add_bloch_occupied_metric_response(
    response: &mut KPointAoResponse,
    problem: &BlochCphfProblem<'_>,
    derivatives: &[BlochAoDerivativeMatrices],
) -> Result<()> {
    if response.points.len() != problem.points.len() || derivatives.len() != problem.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch occupied metric response point count mismatch".to_string(),
        ));
    }
    for ((target, point), matrices) in response
        .points
        .iter_mut()
        .zip(problem.points.iter())
        .zip(derivatives.iter())
    {
        for occupied in &point.point.bands {
            if occupied.occupation <= 1.0e-8 {
                continue;
            }
            for right in &point.point.bands {
                if right.occupation <= 1.0e-8 {
                    continue;
                }
                let occ_scale = 0.5 * (occupied.occupation + right.occupation);
                let (s1_re, s1_im) = bloch_complex_mo_matrix_element(
                    &matrices.overlap_deriv_re,
                    &matrices.overlap_deriv_im,
                    occupied,
                    right,
                )?;
                let density_re = -occ_scale * s1_re;
                let density_im = occ_scale * s1_im;
                if density_re.abs().max(density_im.abs()) > 1.0e-30 {
                    add_complex_mo_outer_with_complex_coeff(
                        &mut target.density_re,
                        &mut target.density_im,
                        occupied,
                        right,
                        density_re,
                        density_im,
                    )?;
                }
                let (f1_re, f1_im) = bloch_complex_mo_matrix_element(
                    &matrices.h0_deriv_re,
                    &matrices.h0_deriv_im,
                    occupied,
                    right,
                )?;
                let energy_sum = occupied.energy + right.energy;
                let weighted_re = occ_scale * (f1_re - energy_sum * s1_re);
                let weighted_im = -occ_scale * (f1_im - energy_sum * s1_im);
                if weighted_re.abs().max(weighted_im.abs()) > 1.0e-30 {
                    add_complex_mo_outer_with_complex_coeff(
                        &mut target.energy_weighted_re,
                        &mut target.energy_weighted_im,
                        occupied,
                        right,
                        weighted_re,
                        weighted_im,
                    )?;
                }
            }
        }
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn add_bloch_metric_scc_rhs(
    rhs_vectors: &mut [Vec<f64>],
    problem: &BlochCphfProblem<'_>,
    derivative_matrices: &[Vec<BlochAoDerivativeMatrices>],
    scale: f64,
) -> Result<()> {
    if scale.abs() <= 1.0e-30 {
        return Ok(());
    }
    if rhs_vectors.len() != derivative_matrices.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch metric-SCC RHS coordinate count mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    for (rhs, derivatives) in rhs_vectors.iter_mut().zip(derivative_matrices.iter()) {
        if rhs.len() != problem.len() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch metric-SCC RHS vector length mismatch".to_string(),
            ));
        }
        let mut metric_response = KPointAoResponse {
            points: problem
                .points
                .iter()
                .map(|point| KPointAoResponsePoint {
                    kpoint: point.point.kpoint,
                    density_re: Matrix::zeros(n, n),
                    density_im: Matrix::zeros(n, n),
                    spin_density_re: Matrix::zeros(n, n),
                    spin_density_im: Matrix::zeros(n, n),
                    energy_weighted_re: Matrix::zeros(n, n),
                    energy_weighted_im: Matrix::zeros(n, n),
                })
                .collect(),
        };
        add_bloch_occupied_metric_response(&mut metric_response, problem, derivatives)?;
        let metric_shell =
            bloch_response_shell_charges_from_response(problem, &metric_response, derivatives)?;
        let shell_potential = matrix_vector_product(problem.shell_scc_kernel, &metric_shell)?;
        let mut fock_by_point = Vec::with_capacity(problem.points.len());
        for point in &problem.points {
            let mut re = Matrix::zeros(n, n);
            let mut im = Matrix::zeros(n, n);
            for mu in 0..n {
                let v_mu = shell_potential[problem.basis.aos[mu].shell_index];
                for nu in 0..n {
                    let v_nu = shell_potential[problem.basis.aos[nu].shell_index];
                    let coeff = -0.5 * (v_mu + v_nu);
                    re[(mu, nu)] = coeff * point.point.matrices.overlap.re[(mu, nu)];
                    im[(mu, nu)] = coeff * point.point.matrices.overlap.im[(mu, nu)];
                }
            }
            fock_by_point.push((re, im));
        }
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let (re, im) = &fock_by_point[label.point];
            let f_ai = bloch_label_fock_projection(re, im, point, label)?;
            rhs[pair_idx] += scale * point.kpoint.weight.sqrt() * (-f_ai);
        }
        crate::profile::event(
            "cphf.bloch_cartesian_metric_scc_rhs_max_abs",
            metric_shell
                .iter()
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max),
        );
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn add_bloch_metric_aes_rhs(
    rhs_vectors: &mut [Vec<f64>],
    problem: &BlochCphfProblem<'_>,
    derivative_matrices: &[Vec<BlochAoDerivativeMatrices>],
    kernel: &BlochAesCphfKernel<'_>,
) -> Result<()> {
    if rhs_vectors.len() != derivative_matrices.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch metric-AES RHS coordinate count mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    for (coord, (rhs, derivatives)) in rhs_vectors
        .iter_mut()
        .zip(derivative_matrices.iter())
        .enumerate()
    {
        if rhs.len() != problem.len() {
            return Err(Gfn2Error::InvalidInput(
                "Bloch metric-AES RHS vector length mismatch".to_string(),
            ));
        }
        let mut metric_response = KPointAoResponse {
            points: problem
                .points
                .iter()
                .map(|point| KPointAoResponsePoint {
                    kpoint: point.point.kpoint,
                    density_re: Matrix::zeros(n, n),
                    density_im: Matrix::zeros(n, n),
                    spin_density_re: Matrix::zeros(n, n),
                    spin_density_im: Matrix::zeros(n, n),
                    energy_weighted_re: Matrix::zeros(n, n),
                    energy_weighted_im: Matrix::zeros(n, n),
                })
                .collect(),
        };
        add_bloch_occupied_metric_response(&mut metric_response, problem, derivatives)?;
        let multipoles = if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_RHS_DENSITY_DM").is_ok() {
            bloch_aes_multipoles_from_response(kernel.system, &kernel.pairs, &metric_response)?
        } else {
            bloch_metric_aes_multipoles(
                kernel.system,
                problem,
                &kernel.pairs,
                coord,
                &metric_response,
                derivatives,
            )?
        };
        let charged_cell =
            aes_response_charged_cell(kernel.system, kernel.options.charged_cell, &multipoles);
        let potential = ewald_aes_potentials(
            kernel.system,
            kernel.params,
            &multipoles,
            kernel.options.ewald,
            charged_cell,
            kernel.options.damping_cutoff,
        )?;
        let mut fock_by_point = Vec::with_capacity(problem.points.len());
        for point in &problem.points {
            let mut re = Matrix::zeros(n, n);
            let mut im = Matrix::zeros(n, n);
            for pair in &kernel.pairs {
                let value = -bloch_aes_fock_pair_from_moments(&potential, pair);
                if value.abs() <= 1.0e-30 {
                    continue;
                }
                let phase = bloch_phase(point.point.kpoint, pair.offset);
                re[(pair.mu, pair.nu)] += value * phase.cos();
                im[(pair.mu, pair.nu)] += value * phase.sin();
            }
            hermitize_complex_matrix_pair(&mut re, &mut im)?;
            fock_by_point.push((re, im));
        }
        for (pair_idx, label) in problem.labels.iter().enumerate() {
            let point = &problem.points[label.point].point;
            let (re, im) = &fock_by_point[label.point];
            let value = bloch_label_fock_projection(re, im, point, label)?;
            rhs[pair_idx] += point.kpoint.weight.sqrt() * (-value);
        }
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn bloch_aes_multipoles_from_response(
    system: &PeriodicSystem,
    pairs: &[AesCphfPair],
    response: &KPointAoResponse,
) -> Result<Vec<AtomicMultipole>> {
    let mut out = zero_multipoles(system.atoms.len());
    // Ket-referenced CAMM moments assign to the ket atom by default (matches the
    // Gamma response CAMM); opt out to bra via GFN2_DIAG_BLOCH_AES_BRA_CENTER.
    let use_bra_center = std::env::var("GFN2_DIAG_BLOCH_AES_BRA_CENTER").is_ok();
    for pair in pairs {
        let rho = response
            .pair_contraction(pair.mu, pair.nu, pair.offset)
            .density;
        let atom = if use_bra_center {
            pair.bra_atom
        } else {
            pair.ket_atom
        };
        accumulate_pair_multipoles_on_atom(&mut out, atom, pair, rho)?;
    }
    finalize_transition_multipoles(&mut out);
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn bloch_metric_aes_multipoles(
    system: &PeriodicSystem,
    problem: &BlochCphfProblem<'_>,
    pairs: &[AesCphfPair],
    coord: usize,
    metric_response: &KPointAoResponse,
    derivatives: &[BlochAoDerivativeMatrices],
) -> Result<Vec<AtomicMultipole>> {
    if metric_response.points.len() != problem.points.len()
        || derivatives.len() != problem.points.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch metric-AES response point count mismatch".to_string(),
        ));
    }
    let nat = system.atoms.len();
    let moved_atom = coord / 3;
    let axis = coord % 3;
    if moved_atom >= nat || axis >= 3 {
        return Err(Gfn2Error::InvalidInput(
            "Bloch metric-AES coordinate out of range".to_string(),
        ));
    }
    let mut out = zero_multipoles(nat);
    // Ket-referenced CAMM moments assign to the ket atom by default, matching the
    // validated Gamma `gamma_metric_aes_multipoles` (both the response-density and
    // the explicit moment-derivative terms accumulate on `pair.ket_atom`).  Opt out
    // to the legacy bra center via GFN2_DIAG_BLOCH_AES_BRA_CENTER.
    let use_bra_center = std::env::var("GFN2_DIAG_BLOCH_AES_BRA_CENTER").is_ok();
    let metric_density_scale = if std::env::var("GFN2_DIAG_BLOCH_AES_NO_METRIC_DENSITY").is_ok() {
        0.0
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_DENSITY_HALF").is_ok() {
        0.5
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_DENSITY_FLIP").is_ok() {
        -1.0
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_DENSITY_DOUBLE").is_ok() {
        2.0
    } else {
        1.0
    };
    let explicit_scale = if std::env::var("GFN2_DIAG_BLOCH_AES_NO_METRIC_EXPLICIT").is_ok() {
        0.0
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_EXPLICIT_HALF").is_ok() {
        0.5
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_EXPLICIT_FLIP").is_ok() {
        -1.0
    } else if std::env::var("GFN2_DIAG_BLOCH_AES_METRIC_EXPLICIT_DOUBLE").is_ok() {
        2.0
    } else {
        1.0
    };
    for pair in pairs {
        let rho_metric = metric_response
            .pair_contraction(pair.mu, pair.nu, pair.offset)
            .density;
        let atom = if use_bra_center {
            pair.bra_atom
        } else {
            pair.ket_atom
        };
        accumulate_pair_multipoles_on_atom(
            &mut out,
            atom,
            pair,
            metric_density_scale * rho_metric,
        )?;

        if moved_atom != pair.bra_atom && moved_atom != pair.ket_atom {
            continue;
        }
        let ao_mu = &problem.basis.aos[pair.mu];
        let ao_nu = &problem.basis.aos[pair.nu];
        let rmu = system.atoms[pair.bra_atom].position;
        let rnu = system.atoms[pair.ket_atom].position
            + system
                .lattice
                .as_ref()
                .map(|lat| lat.translation(pair.offset))
                .unwrap_or_else(Vec3::zero);
        let (_, d_bra, d_ket) = contracted_pair_with_derivatives(ao_mu, ao_nu, rmu, rnu);
        let rho_ground = problem_ground_pair_density(problem, pair)?;
        if rho_ground.abs() <= 1.0e-30 {
            continue;
        }
        let mut moments = [0.0_f64; 10];
        if moved_atom == pair.bra_atom {
            for idx in 0..10 {
                moments[idx] += component(d_bra[idx], axis);
            }
        }
        if moved_atom == pair.ket_atom {
            for idx in 0..10 {
                moments[idx] += component(d_ket[idx], axis);
            }
        }
        accumulate_moments_on_atom(&mut out, atom, explicit_scale * rho_ground, &moments)?;
    }
    finalize_transition_multipoles(&mut out);
    Ok(out)
}

fn problem_ground_pair_density(problem: &BlochCphfProblem<'_>, pair: &AesCphfPair) -> Result<f64> {
    let mut density = 0.0_f64;
    for point in &problem.points {
        let phase = bloch_phase(point.point.kpoint, pair.offset);
        let cp = phase.cos();
        let sp = phase.sin();
        for band in &point.point.bands {
            let wocc = point.point.kpoint.weight * band.occupation;
            if wocc.abs() <= 1.0e-14 {
                continue;
            }
            let re = band.coeff_re[pair.mu] * band.coeff_re[pair.nu]
                + band.coeff_im[pair.mu] * band.coeff_im[pair.nu];
            let im = band.coeff_re[pair.mu] * band.coeff_im[pair.nu]
                - band.coeff_im[pair.mu] * band.coeff_re[pair.nu];
            density += wocc * (re * cp - im * sp);
        }
    }
    Ok(density)
}

/// k-point analogue of the Gamma `response_fock` energy-weighted term: the induced
/// SCC potential from the (neutral) response shell charges shifts the occupied
/// orbital energies, contributing to dW. Mirrors the Gamma path that builds
/// `scalar_response_fock_matrix * 0.5` and feeds it to
/// `add_occupied_metric_energy_weighted_response` with a zero overlap derivative.
/// Bloch AO responses are already spin-summed closed-shell derivatives, so the
/// induced SCC potential enters the energy-weighted response with the full
/// closed-shell coefficient.
fn add_bloch_response_fock_energy_weighted(
    response: &mut KPointAoResponse,
    problem: &BlochCphfProblem<'_>,
    shell_response: &[f64],
) -> Result<()> {
    let shell_potential = matrix_vector_product(problem.shell_scc_kernel, shell_response)?;
    add_bloch_shell_potential_energy_weighted(response, problem, &shell_potential, -1.0)
}

/// `dW += ` the occupied-band fold of a per-shell potential, with the AO
/// coefficient `scale * 1/2 (v_mu + v_nu)` on `S(k)`.
///
/// `scale = -1` is the production isotropic-CHARGE convention, which is what
/// [`add_bloch_response_fock_energy_weighted`] passes. The spin-polarization
/// fold is the SAME object at `scale = +1` on alpha and `-1` on beta, which is
/// why the two-channel Bloch solver needs this split out rather than the
/// charge-only wrapper.
pub(crate) fn add_bloch_shell_potential_energy_weighted(
    response: &mut KPointAoResponse,
    problem: &BlochCphfProblem<'_>,
    shell_potential: &[f64],
    scale: f64,
) -> Result<()> {
    if response.points.len() != problem.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch response-Fock energy-weighted point count mismatch".to_string(),
        ));
    }
    if shell_potential.len() != problem.basis.shells.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch response-Fock energy-weighted shell potential length mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    for (target, point) in response.points.iter_mut().zip(problem.points.iter()) {
        let overlap = &point.point.matrices.overlap;
        // V(k)[mu,nu] = -0.5 (v_mu + v_nu) S(k)[mu,nu].
        let mut rf_re = Matrix::zeros(n, n);
        let mut rf_im = Matrix::zeros(n, n);
        for mu in 0..n {
            let v_mu = shell_potential[problem.basis.aos[mu].shell_index];
            for nu in 0..n {
                let v_nu = shell_potential[problem.basis.aos[nu].shell_index];
                let coeff = scale * 0.5 * (v_mu + v_nu);
                rf_re[(mu, nu)] = coeff * overlap.re[(mu, nu)];
                rf_im[(mu, nu)] = coeff * overlap.im[(mu, nu)];
            }
        }
        for occupied in &point.point.bands {
            if occupied.occupation <= 1.0e-8 {
                continue;
            }
            for right in &point.point.bands {
                if right.occupation <= 1.0e-8 {
                    continue;
                }
                let occ_scale = 0.5 * (occupied.occupation + right.occupation);
                let (f1_re, f1_im) =
                    bloch_complex_mo_matrix_element(&rf_re, &rf_im, occupied, right)?;
                let weighted_re = occ_scale * f1_re;
                let weighted_im = -occ_scale * f1_im;
                if weighted_re.abs().max(weighted_im.abs()) > 1.0e-30 {
                    add_complex_mo_outer_with_complex_coeff(
                        &mut target.energy_weighted_re,
                        &mut target.energy_weighted_im,
                        occupied,
                        right,
                        weighted_re,
                        weighted_im,
                    )?;
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn add_bloch_aes_response_fock_energy_weighted(
    response: &mut KPointAoResponse,
    problem: &BlochCphfProblem<'_>,
    kernel: &BlochAesCphfKernel<'_>,
    multipoles: &[AtomicMultipole],
) -> Result<()> {
    if response.points.len() != problem.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch AES response-Fock point count mismatch".to_string(),
        ));
    }
    let charged_cell =
        aes_response_charged_cell(kernel.system, kernel.options.charged_cell, multipoles);
    let potential = ewald_aes_potentials(
        kernel.system,
        kernel.params,
        multipoles,
        kernel.options.ewald,
        charged_cell,
        kernel.options.damping_cutoff,
    )?;
    let n = problem.basis.len();
    for (target, point) in response.points.iter_mut().zip(problem.points.iter()) {
        let mut rf_re = Matrix::zeros(n, n);
        let mut rf_im = Matrix::zeros(n, n);
        let aes_response_fock_scale = if std::env::var("GFN2_DIAG_BLOCH_AES_DW_SIGN_FLIP").is_ok() {
            1.0
        } else if std::env::var("GFN2_DIAG_BLOCH_AES_DW_PLUS_HALF").is_ok() {
            0.5
        } else if std::env::var("GFN2_DIAG_BLOCH_AES_DW_MINUS_HALF").is_ok() {
            -0.5
        } else if std::env::var("GFN2_DIAG_BLOCH_AES_DW_DOUBLE").is_ok() {
            -2.0
        } else {
            -1.0
        };
        for pair in &kernel.pairs {
            let value =
                aes_response_fock_scale * bloch_aes_fock_pair_from_moments(&potential, pair);
            if value.abs() <= 1.0e-30 {
                continue;
            }
            let phase = bloch_phase(point.point.kpoint, pair.offset);
            rf_re[(pair.mu, pair.nu)] += value * phase.cos();
            rf_im[(pair.mu, pair.nu)] += value * phase.sin();
        }
        hermitize_complex_matrix_pair(&mut rf_re, &mut rf_im)?;
        for occupied in &point.point.bands {
            if occupied.occupation <= 1.0e-8 {
                continue;
            }
            for right in &point.point.bands {
                if right.occupation <= 1.0e-8 {
                    continue;
                }
                let occ_scale = 0.5 * (occupied.occupation + right.occupation);
                let (f1_re, f1_im) =
                    bloch_complex_mo_matrix_element(&rf_re, &rf_im, occupied, right)?;
                let weighted_re = occ_scale * f1_re;
                let weighted_im = -occ_scale * f1_im;
                if weighted_re.abs().max(weighted_im.abs()) > 1.0e-30 {
                    add_complex_mo_outer_with_complex_coeff(
                        &mut target.energy_weighted_re,
                        &mut target.energy_weighted_im,
                        occupied,
                        right,
                        weighted_re,
                        weighted_im,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn assemble_bloch_band_response_hessian(
    responses: &[KPointAoResponse],
    derivatives: &[Vec<BlochAoDerivativeMatrices>],
) -> Result<Matrix> {
    let ndim = derivatives.len();
    if responses.len() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Bloch band response Hessian column count mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(ndim, ndim);
    for row in 0..ndim {
        for col in 0..ndim {
            if responses[col].points.len() != derivatives[row].len() {
                return Err(Gfn2Error::InvalidInput(
                    "Bloch band response Hessian k-point count mismatch".to_string(),
                ));
            }
            let mut value = 0.0_f64;
            for (response, deriv) in responses[col].points.iter().zip(derivatives[row].iter()) {
                let density = complex_trace_product(
                    &response.density_re,
                    &response.density_im,
                    &deriv.h0_deriv_re,
                    &deriv.h0_deriv_im,
                )?;
                let weighted = complex_trace_product(
                    &response.energy_weighted_re,
                    &response.energy_weighted_im,
                    &deriv.overlap_deriv_re,
                    &deriv.overlap_deriv_im,
                )?;
                value += response.kpoint.weight * (density - weighted);
            }
            out[(row, col)] = value;
        }
    }
    symmetrize_real_matrix(&mut out);
    Ok(out)
}

fn complex_trace_product(
    a_re: &Matrix,
    a_im: &Matrix,
    b_re: &Matrix,
    b_im: &Matrix,
) -> Result<f64> {
    if a_re.rows() != a_im.rows()
        || a_re.cols() != a_im.cols()
        || b_re.rows() != b_im.rows()
        || b_re.cols() != b_im.cols()
        || a_re.rows() != b_re.cols()
        || a_re.cols() != b_re.rows()
    {
        return Err(Gfn2Error::InvalidInput(
            "complex trace-product matrix shape mismatch".to_string(),
        ));
    }
    let mut value = 0.0_f64;
    for i in 0..a_re.rows() {
        for j in 0..a_re.cols() {
            value += a_re[(i, j)] * b_re[(j, i)] - a_im[(i, j)] * b_im[(j, i)];
        }
    }
    Ok(value)
}

// pub(crate) for the module split
pub(crate) fn bloch_response_shell_charges(
    problem: &BlochCphfProblem<'_>,
    amplitudes: &[f64],
) -> Result<Vec<f64>> {
    if amplitudes.len() != problem.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF response charge vector length mismatch".to_string(),
        ));
    }
    let nshell = problem.basis.shells.len();
    let mut out = vec![0.0_f64; nshell];
    for ((transition, &amp), label) in problem
        .transition_shell_charges
        .iter()
        .zip(amplitudes.iter())
        .zip(problem.labels.iter())
    {
        if transition.len() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "Bloch CPHF transition charge shell dimension mismatch".to_string(),
            ));
        }
        let point = &problem.points[label.point].point;
        let occupied = &point.bands[label.occupied];
        let virtual_orbital = &point.bands[label.virtual_orbital];
        let occ_diff = occupied.occupation - virtual_orbital.occupation;
        for shell in 0..nshell {
            out[shell] += occ_diff * amp * transition[shell];
        }
    }
    Ok(out)
}

// pub(crate) for the module split
pub(crate) fn bloch_response_shell_charges_from_response(
    problem: &BlochCphfProblem<'_>,
    response: &KPointAoResponse,
    derivatives: &[BlochAoDerivativeMatrices],
) -> Result<Vec<f64>> {
    if response.points.len() != problem.points.len() || derivatives.len() != problem.points.len() {
        return Err(Gfn2Error::InvalidInput(
            "Bloch response shell-charge k-point count mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    let mut out = vec![0.0_f64; problem.basis.shells.len()];
    for ((point, response_point), deriv) in problem
        .points
        .iter()
        .zip(response.points.iter())
        .zip(derivatives.iter())
    {
        if response_point.density_re.rows() != n
            || response_point.density_re.cols() != n
            || response_point.density_im.rows() != n
            || response_point.density_im.cols() != n
            || deriv.overlap_deriv_re.rows() != n
            || deriv.overlap_deriv_re.cols() != n
            || deriv.overlap_deriv_im.rows() != n
            || deriv.overlap_deriv_im.cols() != n
        {
            return Err(Gfn2Error::InvalidInput(
                "Bloch response shell-charge matrix shape mismatch".to_string(),
            ));
        }
        let mut ground_re = Matrix::zeros(n, n);
        let mut ground_im = Matrix::zeros(n, n);
        for band in &point.point.bands {
            if band.occupation.abs() <= 1.0e-14 {
                continue;
            }
            add_complex_mo_outer(&mut ground_re, &mut ground_im, band, band, band.occupation)?;
        }
        let weight = point.point.kpoint.weight;
        for mu in 0..n {
            let mut population = 0.0_f64;
            for nu in 0..n {
                population += complex_same_index_product(
                    response_point.density_re[(mu, nu)],
                    response_point.density_im[(mu, nu)],
                    point.point.matrices.overlap.re[(mu, nu)],
                    point.point.matrices.overlap.im[(mu, nu)],
                );
                population += complex_same_index_product(
                    ground_re[(mu, nu)],
                    ground_im[(mu, nu)],
                    deriv.overlap_deriv_re[(mu, nu)],
                    deriv.overlap_deriv_im[(mu, nu)],
                );
            }
            out[problem.basis.aos[mu].shell_index] -= weight * population;
        }
    }
    Ok(out)
}

#[inline]
fn complex_same_index_product(a_re: f64, a_im: f64, b_re: f64, b_im: f64) -> f64 {
    a_re * b_re - a_im * b_im
}

fn add_complex_symmetric_mo_outer(
    re: &mut Matrix,
    im: &mut Matrix,
    left: &KScfBand,
    right: &KScfBand,
    coeff: f64,
) -> Result<()> {
    add_complex_mo_outer(re, im, left, right, coeff)?;
    add_complex_mo_outer(re, im, right, left, coeff)
}

fn add_complex_mo_outer(
    re: &mut Matrix,
    im: &mut Matrix,
    left: &KScfBand,
    right: &KScfBand,
    coeff: f64,
) -> Result<()> {
    let n = left.coeff_re.len();
    if left.coeff_im.len() != n
        || right.coeff_re.len() != n
        || right.coeff_im.len() != n
        || re.rows() != n
        || re.cols() != n
        || im.rows() != n
        || im.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF complex MO outer-product shape mismatch".to_string(),
        ));
    }
    for mu in 0..n {
        for nu in 0..n {
            re[(mu, nu)] += coeff
                * (left.coeff_re[mu] * right.coeff_re[nu] + left.coeff_im[mu] * right.coeff_im[nu]);
            im[(mu, nu)] += coeff
                * (left.coeff_re[mu] * right.coeff_im[nu] - left.coeff_im[mu] * right.coeff_re[nu]);
        }
    }
    Ok(())
}

fn add_complex_mo_outer_with_complex_coeff(
    re: &mut Matrix,
    im: &mut Matrix,
    left: &KScfBand,
    right: &KScfBand,
    coeff_re: f64,
    coeff_im: f64,
) -> Result<()> {
    let n = left.coeff_re.len();
    if left.coeff_im.len() != n
        || right.coeff_re.len() != n
        || right.coeff_im.len() != n
        || re.rows() != n
        || re.cols() != n
        || im.rows() != n
        || im.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch CPHF complex-coefficient MO outer-product shape mismatch".to_string(),
        ));
    }
    for mu in 0..n {
        for nu in 0..n {
            let outer_re =
                left.coeff_re[mu] * right.coeff_re[nu] + left.coeff_im[mu] * right.coeff_im[nu];
            let outer_im =
                left.coeff_re[mu] * right.coeff_im[nu] - left.coeff_im[mu] * right.coeff_re[nu];
            re[(mu, nu)] += coeff_re * outer_re - coeff_im * outer_im;
            im[(mu, nu)] += coeff_re * outer_im + coeff_im * outer_re;
        }
    }
    Ok(())
}

/// Mulliken shell charges of ONE transition direction.
///
/// `imaginary = false` is the `R+` operator `|a><i| + |i><a|`; `imaginary =
/// true` is its `R-` partner `i(|a><i| - |i><a|)`. In the file-wide
/// `stored = conj(natural)` convention the shell population of a density `D` is
/// `sum_{mu in shell, nu} Re[D_{mu,nu} S_{mu,nu}]` and the returned charge is
/// MINUS that, which is what the `R+` branch below has always computed.
fn bloch_transition_shell_charge(
    basis: &BasisSet,
    point: &KScfPoint,
    occupied: usize,
    virtual_orbital: usize,
    imaginary: bool,
) -> Result<Vec<f64>> {
    let occ = &point.bands[occupied];
    let virt = &point.bands[virtual_orbital];
    let (s_virt_re, s_virt_im) = bloch_complex_matvec(
        &point.matrices.overlap.re,
        &point.matrices.overlap.im,
        &virt.coeff_re,
        &virt.coeff_im,
    )?;
    let (s_occ_re, s_occ_im) = bloch_complex_matvec(
        &point.matrices.overlap.re,
        &point.matrices.overlap.im,
        &occ.coeff_re,
        &occ.coeff_im,
    )?;
    let mut q = vec![0.0_f64; basis.shells.len()];
    for (shell_idx, shell) in basis.shells.iter().enumerate() {
        let end = shell.first_ao + shell.nao;
        for mu in shell.first_ao..end {
            // `R+`: Re[conj(c_a) (S c_i)] + Re[conj(c_i) (S c_a)].
            // `R-`: Im[conj(c_a) (S c_i)] - Im[conj(c_i) (S c_a)], the same two
            // terms with `Re -> Im` and the second one negated, which is
            // `Re[ i (a-b) S ]` for the antisymmetric pair operator.
            q[shell_idx] -= if imaginary {
                (virt.coeff_re[mu] * s_occ_im[mu] - virt.coeff_im[mu] * s_occ_re[mu])
                    - (occ.coeff_re[mu] * s_virt_im[mu] - occ.coeff_im[mu] * s_virt_re[mu])
            } else {
                virt.coeff_re[mu] * s_occ_re[mu]
                    + virt.coeff_im[mu] * s_occ_im[mu]
                    + occ.coeff_re[mu] * s_virt_re[mu]
                    + occ.coeff_im[mu] * s_virt_im[mu]
            };
        }
    }
    Ok(q)
}

// pub(crate) for the module split
pub(crate) fn bloch_complex_matvec(
    re: &Matrix,
    im: &Matrix,
    x_re: &[f64],
    x_im: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    if x_re.len() != x_im.len()
        || re.rows() != x_re.len()
        || re.cols() != x_re.len()
        || im.rows() != x_re.len()
        || im.cols() != x_re.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch complex matrix-vector shape mismatch".to_string(),
        ));
    }
    let re_re = matrix_vector_product(re, x_re)?;
    let im_im = matrix_vector_product(im, x_im)?;
    let re_im = matrix_vector_product(re, x_im)?;
    let im_re = matrix_vector_product(im, x_re)?;
    let mut out_re = Vec::with_capacity(x_re.len());
    let mut out_im = Vec::with_capacity(x_re.len());
    for idx in 0..x_re.len() {
        out_re.push(re_re[idx] - im_im[idx]);
        out_im.push(re_im[idx] + im_re[idx]);
    }
    Ok((out_re, out_im))
}

/// Project a Hermitian complex AO block onto ONE label's response direction.
///
/// `Re <i|M|a>` for the `R+` channel and `-Im <i|M|a>` for its `R-` partner:
/// both are `(1/2) sum_{mu,nu} G_{mu,nu} M_{mu,nu}` with `G` the channel's own
/// transition density, which is what makes the CPHF kernel symmetric across the
/// two channels.
// pub(crate) for the module split
pub(crate) fn bloch_label_fock_projection(
    re: &Matrix,
    im: &Matrix,
    point: &KScfPoint,
    label: &BlochCphfLabel,
) -> Result<f64> {
    let (value_re, value_im) = bloch_complex_mo_matrix_element(
        re,
        im,
        &point.bands[label.occupied],
        &point.bands[label.virtual_orbital],
    )?;
    Ok(if label.imaginary { -value_im } else { value_re })
}

// pub(crate) for the module split
pub(crate) fn bloch_complex_mo_matrix_element(
    re: &Matrix,
    im: &Matrix,
    left: &KScfBand,
    right: &KScfBand,
) -> Result<(f64, f64)> {
    if left.coeff_re.len() != left.coeff_im.len()
        || right.coeff_re.len() != left.coeff_re.len()
        || right.coeff_im.len() != left.coeff_re.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "Bloch complex MO matrix element coefficient shape mismatch".to_string(),
        ));
    }
    let (mx_re, mx_im) = bloch_complex_matvec(re, im, &right.coeff_re, &right.coeff_im)?;
    let mut out_re = 0.0;
    let mut out_im = 0.0;
    for idx in 0..left.coeff_re.len() {
        out_re += left.coeff_re[idx] * mx_re[idx] + left.coeff_im[idx] * mx_im[idx];
        out_im += left.coeff_re[idx] * mx_im[idx] - left.coeff_im[idx] * mx_re[idx];
    }
    Ok((out_re, out_im))
}

/// The Hermitian-symmetrized `(mu, nu)` contribution of one AO-pair derivative
/// to a label's response direction.
///
/// Summed over `(mu, nu, offset)` the `R+` branch contracts to `Re <i|dV_k|a>`;
/// the `R-` branch is the imaginary counterpart `-Im <i|dV_k|a>`, which is the
/// projection onto `i(|a><i| - |i><a|)` with the same two-term structure.
fn bloch_sym_mo_pair_factor(
    left: &KScfBand,
    right: &KScfBand,
    mu: usize,
    nu: usize,
    cp: f64,
    sp: f64,
    imaginary: bool,
) -> f64 {
    let part = if imaginary {
        conj_left_phase_right_im
    } else {
        conj_left_phase_right_re
    };
    let sign = if imaginary { -1.0 } else { 1.0 };
    sign * 0.5
        * (part(
            left.coeff_re[mu],
            left.coeff_im[mu],
            right.coeff_re[nu],
            right.coeff_im[nu],
            cp,
            sp,
        ) + part(
            left.coeff_re[nu],
            left.coeff_im[nu],
            right.coeff_re[mu],
            right.coeff_im[mu],
            cp,
            -sp,
        ))
}

#[inline]
fn conj_left_phase_right_re(
    left_re: f64,
    left_im: f64,
    right_re: f64,
    right_im: f64,
    cp: f64,
    sp: f64,
) -> f64 {
    let phased_re = cp * right_re - sp * right_im;
    let phased_im = cp * right_im + sp * right_re;
    left_re * phased_re + left_im * phased_im
}

#[inline]
fn conj_left_phase_right_im(
    left_re: f64,
    left_im: f64,
    right_re: f64,
    right_im: f64,
    cp: f64,
    sp: f64,
) -> f64 {
    let phased_re = cp * right_re - sp * right_im;
    let phased_im = cp * right_im + sp * right_re;
    left_re * phased_im - left_im * phased_re
}

#[inline]
// pub(crate) for the module split
pub(crate) fn bloch_phase(kpoint: KPoint, offset: ImageOffset) -> f64 {
    2.0 * std::f64::consts::PI
        * (kpoint.fractional[0] * offset.n[0] as f64
            + kpoint.fractional[1] * offset.n[1] as f64
            + kpoint.fractional[2] * offset.n[2] as f64)
}

/// DIRECT band-gap derivatives `d(eps_a(k) - eps_i(k))/dR` for selected
/// occupied -> virtual band pairs, the k-point analogue of the Gamma TD-GFN2
/// direct orbital-gap gradient: one full Bloch Cartesian CPHF solve, then the
/// per-coordinate perturbed Fock is reconstructed per k-point as
///
/// `F^x(k) = h^x(k) + F_scc[K dq^x](k) + F_aes[V(M^x)](k)`
///
/// with the solver's FULL (orbital + metric) shell-charge responses, the FULL
/// response multipoles (`bloch_metric_aes_multipoles` fed the complete AO
/// response = `dP . m + P . dm/dx`), and the same pair/phase folding as the
/// production Bloch Fock; then
/// `d eps_p = [C_p^dag F^x C_p] - eps_p [C_p^dag S^x C_p]`.
///
/// `labels` are `(point_index, occupied_band, virtual_band)` in the ordering
/// of `bands.closed_or_common` (closed-shell only; spin-polarized k-point
/// references are rejected by the underlying solve).
///
/// When `coupling` is supplied as `(tda_amplitudes, transition_potential)` —
/// the TDA amplitude vector over `labels` and the kernel-contracted
/// transition-charge potential `K . Q` per shell — the result additionally
/// carries the per-coordinate transition-charge RESPONSE of the coupling,
/// `dQ(x) . (K Q)` with
/// `dQ = sum_labels t sqrt(w_k) d q_label / dx` assembled from the CPHF
/// orbital rotations (`U_ai = u / sqrt(w_k)`, `U_pq = -1/2 S^x_pq` elsewhere,
/// `U_ia = -U_ai - S^x_ia`) and the explicit `S^x(k)` chain — the k-point
/// analogue of the Gamma direct path's transition block.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bloch_band_gap_gradients_for_labels(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    basis: &BasisSet,
    shell_scc_kernel: &Matrix,
    bands: KPointGradientBands,
    coordination_numbers: &[f64],
    ao_options: AoDerivativeOptions,
    cphf_options: CphfOptions,
    derivative_potential: CphfDerivativePotential<'_>,
    labels: &[(usize, usize, usize)],
    coupling: Option<(&[f64], &[f64])>,
) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
    let _profile = crate::profile::scope("cphf.bloch_band_gap_gradients.total");
    let ndim = 3 * system.atoms.len();
    let problem_bands = bands.clone();
    let result = solve_bloch_cartesian_cphf_hessian_response(
        system,
        params,
        basis,
        shell_scc_kernel,
        bands,
        coordination_numbers,
        ao_options,
        cphf_options,
        derivative_potential,
    )?;
    if !result.converged {
        return Err(Gfn2Error::InvalidInput(format!(
            "Bloch band-gap CPHF did not converge; residual {:.3e}",
            result.max_residual_norm
        )));
    }
    let problem = BlochCphfProblem::build(basis, shell_scc_kernel, problem_bands)?;
    let h_matrices = bloch_cartesian_ao_derivative_matrices(
        system,
        params,
        coordination_numbers,
        ao_options,
        derivative_potential,
        &problem,
    )?;
    let pairs = build_aes_cphf_pairs(system, basis, ao_options)?;
    for &(pt, occ, virt) in labels {
        let Some(point) = problem.points.get(pt) else {
            return Err(Gfn2Error::InvalidInput(format!(
                "band-gap label references k-point {pt} but only {} exist",
                problem.points.len()
            )));
        };
        if occ >= point.point.bands.len() || virt >= point.point.bands.len() {
            return Err(Gfn2Error::InvalidInput(
                "band-gap label band index out of range".to_string(),
            ));
        }
    }
    if let Some((t, potential)) = coupling {
        if t.len() != labels.len() || potential.len() != basis.shells.len() {
            return Err(Gfn2Error::InvalidInput(
                "band-gap coupling request dimension mismatch".to_string(),
            ));
        }
    }
    let n = basis.len();
    let mut out = Vec::with_capacity(ndim);
    let mut coupling_out = Vec::with_capacity(ndim);
    for coord in 0..ndim {
        let vshell = matrix_vector_product(
            shell_scc_kernel,
            &result.shell_charge_responses[coord],
        )?;
        let aes_potential = if let Some(opts) = derivative_potential.aes_response {
            let multipoles = bloch_metric_aes_multipoles(
                system,
                &problem,
                &pairs,
                coord,
                &result.ao_responses[coord],
                &h_matrices[coord],
            )?;
            let charged = aes_response_charged_cell(system, opts.charged_cell, &multipoles);
            Some(ewald_aes_potentials(
                system,
                params,
                &multipoles,
                opts.ewald,
                charged,
                opts.damping_cutoff,
            )?)
        } else {
            None
        };
        let mut per_label = vec![0.0_f64; labels.len()];
        for (point_idx, point) in problem.points.iter().enumerate() {
            if !labels.iter().any(|&(pt, _, _)| pt == point_idx) {
                continue;
            }
            let mats = &h_matrices[coord][point_idx];
            let mut add_re = Matrix::zeros(n, n);
            let mut add_im = Matrix::zeros(n, n);
            for pair in &pairs {
                let mut value = -0.5
                    * (vshell[basis.aos[pair.mu].shell_index]
                        + vshell[basis.aos[pair.nu].shell_index])
                    * pair.moments[0];
                if let Some(pot) = aes_potential.as_ref() {
                    value -= bloch_aes_fock_pair_from_moments(pot, pair);
                }
                if value.abs() <= 1.0e-30 {
                    continue;
                }
                let phase = bloch_phase(point.point.kpoint, pair.offset);
                add_re[(pair.mu, pair.nu)] += value * phase.cos();
                add_im[(pair.mu, pair.nu)] += value * phase.sin();
            }
            hermitize_complex_matrix_pair(&mut add_re, &mut add_im)?;
            let mut f_re = mats.h0_deriv_re.clone();
            let mut f_im = mats.h0_deriv_im.clone();
            for idx in 0..f_re.as_slice().len() {
                f_re.as_mut_slice()[idx] += add_re.as_slice()[idx];
                f_im.as_mut_slice()[idx] += add_im.as_slice()[idx];
            }
            for (label_idx, &(pt, occ, virt)) in labels.iter().enumerate() {
                if pt != point_idx {
                    continue;
                }
                let bands_at = &point.point.bands;
                let (fa, _) = bloch_complex_mo_matrix_element(
                    &f_re,
                    &f_im,
                    &bands_at[virt],
                    &bands_at[virt],
                )?;
                let (fi, _) = bloch_complex_mo_matrix_element(
                    &f_re,
                    &f_im,
                    &bands_at[occ],
                    &bands_at[occ],
                )?;
                let (sa, _) = bloch_complex_mo_matrix_element(
                    &mats.overlap_deriv_re,
                    &mats.overlap_deriv_im,
                    &bands_at[virt],
                    &bands_at[virt],
                )?;
                let (si, _) = bloch_complex_mo_matrix_element(
                    &mats.overlap_deriv_re,
                    &mats.overlap_deriv_im,
                    &bands_at[occ],
                    &bands_at[occ],
                )?;
                let ea = bands_at[virt].energy;
                let ei = bands_at[occ].energy;
                per_label[label_idx] = (fa - ea * sa) - (fi - ei * si);
            }
        }
        out.push(per_label);
        // ---- transition-charge response of the TDA coupling --------------
        if let Some((t_amplitudes, transition_potential)) = coupling {
            let mut dq_total = vec![0.0_f64; basis.shells.len()];
            for (point_idx, point) in problem.points.iter().enumerate() {
                if !labels
                    .iter()
                    .zip(t_amplitudes.iter())
                    .any(|(&(pt, _, _), &t)| pt == point_idx && t != 0.0)
                {
                    continue;
                }
                let bands_at = &point.point.bands;
                let nmo = bands_at.len();
                let mats = &h_matrices[coord][point_idx];
                // Complex S^x in the band basis.
                let mut smo_re = Matrix::zeros(nmo, nmo);
                let mut smo_im = Matrix::zeros(nmo, nmo);
                for p in 0..nmo {
                    for q in 0..nmo {
                        let (re, im) = bloch_complex_mo_matrix_element(
                            &mats.overlap_deriv_re,
                            &mats.overlap_deriv_im,
                            &bands_at[p],
                            &bands_at[q],
                        )?;
                        smo_re[(p, q)] = re;
                        smo_im[(p, q)] = im;
                    }
                }
                // Full orbital-rotation matrix: -1/2 S^x everywhere, the CPHF
                // amplitudes on the virt<-occ block, and the occ<-virt block
                // from differentiated orthonormality U_ia = -U_ai - S^x_ia.
                let mut u_re = Matrix::zeros(nmo, nmo);
                let mut u_im = Matrix::zeros(nmo, nmo);
                for p in 0..nmo {
                    for q in 0..nmo {
                        u_re[(p, q)] = -0.5 * smo_re[(p, q)];
                        u_im[(p, q)] = -0.5 * smo_im[(p, q)];
                    }
                }
                let weight_sqrt = point.point.kpoint.weight.sqrt();
                // The two real channels of one `(i, a)` pair are the real and
                // imaginary parts of ONE complex rotation `U_ai = x+ + i x-`, so
                // the occ->virt block is cleared first and then filled by both
                // labels before the occ<-virt partner is derived from it.
                for cphf_label in result.labels.iter() {
                    if cphf_label.point != point_idx {
                        continue;
                    }
                    let (i, a) = (cphf_label.occupied, cphf_label.virtual_orbital);
                    u_re[(a, i)] = 0.0;
                    u_im[(a, i)] = 0.0;
                }
                for (cphf_idx, cphf_label) in result.labels.iter().enumerate() {
                    if cphf_label.point != point_idx {
                        continue;
                    }
                    let u_value = result.solutions[coord].amplitudes[cphf_idx]
                        / weight_sqrt.max(1.0e-14);
                    let (i, a) = (cphf_label.occupied, cphf_label.virtual_orbital);
                    if cphf_label.imaginary {
                        u_im[(a, i)] = u_value;
                    } else {
                        u_re[(a, i)] = u_value;
                    }
                }
                // Differentiated orthonormality: U_ia = -conj(U_ai) - S^x_ia.
                for cphf_label in result.labels.iter() {
                    if cphf_label.point != point_idx {
                        continue;
                    }
                    let (i, a) = (cphf_label.occupied, cphf_label.virtual_orbital);
                    u_re[(i, a)] = -u_re[(a, i)] - smo_re[(i, a)];
                    u_im[(i, a)] = u_im[(a, i)] - smo_im[(i, a)];
                }
                // dc_p = sum_q c_q U_qp for the bands the labels touch.
                let mut needed: Vec<usize> = Vec::new();
                for (&(pt, occ, virt), &t) in labels.iter().zip(t_amplitudes.iter()) {
                    if pt == point_idx && t != 0.0 {
                        if !needed.contains(&occ) {
                            needed.push(occ);
                        }
                        if !needed.contains(&virt) {
                            needed.push(virt);
                        }
                    }
                }
                let mut dc: std::collections::HashMap<usize, (Vec<f64>, Vec<f64>)> =
                    std::collections::HashMap::new();
                for &p in &needed {
                    let mut re = vec![0.0_f64; n];
                    let mut im = vec![0.0_f64; n];
                    for q in 0..nmo {
                        let (ur, ui) = (u_re[(q, p)], u_im[(q, p)]);
                        if ur == 0.0 && ui == 0.0 {
                            continue;
                        }
                        let cq = &bands_at[q];
                        for mu in 0..n {
                            re[mu] += cq.coeff_re[mu] * ur - cq.coeff_im[mu] * ui;
                            im[mu] += cq.coeff_re[mu] * ui + cq.coeff_im[mu] * ur;
                        }
                    }
                    dc.insert(p, (re, im));
                }
                let s_block = &point.point.matrices.overlap;
                for (&(pt, occ, virt), &t) in labels.iter().zip(t_amplitudes.iter()) {
                    if pt != point_idx || t == 0.0 {
                        continue;
                    }
                    let ci = &bands_at[occ];
                    let ca = &bands_at[virt];
                    let (dci_re, dci_im) = dc.get(&occ).expect("dc occupied");
                    let (dca_re, dca_im) = dc.get(&virt).expect("dc virtual");
                    let (sca_re, sca_im) =
                        bloch_complex_matvec(&s_block.re, &s_block.im, &ca.coeff_re, &ca.coeff_im)?;
                    let (sci_re, sci_im) =
                        bloch_complex_matvec(&s_block.re, &s_block.im, &ci.coeff_re, &ci.coeff_im)?;
                    let (sdca_re, sdca_im) =
                        bloch_complex_matvec(&s_block.re, &s_block.im, dca_re, dca_im)?;
                    let (sdci_re, sdci_im) =
                        bloch_complex_matvec(&s_block.re, &s_block.im, dci_re, dci_im)?;
                    let (dsca_re, dsca_im) = bloch_complex_matvec(
                        &mats.overlap_deriv_re,
                        &mats.overlap_deriv_im,
                        &ca.coeff_re,
                        &ca.coeff_im,
                    )?;
                    let (dsci_re, dsci_im) = bloch_complex_matvec(
                        &mats.overlap_deriv_re,
                        &mats.overlap_deriv_im,
                        &ci.coeff_re,
                        &ci.coeff_im,
                    )?;
                    let scale = t * weight_sqrt;
                    for (shell_idx, shell) in basis.shells.iter().enumerate() {
                        let end = shell.first_ao + shell.nao;
                        let mut dq = 0.0;
                        for mu in shell.first_ao..end {
                            // d Re[conj(c_i) (S c_a)] terms
                            dq += dci_re[mu] * sca_re[mu] + dci_im[mu] * sca_im[mu];
                            dq += ci.coeff_re[mu] * (dsca_re[mu] + sdca_re[mu])
                                + ci.coeff_im[mu] * (dsca_im[mu] + sdca_im[mu]);
                            // d Re[conj(c_a) (S c_i)] terms
                            dq += dca_re[mu] * sci_re[mu] + dca_im[mu] * sci_im[mu];
                            dq += ca.coeff_re[mu] * (dsci_re[mu] + sdci_re[mu])
                                + ca.coeff_im[mu] * (dsci_im[mu] + sdci_im[mu]);
                        }
                        dq_total[shell_idx] += scale * dq;
                    }
                }
            }
            let mut value = 0.0;
            for (shell_idx, &dq) in dq_total.iter().enumerate() {
                value += dq * transition_potential[shell_idx];
            }
            if std::env::var("GFN2_DIAG_BLOCH_TD_COUPLING").is_ok() {
                eprintln!(
                    "coord {coord}: dq_total {dq_total:?} potential {transition_potential:?} \
                     value {value:.6e}"
                );
            }
            coupling_out.push(value);
        } else {
            coupling_out.push(0.0);
        }
    }
    Ok((out, coupling_out))
}
