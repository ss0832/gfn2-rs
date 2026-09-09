// SPDX-License-Identifier: GPL-3.0-or-later
//! Bloch (k-point) TD-GFN2 solvers: the k-resolved TDA problem, its sigma
//! products over complex bands, the spin-adapted and open-shell Bloch channels,
//! and the k-point response density used by the excited-state gradient.

use std::collections::HashMap;
use std::f64::consts::FRAC_1_SQRT_2;

use crate::basis::BasisSet;
use crate::electronic::{
    reconstruct_kpoint_gradient_bands, response_shell_scc_kernel_matrix, ComplexMatrixBlock,
    ElectronicResult, KPointAoResponse, KPointAoResponsePoint, KPointGradientBands, KScfBand,
    KScfPoint,
};
use crate::error::{Gfn2Error, Result};
use crate::linalg::{matrix_vector_product, symmetric_eigen_jacobi, Matrix};
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::shell_resolved_ies_gradient_stress;
use crate::system::PeriodicSystem;

use super::{
    SpinChannel, TdaOptions, TdaResult, TdaResultWithAmplitudes, TdaSpinAdaptation, TdaState,
};

#[cfg(test)]
mod coupling_fd_tests {
    use super::*;
    use crate::cphf::{
        bloch_band_gap_gradients_for_labels, AoDerivativeOptions, CphfDerivativePotential,
        CphfOptions,
    };
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::lattice::Lattice;
    use crate::math::Mat3;
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;

    fn h2_cell(r: f64) -> PeriodicSystem {
        h2_cell_a(r, 7.0)
    }

    fn h2_cell_a(r: f64, a: f64) -> PeriodicSystem {
        let lattice = Lattice::new(
            Mat3::from_columns(
                Vec3::new(a, 0.0, 0.0),
                Vec3::new(0.0, a, 0.0),
                Vec3::new(0.0, 0.0, a),
            ),
            [true, true, true],
        )
        .unwrap();
        PeriodicSystem::new(
            vec![
                Atom {
                    z: 1,
                    position: Vec3::new(0.0, 0.0, 0.0),
                },
                Atom {
                    z: 1,
                    position: Vec3::new(r, 0.0, 0.0),
                },
            ],
            Some(lattice),
        )
    }

    fn electronic_options() -> ElectronicOptions {
        let mut eo = ElectronicOptions::default();
        eo.kpoint_grid = Some([2, 1, 1]);
        eo.enable_d4 = false;
        eo.enable_d4_atm = false;
        eo.enable_aes_scf = false;
        eo.enable_cn_hamiltonian = false;
        eo.max_scf = 120;
        eo.charge_tolerance = 1.0e-11;
        eo.final_polish_iterations = 4;
        eo
    }

    fn gauge_align(reference: &KPointGradientBands, bands: &mut KPointGradientBands) {
        for (rp, dp) in reference
            .closed_or_common
            .iter()
            .zip(bands.closed_or_common.iter_mut())
        {
            for (rb, db) in rp.bands.iter().zip(dp.bands.iter_mut()) {
                let mut s_re = 0.0;
                let mut s_im = 0.0;
                for mu in 0..rb.coeff_re.len() {
                    s_re += rb.coeff_re[mu] * db.coeff_re[mu] + rb.coeff_im[mu] * db.coeff_im[mu];
                    s_im += rb.coeff_re[mu] * db.coeff_im[mu] - rb.coeff_im[mu] * db.coeff_re[mu];
                }
                let norm = (s_re * s_re + s_im * s_im).sqrt().max(1.0e-30);
                let (pr, pi) = (s_re / norm, -s_im / norm);
                for mu in 0..db.coeff_re.len() {
                    let (re, im) = (db.coeff_re[mu], db.coeff_im[mu]);
                    db.coeff_re[mu] = re * pr - im * pi;
                    db.coeff_im[mu] = re * pi + im * pr;
                }
            }
        }
    }

    /// Frozen-amplitude FD decomposition of the k-point TDA coupling
    /// derivative: `d(c Q^T K Q)/dx` from gauge-aligned displaced bands must
    /// equal [explicit kernel derivative] + [transition-charge response from
    /// `bloch_band_gap_gradients_for_labels`]. Pinpoints coupling-derivative
    /// defects independently of the eigenproblem.
    #[test]
    fn frozen_t_coupling_fd_decomposition() {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let eo = electronic_options();
        let r0 = 1.45;
        let center = run_electronic_core(&h2_cell(r0), &model, eo.clone()).unwrap();
        let center_bands =
            reconstruct_kpoint_gradient_bands(&h2_cell(r0), &model, &center, &eo).unwrap();
        let kernel =
            response_shell_scc_kernel_matrix(&h2_cell(r0), &model, &center.basis).unwrap();
        let problem =
            KPointTdaProblem::build(&center.basis, &kernel, center_bands.clone()).unwrap();
        let labels = problem.excitation_labels();
        assert!(labels.len() >= 2, "need at least two excitation labels");
        let mut t = vec![0.0_f64; labels.len()];
        t[0] = 0.8;
        t[1] = -0.6;
        let coupling_factor = problem.coupling_factor();
        let q_center = problem.contracted_transition_charges(&t).unwrap();
        let potential_center = matrix_vector_product(&kernel, &q_center).unwrap();

        let coupling_at = |r: f64| -> f64 {
            let system = h2_cell(r);
            let mut o = eo.clone();
            o.initial_atomic_charges = Some(center.atomic_charges.clone());
            o.initial_shell_charges = Some(center.shell_charges.clone());
            let res = run_electronic_core(&system, &model, o.clone()).unwrap();
            let mut bands =
                reconstruct_kpoint_gradient_bands(&system, &model, &res, &o).unwrap();
            gauge_align(&center_bands, &mut bands);
            let k_disp =
                response_shell_scc_kernel_matrix(&system, &model, &res.basis).unwrap();
            let mut q_total = vec![0.0_f64; res.basis.shells.len()];
            for (&(pt, occ, virt), &amp) in labels.iter().zip(t.iter()) {
                if amp == 0.0 {
                    continue;
                }
                let point = &bands.closed_or_common[pt];
                let q = kpoint_transition_shell_charge(&res.basis, point, occ, virt).unwrap();
                let scale = amp * point.kpoint.weight.sqrt();
                for (dst, &src) in q_total.iter_mut().zip(q.iter()) {
                    *dst += scale * src;
                }
            }
            let potential = matrix_vector_product(&k_disp, &q_total).unwrap();
            coupling_factor
                * q_total
                    .iter()
                    .zip(potential.iter())
                    .map(|(&a, &b)| a * b)
                    .sum::<f64>()
        };
        let h = 2.0e-4;
        let fd = (coupling_at(r0 + h) - coupling_at(r0 - h)) / (2.0 * h);

        // Analytic explicit part: c Q^T dK Q = 2 c * grad(1/2 Q^T K Q).
        let explicit = shell_resolved_ies_gradient_stress(
            &h2_cell(r0),
            &model,
            &center.basis,
            &q_center,
            model.cutoffs.scc_short_range,
        )
        .unwrap();
        let explicit_x = 2.0 * coupling_factor * explicit.gradient[1].x;

        // Analytic response part via the Bloch machinery.
        let d4_shift =
            crate::hessian::cphf_d4_atomic_potential(&h2_cell(r0), &model, &center, false)
                .unwrap();
        let ao_scalar = crate::native_gradient::native_ao_scalar_potentials(
            &h2_cell(r0),
            &model,
            &center.basis,
            &center.shell_charges,
            Some(&center.shell_scc_potential),
            &d4_shift,
            model.cutoffs.scc_short_range,
        )
        .unwrap();
        let ao_scalar_derivatives = crate::hessian::cphf_ao_scalar_potential_derivatives(
            &h2_cell(r0),
            &model,
            &center,
            false,
        )
        .unwrap();
        let derivative_potential = CphfDerivativePotential {
            ao_scalar_potential: Some(&ao_scalar),
            ao_scalar_potential_derivatives: Some(&ao_scalar_derivatives),
            cn_h0_derivatives: None,
            aes_potential: None,
            aes_potential_derivatives: None,
            aes_response: None,
        };
        let ao_options = AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        };
        let cphf = CphfOptions {
            tol: 1.0e-10,
            max_iter: 200,
            ..CphfOptions::default()
        };
        let (_, response) = bloch_band_gap_gradients_for_labels(
            &h2_cell(r0),
            &model.params,
            &center.basis,
            &kernel,
            center_bands.clone(),
            &center.coordination_numbers,
            ao_options,
            cphf,
            derivative_potential,
            &labels,
            Some((&t, &potential_center)),
        )
        .unwrap();
        let response_x = 2.0 * coupling_factor * response[3];
        println!(
            "frozen-t coupling: FD {fd:.9e} explicit {explicit_x:.9e} \
             response {response_x:.9e} sum {:.9e} (diff {:.3e})",
            explicit_x + response_x,
            (fd - explicit_x - response_x).abs()
        );
        assert!(
            (fd - explicit_x - response_x).abs() < 1.0e-6 * (1.0 + fd.abs()),
            "frozen-t coupling decomposition: FD {fd:.9e} vs explicit {explicit_x:.9e} + \
             response {response_x:.9e}"
        );
    }

    /// Frozen-amplitude FD of the COMPLETE omega functional
    /// `omega(t; x) = sum t^2 gap(x) + c Q(x)^T K(x) Q(x)` in the dispersive
    /// 5-bohr cell at an eigenvector-like `t`, against the full analytic
    /// assembly (direct gap gradients + explicit kernel + transition-charge
    /// response). By the Hellmann-Feynman theorem this IS d(omega)/dx at the
    /// eigenvector, so this is the well-posed 1e-6 singlet acceptance (the
    /// adiabatic-state FD is contaminated by the quasi-degenerate k-labels).
    #[test]
    fn frozen_t_full_omega_fd_matches_analytic_assembly() {
        let params = Gfn2Parameters::bundled_gfn2().unwrap();
        let model = Gfn2PbcModel::new(params);
        let eo = electronic_options();
        let cell = 5.0;
        let r0 = 1.45;
        let center = run_electronic_core(&h2_cell_a(r0, cell), &model, eo.clone()).unwrap();
        let center_bands =
            reconstruct_kpoint_gradient_bands(&h2_cell_a(r0, cell), &model, &center, &eo)
                .unwrap();
        let kernel =
            response_shell_scc_kernel_matrix(&h2_cell_a(r0, cell), &model, &center.basis)
                .unwrap();
        let problem =
            KPointTdaProblem::build(&center.basis, &kernel, center_bands.clone()).unwrap();
        let labels = problem.excitation_labels();
        assert!(labels.len() >= 2);
        // Eigenvector-like frozen amplitudes (values from the solved singlet).
        let mut t = vec![0.0_f64; labels.len()];
        t[0] = 0.978_198_729_4;
        t[1] = -0.207_671_003_9;
        let coupling_factor = problem.coupling_factor();
        let q_center = problem.contracted_transition_charges(&t).unwrap();
        let potential_center = matrix_vector_product(&kernel, &q_center).unwrap();

        let omega_at = |r: f64| -> f64 {
            let system = h2_cell_a(r, cell);
            let mut o = eo.clone();
            o.initial_atomic_charges = Some(center.atomic_charges.clone());
            o.initial_shell_charges = Some(center.shell_charges.clone());
            let res = run_electronic_core(&system, &model, o.clone()).unwrap();
            let mut bands =
                reconstruct_kpoint_gradient_bands(&system, &model, &res, &o).unwrap();
            gauge_align(&center_bands, &mut bands);
            let k_disp =
                response_shell_scc_kernel_matrix(&system, &model, &res.basis).unwrap();
            let mut gap_part = 0.0;
            let mut q_total = vec![0.0_f64; res.basis.shells.len()];
            for (&(pt, occ, virt), &amp) in labels.iter().zip(t.iter()) {
                if amp == 0.0 {
                    continue;
                }
                let point = &bands.closed_or_common[pt];
                gap_part +=
                    amp * amp * (point.bands[virt].energy - point.bands[occ].energy);
                let q = kpoint_transition_shell_charge(&res.basis, point, occ, virt).unwrap();
                let scale = amp * point.kpoint.weight.sqrt();
                for (dst, &src) in q_total.iter_mut().zip(q.iter()) {
                    *dst += scale * src;
                }
            }
            let potential = matrix_vector_product(&k_disp, &q_total).unwrap();
            gap_part
                + coupling_factor
                    * q_total
                        .iter()
                        .zip(potential.iter())
                        .map(|(&a, &b)| a * b)
                        .sum::<f64>()
        };
        let h = 2.0e-4;
        let fd = (omega_at(r0 + h) - omega_at(r0 - h)) / (2.0 * h);

        let explicit = shell_resolved_ies_gradient_stress(
            &h2_cell_a(r0, cell),
            &model,
            &center.basis,
            &q_center,
            model.cutoffs.scc_short_range,
        )
        .unwrap();
        let explicit_x = 2.0 * coupling_factor * explicit.gradient[1].x;

        let d4_shift = crate::hessian::cphf_d4_atomic_potential(
            &h2_cell_a(r0, cell),
            &model,
            &center,
            false,
        )
        .unwrap();
        let ao_scalar = crate::native_gradient::native_ao_scalar_potentials(
            &h2_cell_a(r0, cell),
            &model,
            &center.basis,
            &center.shell_charges,
            Some(&center.shell_scc_potential),
            &d4_shift,
            model.cutoffs.scc_short_range,
        )
        .unwrap();
        let ao_scalar_derivatives = crate::hessian::cphf_ao_scalar_potential_derivatives(
            &h2_cell_a(r0, cell),
            &model,
            &center,
            false,
        )
        .unwrap();
        let derivative_potential = CphfDerivativePotential {
            ao_scalar_potential: Some(&ao_scalar),
            ao_scalar_potential_derivatives: Some(&ao_scalar_derivatives),
            cn_h0_derivatives: None,
            aes_potential: None,
            aes_potential_derivatives: None,
            aes_response: None,
        };
        let ao_options = AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        };
        let cphf = CphfOptions {
            tol: 1.0e-10,
            max_iter: 200,
            ..CphfOptions::default()
        };
        let (dgaps, response) = bloch_band_gap_gradients_for_labels(
            &h2_cell_a(r0, cell),
            &model.params,
            &center.basis,
            &kernel,
            center_bands.clone(),
            &center.coordination_numbers,
            ao_options,
            cphf,
            derivative_potential,
            &labels,
            Some((&t, &potential_center)),
        )
        .unwrap();
        let coord = 3; // atom 1, x
        let mut gap_x = 0.0;
        for (idx, &amp) in t.iter().enumerate() {
            gap_x += amp * amp * dgaps[coord][idx];
        }
        let response_x = 2.0 * coupling_factor * response[coord];
        let analytic = gap_x + explicit_x + response_x;
        println!(
            "frozen-t full omega: FD {fd:.9e} vs analytic {analytic:.9e} \
             (gap {gap_x:.9e} explicit {explicit_x:.9e} response {response_x:.9e}, \
             diff {:.3e})",
            (fd - analytic).abs()
        );
        assert!(
            (fd - analytic).abs() < 1.0e-6 * (1.0 + fd.abs()),
            "frozen-t full omega: FD {fd:.9e} vs analytic {analytic:.9e}"
        );
    }
}

pub fn solve_kpoint_td_gfn2_from_electronic(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    electronic_options: &crate::electronic::ElectronicOptions,
    options: TdaOptions,
) -> Result<TdaResult> {
    Ok(solve_kpoint_td_gfn2_from_electronic_with_amplitudes(
        system,
        model,
        electronic,
        electronic_options,
        options,
    )?
    .result)
}

pub fn solve_kpoint_td_gfn2_from_electronic_with_amplitudes(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    electronic_options: &crate::electronic::ElectronicOptions,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let shell_scc_kernel = response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
    let bands = reconstruct_kpoint_gradient_bands(system, model, electronic, electronic_options)?;
    let problem = KPointTdaProblem::build(&electronic.basis, &shell_scc_kernel, bands)?;
    solve_kpoint_tda_problem_with_amplitudes(&problem, options)
}

/// Legacy minimal k-point TDA diagnostic over the flattened weighted band spectrum.
///
/// Production k-point TD-GFN2 uses
/// `solve_kpoint_td_gfn2_from_electronic_with_amplitudes`, which reconstructs
/// final Bloch coefficients from the converged SCC potentials and assembles
/// k-resolved transition shell charges. This compatibility routine intentionally
/// exposes only positive orbital-gap excitations.
pub fn solve_kpoint_gap_tda_from_electronic(
    electronic: &ElectronicResult,
    options: TdaOptions,
) -> Result<TdaResult> {
    if electronic.orbital_energies.len() != electronic.occupations.len() {
        return Err(Gfn2Error::InvalidInput(
            "k-point gap TDA requires matching flattened band energies and occupations".to_string(),
        ));
    }
    for &occ in &electronic.occupations {
        let integer = occ.abs() <= 1.0e-8 || (occ - 2.0).abs() <= 1.0e-8;
        if !integer {
            return Err(Gfn2Error::InvalidInput(
                "k-point gap TDA requires integer closed-shell band occupations; disable electronic temperature"
                    .to_string(),
            ));
        }
    }
    let mut candidates = Vec::new();
    for (i, &occ_i) in electronic.occupations.iter().enumerate() {
        if occ_i <= 1.0e-8 {
            continue;
        }
        for (a, &occ_a) in electronic.occupations.iter().enumerate() {
            if occ_a > 1.0e-8 {
                continue;
            }
            let gap = electronic.orbital_energies[a] - electronic.orbital_energies[i];
            if gap > 1.0e-12 {
                candidates.push((gap, i, a));
            }
        }
    }
    candidates.sort_by(|lhs, rhs| {
        lhs.0
            .partial_cmp(&rhs.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let n_states = options.n_states.min(candidates.len());
    let states = candidates
        .into_iter()
        .take(n_states)
        .map(|(gap, i, a)| TdaState {
            excitation_energy: gap,
            oscillator_strength: 0.0,
            transition_dipole: Vec3::zero(),
            dominant_excitations: vec![(i, a, 1.0)],
        })
        .collect::<Vec<_>>();
    Ok(TdaResult {
        states,
        n_iterations: 0,
        converged: true,
    })
}

#[derive(Clone, Debug)]
// pub(crate) for the module split
pub(crate) struct KPointTdaProblem<'a> {
    basis: &'a BasisSet,
    shell_scc_kernel: &'a Matrix,
    points: Vec<KPointTdaPoint>,
    response_kpoints: Vec<crate::kpoints::KPoint>,
    coupling_factor: f64,
    pub(crate) diagonal: Vec<f64>,
    transition_shell_charges: Vec<Vec<f64>>,
    labels: Vec<KPointExcitation>,
}

#[derive(Clone, Debug)]
struct KPointTdaPoint {
    point: KScfPoint,
    occupied: Vec<usize>,
    virtuals: Vec<usize>,
    spin: Option<SpinChannel>,
    response_index: usize,
    spin_density_sign: f64,
}

#[derive(Clone, Copy, Debug)]
struct KPointExcitation {
    point: usize,
    occupied: usize,
    virtual_orbital: usize,
}

impl<'a> KPointTdaProblem<'a> {
    // pub(crate) for the module split
    pub(crate) fn build(
        basis: &'a BasisSet,
        shell_scc_kernel: &'a Matrix,
        bands: KPointGradientBands,
    ) -> Result<Self> {
        let nshell = basis.shells.len();
        if shell_scc_kernel.rows() != nshell || shell_scc_kernel.cols() != nshell {
            return Err(Gfn2Error::InvalidInput(
                "k-point TD-GFN2 SCC kernel shape does not match basis shells".to_string(),
            ));
        }
        let spin_polarized = bands.beta.is_some();
        let mut points = Vec::with_capacity(if spin_polarized {
            2 * bands.closed_or_common.len()
        } else {
            bands.closed_or_common.len()
        });
        let mut response_kpoints = Vec::with_capacity(bands.closed_or_common.len());
        let mut diagonal = Vec::new();
        let mut transitions = Vec::new();
        let mut labels = Vec::new();

        if let Some(beta_points) = bands.beta {
            if beta_points.len() != bands.closed_or_common.len() {
                return Err(Gfn2Error::InvalidInput(
                    "k-point open-shell TD-GFN2 alpha/beta k-point counts differ".to_string(),
                ));
            }
            for (alpha, beta) in bands
                .closed_or_common
                .into_iter()
                .zip(beta_points.into_iter())
            {
                let response_index = response_kpoints.len();
                ensure_same_kpoint(alpha.kpoint, beta.kpoint, response_index)?;
                response_kpoints.push(alpha.kpoint);
                append_kpoint_tda_channel(
                    basis,
                    &mut points,
                    &mut diagonal,
                    &mut transitions,
                    &mut labels,
                    alpha,
                    Some(SpinChannel::Alpha),
                    response_index,
                    1.0,
                )?;
                append_kpoint_tda_channel(
                    basis,
                    &mut points,
                    &mut diagonal,
                    &mut transitions,
                    &mut labels,
                    beta,
                    Some(SpinChannel::Beta),
                    response_index,
                    -1.0,
                )?;
            }
        } else {
            for point in bands.closed_or_common {
                let response_index = response_kpoints.len();
                response_kpoints.push(point.kpoint);
                append_kpoint_tda_channel(
                    basis,
                    &mut points,
                    &mut diagonal,
                    &mut transitions,
                    &mut labels,
                    point,
                    None,
                    response_index,
                    0.0,
                )?;
            }
        }

        if diagonal.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "k-point TD-GFN2 requires at least one occupied-virtual band pair".to_string(),
            ));
        }
        Ok(Self {
            basis,
            shell_scc_kernel,
            points,
            response_kpoints,
            coupling_factor: if spin_polarized { 1.0 } else { 2.0 },
            diagonal,
            transition_shell_charges: transitions,
            labels,
        })
    }

    // pub(crate) for the module split
    pub(crate) fn len(&self) -> usize {
        self.diagonal.len()
    }

    /// Excitation labels `(point_index, occupied_band, virtual_band)` in the
    /// amplitude ordering. For closed-shell references the point index equals
    /// the position in `bands.closed_or_common` (spin channels interleave for
    /// spin-polarized ones, which the direct k-point gradient rejects).
    pub(crate) fn excitation_labels(&self) -> Vec<(usize, usize, usize)> {
        self.labels
            .iter()
            .map(|l| (l.point, l.occupied, l.virtual_orbital))
            .collect()
    }

    /// Excitation labels resolved into `(is_alpha, k_index, occupied_band,
    /// virtual_band)` for a SPIN-POLARIZED reference.
    ///
    /// The alpha and beta channels of a spin-polarized problem interleave in
    /// `points` (one alpha entry and one beta entry per k-point, sharing a
    /// `response_index`), so a consumer that works per spin channel 窶・the
    /// direct spin-polarized k-point gradient, which drives one two-channel
    /// Bloch CPHF whose channels are indexed independently 窶・needs the channel
    /// tag and the SHARED k-point index rather than the interleaved position
    /// [`excitation_labels`](Self::excitation_labels) returns.
    pub(crate) fn spin_excitation_labels(&self) -> Result<Vec<(bool, usize, usize, usize)>> {
        self.labels
            .iter()
            .map(|l| {
                let point = &self.points[l.point];
                let is_alpha = match point.spin {
                    Some(SpinChannel::Alpha) => true,
                    Some(SpinChannel::Beta) => false,
                    None => {
                        return Err(Gfn2Error::InvalidInput(
                            "spin-resolved k-point TDA labels requested for a closed-shell problem"
                                .to_string(),
                        ))
                    }
                };
                Ok((
                    is_alpha,
                    point.response_index,
                    l.occupied,
                    l.virtual_orbital,
                ))
            })
            .collect()
    }

    /// `Q = sum_labels t_label q_label` 窶・the amplitude-contracted transition
    /// shell charges (each `q_label` already carries its `sqrt(w_k)`).
    pub(crate) fn contracted_transition_charges(&self, amplitudes: &[f64]) -> Result<Vec<f64>> {
        if amplitudes.len() != self.transition_shell_charges.len() {
            return Err(Gfn2Error::InvalidInput(
                "k-point TDA amplitude/transition-charge length mismatch".to_string(),
            ));
        }
        let nshell = self.basis.shells.len();
        let mut out = vec![0.0_f64; nshell];
        for (q, &t) in self.transition_shell_charges.iter().zip(amplitudes.iter()) {
            if t == 0.0 {
                continue;
            }
            for (dst, &src) in out.iter_mut().zip(q.iter()) {
                *dst += t * src;
            }
        }
        Ok(out)
    }

    /// The coupling prefactor `c` of `omega = t^T diag t + c Q^T K Q`.
    pub(crate) fn coupling_factor(&self) -> f64 {
        self.coupling_factor
    }


    /// The SCC kernel this problem couples through.
    pub(crate) fn kernel(&self) -> &Matrix {
        self.shell_scc_kernel
    }

    // pub(crate) for the module split
    pub(crate) fn is_spin_polarized(&self) -> bool {
        self.points.iter().any(|point| point.spin.is_some())
    }

    fn reference_multiplicity(&self) -> Result<usize> {
        let mut n_alpha = 0.0_f64;
        let mut n_beta = 0.0_f64;
        for point in &self.points {
            let electron_count = point
                .point
                .bands
                .iter()
                .map(|band| band.occupation * point.point.kpoint.weight)
                .sum::<f64>();
            match point.spin {
                Some(SpinChannel::Alpha) => n_alpha += electron_count,
                Some(SpinChannel::Beta) => n_beta += electron_count,
                None => {
                    n_alpha += 0.5 * electron_count;
                    n_beta += 0.5 * electron_count;
                }
            }
        }
        let unpaired = (n_alpha - n_beta).abs().round();
        if ((n_alpha - n_beta).abs() - unpaired).abs() > 1.0e-6 {
            return Err(Gfn2Error::InvalidInput(
                "k-point TD-GFN2 reference spin population is not integer".to_string(),
            ));
        }
        Ok(unpaired as usize + 1)
    }

    fn spin_adapted_beta_sign(&self, options: TdaOptions) -> Result<f64> {
        let Some(target_multiplicity) = options.spin_adaptation.target_multiplicity() else {
            return Ok(1.0);
        };
        let reference_multiplicity = self.reference_multiplicity()?;
        if target_multiplicity == reference_multiplicity {
            return Ok(1.0);
        }
        if target_multiplicity == reference_multiplicity + 2 {
            return Ok(-1.0);
        }
        if reference_multiplicity == 1 && target_multiplicity == 3 {
            return Ok(-1.0);
        }
        Err(Gfn2Error::InvalidInput(format!(
            "spin-pure k-point TD-GFN2 target multiplicity {target_multiplicity} requires spin-flip CSF response from reference multiplicity {reference_multiplicity}; the current analytical-gradient contraction supports the spin-conserving spin-adapted sectors M and M+2"
        )))
    }

    fn spin_channel_indices(&self, spin: SpinChannel) -> Vec<usize> {
        self.labels
            .iter()
            .enumerate()
            .filter_map(|(idx, label)| (self.points[label.point].spin == Some(spin)).then_some(idx))
            .collect()
    }

    // pub(crate) for the module split
    pub(crate) fn sigma(&self, amplitudes: &[f64]) -> Result<Vec<f64>> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point TD-GFN2 vector has length {}, expected {}",
                amplitudes.len(),
                self.len()
            )));
        }
        let nshell = self.basis.shells.len();
        let mut induced = vec![0.0_f64; nshell];
        for (qia, &amp) in self.transition_shell_charges.iter().zip(amplitudes.iter()) {
            for shell in 0..nshell {
                induced[shell] += qia[shell] * amp;
            }
        }
        let potential = matrix_vector_product(self.shell_scc_kernel, &induced)?;
        let mut out = vec![0.0_f64; self.len()];
        for idx in 0..self.len() {
            let coupling = self.transition_shell_charges[idx]
                .iter()
                .zip(potential.iter())
                .map(|(&q, &v)| q * v)
                .sum::<f64>();
            out[idx] = self.diagonal[idx] * amplitudes[idx] + self.coupling_factor * coupling;
        }
        Ok(out)
    }

    fn induced_transition_shell_charges(&self, amplitudes: &[f64]) -> Result<Vec<f64>> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point TD-GFN2 vector has length {}, expected {}",
                amplitudes.len(),
                self.len()
            )));
        }
        let nshell = self.basis.shells.len();
        let mut induced = vec![0.0_f64; nshell];
        for (qia, &amp) in self.transition_shell_charges.iter().zip(amplitudes.iter()) {
            for shell in 0..nshell {
                induced[shell] += qia[shell] * amp;
            }
        }
        Ok(induced)
    }

    fn transition_dipole(&self, amplitudes: &[f64]) -> Result<Vec3> {
        if amplitudes.len() != self.len() {
            return Err(Gfn2Error::InvalidInput(
                "k-point TD-GFN2 transition-dipole amplitude length mismatch".to_string(),
            ));
        }
        let mut out = Vec3::zero();
        for (idx, label) in self.labels.iter().enumerate() {
            let point = &self.points[label.point].point;
            let occupied = &point.bands[label.occupied];
            let virtual_band = &point.bands[label.virtual_orbital];
            let weight = amplitudes[idx] * (point.kpoint.weight * occupied.occupation).sqrt();
            out.x += weight
                * complex_mo_matrix_element_re(&point.matrices.dipole_x, occupied, virtual_band)?;
            out.y += weight
                * complex_mo_matrix_element_re(&point.matrices.dipole_y, occupied, virtual_band)?;
            out.z += weight
                * complex_mo_matrix_element_re(&point.matrices.dipole_z, occupied, virtual_band)?;
        }
        Ok(out)
    }

    fn dominant_excitations(
        &self,
        amplitudes: &[f64],
        max_items: usize,
    ) -> Vec<(usize, usize, f64)> {
        self.dominant_excitations_from_indices(amplitudes, None, max_items, true)
    }

    fn dominant_excitations_from_indices(
        &self,
        amplitudes: &[f64],
        indices: Option<&[usize]>,
        max_items: usize,
        include_spin_offset: bool,
    ) -> Vec<(usize, usize, f64)> {
        let nband = self.points.first().map_or(0, |p| p.point.bands.len());
        let mut items = match indices {
            Some(indices) => indices
                .iter()
                .zip(amplitudes.iter())
                .map(|(&global_idx, &c)| {
                    let label = &self.labels[global_idx];
                    let point = &self.points[label.point];
                    let spin_offset = if include_spin_offset {
                        match point.spin {
                            Some(SpinChannel::Beta) => self.response_kpoints.len() * nband,
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    (
                        spin_offset + point.response_index * nband + label.occupied,
                        spin_offset + point.response_index * nband + label.virtual_orbital,
                        c,
                    )
                })
                .collect::<Vec<_>>(),
            None => self
                .labels
                .iter()
                .zip(amplitudes.iter())
                .map(|(label, &c)| {
                    let point = &self.points[label.point];
                    let spin_offset = if include_spin_offset {
                        match point.spin {
                            Some(SpinChannel::Beta) => self.response_kpoints.len() * nband,
                            _ => 0,
                        }
                    } else {
                        0
                    };
                    (
                        spin_offset + point.response_index * nband + label.occupied,
                        spin_offset + point.response_index * nband + label.virtual_orbital,
                        c,
                    )
                })
                .collect::<Vec<_>>(),
        };
        items.sort_by(|a, b| {
            b.2.abs()
                .partial_cmp(&a.2.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        items.truncate(max_items);
        items
    }
}

// pub(crate) for the module split
pub(crate) fn kpoint_tda_kernel_gradient_stress(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    problem: &KPointTdaProblem<'_>,
    amplitudes: &[f64],
    compute_stress: bool,
) -> Result<crate::native_gradient::ShellIesGradientStress> {
    let induced = problem.induced_transition_shell_charges(amplitudes)?;
    let mut out = shell_resolved_ies_gradient_stress(
        system,
        model,
        problem.basis,
        &induced,
        model.cutoffs.scc_short_range,
    )?;
    let scale = 2.0 * problem.coupling_factor;
    for g in &mut out.gradient {
        *g = *g * scale;
    }
    for f in &mut out.forces {
        *f = *f * scale;
    }
    out.energy *= scale;
    if compute_stress {
        for a in 0..3 {
            for b in 0..3 {
                out.stress[a][b] *= scale;
            }
        }
    } else {
        out.stress = [[0.0; 3]; 3];
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn append_kpoint_tda_channel(
    basis: &BasisSet,
    points: &mut Vec<KPointTdaPoint>,
    diagonal: &mut Vec<f64>,
    transitions: &mut Vec<Vec<f64>>,
    labels: &mut Vec<KPointExcitation>,
    point: KScfPoint,
    spin: Option<SpinChannel>,
    response_index: usize,
    spin_density_sign: f64,
) -> Result<()> {
    let point_index = points.len();
    let mut occupied = Vec::new();
    let mut virtuals = Vec::new();
    let expected_occ = if spin.is_some() { 1.0 } else { 2.0 };
    for (band_idx, band) in point.bands.iter().enumerate() {
        let integer =
            band.occupation.abs() <= 1.0e-8 || (band.occupation - expected_occ).abs() <= 1.0e-8;
        if !integer {
            let reference = if spin.is_some() {
                "open-shell spin-channel"
            } else {
                "closed-shell"
            };
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point TD-GFN2 requires integer {reference} band occupations; disable electronic temperature"
            )));
        }
        if band.occupation > 1.0e-8 {
            occupied.push(band_idx);
        } else {
            virtuals.push(band_idx);
        }
    }
    for &i in &occupied {
        for &a in &virtuals {
            let gap = point.bands[a].energy - point.bands[i].energy;
            if gap <= 1.0e-12 {
                continue;
            }
            let mut q = kpoint_transition_shell_charge(basis, &point, i, a)?;
            let scale = point.kpoint.weight.sqrt();
            for value in &mut q {
                *value *= scale;
            }
            diagonal.push(gap);
            transitions.push(q);
            labels.push(KPointExcitation {
                point: point_index,
                occupied: i,
                virtual_orbital: a,
            });
        }
    }
    points.push(KPointTdaPoint {
        point,
        occupied,
        virtuals,
        spin,
        response_index,
        spin_density_sign,
    });
    Ok(())
}

fn ensure_same_kpoint(
    lhs: crate::kpoints::KPoint,
    rhs: crate::kpoints::KPoint,
    index: usize,
) -> Result<()> {
    for axis in 0..3 {
        if (lhs.fractional[axis] - rhs.fractional[axis]).abs() > 1.0e-12 {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point open-shell TD-GFN2 alpha/beta point {index} differs on axis {axis}"
            )));
        }
    }
    if (lhs.weight - rhs.weight).abs() > 1.0e-12 {
        return Err(Gfn2Error::InvalidInput(format!(
            "k-point open-shell TD-GFN2 alpha/beta point {index} weights differ"
        )));
    }
    Ok(())
}

// pub(crate) for the module split
pub(crate) fn solve_kpoint_tda_problem_with_amplitudes(
    problem: &KPointTdaProblem<'_>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.kpoint.solve_dense_problem");
    match options.spin_adaptation {
        TdaSpinAdaptation::SpinConserving => {}
        TdaSpinAdaptation::Singlet if !problem.is_spin_polarized() => {}
        TdaSpinAdaptation::Multiplicity(1) if !problem.is_spin_polarized() => {}
        TdaSpinAdaptation::Triplet | TdaSpinAdaptation::Multiplicity(3)
            if !problem.is_spin_polarized() => {}
        TdaSpinAdaptation::Multiplicity(m) if !problem.is_spin_polarized() => {
            return Err(Gfn2Error::InvalidInput(format!(
                "closed-shell k-point single-reference TD-GFN2 has no spin-pure single-excitation subspace for multiplicity {m}; supported closed-shell target multiplicities are 1 and 3"
            )));
        }
        TdaSpinAdaptation::Singlet
        | TdaSpinAdaptation::Triplet
        | TdaSpinAdaptation::Multiplicity(_) => {
            return solve_kpoint_spin_adapted_tda_problem_with_amplitudes(problem, options);
        }
    }
    let triplet_like = matches!(
        options.spin_adaptation,
        TdaSpinAdaptation::Triplet | TdaSpinAdaptation::Multiplicity(3)
    ) && !problem.is_spin_polarized();
    let n = problem.len();
    let mut a = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let sigma = if triplet_like {
            problem
                .diagonal
                .iter()
                .zip(unit.iter())
                .map(|(&gap, &x)| gap * x)
                .collect::<Vec<_>>()
        } else {
            problem.sigma(&unit)?
        };
        for row in 0..n {
            a[(row, col)] = sigma[row];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    let eig = symmetric_eigen_jacobi(&a, options.davidson_tol.max(1.0e-12), 100 * n.max(1))?;
    let n_states = options.n_states.min(n);
    let mut states = Vec::with_capacity(n_states);
    let mut state_amplitudes = Vec::with_capacity(n_states);
    for state in 0..n_states {
        let amplitudes = eig.vectors.column(state);
        let transition_dipole = if triplet_like {
            Vec3::zero()
        } else {
            problem.transition_dipole(&amplitudes)?
        };
        let omega = eig.values[state];
        let oscillator_strength = if !triplet_like && omega > 0.0 {
            (2.0 / 3.0) * omega * transition_dipole.norm2()
        } else {
            0.0
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: problem.dominant_excitations(&amplitudes, 8),
        });
        state_amplitudes.push(amplitudes);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: 1,
            converged: true,
        },
        amplitudes: state_amplitudes,
    })
}

fn solve_kpoint_spin_adapted_tda_problem_with_amplitudes(
    problem: &KPointTdaProblem<'_>,
    options: TdaOptions,
) -> Result<TdaResultWithAmplitudes> {
    let _profile = crate::profile::scope("td_gfn2.kpoint.solve_spin_adapted");
    if !problem.is_spin_polarized() {
        return Err(Gfn2Error::InvalidInput(
            "k-point spin-adapted TD-GFN2 requires an open-shell spin-polarized reference"
                .to_string(),
        ));
    }
    let alpha_indices = problem.spin_channel_indices(SpinChannel::Alpha);
    let beta_indices = problem.spin_channel_indices(SpinChannel::Beta);
    let target_is_reference = options
        .spin_adaptation
        .target_multiplicity()
        .map_or(false, |m| {
            problem
                .reference_multiplicity()
                .map_or(false, |reference| m == reference)
        });
    if target_is_reference {
        let mut fallback = options;
        fallback.spin_adaptation = TdaSpinAdaptation::SpinConserving;
        return solve_kpoint_tda_problem_with_amplitudes(problem, fallback);
    }
    if alpha_indices.is_empty() || beta_indices.is_empty() {
        return Err(Gfn2Error::InvalidInput(format!(
            "k-point spin-adapted TD-GFN2 requires alpha and beta occupied-virtual pairs; alpha={}, beta={}",
            alpha_indices.len(),
            beta_indices.len()
        )));
    }
    validate_matching_kpoint_spin_pairs(problem, &alpha_indices, &beta_indices)?;
    let beta_sign = problem.spin_adapted_beta_sign(options)?;
    let oscillator_allowed = options
        .spin_adaptation
        .target_multiplicity()
        .map_or(true, |m| {
            problem.reference_multiplicity().map_or(false, |r| m == r)
        });
    let n = alpha_indices.len();
    let mut a = Matrix::zeros(n, n);
    for col in 0..n {
        let mut unit = vec![0.0_f64; n];
        unit[col] = 1.0;
        let sigma =
            kpoint_spin_adapted_sigma(problem, &alpha_indices, &beta_indices, beta_sign, &unit)?;
        for row in 0..n {
            a[(row, col)] = sigma[row];
        }
    }
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
    let eig = symmetric_eigen_jacobi(&a, options.davidson_tol.max(1.0e-12), 100 * n.max(1))?;
    let n_states = options.n_states.min(n);
    let mut states = Vec::with_capacity(n_states);
    let mut state_amplitudes = Vec::with_capacity(n_states);
    for state_idx in 0..n_states {
        let reduced = eig.vectors.column(state_idx);
        let full = kpoint_spin_adapted_full_amplitudes(
            problem.len(),
            &alpha_indices,
            &beta_indices,
            beta_sign,
            &reduced,
        )?;
        let omega = eig.values[state_idx];
        let transition_dipole = if oscillator_allowed {
            problem.transition_dipole(&full)?
        } else {
            Vec3::zero()
        };
        let oscillator_strength = match options.spin_adaptation {
            _ if oscillator_allowed && omega > 0.0 => {
                (2.0 / 3.0) * omega * transition_dipole.norm2()
            }
            _ => 0.0,
        };
        states.push(TdaState {
            excitation_energy: omega,
            oscillator_strength,
            transition_dipole,
            dominant_excitations: problem.dominant_excitations_from_indices(
                &reduced,
                Some(&alpha_indices),
                8,
                false,
            ),
        });
        state_amplitudes.push(full);
    }
    Ok(TdaResultWithAmplitudes {
        result: TdaResult {
            states,
            n_iterations: 1,
            converged: true,
        },
        amplitudes: state_amplitudes,
    })
}

fn validate_matching_kpoint_spin_pairs(
    problem: &KPointTdaProblem<'_>,
    alpha_indices: &[usize],
    beta_indices: &[usize],
) -> Result<()> {
    if alpha_indices.len() != beta_indices.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "k-point spin-adapted TD-GFN2 requires matching alpha/beta pair counts; alpha={}, beta={}",
            alpha_indices.len(),
            beta_indices.len()
        )));
    }
    for (pair_idx, (&alpha_idx, &beta_idx)) in
        alpha_indices.iter().zip(beta_indices.iter()).enumerate()
    {
        let alpha = problem.labels[alpha_idx];
        let beta = problem.labels[beta_idx];
        let alpha_point = &problem.points[alpha.point];
        let beta_point = &problem.points[beta.point];
        if alpha_point.response_index != beta_point.response_index
            || alpha.occupied != beta.occupied
            || alpha.virtual_orbital != beta.virtual_orbital
        {
            return Err(Gfn2Error::InvalidInput(format!(
                "k-point spin-adapted TD-GFN2 requires matching alpha/beta occupied-virtual labels; pair {pair_idx} differs, so arbitrary-multiplicity spin adaptation is not available"
            )));
        }
    }
    Ok(())
}

fn kpoint_spin_adapted_full_amplitudes(
    n_full: usize,
    alpha_indices: &[usize],
    beta_indices: &[usize],
    beta_sign: f64,
    amplitudes: &[f64],
) -> Result<Vec<f64>> {
    if alpha_indices.len() != beta_indices.len() || alpha_indices.len() != amplitudes.len() {
        return Err(Gfn2Error::InvalidInput(
            "k-point spin-adapted TDA vector length mismatch".to_string(),
        ));
    }
    let mut full = vec![0.0_f64; n_full];
    for ((&alpha_idx, &beta_idx), &amp) in alpha_indices
        .iter()
        .zip(beta_indices.iter())
        .zip(amplitudes.iter())
    {
        if alpha_idx >= n_full || beta_idx >= n_full {
            return Err(Gfn2Error::InvalidInput(
                "k-point spin-adapted TDA index is out of range".to_string(),
            ));
        }
        full[alpha_idx] = amp * FRAC_1_SQRT_2;
        full[beta_idx] = beta_sign * amp * FRAC_1_SQRT_2;
    }
    Ok(full)
}

fn kpoint_spin_adapted_sigma(
    problem: &KPointTdaProblem<'_>,
    alpha_indices: &[usize],
    beta_indices: &[usize],
    beta_sign: f64,
    amplitudes: &[f64],
) -> Result<Vec<f64>> {
    let full = kpoint_spin_adapted_full_amplitudes(
        problem.len(),
        alpha_indices,
        beta_indices,
        beta_sign,
        amplitudes,
    )?;
    let sigma = problem.sigma(&full)?;
    Ok(alpha_indices
        .iter()
        .zip(beta_indices.iter())
        .map(|(&alpha_idx, &beta_idx)| {
            (sigma[alpha_idx] + beta_sign * sigma[beta_idx]) * FRAC_1_SQRT_2
        })
        .collect())
}

/// Symmetric Mulliken transition shell charges for a Bloch excitation `i -> a`.
///
/// The shell charge is `q^A = Re( <i|S|a>_A + <a|S|i>_A )`, the symmetric
/// Mulliken partition of the transition density restricted to shell `A`. BOTH
/// orderings are required: although `<i|S|a> = <a|S|i>* ` so they share the same
/// (zero) total, their per-shell partial sums differ by the inter-atomic overlap
/// (`<i|S|a>_A ~ c_i c_a (1-S_AB)`, `<a|S|i>_A ~ c_i c_a (1+S_AB)`). Keeping only
/// the `<i|S|a>_A` ordering (as a one-sided Mulliken population) underestimates
/// the on-shell transition charge by a factor `~1/(1+S_AB)` and collapses the
/// k-point singlet exchange onto the triplet (it folds to ~35x too-weak coupling
/// for a dispersive chain). This now matches the real-space `transition_shell_charges`
/// convention used by the Gamma path, so a single k-point reproduces the molecular
/// TDA and a Monkhorst-Pack grid band-folds onto the equivalent Gamma supercell.
fn kpoint_transition_shell_charge(
    basis: &BasisSet,
    point: &KScfPoint,
    occupied: usize,
    virtual_orbital: usize,
) -> Result<Vec<f64>> {
    let occ = &point.bands[occupied];
    let virt = &point.bands[virtual_orbital];
    let (sc_virt_re, sc_virt_im) =
        complex_matvec(&point.matrices.overlap, &virt.coeff_re, &virt.coeff_im)?;
    let (sc_occ_re, sc_occ_im) =
        complex_matvec(&point.matrices.overlap, &occ.coeff_re, &occ.coeff_im)?;
    let mut q = vec![0.0_f64; basis.shells.len()];
    for (shell_idx, shell) in basis.shells.iter().enumerate() {
        let end = shell.first_ao + shell.nao;
        for mu in shell.first_ao..end {
            // Re(<occ|S|virt>_mu) + Re(<virt|S|occ>_mu)
            q[shell_idx] += occ.coeff_re[mu] * sc_virt_re[mu]
                + occ.coeff_im[mu] * sc_virt_im[mu]
                + virt.coeff_re[mu] * sc_occ_re[mu]
                + virt.coeff_im[mu] * sc_occ_im[mu];
        }
    }
    Ok(q)
}

fn complex_matvec(
    m: &ComplexMatrixBlock,
    x_re: &[f64],
    x_im: &[f64],
) -> Result<(Vec<f64>, Vec<f64>)> {
    if x_re.len() != x_im.len()
        || m.re.rows() != x_re.len()
        || m.re.cols() != x_re.len()
        || m.im.rows() != x_re.len()
        || m.im.cols() != x_re.len()
    {
        return Err(Gfn2Error::InvalidInput(
            "complex matrix-vector shape mismatch".to_string(),
        ));
    }
    let re_re = matrix_vector_product(&m.re, x_re)?;
    let im_im = matrix_vector_product(&m.im, x_im)?;
    let re_im = matrix_vector_product(&m.re, x_im)?;
    let im_re = matrix_vector_product(&m.im, x_re)?;
    let mut out_re = Vec::with_capacity(x_re.len());
    let mut out_im = Vec::with_capacity(x_re.len());
    for idx in 0..x_re.len() {
        out_re.push(re_re[idx] - im_im[idx]);
        out_im.push(re_im[idx] + im_re[idx]);
    }
    Ok((out_re, out_im))
}

fn complex_mo_matrix_element_re(
    operator: &ComplexMatrixBlock,
    left: &KScfBand,
    right: &KScfBand,
) -> Result<f64> {
    let (op_re, op_im) = complex_matvec(operator, &right.coeff_re, &right.coeff_im)?;
    let mut value = 0.0;
    for mu in 0..left.coeff_re.len() {
        value += left.coeff_re[mu] * op_re[mu] + left.coeff_im[mu] * op_im[mu];
    }
    Ok(value)
}

// pub(crate) for the module split
pub(crate) fn kpoint_tda_response_density(
    problem: &KPointTdaProblem<'_>,
    amplitudes: &[f64],
    z_vector: &[f64],
) -> Result<KPointAoResponse> {
    let _profile = crate::profile::scope("td_gfn2.kpoint.response_density.build_ao");
    if amplitudes.len() != problem.len() || z_vector.len() != problem.len() {
        return Err(Gfn2Error::InvalidInput(
            "k-point TD-GFN2 response vector length mismatch".to_string(),
        ));
    }
    let n = problem.basis.len();
    let mut response_points = problem
        .response_kpoints
        .iter()
        .map(|&kpoint| KPointAoResponsePoint {
            kpoint,
            density_re: Matrix::zeros(n, n),
            density_im: Matrix::zeros(n, n),
            spin_density_re: Matrix::zeros(n, n),
            spin_density_im: Matrix::zeros(n, n),
            energy_weighted_re: Matrix::zeros(n, n),
            energy_weighted_im: Matrix::zeros(n, n),
        })
        .collect::<Vec<_>>();
    for pidx in 0..problem.points.len() {
        let point = &problem.points[pidx];
        let mut density_re = Matrix::zeros(n, n);
        let mut density_im = Matrix::zeros(n, n);
        let mut energy_re = Matrix::zeros(n, n);
        let mut energy_im = Matrix::zeros(n, n);
        let local = problem
            .labels
            .iter()
            .enumerate()
            .filter(|(_, label)| label.point == pidx)
            .collect::<Vec<_>>();
        let local_index = local
            .iter()
            .map(|&(idx, label)| ((label.occupied, label.virtual_orbital), idx))
            .collect::<HashMap<_, _>>();

        for &i in &point.occupied {
            for &j in &point.occupied {
                let mut coeff = 0.0;
                for &a in &point.virtuals {
                    if let (Some(&ia), Some(&ja)) =
                        (local_index.get(&(i, a)), local_index.get(&(j, a)))
                    {
                        coeff -= amplitudes[ia] * amplitudes[ja];
                    }
                }
                if coeff.abs() > 1.0e-18 {
                    add_complex_mo_outer(
                        &mut density_re,
                        &mut density_im,
                        &point.point.bands[i],
                        &point.point.bands[j],
                        coeff,
                    )?;
                }
            }
        }
        for &a in &point.virtuals {
            for &b in &point.virtuals {
                let mut coeff = 0.0;
                for &i in &point.occupied {
                    if let (Some(&ia), Some(&ib)) =
                        (local_index.get(&(i, a)), local_index.get(&(i, b)))
                    {
                        coeff += amplitudes[ia] * amplitudes[ib];
                    }
                }
                if coeff.abs() > 1.0e-18 {
                    add_complex_mo_outer(
                        &mut density_re,
                        &mut density_im,
                        &point.point.bands[a],
                        &point.point.bands[b],
                        coeff,
                    )?;
                }
            }
        }
        for &(global_idx, label) in &local {
            let i = label.occupied;
            let a = label.virtual_orbital;
            add_complex_symmetric_mo_outer(
                &mut density_re,
                &mut density_im,
                &point.point.bands[i],
                &point.point.bands[a],
                z_vector[global_idx],
            )?;
            add_complex_symmetric_mo_outer(
                &mut energy_re,
                &mut energy_im,
                &point.point.bands[i],
                &point.point.bands[a],
                0.5 * (z_vector[global_idx] + amplitudes[global_idx]) * point.point.bands[i].energy,
            )?;
        }
        let target = response_points
            .get_mut(point.response_index)
            .ok_or_else(|| {
                Gfn2Error::InvalidInput(
                    "k-point TD-GFN2 response index is out of range".to_string(),
                )
            })?;
        let response_weight = if point.point.kpoint.weight > 1.0e-14 {
            point.point.kpoint.weight.recip()
        } else {
            1.0
        };
        add_matrix_scaled(&mut target.density_re, &density_re, response_weight)?;
        add_matrix_scaled(&mut target.density_im, &density_im, response_weight)?;
        if point.spin_density_sign != 0.0 {
            add_matrix_scaled(
                &mut target.spin_density_re,
                &density_re,
                point.spin_density_sign * response_weight,
            )?;
            add_matrix_scaled(
                &mut target.spin_density_im,
                &density_im,
                point.spin_density_sign * response_weight,
            )?;
        }
        add_matrix_scaled(&mut target.energy_weighted_re, &energy_re, response_weight)?;
        add_matrix_scaled(&mut target.energy_weighted_im, &energy_im, response_weight)?;
    }
    Ok(KPointAoResponse {
        points: response_points,
    })
}

fn add_matrix_scaled(dst: &mut Matrix, src: &Matrix, scale: f64) -> Result<()> {
    if dst.rows() != src.rows() || dst.cols() != src.cols() {
        return Err(Gfn2Error::InvalidInput(
            "k-point TD-GFN2 response accumulation shape mismatch".to_string(),
        ));
    }
    for (d, &s) in dst.as_mut_slice().iter_mut().zip(src.as_slice().iter()) {
        *d += scale * s;
    }
    Ok(())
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
            "complex MO outer-product shape mismatch".to_string(),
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

// pub(crate) for the module split
pub(crate) fn kpoint_response_home_matrix(
    response: &KPointAoResponse,
    energy_weighted: bool,
) -> Result<Matrix> {
    let first = response
        .points
        .first()
        .ok_or_else(|| Gfn2Error::InvalidInput("empty k-point TD-GFN2 response".to_string()))?;
    let n = first.density_re.rows();
    let mut out = Matrix::zeros(n, n);
    for point in &response.points {
        let matrix = if energy_weighted {
            &point.energy_weighted_re
        } else {
            &point.density_re
        };
        if matrix.rows() != n || matrix.cols() != n {
            return Err(Gfn2Error::InvalidInput(
                "k-point TD-GFN2 response matrix shape mismatch".to_string(),
            ));
        }
        for mu in 0..n {
            for nu in 0..n {
                out[(mu, nu)] += point.kpoint.weight * matrix[(mu, nu)];
            }
        }
    }
    Ok(out)
}
