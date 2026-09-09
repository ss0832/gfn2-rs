// SPDX-License-Identifier: GPL-3.0-or-later
//! Rust implementation components for periodic GFN2-xTB-style calculations.
//!
//! The public API separates parameter parsing, triclinic PBC geometry,
//! STO-nG AO basis construction, one-electron integrals, Mulliken moments,
//! short-range kernels with explicit cutoffs, bulk/slab electrostatics, and
//! multipolar Ewald kernels.

pub mod aes;
pub mod basis;
pub mod cli;
pub mod coordination;
pub mod cphf;
pub mod cutoff;
pub mod d4_reference;
pub mod data_tables;
pub mod dc;
pub mod defaults;
/// Self-consistent linear response at a wavevector — the dynamical matrix
/// `D(q)`. `q = 0` today; see the module docs for what a non-zero `q` needs.
pub mod dfpt;
pub mod dispersion;
pub mod eeqbc;
pub mod eeqbc_mctc_data;
pub mod eeqbc_params;
pub mod electronic;
pub mod element_coverage;
pub mod error;
pub mod gradients;
pub mod hessian;
pub mod integrals;
pub mod integrals_third_derivatives;
pub mod ko_ewald;
pub mod kpoints;
pub mod lattice;
pub mod licenses;
pub mod linalg;
pub mod lr_exchange;
pub mod math;
pub mod model;
pub mod molden;
pub mod multipole;
pub mod native_gradient;
pub mod neighbor;
pub mod nn;
pub mod occupations;
pub mod one_center_d;
pub mod optimizer;
pub mod pairlist;
pub mod params;
pub mod pme;
pub mod profile;
#[cfg(feature = "python")]
pub mod python;
pub mod range_separation;
pub mod scc_accel;
pub mod spin;
pub mod spin_projection;
pub mod stability;
pub mod sto;
pub mod system;
#[cfg(test)]
mod term_physics;
pub mod tda;
pub mod third_derivatives;
pub mod vibrations;
pub mod wire_sum;

pub use aes::{direct_aes_potentials, ewald_aes_potentials, AesPotentials};
pub use basis::{
    gfn2_number_of_primitives, gfn2_reference_occupation, neutral_valence_electrons,
    AOBasisFunction, BasisOptions, BasisSet, CartesianComponent, CartesianPower, AUTO_NPRIM,
    EV_TO_HARTREE,
};
pub use coordination::{
    coordination_numbers, coordination_with_derivatives, CoordinationDerivatives,
    CoordinationOptions,
};
pub use cphf::{
    apply_orbital_gap_matrix, apply_scc_coupling_matrix, assemble_hessian_pulay_response,
    cphf_matvec, cphf_rhs_vector, gamma_ao_derivative_matrices, response_density,
    response_energy_weighted_density, solve_cphf, solve_cphf_with_deflation,
    solve_cphf_with_options, solve_gamma_cartesian_cphf_response, transition_shell_charges,
    AoDerivativeMatrices, AoDerivativeOptions, CphfOptions, CphfSolution, CphfSpace,
    GammaCartesianCphfResult,
};
pub use cutoff::{
    all_center_neighbors, center_neighbors, directed_pair_list, CenterNeighbor, CutoffSwitch,
    DirectedPair, SmoothCutoff,
};
pub use d4_reference::{d4_c6_with_derivatives, d4_r4r2_atom, has_d4_reference_data};
pub use dc::{
    build_partition, dc_density_step, DcBufferAtom, DcDensityStep, DcPartitionScheme, DcResultData,
    DcSubsystem, DcSubsystemSolution, DEFAULT_DC_BUFFER_RADIUS, DEFAULT_DC_TARGET_CORE_ATOMS,
};
pub use defaults::{DEFAULT_MAX_SCF, DEFAULT_SCF_TOLERANCE};
pub use dispersion::{
    default_d4_options_from_system, D4ChargeSource, D4Energy, D4Options, D4PairContribution,
    D4SelfConsistent,
};
pub use electronic::{
    anneal_electronic_temperature, apply_scc_rung, classify_from_frontier,
    fourth_order_coefficient, kerker_precondition, mulliken_analysis, run_electronic_core,
    scc_charge_curvature, set_fourth_order_coefficient, AnnealingReport, AnnealingSchedule,
    ElectronicOptions, ElectronicResult, EnergyTerms, FrontierChannel, FrontierOrbitals,
    MullikenAnalysis, ResidualMonitor, ResidualVerdict, SccClass, SccPreset,
    INTEGRAL_OCCUPATION_TOL, METALLIC_GAP_HARTREE, SCC_LADDER_TOP,
};
pub use element_coverage::{validate_h_to_rn_coverage, ElementCoverageItem, ElementCoverageReport};
pub use error::{Gfn2Error, Result};
pub use gradients::{classical_gradients_stress, GradientOptions, GradientStressResult};
pub use hessian::{
    classical_hessian, compute_hessian, fixed_charge_scc_hessian, repulsion_hessian,
    ClassicalHessianOptions, ClassicalHessianResult, HessianMode, HessianOptions, HessianResult,
    HESSIAN_CPHF_DEFAULTS,
};
pub use integrals::{IntegralMatrices, IntegralOptions};
pub use ko_ewald::{
    ewald_coulomb_energy, ewald_coulomb_energy_3d, ewald_coulomb_energy_slab_yb,
    ewald_coulomb_forces_stress, ewald_coulomb_forces_stress_3d,
    ewald_coulomb_forces_stress_slab_yb, ewald_coulomb_potential, ewald_coulomb_potential_3d,
    ewald_coulomb_potential_slab_yb, periodic_dimensionality, r3_pair_ewald_energy_3d,
    r3_pair_ewald_energy_3d_with_coeff, r3_pair_ewald_forces_stress_3d,
    r3_pair_ewald_forces_stress_3d_with_coeff, r3_pair_ewald_potentials_3d,
    r3_pair_ewald_potentials_3d_with_coeff, r3_real_kernel_derivative, CoulombEwaldBreakdown,
    EwaldDerivativeResult, PeriodicDimensionality, R3EwaldBreakdown,
};
pub use kpoints::{
    build_bloch_matrices, build_bloch_matrices_with_screening,
    compact_complex_eigenvalues_with_metric, monkhorst_pack_with_time_reversal, solve_kpoint_bloch,
    solve_kpoint_bloch_with_screening, solve_kpoint_grid, solve_kpoint_grid_with_screening,
    BlochMatrices, KPoint, KPointGrid, KPointSolution,
};
pub use lattice::{mask_stress_to_periodic_axes, ImageOffset, Lattice};
pub use linalg::{
    lowdin_orthogonalizer, lowdin_solve_generalized, lowdin_solve_with_orthogonalizer,
    symmetric_eigen_jacobi, EigenDecomposition, LowdinOrthogonalizer, Matrix,
};
pub use lr_exchange::{
    antisymmetric_norm, ao_gamma_from_atom, atom_taus, build_atom_gamma_lr, build_atom_gamma_sr,
    lr_exchange_conjugates, lr_exchange_energy, lr_exchange_fock, reference_density, trace_product,
    RangeSeparatedExchange,
};
pub use math::{Mat3, Vec3};
pub use model::{
    ChargedCellTreatment, Cutoffs, ElectrostaticBoundary, EnergyBreakdown, EwaldOptions,
    Gfn2PbcModel, PeriodicElectrostatics,
};
pub use molden::{molden_string, write_molden};
pub use multipole::{
    AtomicMultipole, BoundaryCondition, DampedMultipoleEwald3D, MultipoleEnergy, MultipoleEwald3D,
    Quadrupole,
};
pub use native_gradient::{
    lattice_gradient_from_strain_derivative, native_analytic_gradient,
    NativeAnalyticGradientOptions, NativeAnalyticGradientResult,
};
pub use neighbor::{directed_pairs, NeighborList, NeighborPair};
pub use occupations::{
    closed_shell_aufbau, finite_temperature_occupations, resolve_spin_specification,
    spin_channel_occupations, spin_resolved_occupations, spin_resolved_weighted_occupations,
    weighted_spin_channel_occupations, OccupationResult, SpinOccupationResult, SpinSpecification,
    WeightedSpinOccupationResult,
};
pub use one_center_d::{one_center_correction, radial_f2_f4, OneCenterDContext, OneCenterDTensor};
pub use optimizer::{
    lbfgs_optimize, lbfgs_optimize_excited_state_with_observer, lbfgs_optimize_with_observer,
    CellRelaxation, LbfgsIteration, LbfgsOptions, LbfgsResult, OptObjective,
};
pub use pairlist::{
    all_center_short_range_neighbors, center_short_range_neighbors, directed_short_range_pairs,
    for_each_directed_short_range_pair, for_each_unique_short_range_pair, unique_short_range_pairs,
    PairListOptions, ShortRangePair,
};
pub use params::{
    resolve_param_path, resolve_param_source, AngularMomentum, ElementParam, Gfn2Parameters,
    MultipoleDamping, ParamSource, ParameterTarget, ShellParam, BUNDLED_GFN2_PARAM_TEXT,
    GFN2_PARAM_ENV, LNXTB_PARAM_ENV,
};
pub use pme::{
    bspline_coefficients, nfft_reciprocal_charge_energy, pme_reciprocal_charge_energy,
    LongRangeBackend, MeshEwaldEnergy, NfftOptions, PmeOptions,
};
pub use scc_accel::{
    adiis_coefficients, ao_commutator, cdiis_coefficients, extrapolated_fock,
    extrapolated_focks, orthogonal_commutator, FockAccelEntry, FockAccelHistory, FockAccelKind,
    SccAccelerator,
};

pub use range_separation::{
    experimental_corrections, gamma_full, gamma_full_jet, gamma_lr, gamma_lr_jet, gamma_sr,
    gamma_sr_jet, radial_to_cartesian_grad, radial_to_cartesian_hessian, tau_from_hardness,
    ExchangeDensity, LrKernelJet, OneCenterDMode, OneCenterDOptions, RangeSeparationOptions,
};
pub use spin::{
    apply_spin_polarization_fock, resolve_spin_param_source,
    shell_magnetizations_from_spin_density, spin_polarization_state,
    SpinPolarizationOptions, SpinPolarizationParameters, SpinPolarizationState, SpinParamSource,
    BUNDLED_SPIN_GFN2_PARAM_TEXT, SPIN_PARAM_ENV,
};
pub use spin_projection::{
    compute_spin_projection, compute_spin_projection_from_electronic, SpinProjectionOptions,
    SpinProjectionResult,
};
pub use sto::{slater_to_gauss, PrimitiveGaussian, DEFAULT_NPRIM};
pub use system::{symbol_to_z, z_to_symbol, Atom, PeriodicSystem};
pub use third_derivatives::{
    compute_classical_third_derivatives, compute_classical_third_derivatives_with_options,
    compute_third_derivatives, dense_third_index, dense_third_len,
    reject_periodic_third_derivatives, third_index, ClassicalThirdDerivativeOptions,
    ElectronicThirdDerivativeEnergies,
    ElectronicThirdDerivativeOptions, ThirdDerivativeForm, ThirdDerivativeOptions,
    ThirdDerivativeRequest, ThirdDerivativeResult, MAX_FULL_TENSOR_NDIM,
};
pub use tda::{
    dominant_excitations, solve_kpoint_gap_tda_from_electronic,
    solve_kpoint_td_gfn2_from_electronic, solve_kpoint_td_gfn2_from_electronic_with_amplitudes,
    solve_spin_adapted_td_gfn2,
    solve_spin_conserving_open_shell_td_gfn2_from_electronic_with_amplitudes,
    solve_spin_conserving_open_shell_tda_from_electronic, solve_tda_davidson,
    solve_tda_davidson_with_amplitudes, solve_tda_dense, solve_tda_from_electronic,
    solve_tda_from_electronic_with_amplitudes, solve_tda_z_vector, td_gfn2_excited_state_gradient,
    td_gfn2_excited_state_gradient_from_ground, tda_relaxed_density_matrices, tda_sigma_vectors,
    tda_unrelaxed_ao_density, tda_unrelaxed_density_blocks, TdGfn2ExcitedStateGradientResult,
    TdGfn2GradientOptions, TdaOptions, TdaResult, TdaResultWithAmplitudes, TdaSpinAdaptation,
    TdaState,
};
