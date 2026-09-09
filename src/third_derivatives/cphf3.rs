// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** 2n+1 CPHF response context for the analytic electronic
//! THIRD derivatives (molecular, closed-shell, integer occupations).
//!
//! Derivation (recorded here because the sign bookkeeping is what kills this
//! work). Parametrize the SCF by the occupied MO columns `C` and the
//! symmetric occupied-block multipliers `Lambda` of
//!
//! ```text
//! L(C, Lambda, R) = E[P(C), R] - sum_ij Lambda_ij (c_i^T S(R) c_j - delta_ij)
//! ```
//!
//! with `P = 2 sum_i c_i c_i^T`, stationarity `F c_i = eps_i S c_i`,
//! `Lambda_ij = 2 eps_i delta_ij` (canonical), `W = 2 sum_i eps_i c_i c_i^T`.
//! Because `L` is stationary in `(C, Lambda)` at every geometry, second-order
//! parameter responses multiply vanishing gradients, and the third total
//! derivative closes over FIRST-order responses only (the 2n+1 rule):
//!
//! ```text
//! E^abc = L_RRR^abc                                            (T0)
//!       + sum_{x in {a,b,c}} [ L_RRC^{yz}(C^x) + L_RRLam^{yz}(Lam^x) ]   (T1)
//!       + sum_{x} L_RCC^{x}[C^y, C^z]                          (T2-CC)
//!       + sum_{(x; y, z) perms} L_RCLam^{x}[C^y, Lam^z]        (T2-CLam)
//!       + L_CCC[C^a, C^b, C^c]                                 (T3-CCC)
//!       + sum_{x} L_CCLam[C^y, C^z, Lam^x]                     (T3-CCLam)
//! ```
//!
//! where `C^x = C U^x` with the full first-order rotation
//! `U^x_{ai} = u^x_{ia}` (CPHF amplitudes), `U^x_{ia} = -U^x_{ai} - S^x_ia`,
//! `U^x_{ij} = -1/2 S^x_ij`, `U^x_{ab} = -1/2 S^x_ab` (all MO-basis overlap
//! derivatives), satisfying `U^x + U^{xT} + S^x_MO = 0`; and
//! `Lambda^x_ij = 2 [ F^x_MO,ij - 1/2 (eps_i + eps_j) S^x_MO,ij ]` from the
//! total (explicit + kernel-response) Fock derivative.
//!
//! This file is the CONTEXT layer: it reproduces the analytic Hessian's Gamma
//! CPHF solve verbatim (same kernel, same scalar-potential wiring, same CN
//! chain) and builds the MO-space response objects the term assembly consumes.
//! Every convention is PINNED by tests against the solver's own AO response
//! densities and against finite differences before any E^xyz term uses it:
//! the construction of `dP^x` / `dW^x` from `U^x` and `Lambda^x` must
//! reproduce `GammaCartesianCphfResult::density_responses` /
//! `energy_weighted_density_responses` to near machine precision, and the
//! full shell-charge response must match the FD of the converged charges.

use crate::cphf::{
    gamma_aes_response_multipoles_and_focks_for_coordinates,
    solve_gamma_cartesian_cphf_hessian_response, AoDerivativeOptions, CphfAesResponseOptions,
    CphfDerivativePotential, CphfOptions, CphfSpace,
};
use crate::electronic::{response_shell_scc_kernel_matrix, ElectronicResult};
use crate::error::{Gfn2Error, Result};
use crate::hessian::{
    add_d4_charge_response_kernel, add_gamma_response_fock_energy_weighted,
    add_third_order_response_kernel, cphf_aes_potential_derivatives,
    cphf_ao_scalar_potential_derivatives, cphf_cn_h0_cartesian_derivatives,
    cphf_d4_atomic_potential, HessianOptions,
};
use crate::linalg::{lowdin_solve_generalized, Matrix};
use crate::model::Gfn2PbcModel;
use crate::multipole::AtomicMultipole;
use crate::native_gradient::native_ao_scalar_potentials;
use crate::system::PeriodicSystem;

/// MO-space first-order response context for the third-derivative assembly.
pub(crate) struct Cphf3Context {
    pub ndim: usize,
    pub nao: usize,
    /// MO coefficients (AO x MO), from the same Lowdin generalized eigensolve
    /// the analytic Hessian uses on the converged Fock.
    pub mos: Matrix,
    pub eps: Vec<f64>,
    pub occupations: Vec<f64>,
    pub occupied: Vec<usize>,
    /// Full first-order MO rotations `U^x` (MO x MO), one per coordinate.
    pub u: Vec<Matrix>,
    /// MO-basis overlap derivatives `S^x_MO = C^T S^x C`.
    pub s_mo: Vec<Matrix>,
    /// The solver's one-electron derivative matrices — the COMPLETE explicit
    /// Fock derivative: raw `H0^x` + the CN chain + the scalar-shift folds
    /// against BOTH factors (`-dV_bar^x o S` from
    /// `add_all_coordinate_scalar_derivative_matrices` and `-V_bar o S^x`
    /// inside `add_center_derivative`'s `fock_deriv`). Only the kernel
    /// response fold `-(K dq^x) o S` is missing from it.
    pub h_eff_deriv: Vec<Matrix>,
    /// The solver's total AO density responses `dP^x` (orbital + occupied
    /// metric). Kept for T1 contractions and verification.
    pub dp: Vec<Matrix>,
    /// The solver's total AO energy-weighted responses `dW^x`.
    pub dw: Vec<Matrix>,
    /// Occupied-block multiplier responses `Lambda^x` (nocc x nocc, in the
    /// order of `occupied`).
    pub lambda_resp: Vec<Matrix>,
    /// Shell-space SCC response kernel `K = d^2 E / dq^2` (gamma + third-order
    /// diagonal [+ D4 when enabled]).
    pub kernel: Matrix,
    /// Converged AO scalar potential `v_mu` (the CPHF's frozen scalar shift).
    /// (Its explicit geometric derivatives `v^x_mu` are not stored: they enter
    /// the solve through `CphfDerivativePotential` and come back folded into
    /// [`Self::h_eff_deriv`], which is the only form any consumer needs.)
    pub ao_potential: Vec<f64>,
    /// Full shell-charge responses `dq^x = d^x + m^x` (orbital + metric).
    pub dq_total: Vec<Vec<f64>>,
    /// Metric-only shell-charge responses `m^x = -rho(P, S^x)`.
    pub m_metric: Vec<Vec<f64>>,
    /// AES only (`None` when `include_aes` is false): the frozen (converged)
    /// CAMM multipoles of the AES-enabled reference — a clone of
    /// `electronic.multipoles` (ket-referenced CAMM, electron contributions
    /// entering with a minus sign, quadrupoles `gfn2_traceless`-projected;
    /// built by `density_multipoles` in src/electronic/scc_common.rs:2292).
    pub frozen_multipoles: Option<Vec<AtomicMultipole>>,
    /// AES only: per-coordinate TOTAL multipole responses
    /// `M^x = d(multipoles)/dx = dP^x . m + P . dm/dx`, from
    /// `gamma_metric_aes_multipoles` (src/cphf/gamma.rs) fed with the solver's
    /// TOTAL `dP^x` (which already carries the occupied-metric `S^x` part —
    /// the metric density lives INSIDE `dp`, so the moment-derivative pass
    /// only adds the ground-density `P . dm/dx` term; re-adding a metric
    /// density there is the double count the Hessian path documents).
    /// Conventions: contributions accumulate on the KET atom (CAMM
    /// ket-referenced, matching the SCF's `density_multipoles`); `dm/dx` uses
    /// the `contracted_pair_with_derivatives` bra/ket-center derivatives (a
    /// positive `+dr` displacement of the owning atom, including the moving
    /// moment reference center); electron terms carry the CAMM minus sign, so
    /// the charge component equals the Mulliken atomic-charge derivative; the
    /// quadrupole response is `gfn2_traceless`-projected AFTER accumulation
    /// (`finalize_transition_multipoles`, src/cphf/mod.rs:659), matching the
    /// projection of the frozen multipoles (projection is linear and
    /// geometry-independent, so it commutes with d/dx).
    pub aes_multipole_responses: Option<Vec<Vec<AtomicMultipole>>>,
    /// AES only: per-coordinate induced-multipole response Fock matrices
    /// `F_AES[M^x]` (multipole response -> `ewald_aes_potentials` ->
    /// `aes_response_fock_matrix`, exactly the Focks
    /// `gamma_aes_response_focks_for_coordinates` builds in
    /// src/cphf/gamma.rs:615 and the Hessian assembly rebuilds per column in
    /// src/hessian/cphf_gamma.rs:551-593). Already folded into `lambda_resp`
    /// and `dw` here; stored so the term assembly can contract them without
    /// rebuilding the AES pair list.
    pub aes_response_focks: Option<Vec<Matrix>>,
}

/// `rho_l(A, B) = 1/2 sum_{mu in l} (A B + B A)_{mu mu}` — the Mulliken shell
/// POPULATION functional; the shell CHARGE is `q_l = q0_l - rho_l(P, S)`, so
/// every charge differential below carries a minus sign relative to this.
pub(crate) fn shell_population_trace(
    basis: &crate::basis::BasisSet,
    a: &Matrix,
    b: &Matrix,
) -> Vec<f64> {
    let n = a.rows();
    let mut out = vec![0.0_f64; basis.shells.len()];
    for (mu, ao) in basis.aos.iter().enumerate() {
        let mut acc = 0.0;
        for nu in 0..n {
            acc += 0.5 * (a[(mu, nu)] * b[(nu, mu)] + b[(mu, nu)] * a[(nu, mu)]);
        }
        out[ao.shell_index] += acc;
    }
    out
}

impl Cphf3Context {
    /// Reproduce the analytic Hessian's Gamma CPHF solve and lift its
    /// responses into MO space. With `include_d4` the SCC kernel gains the
    /// D4 charge-response block, the frozen scalar potential the D4 atomic
    /// shift, and the explicit potential derivatives the analytic
    /// `d^2 E_D4 / dq dR` term — the exact context the analytic Hessian uses
    /// with D4 on.
    ///
    /// With `include_aes` (which requires `electronic` from an AES-enabled
    /// SCF, `enable_aes_scf = true`) the context mirrors the relaxed
    /// Hessian's AES CPHF wiring (src/hessian/mod.rs:667-723) term for term:
    /// * `aes_potential`: the frozen converged AES potential map
    ///   (`electronic.aes_potential`), folded against the moment-integral
    ///   derivatives inside `add_center_derivative`
    ///   (src/cphf/rhs_gamma.rs:853-879), i.e. the `-V_AES o dm/dx` part of
    ///   the explicit Fock derivative;
    /// * `aes_potential_derivatives`: the analytic frozen-multipole potential
    ///   derivatives from the production dispatcher
    ///   `cphf_aes_potential_derivatives`
    ///   (src/hessian/aes_potential_deriv.rs:188 — the analytic replacement
    ///   of the historical five-point FD), folded against the frozen moments
    ///   in `add_all_coordinate_aes_potential_derivative_matrices`
    ///   (src/cphf/rhs_gamma.rs:221-272), i.e. the `-dV_AES/dx o m` part;
    /// * `aes_response`: the induced-multipole response operator
    ///   (`GammaAesCphfKernel`, src/cphf/mod.rs:380: transition multipoles ->
    ///   `ewald_aes_potentials` -> `aes_response_fock_matrix`) inside the
    ///   CPHF matvec, plus the metric-AES RHS
    ///   (`add_gamma_metric_aes_rhs`, src/cphf/gamma.rs).
    /// Both AES potential folds therefore land inside `h_eff_deriv` exactly
    /// as on the Hessian path; the induced-multipole response Fock
    /// `F_AES[M^x]` is added to the TOTAL Fock derivative for `lambda_resp`
    /// and folded into the stored `dw` (the solver's `dW` excludes it — the
    /// Hessian assembly adds it per column via
    /// `add_gamma_response_fock_energy_weighted`,
    /// src/hessian/cphf_gamma.rs:574-580).
    pub(crate) fn build(
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        electronic: &ElectronicResult,
        include_d4: bool,
        include_aes: bool,
    ) -> Result<Self> {
        Self::build_inner(system, model, electronic, include_d4, include_aes, None)
    }

    /// [`Self::build`] reusing the analytic Hessian's own Gamma CPHF response
    /// (captured by `compute_hessian_with_gamma_response`) instead of
    /// re-running the Lowdin eigensolve and the 3N-column CPHF solve. The
    /// response must have been solved at least as tightly as `build`'s own
    /// 1e-10 (the third-derivative pins compare `dP^x` itself against
    /// five-point SCF finite differences); a looser solve is rejected loudly
    /// rather than silently degrading the context.
    pub(crate) fn from_gamma_response(
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        electronic: &ElectronicResult,
        include_d4: bool,
        include_aes: bool,
        response: crate::hessian::GammaCphfResponse,
    ) -> Result<Self> {
        if response.cphf.tol > 1.0e-10 {
            return Err(Gfn2Error::InvalidInput(format!(
                "the third-derivative context requires a CPHF response solved to <= 1e-10 \
                 (got {:.1e}); request the Hessian with CphfOptions {{ tol: 1e-10, .. }} or \
                 use Cphf3Context::build",
                response.cphf.tol
            )));
        }
        Self::build_inner(
            system,
            model,
            electronic,
            include_d4,
            include_aes,
            Some(response),
        )
    }

    fn build_inner(
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        electronic: &ElectronicResult,
        include_d4: bool,
        include_aes: bool,
        supplied: Option<crate::hessian::GammaCphfResponse>,
    ) -> Result<Self> {
        let _profile = crate::profile::scope("third_derivatives.cphf3.context");
        let nat = system.atoms.len();
        let ndim = 3 * nat;
        let nao = electronic.basis.len();

        let ao_options = AoDerivativeOptions {
            cutoff: model.cutoffs.integral,
            screening_threshold: 0.0,
        };
        // Same response options the Hessian passes (src/hessian/mod.rs:716-722).
        let aes_response_options = include_aes.then_some(CphfAesResponseOptions {
            ewald: model.ewald,
            charged_cell: model.pbc_electrostatics.charged_cell,
            damping_cutoff: model.cutoffs.aes,
        });

        let (kernel, ao_potential, mos, eps, derivative_matrices, solutions, density_responses, dw_solver) = match supplied {
            // The Hessian already solved the identical CPHF context (same
            // kernel, frozen potentials, derivative matrices and operator);
            // adopt its state wholesale. The tolerance gate lives in
            // `from_gamma_response`.
            Some(r) => (
                r.shell_scc_kernel,
                r.ao_scalar_potential,
                r.mos,
                r.orbital_energies,
                r.derivative_matrices,
                r.solutions,
                r.density_responses,
                r.energy_weighted_density_responses,
            ),
            None => {
                // -- the Hessian's CPHF context, term for term --------------
                let hessian_options = HessianOptions {
                    include_fixed_charge: true,
                    include_d4,
                    include_aes_frozen: include_aes,
                    include_cphf_response: true,
                    include_direct_pulay: false,
                    electronic_options: None,
                    ..HessianOptions::default()
                };
                let mut kernel =
                    response_shell_scc_kernel_matrix(system, model, &electronic.basis)?;
                add_third_order_response_kernel(&mut kernel, model, electronic)?;
                add_d4_charge_response_kernel(&mut kernel, system, model, electronic, include_d4)?;
                let d4_shift = cphf_d4_atomic_potential(system, model, electronic, include_d4)?;
                let ao_potential = native_ao_scalar_potentials(
                    system,
                    model,
                    &electronic.basis,
                    &electronic.shell_charges,
                    Some(&electronic.shell_scc_potential),
                    &d4_shift,
                    model.cutoffs.scc_short_range,
                )?;
                let ao_potential_deriv =
                    cphf_ao_scalar_potential_derivatives(system, model, electronic, include_d4)?;
                let cn_h0_gradients =
                    cphf_cn_h0_cartesian_derivatives(system, model, &hessian_options)?;
                // Analytic frozen-multipole AES potential derivatives (the
                // 1e-5 step mirrors the Hessian's `GFN2_DIAG_CPHF_AES_DV_STEP`
                // default; the analytic dispatcher only reads it on FD
                // fallback paths).
                let aes_potential_deriv = if include_aes {
                    Some(cphf_aes_potential_derivatives(
                        system,
                        model,
                        &electronic.multipoles,
                        1.0e-5,
                    )?)
                } else {
                    None
                };
                let derivative_potential = CphfDerivativePotential {
                    ao_scalar_potential: Some(&ao_potential),
                    ao_scalar_potential_derivatives: Some(&ao_potential_deriv),
                    cn_h0_derivatives: Some(&cn_h0_gradients),
                    aes_potential: include_aes.then_some(&electronic.aes_potential),
                    aes_potential_derivatives: aes_potential_deriv.as_deref(),
                    aes_response: aes_response_options,
                };
                let eig = lowdin_solve_generalized(
                    &electronic.fock,
                    &electronic.integrals.overlap,
                    1.0e-10,
                )?;
                // Deeper CG convergence than the Hessian's 1e-8 default: the
                // third-derivative pins compare dP^x itself (not just its
                // energy contractions) against five-point SCF finite
                // differences at the 1e-8 level, and with the AES operator in
                // the matvec the default tolerance leaves ~2e-8 amplitude
                // residue in dP. Same tightening direction as the Hessian's
                // own AES regression fixture (src/hessian/tests.rs:2141-2144,
                // tol 1e-9 / max_iter 300).
                let cphf_options = CphfOptions {
                    tol: 1.0e-10,
                    max_iter: 300,
                };
                let response = solve_gamma_cartesian_cphf_hessian_response(
                    system,
                    &model.params,
                    &electronic.basis,
                    &kernel,
                    &eig.vectors,
                    &eig.values,
                    &electronic.occupations,
                    &electronic.integrals.overlap,
                    &electronic.coordination_numbers,
                    ao_options,
                    cphf_options,
                    derivative_potential,
                )?;
                if !response.converged {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "third-derivative CPHF did not converge; max residual {:.3e}",
                        response.max_residual_norm
                    )));
                }
                (
                    kernel,
                    ao_potential,
                    eig.vectors,
                    eig.values,
                    response.derivative_matrices,
                    response.solutions,
                    response.density_responses,
                    response.energy_weighted_density_responses,
                )
            }
        };

        // -- MO-space lift ---------------------------------------------------
        let occupations = electronic.occupations.clone();
        let space = CphfSpace::from_occupations(&occupations)?;
        let nmo = mos.cols();
        let occupied = space.occupied.clone();

        let mut s_mo = Vec::with_capacity(ndim);
        let mut s_deriv = Vec::with_capacity(ndim);
        let mut h_eff_deriv = Vec::with_capacity(ndim);
        for m in &derivative_matrices {
            s_mo.push(mo_transform(&mos, &m.overlap_deriv));
            s_deriv.push(m.overlap_deriv.clone());
            h_eff_deriv.push(m.h0_deriv.clone());
        }

        // Full rotations U^x from the amplitudes + the differentiated
        // orthonormality (U + U^T + S^x_MO = 0 with the standard symmetric
        // split of the redundant blocks).
        let mut u = Vec::with_capacity(ndim);
        for x in 0..ndim {
            let amp = &solutions[x].amplitudes;
            if amp.len() != space.pairs.len() {
                return Err(Gfn2Error::InvalidInput(
                    "third-derivative CPHF amplitude dimension mismatch".to_string(),
                ));
            }
            let sm = &s_mo[x];
            let mut ux = Matrix::zeros(nmo, nmo);
            for p in 0..nmo {
                for q in 0..nmo {
                    ux[(p, q)] = -0.5 * sm[(p, q)];
                }
            }
            for (pair_idx, &(i, a)) in space.pairs.iter().enumerate() {
                ux[(a, i)] = amp[pair_idx];
                ux[(i, a)] = -amp[pair_idx] - sm[(i, a)];
            }
            u.push(ux);
        }

        // -- AES response objects (include_aes only) -------------------------
        // Total multipole responses M^x = dP^x . m + P . dm/dx and the
        // induced-multipole response Focks F_AES[M^x], built exactly as
        // `gamma_aes_response_focks_for_coordinates` (src/cphf/gamma.rs:615)
        // does for the TD direct gradient and as the Hessian assembly rebuilds
        // per column (src/hessian/cphf_gamma.rs:551-593). CRITICAL: the
        // solver's `density_responses` ALREADY include the occupied-metric
        // part, so the metric-multipole helper only contributes the
        // ground-density `P . dm/dx` term — feeding a metric density in again
        // is the double count the Hessian path documents.
        let aes_pack = if let Some(aes_options) = aes_response_options {
            Some(gamma_aes_response_multipoles_and_focks_for_coordinates(
                system,
                &model.params,
                &electronic.basis,
                &mos,
                &occupations,
                ao_options,
                aes_options,
                &density_responses,
                &derivative_matrices,
            )?)
        } else {
            None
        };

        // Charge responses: metric m^x = -rho(P, S^x), orbital d^x =
        // -rho(dP_orb^x, S)... the solver's dP is the TOTAL response, so the
        // full charge response is dq^x = -rho(dP^x, S) - rho(P, S^x).
        let overlap = &electronic.integrals.overlap;
        let density = &electronic.density;
        let mut dq_total = Vec::with_capacity(ndim);
        let mut m_metric = Vec::with_capacity(ndim);
        for x in 0..ndim {
            let m = shell_population_trace(&electronic.basis, density, &s_deriv[x]);
            let d = shell_population_trace(&electronic.basis, &density_responses[x], overlap);
            let mut dq = vec![0.0_f64; m.len()];
            for l in 0..m.len() {
                dq[l] = -(d[l] + m[l]);
            }
            m_metric.push(m.iter().map(|v| -v).collect());
            dq_total.push(dq);
        }

        // Multiplier responses Lambda^x_ij = 2 [F^x_MO,ij - 1/2(eps_i+eps_j)
        // S^x_MO,ij], with the TOTAL Fock derivative
        //   F^x_AO = h_eff^x - (K dq^x)_fold o S [+ F_AES[M^x] with AES].
        // h_eff^x is already the complete explicit derivative (CN chain and
        // BOTH scalar-shift folds -dVbar^x o S and -Vbar o S^x — see the
        // field doc; adding -Vbar o S^x here again was a 1e-2 double count
        // caught by the dW-vs-SCF-FD pin). With AES, h_eff^x additionally
        // carries both explicit AES folds (-V_AES o dm/dx and -dV_AES/dx o m,
        // see `build`'s doc), and the induced-multipole response Fock
        // F_AES[M^x] joins the kernel fold as the AES part of the
        // kernel-response Fock — the same two-piece split
        // (explicit-in-h_eff^x + response Fock) the Hessian uses.
        let nsh = kernel.rows();
        let mut lambda_resp = Vec::with_capacity(ndim);
        for x in 0..ndim {
            // kernel response potential per shell: (K dq^x)_l
            let mut dv_shell = vec![0.0_f64; nsh];
            for l in 0..nsh {
                let mut acc = 0.0;
                for lp in 0..nsh {
                    acc += kernel[(l, lp)] * dq_total[x][lp];
                }
                dv_shell[l] = acc;
            }
            let mut f_x = h_eff_deriv[x].clone();
            for (mu, ao_mu) in electronic.basis.aos.iter().enumerate() {
                for (nu, ao_nu) in electronic.basis.aos.iter().enumerate() {
                    let dv = 0.5 * (dv_shell[ao_mu.shell_index] + dv_shell[ao_nu.shell_index]);
                    f_x[(mu, nu)] -= dv * overlap[(mu, nu)];
                }
            }
            if let Some(pack) = aes_pack.as_ref() {
                let fock = &pack[x].1;
                for mu in 0..nao {
                    for nu in 0..nao {
                        f_x[(mu, nu)] += fock[(mu, nu)];
                    }
                }
            }
            let f_x_mo = mo_transform(&mos, &f_x);
            let nocc = occupied.len();
            let mut lam = Matrix::zeros(nocc, nocc);
            for (ii, &i) in occupied.iter().enumerate() {
                for (jj, &j) in occupied.iter().enumerate() {
                    lam[(ii, jj)] =
                        2.0 * (f_x_mo[(i, j)] - 0.5 * (eps[i] + eps[j]) * s_mo[x][(i, j)]);
                }
            }
            lambda_resp.push(lam);
        }

        // The solver's dW deliberately excludes the AES-induced response Fock
        // (the Hessian assembly adds it per column in
        // `gamma_cphf_response_hessian`, src/hessian/cphf_gamma.rs:574-580);
        // fold it in here so the stored `dw` is the physical total, exactly
        // like the SCC kernel-response fold the solver already applied.
        let mut dw = dw_solver;
        if let Some(pack) = aes_pack.as_ref() {
            for (w, (_, fock)) in dw.iter_mut().zip(pack.iter()) {
                add_gamma_response_fock_energy_weighted(w, &mos, &occupations, fock)?;
            }
        }
        let (aes_multipole_responses, aes_response_focks) = match aes_pack {
            Some(pack) => {
                let mut multipoles = Vec::with_capacity(pack.len());
                let mut focks = Vec::with_capacity(pack.len());
                for (m, fock) in pack {
                    multipoles.push(m);
                    focks.push(fock);
                }
                (Some(multipoles), Some(focks))
            }
            None => (None, None),
        };

        Ok(Self {
            ndim,
            nao,
            mos,
            eps,
            occupations,
            occupied,
            u,
            s_mo,
            h_eff_deriv,
            dp: density_responses,
            dw,
            lambda_resp,
            kernel,
            ao_potential,
            dq_total,
            m_metric,
            frozen_multipoles: include_aes.then(|| electronic.multipoles.clone()),
            aes_multipole_responses,
            aes_response_focks,
        })
    }

    /// `C^x = C U^x` — first-order MO coefficient responses (all columns).
    /// (Used by the convention-pinning tests; the production assembly reads
    /// `dp`/`dw` directly.)
    #[allow(dead_code)]
    pub(crate) fn mo_response(&self, x: usize) -> Matrix {
        mat_mul(&self.mos, &self.u[x])
    }

    /// Rebuild the total density response from `U^x`:
    /// `dP^x = 2 sum_i (c^x_i c_i^T + c_i c^x_i^T)` over occupied columns
    /// (n_i = 2 is asserted by the integer-occupation gate upstream).
    #[allow(dead_code)]
    pub(crate) fn density_response_from_u(&self, x: usize) -> Matrix {
        let cx = self.mo_response(x);
        let n = self.nao;
        let mut out = Matrix::zeros(n, n);
        for &i in &self.occupied {
            let n_i = self.occupations[i];
            for mu in 0..n {
                for nu in 0..n {
                    out[(mu, nu)] += n_i
                        * (cx[(mu, i)] * self.mos[(nu, i)] + self.mos[(mu, i)] * cx[(nu, i)]);
                }
            }
        }
        out
    }

    /// Rebuild the total energy-weighted response from `U^x` and `Lambda^x`:
    /// `dW^x = sum_ij Lam^x_ij c_i c_j^T + sum_ij Lam_ij (c^x_i c_j^T
    /// + c_i c^x_j^T)` with `Lam_ij = n_i eps_i delta_ij`.
    #[allow(dead_code)]
    pub(crate) fn energy_weighted_response_from_u(&self, x: usize) -> Matrix {
        let cx = self.mo_response(x);
        let n = self.nao;
        let mut out = Matrix::zeros(n, n);
        for (ii, &i) in self.occupied.iter().enumerate() {
            let n_i = self.occupations[i];
            // orbital fold with the reference multipliers (canonical diag)
            for mu in 0..n {
                for nu in 0..n {
                    out[(mu, nu)] += n_i
                        * self.eps[i]
                        * (cx[(mu, i)] * self.mos[(nu, i)] + self.mos[(mu, i)] * cx[(nu, i)]);
                }
            }
            // multiplier response fold: the occupation scale is carried by
            // Lambda itself (Lambda_ij = 2 F_ij for n = 2), so the rebuild
            // multiplies by n_i/2 * ... — spelled out: W = sum_ij Lam_ij c c^T
            // with Lam = n eps at reference; the response block uses the
            // stored lambda_resp which was built as 2 dF (n = 2).
            for (jj, &j) in self.occupied.iter().enumerate() {
                let lam = self.lambda_resp[x][(ii, jj)];
                if lam != 0.0 {
                    for mu in 0..n {
                        for nu in 0..n {
                            out[(mu, nu)] += lam * self.mos[(mu, i)] * self.mos[(nu, j)];
                        }
                    }
                }
            }
        }
        out
    }
}

/// `C^T M C` for a symmetric AO matrix.
pub(crate) fn mo_transform(mos: &Matrix, m: &Matrix) -> Matrix {
    let tmp = mat_mul(m, mos);
    let mut out = Matrix::zeros(mos.cols(), mos.cols());
    for p in 0..mos.cols() {
        for q in 0..mos.cols() {
            let mut acc = 0.0;
            for mu in 0..mos.rows() {
                acc += mos[(mu, p)] * tmp[(mu, q)];
            }
            out[(p, q)] = acc;
        }
    }
    out
}

pub(crate) fn mat_mul(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = Matrix::zeros(a.rows(), b.cols());
    for i in 0..a.rows() {
        for k in 0..a.cols() {
            let av = a[(i, k)];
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
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
    use crate::math::Vec3;
    use crate::params::Gfn2Parameters;
    use crate::system::Atom;
    use std::path::PathBuf;

    fn param_path() -> PathBuf {
        if let Ok(path) = std::env::var("GFN2_XTB_PARAM") {
            return PathBuf::from(path);
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/param_gfn2-xtb.txt")
    }

    fn test_model() -> Gfn2PbcModel {
        Gfn2PbcModel::new(Gfn2Parameters::from_file(param_path()).unwrap())
    }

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

    fn scc_only_options() -> ElectronicOptions {
        let mut options = ElectronicOptions::default();
        options.enable_d4 = false;
        options.enable_d4_atm = false;
        options.enable_aes_scf = false;
        options.charge_tolerance = 1.0e-12;
        options
    }

    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        let mut worst = 0.0_f64;
        for i in 0..a.rows() {
            for j in 0..a.cols() {
                worst = worst.max((a[(i, j)] - b[(i, j)]).abs());
            }
        }
        worst
    }

    /// CONVENTION PIN 1: the density response rebuilt from the full rotation
    /// `U^x` (amplitudes + differentiated orthonormality) must reproduce the
    /// solver's own total `dP^x` — this fixes the amplitude indexing, the
    /// occ-occ/virt-virt `-1/2 S^x_MO` split and the `U + U^T + S^x = 0`
    /// convention all at once.
    #[test]
    fn rotation_rebuild_matches_solver_density_responses() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, scc_only_options()).unwrap();
        let ctx = Cphf3Context::build(&system, &model, &electronic, false, false).unwrap();
        let mut worst = 0.0_f64;
        for x in 0..ctx.ndim {
            let rebuilt = ctx.density_response_from_u(x);
            worst = worst.max(max_abs_diff(&rebuilt, &ctx.dp[x]));
        }
        println!("dP rebuild worst deviation {worst:.3e}");
        assert!(
            worst < 1.0e-10,
            "U-rebuilt density response deviates from the solver's: {worst:.3e}"
        );
    }

    /// CONVENTION PIN 2: `dW^x` rebuilt from `U^x` and the multiplier
    /// response `Lambda^x = 2[F^x_MO - 1/2(eps_i+eps_j) S^x_MO]` must match
    /// the central FD of the CONVERGED energy-weighted density `W(R)` — a
    /// gauge/phase-free physical oracle (`W = sum_i n_i eps_i c_i c_i^T` is
    /// invariant per orbital and over degenerate subspaces). This pins the
    /// TOTAL Fock-derivative assembly (`h_eff^x - (K dq^x) o S`, with
    /// `h_eff^x` already carrying both scalar-shift folds and the CN chain):
    /// scalar-potential sign, kernel fold and CN chain placement at once.
    /// The FD is preferred over the solver's
    /// `energy_weighted_density_responses` as the oracle because it is
    /// solver-independent; historically this pin caught a `Vbar o S^x`
    /// double count in the F^x assembly (1e-2 on water).
    #[test]
    fn multiplier_rebuild_matches_energy_weighted_density_fd() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, scc_only_options()).unwrap();
        let ctx = Cphf3Context::build(&system, &model, &electronic, false, false).unwrap();
        let step = 1.0e-5;
        let mut worst = 0.0_f64;
        for atom in 0..system.atoms.len() {
            for axis in 0..3 {
                let x = 3 * atom + axis;
                let displaced = |sign: f64| -> Matrix {
                    let mut atoms = system.atoms.clone();
                    let mut p = atoms[atom].position.to_array();
                    p[axis] += sign * step;
                    atoms[atom].position = Vec3::new(p[0], p[1], p[2]);
                    let displaced_system = PeriodicSystem::new(atoms, None);
                    run_electronic_core(&displaced_system, &model, scc_only_options())
                        .unwrap()
                        .energy_weighted_density
                };
                let plus = displaced(1.0);
                let minus = displaced(-1.0);
                let rebuilt = ctx.energy_weighted_response_from_u(x);
                for mu in 0..ctx.nao {
                    for nu in 0..ctx.nao {
                        let fd = (plus[(mu, nu)] - minus[(mu, nu)]) / (2.0 * step);
                        worst = worst.max((fd - rebuilt[(mu, nu)]).abs());
                    }
                }
            }
        }
        println!("dW (Lambda rebuild) vs SCF-FD worst deviation {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "Lambda-rebuilt energy-weighted response deviates from the SCF FD: {worst:.3e}"
        );
    }

    /// The same physical-FD oracle for the density response: the solver's
    /// total `dP^x` must be the derivative of the converged density matrix.
    /// (PIN 1 ties my `U^x` rebuild to the solver; this ties the solver to
    /// the physical object, closing the chain.)
    #[test]
    fn density_response_matches_scf_fd() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, scc_only_options()).unwrap();
        let ctx = Cphf3Context::build(&system, &model, &electronic, false, false).unwrap();
        let step = 1.0e-5;
        let mut worst = 0.0_f64;
        for atom in 0..system.atoms.len() {
            for axis in 0..3 {
                let x = 3 * atom + axis;
                let displaced = |sign: f64| -> Matrix {
                    let mut atoms = system.atoms.clone();
                    let mut p = atoms[atom].position.to_array();
                    p[axis] += sign * step;
                    atoms[atom].position = Vec3::new(p[0], p[1], p[2]);
                    let displaced_system = PeriodicSystem::new(atoms, None);
                    run_electronic_core(&displaced_system, &model, scc_only_options())
                        .unwrap()
                        .density
                };
                let plus = displaced(1.0);
                let minus = displaced(-1.0);
                for mu in 0..ctx.nao {
                    for nu in 0..ctx.nao {
                        let fd = (plus[(mu, nu)] - minus[(mu, nu)]) / (2.0 * step);
                        worst = worst.max((fd - ctx.dp[x][(mu, nu)]).abs());
                    }
                }
            }
        }
        println!("dP vs SCF-FD worst deviation {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "solver density response deviates from the SCF FD: {worst:.3e}"
        );
    }

    /// CONVENTION PIN 3: the full shell-charge response `dq^x` must match the
    /// central FD of the CONVERGED shell charges — an orbital-phase-free,
    /// solver-independent oracle for the charge chain (orbital + metric).
    #[test]
    fn charge_response_matches_scf_fd() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, scc_only_options()).unwrap();
        let ctx = Cphf3Context::build(&system, &model, &electronic, false, false).unwrap();
        let step = 1.0e-5;
        let mut worst = 0.0_f64;
        for atom in 0..system.atoms.len() {
            for axis in 0..3 {
                let x = 3 * atom + axis;
                let displaced = |sign: f64| -> Vec<f64> {
                    let mut atoms = system.atoms.clone();
                    let mut p = atoms[atom].position.to_array();
                    p[axis] += sign * step;
                    atoms[atom].position = Vec3::new(p[0], p[1], p[2]);
                    let displaced_system = PeriodicSystem::new(atoms, None);
                    run_electronic_core(&displaced_system, &model, scc_only_options())
                        .unwrap()
                        .shell_charges
                };
                let plus = displaced(1.0);
                let minus = displaced(-1.0);
                for l in 0..plus.len() {
                    let fd = (plus[l] - minus[l]) / (2.0 * step);
                    worst = worst.max((fd - ctx.dq_total[x][l]).abs());
                }
            }
        }
        println!("dq vs SCF-FD worst deviation {worst:.3e}");
        assert!(
            worst < 1.0e-6,
            "analytic shell-charge response deviates from the SCF FD: {worst:.3e}"
        );
    }

    // ---- AES-enabled reference pins ---------------------------------------
    // Same water geometry, ElectronicOptions with enable_aes_scf = true and
    // D4 off; the SCF polish settings mirror the analytic Hessian's AES
    // regression fixtures (src/hessian/tests.rs:2096-2102). The oracles are
    // FIVE-point central differences of `run_electronic_core` observables —
    // the tightened 1e-8 pins need the h^4 truncation (a two-point stencil at
    // h = 1e-5 leaves ~1e-9..1e-10 truncation error of its own).

    fn aes_scc_options() -> ElectronicOptions {
        let mut options = ElectronicOptions::default();
        options.enable_d4 = false;
        options.enable_d4_atm = false;
        options.enable_aes_scf = true;
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        options.max_scf = 500;
        options
    }

    fn displaced_aes_electronic(
        system: &PeriodicSystem,
        model: &Gfn2PbcModel,
        atom: usize,
        axis: usize,
        delta: f64,
    ) -> ElectronicResult {
        let mut atoms = system.atoms.clone();
        let mut p = atoms[atom].position.to_array();
        p[axis] += delta;
        atoms[atom].position = Vec3::new(p[0], p[1], p[2]);
        let displaced_system = PeriodicSystem::new(atoms, None);
        run_electronic_core(&displaced_system, model, aes_scc_options()).unwrap()
    }

    /// Five-point central stencil `f'(0) = [f(-2h) - 8 f(-h) + 8 f(h)
    /// - f(2h)] / (12 h)` (O(h^4) truncation). Arguments are the four
    /// displaced samples in the order `f(+2h), f(+h), f(-h), f(-2h)`.
    fn five_point(p2: f64, p1: f64, m1: f64, m2: f64, step: f64) -> f64 {
        (m2 - 8.0 * m1 + 8.0 * p1 - p2) / (12.0 * step)
    }

    fn multipole_components(m: &AtomicMultipole) -> [f64; 10] {
        [
            m.charge,
            m.dipole.x,
            m.dipole.y,
            m.dipole.z,
            m.quadrupole.xx,
            m.quadrupole.xy,
            m.quadrupole.yy,
            m.quadrupole.xz,
            m.quadrupole.yz,
            m.quadrupole.zz,
        ]
    }

    /// AES PIN 1 (= CONVENTION PIN 1 on an AES-enabled reference): the
    /// `U^x`-rebuilt density response must reproduce the solver's total
    /// `dP^x` to near machine precision. The rebuild only exercises the
    /// rotation bookkeeping, so AES must not degrade it at all.
    #[test]
    fn aes_rotation_rebuild_matches_solver_density_responses() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, aes_scc_options()).unwrap();
        let ctx = Cphf3Context::build(&system, &model, &electronic, false, true).unwrap();
        let mut worst = 0.0_f64;
        for x in 0..ctx.ndim {
            let rebuilt = ctx.density_response_from_u(x);
            worst = worst.max(max_abs_diff(&rebuilt, &ctx.dp[x]));
        }
        println!("AES dP rebuild worst deviation {worst:.3e} (tolerance 1e-13)");
        assert!(
            worst < 1.0e-13,
            "AES U-rebuilt density response deviates from the solver's: {worst:.3e}"
        );
    }

    /// AES PIN 2 (= CONVENTION PIN 3 on an AES-enabled reference): the full
    /// shell-charge response `dq^x` vs the five-point FD of the converged
    /// shell charges. Validates that the AES pieces of the solve (explicit
    /// potential folds in the RHS, induced-multipole operator, metric-AES
    /// RHS) produce the charge chain of the AES-enabled SCF.
    #[test]
    fn aes_charge_response_matches_scf_fd() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, aes_scc_options()).unwrap();
        let ctx = Cphf3Context::build(&system, &model, &electronic, false, true).unwrap();
        let step = 1.0e-5;
        let mut worst = 0.0_f64;
        for atom in 0..system.atoms.len() {
            for axis in 0..3 {
                let x = 3 * atom + axis;
                let charges = |delta: f64| -> Vec<f64> {
                    displaced_aes_electronic(&system, &model, atom, axis, delta).shell_charges
                };
                let p2 = charges(2.0 * step);
                let p1 = charges(step);
                let m1 = charges(-step);
                let m2 = charges(-2.0 * step);
                for l in 0..p1.len() {
                    let fd = five_point(p2[l], p1[l], m1[l], m2[l], step);
                    worst = worst.max((fd - ctx.dq_total[x][l]).abs());
                }
            }
        }
        println!("AES dq vs SCF-FD worst deviation {worst:.3e} (tolerance 1e-8)");
        assert!(
            worst < 1.0e-8,
            "AES analytic shell-charge response deviates from the SCF FD: {worst:.3e}"
        );
    }

    /// AES PIN 3 (= the dP-vs-SCF-FD pin on an AES-enabled reference): the
    /// solver's total `dP^x` vs the five-point FD of the converged density
    /// matrix.
    #[test]
    fn aes_density_response_matches_scf_fd() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, aes_scc_options()).unwrap();
        let ctx = Cphf3Context::build(&system, &model, &electronic, false, true).unwrap();
        let step = 1.0e-5;
        let mut worst = 0.0_f64;
        for atom in 0..system.atoms.len() {
            for axis in 0..3 {
                let x = 3 * atom + axis;
                let density = |delta: f64| -> Matrix {
                    displaced_aes_electronic(&system, &model, atom, axis, delta).density
                };
                let p2 = density(2.0 * step);
                let p1 = density(step);
                let m1 = density(-step);
                let m2 = density(-2.0 * step);
                for mu in 0..ctx.nao {
                    for nu in 0..ctx.nao {
                        let fd = five_point(
                            p2[(mu, nu)],
                            p1[(mu, nu)],
                            m1[(mu, nu)],
                            m2[(mu, nu)],
                            step,
                        );
                        worst = worst.max((fd - ctx.dp[x][(mu, nu)]).abs());
                    }
                }
            }
        }
        println!("AES dP vs SCF-FD worst deviation {worst:.3e} (tolerance 1e-8)");
        assert!(
            worst < 1.0e-8,
            "AES solver density response deviates from the SCF FD: {worst:.3e}"
        );
    }

    /// AES PIN 4 (= CONVENTION PIN 2 on an AES-enabled reference): `dW^x`
    /// rebuilt from `U^x` and `Lambda^x` vs the five-point FD of the
    /// converged energy-weighted density. This is the pin that would catch
    /// any AES Fock mis-assembly: `Lambda^x` uses the TOTAL Fock derivative
    /// `h_eff^x - (K dq^x) o S + F_AES[M^x]`, so a missing/doubled AES
    /// response Fock (the metric double-count trap) or a missing explicit
    /// AES potential fold shows up here at the 1e-3..1e-5 level.
    #[test]
    fn aes_multiplier_rebuild_matches_energy_weighted_density_fd() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, aes_scc_options()).unwrap();
        let ctx = Cphf3Context::build(&system, &model, &electronic, false, true).unwrap();
        let step = 1.0e-5;
        let mut worst = 0.0_f64;
        for atom in 0..system.atoms.len() {
            for axis in 0..3 {
                let x = 3 * atom + axis;
                let weighted = |delta: f64| -> Matrix {
                    displaced_aes_electronic(&system, &model, atom, axis, delta)
                        .energy_weighted_density
                };
                let p2 = weighted(2.0 * step);
                let p1 = weighted(step);
                let m1 = weighted(-step);
                let m2 = weighted(-2.0 * step);
                let rebuilt = ctx.energy_weighted_response_from_u(x);
                for mu in 0..ctx.nao {
                    for nu in 0..ctx.nao {
                        let fd = five_point(
                            p2[(mu, nu)],
                            p1[(mu, nu)],
                            m1[(mu, nu)],
                            m2[(mu, nu)],
                            step,
                        );
                        worst = worst.max((fd - rebuilt[(mu, nu)]).abs());
                    }
                }
            }
        }
        println!("AES dW (Lambda rebuild) vs SCF-FD worst deviation {worst:.3e} (tolerance 1e-8)");
        assert!(
            worst < 1.0e-8,
            "AES Lambda-rebuilt energy-weighted response deviates from the SCF FD: {worst:.3e}"
        );
    }

    /// NEW AES PIN: the analytic per-coordinate TOTAL multipole response
    /// `M^x = dP^x . m + P . dm/dx` stored on the context must be the
    /// derivative of the CONVERGED CAMM multipoles (`electronic.multipoles`:
    /// charge, dipole and traceless-quadrupole components), via the
    /// five-point FD. Coordinates cover one oxygen coordinate (x = 0, O-x)
    /// and two hydrogen coordinates (x = 4, H1-y; x = 8, H2-z). This pins
    /// the CAMM ket-center assignment, the electron-term minus sign, the
    /// `+dr` moment-derivative direction (including the moving reference
    /// center) and the traceless projection at once — and, because `dP^x`
    /// already carries the occupied-metric part, it would catch the
    /// metric-density double count at the ~1e-4 level.
    #[test]
    fn aes_multipole_response_matches_scf_fd() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, aes_scc_options()).unwrap();
        let ctx = Cphf3Context::build(&system, &model, &electronic, false, true).unwrap();
        let responses = ctx
            .aes_multipole_responses
            .as_ref()
            .expect("AES context must store the total multipole responses");
        let frozen = ctx
            .frozen_multipoles
            .as_ref()
            .expect("AES context must store the frozen multipoles");
        assert_eq!(frozen.len(), system.atoms.len());
        let step = 1.0e-5;
        let mut worst = 0.0_f64;
        for &x in &[0usize, 4, 8] {
            let (atom, axis) = (x / 3, x % 3);
            let multipoles = |delta: f64| -> Vec<AtomicMultipole> {
                displaced_aes_electronic(&system, &model, atom, axis, delta).multipoles
            };
            let p2 = multipoles(2.0 * step);
            let p1 = multipoles(step);
            let m1 = multipoles(-step);
            let m2 = multipoles(-2.0 * step);
            for a in 0..system.atoms.len() {
                let p2c = multipole_components(&p2[a]);
                let p1c = multipole_components(&p1[a]);
                let m1c = multipole_components(&m1[a]);
                let m2c = multipole_components(&m2[a]);
                let analytic = multipole_components(&responses[x][a]);
                for c in 0..10 {
                    let fd = five_point(p2c[c], p1c[c], m1c[c], m2c[c], step);
                    worst = worst.max((fd - analytic[c]).abs());
                }
            }
        }
        println!("AES dm/dx vs SCF-FD worst deviation {worst:.3e} (tolerance 1e-7)");
        assert!(
            worst < 1.0e-7,
            "analytic total multipole response deviates from the SCF FD: {worst:.3e}"
        );
    }
}
