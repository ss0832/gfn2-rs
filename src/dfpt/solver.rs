// SPDX-License-Identifier: GPL-3.0-or-later
//! Orchestration of the wavevector-resolved force constants: validation,
//! the skeleton, the response, and the contraction.
//!
//! # The contraction
//!
//! With `F_a` the bare first-order Fock at FIXED shell potential and `S_a` the
//! first-order overlap of the row perturbation `a`, and `dP_b`, `dW_b`,
//! `dq_b`, `dv_b` the self-consistent response to the column perturbation `b`:
//!
//! ```text
//! C(q)_{ab} = Skel_{ab}
//!           + sum_k w_k ( Tr[F_a(k+q,k)^H dP_b(k+q,k)] - Tr[S_a^H dW_b] )
//!           + sum_s dv_{b,s} conj(m_{a,s})
//!           + sum_s dq_{b,s} conj(dv^geo_{a,s})
//! ```
//!
//! `m_a` is the metric (fixed-density) charge response of the row
//! perturbation and `dv^geo_a` the geometric derivative of the shell
//! potential at fixed charges. The two charge terms are the phased forms of
//! what the `q = 0` assembly (`hessian::cphf_bloch`) adds as
//! `ao_scalar_derivative_ground_density_gradient` and
//! `shell_ies_cross_gradient`; the conjugates come from the row perturbation
//! being the `-q` partner, whose real-space derivatives are the complex
//! conjugates of the `+q` ones.
//!
//! The bare `F_a` on the left, not the screened one: that is the
//! non-variational form the 2n+1 theorem leaves once the kernel's double
//! counting cancels; contracting the self-consistent potential instead
//! double-counts the kernel by a structure-preserving amount.

use crate::error::{Gfn2Error, Result};
use crate::hessian::HessianOptions;
use crate::integrals::IntegralOptions;
use crate::ko_ewald::{periodic_dimensionality, PeriodicDimensionality};
use crate::kpoints::KPoint;
use crate::linalg::Matrix;
use crate::model::Gfn2PbcModel;
use crate::native_gradient::native_ao_scalar_potentials;
use crate::system::PeriodicSystem;

use super::bands::{build_response_bands, mesh_shell_charges, ResponseBands};
use super::cn::CnGeometry;
use super::complex::{C64, CMat};
use super::kernel::{build_ies_kernel_at_q, IesKernelAtQ};
use super::perturbation::{build_perturbations, Perturbations};
use super::response::{solve_perturbation, susceptibility};
use super::skeleton::{fixed_density_at_q, repulsion_at_q, shell_ies_at_q};
use super::{DfptOptions, DfptResult, DfptRoute, LongRange};

/// Coordination numbers rebuilt here must agree with the SCF's to this.
const CN_CONSISTENCY_TOL: f64 = 1.0e-8;
/// Shell charges of the rebuilt mesh density must agree with the SCF's to
/// this (the SCF converges them to `charge_tolerance`, which callers set
/// far tighter than this for a Hessian).
const CHARGE_CONSISTENCY_TOL: f64 = 1.0e-6;

/// Everything the `q`-point solve is built on. Public within the crate so
/// the acceptance tests can pin each part against its own oracle.
pub(crate) struct DfptContext<'a> {
    pub system: &'a PeriodicSystem,
    pub model: &'a Gfn2PbcModel,
    pub electronic: &'a crate::electronic::ElectronicResult,
    pub q: KPoint,
    pub bands: ResponseBands,
    pub kernel: IesKernelAtQ,
    /// `K(q)`: the phased IES kernel plus the on-site third-order diagonal.
    pub response_kernel: CMat,
    pub cn: CnGeometry,
    pub ao_scalar_potential: Vec<f64>,
    pub integral: IntegralOptions,
}

fn refuse(msg: &str) -> Gfn2Error {
    Gfn2Error::InvalidInput(format!("DFPT at non-zero q: {msg}"))
}

/// Validate the request and build everything that is fixed for the whole
/// calculation.
pub(crate) fn build_context<'a>(
    system: &'a PeriodicSystem,
    model: &'a Gfn2PbcModel,
    electronic: &'a crate::electronic::ElectronicResult,
    hessian_options: &'a HessianOptions,
    dfpt: &DfptOptions,
    q: KPoint,
) -> Result<DfptContext<'a>> {
    if periodic_dimensionality(system.lattice.as_ref()) != PeriodicDimensionality::ThreeD {
        return Err(refuse(
            "only fully periodic (3D) cells are implemented; the phased 1D/2D Ewald sums do not \
             exist yet",
        ));
    }
    let eo = hessian_options.electronic_options.as_ref().ok_or_else(|| {
        refuse("HessianOptions.electronic_options (the SCF settings and k-mesh) are required")
    })?;
    if !hessian_options.include_fixed_charge
        || !hessian_options.include_cphf_response
        || !hessian_options.include_direct_pulay
    {
        return Err(refuse(
            "the q-point force constants are only defined for the COMPLETE second derivative; \
             set include_fixed_charge, include_cphf_response and include_direct_pulay",
        ));
    }
    if hessian_options.include_d4 || eo.enable_d4 {
        return Err(refuse(
            "the D4 dispersion has no phased force-constant or charge-response kernel yet \
             (HessianOptions.include_d4 / ElectronicOptions.enable_d4 must be off)",
        ));
    }
    if hessian_options.include_aes_frozen || eo.enable_aes_scf {
        return Err(refuse(
            "the anisotropic (AES) multipole electrostatics have no phased kernel yet \
             (HessianOptions.include_aes_frozen / ElectronicOptions.enable_aes_scf must be off)",
        ));
    }
    if !eo.enable_cn_hamiltonian {
        return Err(refuse(
            "the H0 coordination-number chain is assumed on (enable_cn_hamiltonian = false is \
             not wired)",
        ));
    }
    if eo.spin_polarization.enabled || eo.range_separation.is_some() || eo.one_center_d.enabled {
        return Err(refuse(
            "spin polarization, range separation and the one-centre d correction are not \
             supported",
        ));
    }
    if eo.dc_enabled {
        return Err(refuse("divide-and-conquer references are not supported"));
    }
    if electronic.lc.is_some() {
        return Err(refuse("LC (range-separated) references are not supported"));
    }
    if let Some(mesh) = eo.kpoint_grid {
        crate::electronic::validate_kpoint_mesh_for_system(system, mesh)?;
    }
    let include_g0 = dfpt.long_range != LongRange::Off;

    let bands = build_response_bands(system, model, electronic, eo, q)?;
    let basis = &electronic.basis;
    let rebuilt = mesh_shell_charges(&bands, basis)?;
    let worst_charge = rebuilt
        .iter()
        .zip(electronic.shell_charges.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    if worst_charge > CHARGE_CONSISTENCY_TOL {
        return Err(refuse(&format!(
            "the bands rebuilt from the converged Fock do not reproduce the SCF shell charges \
             (largest difference {worst_charge:.3e}); the SCF is not converged on this mesh or \
             was run with ingredients this route does not rebuild"
        )));
    }

    let kernel = build_ies_kernel_at_q(system, model, basis, q, include_g0)?;
    let mut response_kernel = kernel.value.clone();
    {
        let nshell = basis.shells.len();
        let mut third = Matrix::zeros(nshell, nshell);
        crate::hessian::add_third_order_response_kernel(&mut third, model, electronic)?;
        for s in 0..nshell {
            for t in 0..nshell {
                response_kernel.add_at(s, t, C64::real(third[(s, t)]));
            }
        }
    }

    let cn = CnGeometry::build(system, &model.params, model.cutoffs.coordination)?;
    let worst_cn = cn
        .cn
        .iter()
        .zip(electronic.coordination_numbers.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    if worst_cn > CN_CONSISTENCY_TOL {
        return Err(refuse(&format!(
            "the site-resolved coordination numbers differ from the SCF's by {worst_cn:.3e}; \
             the CN cutoff policy of the reference is not the one this route assumes \
             (model.cutoffs.coordination, hard cutoff)"
        )));
    }

    let nat = system.atoms.len();
    let ao_scalar_potential = native_ao_scalar_potentials(
        system,
        model,
        basis,
        &electronic.shell_charges,
        Some(&electronic.shell_scc_potential),
        &vec![0.0_f64; nat],
        model.cutoffs.scc_short_range,
    )?;
    let integral = IntegralOptions {
        cutoff: if eo.integral_cutoff > 0.0 {
            eo.integral_cutoff
        } else {
            model.cutoffs.integral
        },
        screening_threshold: eo.integral_screening.max(0.0),
    };
    Ok(DfptContext {
        system,
        model,
        electronic,
        q,
        bands,
        kernel,
        response_kernel,
        cn,
        ao_scalar_potential,
        integral,
    })
}

/// The three skeleton blocks.
pub(crate) fn skeleton(ctx: &DfptContext<'_>) -> Result<CMat> {
    let mut total = repulsion_at_q(ctx.system, ctx.model, ctx.q)?;
    total.add_assign(&shell_ies_at_q(
        &ctx.electronic.basis,
        &ctx.electronic.shell_charges,
        &ctx.kernel,
        ctx.system.atoms.len(),
    )?)?;
    total.add_assign(&fixed_density_at_q(
        ctx.system,
        ctx.model,
        ctx.electronic,
        &ctx.bands.mesh,
        &ctx.cn,
        ctx.q,
        &ctx.ao_scalar_potential,
        ctx.integral,
    )?)?;
    Ok(total)
}

/// The bare perturbations of every coordinate.
pub(crate) fn perturbations(ctx: &DfptContext<'_>) -> Result<Perturbations> {
    build_perturbations(
        ctx.system,
        ctx.model,
        ctx.electronic,
        &ctx.bands,
        &ctx.cn,
        &ctx.kernel,
        &ctx.ao_scalar_potential,
        ctx.integral,
    )
}

/// The response block: every column solved, contracted against every row.
/// Returns the block and the largest shell-space self-consistency residual.
pub(crate) fn response_block(ctx: &DfptContext<'_>, pert: &Perturbations) -> Result<(CMat, f64)> {
    let basis = &ctx.electronic.basis;
    let ndim = pert.ndim;
    let nshell = basis.shells.len();
    let chi = susceptibility(&ctx.bands, basis)?;
    let mut out = CMat::zeros(ndim, ndim);
    let mut worst_residual = 0.0_f64;
    for col in 0..ndim {
        let sol = solve_perturbation(
            &ctx.bands,
            basis,
            &ctx.response_kernel,
            &chi,
            &pert.fock[col],
            &pert.overlap[col],
            &pert.metric_charge[col],
            &pert.potential_derivative[col],
        )?;
        worst_residual = worst_residual.max(sol.residual);
        for row in 0..ndim {
            let mut acc = C64::zero();
            for (kp, pair) in ctx.bands.pairs.iter().enumerate() {
                let band = pert.fock_fixed[row][kp].trace_adjoint_product(&sol.dp[kp])?;
                let pulay = pert.overlap[row][kp].trace_adjoint_product(&sol.dw[kp])?;
                acc = acc.add(band.sub(pulay).scale(pair.weight));
            }
            for s in 0..nshell {
                acc = acc.add(sol.dv[s].mul(pert.metric_charge[row][s].conj()));
                acc = acc.add(sol.dq[s].mul(pert.potential_derivative[row][s].conj()));
            }
            out.set(row, col, acc);
        }
    }
    Ok((out, worst_residual))
}

/// The complete force constants at `q`.
pub(crate) fn force_constants_at_q_dfpt(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &crate::electronic::ElectronicResult,
    hessian_options: &HessianOptions,
    dfpt: &DfptOptions,
    q: KPoint,
) -> Result<DfptResult> {
    let _profile = crate::profile::scope("dfpt.q.total");
    let ctx = build_context(system, model, electronic, hessian_options, dfpt, q)?;
    let skel = {
        let _profile = crate::profile::scope("dfpt.q.skeleton");
        skeleton(&ctx)?
    };
    let pert = {
        let _profile = crate::profile::scope("dfpt.q.perturbations");
        perturbations(&ctx)?
    };
    let (resp, residual) = {
        let _profile = crate::profile::scope("dfpt.q.response");
        response_block(&ctx, &pert)?
    };
    if !(residual.is_finite() && residual <= dfpt.cpscf_tol.max(1.0e-9)) {
        return Err(Gfn2Error::InvalidInput(format!(
            "DFPT shell-space response did not close: self-consistency residual {residual:.3e} \
             exceeds the tolerance {:.1e}",
            dfpt.cpscf_tol.max(1.0e-9)
        )));
    }
    let mut total = skel;
    total.add_assign(&resp)?;
    let hermiticity_residual = total.anti_hermitian_norm();
    total.hermitize();
    Ok(DfptResult {
        force_constants_re: total.re,
        force_constants_im: total.im,
        q,
        long_range_included: ctx.kernel.long_range_g0_included,
        route: DfptRoute::PeriodicCphf,
        frontier_gap: Some(ctx.bands.gap),
        hermiticity_residual,
        response_residual: residual,
    })
}
