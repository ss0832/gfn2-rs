// SPDX-License-Identifier: GPL-3.0-or-later
//! Implementation of the `gfn2_rs` command line driver.
//!
//! The logic lives in the library so that both the cargo-built `gfn2_rs`
//! binary and the `gfn2-rs` Python console script run exactly the same code.
use crate::electronic::{run_electronic_core, ElectronicOptions, ElectronicResult};
use crate::hessian::HessianMode;
use crate::math::{Mat3, Vec3};
use crate::model::{
    ChargedCellTreatment, Cutoffs, ElectrostaticBoundary, EwaldOptions, Gfn2PbcModel,
    PeriodicElectrostatics,
};
use crate::multipole::{parse_multipoles_file, BoundaryCondition, DampedMultipoleEwald3D};
use crate::nn::calculator::{load_nn_calculator, NnFallbackPolicy};
use crate::params::Gfn2Parameters;
use crate::spin::{
    resolve_spin_param_source, SpinParamSource, SpinPolarizationOptions, SpinPolarizationParameters,
};
use crate::system::{parse_charges_file, PeriodicSystem, HARTREE_TO_EV};
use crate::{
    compute_hessian, compute_spin_projection_from_electronic, direct_aes_potentials,
    lbfgs_optimize_excited_state_with_observer, lbfgs_optimize_with_observer,
    native_analytic_gradient, pme_reciprocal_charge_energy, solve_kpoint_td_gfn2_from_electronic,
    solve_spin_conserving_open_shell_tda_from_electronic, solve_tda_from_electronic,
    td_gfn2_excited_state_gradient_from_ground, validate_h_to_rn_coverage,
    write_molden, CellRelaxation, CphfOptions, Gfn2Error, HessianOptions, KPointGrid, Lattice,
    SccPreset as CliSccPreset,
    LbfgsIteration, LbfgsOptions, Matrix, NativeAnalyticGradientOptions, PmeOptions, Result,
    SpinProjectionOptions,
    TdGfn2ExcitedStateGradientResult, TdGfn2GradientOptions, TdaOptions, TdaSpinAdaptation,
    AUTO_NPRIM, DEFAULT_MAX_SCF, DEFAULT_SCF_TOLERANCE,
};
use crate::{
    D4ChargeSource, DcPartitionScheme, ExchangeDensity, OneCenterDMode, OneCenterDOptions,
    RangeSeparationOptions,
};
use std::fs;

const BOHR_TO_ANGSTROM: f64 = 1.0 / crate::system::ANGSTROM_TO_BOHR;

/// Run the `gfn2_rs` CLI on `args` (the argument list *without* argv[0]) and
/// return the process exit code: 0 on success (including `--help`), 2 on error.
pub fn cli_main(args: &[String]) -> i32 {
    if let Err(err) = run(args) {
        eprintln!("error: {err}");
        eprintln!();
        print_usage();
        return 2;
    }
    0
}

fn run(args: &[String]) -> Result<()> {
    let _profile_guard = crate::profile::report_on_drop();
    // `Cli::parse` returns `None` after printing the usage text (the old
    // `std::process::exit(0)` help path); that is a successful exit here.
    let cli = match Cli::parse(args.to_vec())? {
        Some(cli) => cli,
        None => return Ok(()),
    };
    let param_arg = (!cli.param_path.is_empty()).then_some(cli.param_path.as_str());
    let mut params = Gfn2Parameters::load(param_arg)?;
    if cli.ln_xtb {
        // Ln-xTB overlay (Zhang, JCC 2026, DOI 10.1002/jcc.70321): replaces the
        // lanthanide blocks Z=57-71; 4f electrons stay f-in-core. The reference
        // protocol sets UHF to the Ln(III) 4f unpaired count (see --help).
        // The parameters are NOT bundled and must be supplied; the error names
        // both inputs and the generator script.
        let overlay_arg =
            (!cli.ln_xtb_param.is_empty()).then_some(cli.ln_xtb_param.as_str());
        params.apply_lnxtb_overlay(overlay_arg)?;
        eprintln!("note: Ln-xTB lanthanide overlay active (Z=57-71 re-parametrized)");
    }
    let params = params;
    if cli.check_element_coverage {
        let report = validate_h_to_rn_coverage(&params)?;
        println!("element_coverage        H..Rn");
        println!("complete_h_to_rn        {}", report.is_complete_h_to_rn());
        println!("min_atomic_number       {}", report.min_z);
        println!("max_atomic_number       {}", report.max_z);
        println!("checked_elements        {}", report.item_count);
        println!(
            "first_element           {}",
            report.items.first().map(|x| x.symbol).unwrap_or("?")
        );
        println!(
            "last_element            {}",
            report.items.last().map(|x| x.symbol).unwrap_or("?")
        );
        println!("total_shells            {}", report.total_shells);
        println!(
            "total_aos_neutral_set   {}",
            report.total_aos_neutral_atom_set
        );
        println!("unsupported_shells      0");
        println!("z symbol ao shells aos primitive_counts shell_details");
        for item in &report.items {
            let prims = item
                .primitive_counts
                .iter()
                .map(|p| p.to_string())
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{:>2} {:<2} {:<10} {:>2} {:>3} {:<8} {}",
                item.z,
                item.symbol,
                item.ao_raw,
                item.shell_count,
                item.ao_count,
                prims,
                item.shell_labels.join(",")
            );
        }
        return Ok(());
    }
    let mut system = PeriodicSystem::from_xyz_file(&cli.xyz_path)?;
    if let Some(cell) = cli.lattice {
        system.lattice = Some(Lattice::new(
            cell,
            cli.periodic.unwrap_or([true, true, true]),
        )?);
    } else if let Some(lat) = system.lattice {
        system.lattice = Some(Lattice::new(
            lat.cell,
            cli.periodic.unwrap_or(lat.periodic),
        )?);
    }
    if cli.angstrom {
        system.convert_angstrom_to_bohr();
    }
    if cli.wrap {
        system.wrap_positions();
    }
    warn_electron_parity(&system, &cli);

    let mut model = Gfn2PbcModel::new(params.clone());
    let mut cutoffs = model.cutoffs;
    if let Some(c) = cli.cutoff {
        cutoffs = Cutoffs::uniform(c);
    }
    if let Some(c) = cli.repulsion_cutoff {
        cutoffs.repulsion = c;
    }
    if let Some(c) = cli.scc_cutoff {
        cutoffs.scc_short_range = c;
    }
    if let Some(c) = cli.cn_cutoff {
        cutoffs.coordination = c;
    }
    if let Some(c) = cli.integral_cutoff {
        cutoffs.integral = c;
    }
    if let Some(c) = cli.d4_cutoff {
        cutoffs.d4 = c;
    }
    if let Some(c) = cli.aes_cutoff {
        cutoffs.aes = c;
    }
    model = model.with_cutoffs(cutoffs);
    model = model.with_periodic_electrostatics(PeriodicElectrostatics {
        boundary: cli.ewald_boundary,
        charged_cell: cli.charged_pbc,
    });
    let mut ewald_options = model.ewald;
    if let Some(rcut) = cli.ewald_real_cutoff {
        ewald_options = EwaldOptions::from_real_cutoff(rcut);
    }
    if let Some(acc) = cli.ewald_accuracy {
        ewald_options = EwaldOptions::from_accuracy(ewald_options.real_cutoff, acc);
    }
    if let Some(alpha) = cli.ewald_alpha {
        ewald_options = ewald_options.with_alpha(alpha);
    }
    if let Some(kcut) = cli.ewald_recip_cutoff {
        ewald_options = ewald_options.with_reciprocal_cutoff(kcut);
    }
    model = model.with_ewald(ewald_options);

    let name = params.info.get("name").map(String::as_str).ok_or_else(|| {
        Gfn2Error::InvalidInput("missing $info name in parameter file".to_string())
    })?;
    println!("method              {name}");
    println!("atoms               {}", system.len());
    println!(
        "periodic            {:?}",
        system.lattice.as_ref().map(|l| l.periodic)
    );
    println!(
        "units               {}",
        if cli.angstrom {
            "input Angstrom converted to Bohr"
        } else {
            "input assumed Bohr"
        }
    );
    println!("repulsion_cutoff_bohr {:.12}", model.cutoffs.repulsion);
    println!("scc_cutoff_bohr     {:.12}", model.cutoffs.scc_short_range);
    println!("cn_cutoff_bohr      {:.12}", model.cutoffs.coordination);
    println!(
        "cn_smoothing_bohr   {:.12}",
        cli.cn_smoothing.unwrap_or(0.0)
    );
    println!("integral_cutoff_bohr {:.12}", model.cutoffs.integral);
    println!("d4_cutoff_bohr      {:.12}", model.cutoffs.d4);
    println!("d4_native_route     pure-rust");
    println!("aes_cutoff_bohr     {:.12}", model.cutoffs.aes);
    println!("integral_screening  {:.3e}", cli.integral_screening);
    println!("ewald_alpha         {:.12}", model.ewald.alpha);
    println!("ewald_real_cutoff   {:.12}", model.ewald.real_cutoff);
    println!("ewald_recip_cutoff  {:.12}", model.ewald.reciprocal_cutoff);
    println!(
        "charged_pbc         {:?}",
        model.pbc_electrostatics.charged_cell
    );
    println!(
        "ewald_boundary      {:?}",
        model.pbc_electrostatics.boundary
    );
    let damping = params.multipole_damping()?;
    println!(
        "aes_damping         dmp3={:.6} dmp5={:.6} kexp={:.6} shift={:.6} rmax={:.6}",
        damping.dmp3, damping.dmp5, damping.kexp, damping.shift, damping.rmax
    );

    if cli.electronic {
        let spin_polarization = cli.spin_polarization_options()?;
        let opts = ElectronicOptions {
            charge: cli.charge,
            multiplicity: None,
            unpaired_electrons: cli.unpaired_electrons,
            spin_polarization,
            max_scf: cli.max_scf,
            charge_tolerance: cli.scf_tol,
            final_polish_iterations: if cli.gradients || cli.optimize {
                cli.gradient_polish
            } else {
                8
            },
            mixing: cli.mix,
            scf_adaptive_mixing: true,
            scf_min_mixing: 0.05,
            scf_max_mixing: 0.50,
            scf_diis: true,
            scf_diis_start: 2,
            scf_diis_size: 12,
            scf_diis_period: 1,
            scf_diis_restart_factor: 6.0,
            scf_accelerator: cli.scf_accelerator,
            scf_broyden: false,
            scf_broyden_size: 8,
            level_shift: 0.0,
            level_shift_decay: 0.5,
            kerker_beta: cli.kerker_beta,
            initial_atomic_charges: None,
            initial_shell_charges: None,
            initial_multipoles: None,
            initial_spin_shell_magnetizations: None,
            nprim: cli.nprim,
            eigen_tolerance: cli.eigen_tol,
            integral_cutoff: model.cutoffs.integral,
            integral_screening: cli.integral_screening,
            coordination_cutoff: model.cutoffs.coordination,
            coordination_smoothing: cli.cn_smoothing.unwrap_or(0.0),
            electronic_temperature: cli.etemp,
            kpoint_grid: cli.kgrid,
            kpoint_shifted: cli.kshift,
            kpoint_time_reversal: cli.kpoint_trs,
            enable_cn_hamiltonian: !cli.no_cn_hamiltonian,
            enable_d4: !cli.no_d4,
            d4_charge_source: if cli.d4_eeqbc {
                D4ChargeSource::EeqBc
            } else {
                D4ChargeSource::Scf
            },
            allow_native_d4_reference: cli.allow_native_d4,
            d4_cutoff: model.cutoffs.d4,
            d4_atm_cutoff: cli.d4_atm_cutoff.unwrap_or(0.0),
            d4_cn_cutoff: cli.d4_cn_cutoff.unwrap_or(model.cutoffs.coordination),
            d4_smoothing: cli.d4_smoothing.unwrap_or(-1.0),
            d4_atm_smoothing: cli.d4_atm_smoothing.unwrap_or(-1.0),
            d4_atm_workers: cli.d4_atm_workers,
            enable_d4_atm: !cli.no_d4_atm,
            enable_aes_scf: !cli.no_aes_scf,
            aes_cutoff: model.cutoffs.aes,
            range_separation: if cli.experimental_lc {
                Some(RangeSeparationOptions {
                    enabled: true,
                    omega: cli.lc_omega,
                    exx_short_range: cli.lc_exx_sr,
                    exx_long_range: cli.lc_exx_lr,
                    exchange_density: if cli.lc_exchange_full {
                        ExchangeDensity::Full
                    } else {
                        ExchangeDensity::Fluctuation
                    },
                    diagnostics: cli.lc_diagnostics,
                })
            } else {
                None
            },
            one_center_d: OneCenterDOptions {
                enabled: cli.lc_one_center_d != OneCenterDMode::Off,
                mode: cli.lc_one_center_d,
                diagnostics: cli.lc_diagnostics,
            },
            // Experimental on-site 4th-order charge term (`--q4 C`). The
            // GFN2_FOURTH_ORDER_C env var overrides this at runtime if set.
            fourth_order_coefficient: cli.q4,
            // EXPERIMENTAL divide-and-conquer SCC (`--dc`, `--dc-buffer-radius`,
            // `--dc-core-atoms`, `--dc-fragments`).
            dc_enabled: cli.dc_enabled,
            dc_scheme: cli.dc_partition_scheme()?,
            dc_buffer_radius: cli.dc_buffer_radius,
            ..ElectronicOptions::default()
        };
        // The preset selects which regime's settings to start from. `auto`
        // changes nothing here: it is resolved by measuring the first solve
        // rather than by guessing ahead of it (see `run_electronic_with_ladder`).
        let mut opts = opts;
        cli.scc_preset.apply(&mut opts);
        if let Some(warning) = cli.scc_preset.warning(&opts) {
            eprintln!("warning: {warning}");
        }
        let opts = opts;
        let gradient_options = NativeAnalyticGradientOptions {
            electronic: opts.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: !cli.no_d4,
            include_aes: !cli.no_aes_scf,
            scf_tolerance_cap: cli.gradient_scf_tol,
            compute_stress: cli.stress,
        };
        if !cli.nn_weights.is_empty() {
            // EXPERIMENTAL NN-xTB: one early branch off the normal driver, using
            // exactly the ElectronicOptions built above.
            run_nn_cli(&system, &model, &opts, &gradient_options, &cli)?;
            return Ok(());
        }
        if cli.optimize {
            run_lbfgs_cli(&system, &model, gradient_options.clone(), &cli)?;
            return Ok(());
        }
        if cli.hessian {
            run_hessian_cli(&system, &model, opts.clone(), &cli)?;
            return Ok(());
        }
        let native_gradient_result = if cli.gradients || cli.td_gradient_state.is_some() {
            Some(native_analytic_gradient(
                &system,
                &model,
                gradient_options.clone(),
            )?)
        } else {
            None
        };
        let result = if let Some(ng) = native_gradient_result.as_ref() {
            ng.electronic_result.clone()
        } else {
            run_electronic_with_ladder(&system, &model, &opts, cli.scc_ladder, cli.scc_search)?
        };
        let td_gradient_result: Option<TdGfn2ExcitedStateGradientResult> =
            if let Some(state_index) = cli.td_gradient_state {
                let ground = native_gradient_result.as_ref().ok_or_else(|| {
                    Gfn2Error::InvalidInput(
                        "internal error: TD-GFN2 gradient missing ground-state gradient"
                            .to_string(),
                    )
                })?;
                Some(td_gfn2_excited_state_gradient_from_ground(
                    &system,
                    &model,
                    ground.clone(),
                    TdGfn2GradientOptions {
                        gradient: gradient_options.clone(),
                        tda: cli.tda_options(),
                        cphf: cli.cphf_options(),
                        state_index,
                    },
                )?)
            } else {
                None
            };
        println!("mode                electronic-core");
        println!("basis_functions     {}", result.basis.len());
        println!("formal_charge       {:.6}", cli.charge);
        println!("electrons           {:.6}", result.nelec);
        println!("alpha_electrons     {:.6}", result.n_alpha);
        println!("beta_electrons      {:.6}", result.n_beta);
        println!("uhf_unpaired        {}", result.unpaired_electrons);
        println!("spin_multiplicity   {}", result.spin_multiplicity);
        println!(
            "sto_ng              {}",
            if cli.nprim == AUTO_NPRIM {
                "auto".to_string()
            } else {
                cli.nprim.to_string()
            }
        );
        println!("basis_shells        {}", result.basis.shells.len());
        println!("scf_iterations      {}", result.iterations);
        println!("scf_converged       {}", result.converged);
        // Always reported, on or off: "did my --dc flag actually take effect"
        // should not require reading the energy to guess.
        println!("dc_enabled          {}", result.used_dc);
        if let Some(dc) = result.dc.as_ref() {
            println!("dc_subsystems       {}", dc.partition.len());
        }
        println!("electronic_Eh       {:.16}", result.electronic_energy);
        println!("repulsion_Eh        {:.16}", result.repulsion_energy);
        println!("isotropic_scc_Eh    {:.16}", result.isotropic_scc_energy);
        println!("third_order_Eh      {:.16}", result.third_order_energy);
        let q4_c = crate::electronic::fourth_order_coefficient();
        if q4_c != 0.0 {
            // third_order_Eh above already includes the experimental quartic
            // E4 = (1/4) (C kappa^2/eta) q^4 when --q4 C is active.
            println!("fourth_order_C      {q4_c:.16}");
        }
        println!("spinpol_enabled     {}", spin_polarization.enabled);
        println!(
            "spin_polarization_Eh {:.16}",
            result.spin_polarization_energy
        );
        println!("d4_Eh               {:.16}", result.d4_energy);
        println!("d4_pair_Eh          {:.16}", result.d4_pair_energy);
        println!("d4_atm_Eh           {:.16}", result.d4_atm_energy);
        println!("self_consistent_aes_Eh {:.16}", result.aes_energy);
        println!("aes_pair_direct_Eh  {:.16}", result.aes_pair_energy);
        println!(
            "aes_onsite_kernel_Eh {:.16}",
            result.aes_onsite_polarization_energy
        );
        if let Some(lc) = result.lc.as_ref() {
            println!("lc_method           experimental-LC-omega-xTB-style-range-separated-GFN2");
            println!("lc_omega_bohr^-1    {:.16}", lc.omega);
            println!("lc_delta_lrx_Eh     {:.16}", lc.lr_exchange_energy);
            println!("ofx_energy_Eh       {:.16}", lc.one_center_d_energy);
            if cli.lc_diagnostics {
                println!(
                    "lc_range_separation_enabled {}",
                    lc.range_separation_enabled
                );
                println!("ofx_enabled {}", lc.one_center_d_enabled);
            }
        }
        println!(
            "electronic_entropy_Eh {:.16}",
            result.electronic_entropy_term
        );
        println!("fermi_level_Eh      {:.16}", result.fermi_level);
        println!("fermi_alpha_Eh      {:.16}", result.fermi_level_alpha);
        println!("fermi_beta_Eh       {:.16}", result.fermi_level_beta);
        println!(
            "total_internal_without_aes_Eh {:.16}",
            result.total_internal_without_aes
        );
        println!("total_internal_Eh   {:.16}", result.total_internal);
        println!(
            "total_free_without_aes_Eh {:.16}",
            result.total_free_without_aes
        );
        println!("total_free_Eh       {:.16}", result.total_free);
        // Backward-compatible aliases. At finite electronic temperature these are free energies.
        println!(
            "total_without_aes_Eh {:.16}",
            result.total_energy_without_aes
        );
        println!("total_Eh            {:.16}", result.total_energy);
        if let Some(mesh) = cli.kgrid {
            // The self-consistent k-point energy above already diagonalized every
            // k-point. Previously this block re-ran a full non-self-consistent
            // k-grid H0 diagonalization (`solve_kpoint_grid_with_screening`) purely
            // to report the k-point count, costing several seconds on every
            // non-Gamma single point. Generate the Monkhorst-Pack mesh instead
            // (pure arithmetic) and report its size.
            match KPointGrid::monkhorst_pack(mesh, cli.kshift) {
                Ok(points) => println!("kpoints_h0_diag     {}", points.len()),
                Err(err) => println!("kpoints_h0_diag     not evaluated ({err})"),
            }
        }
        if let Some(grid) = cli.pme_grid {
            match pme_reciprocal_charge_energy(
                &system,
                &result.atomic_charges,
                model.ewald,
                PmeOptions {
                    grid,
                    assignment_order: cli.pme_order,
                },
            ) {
                Ok(pe) => println!("pme_recip_charge_Eh {:.16}", pe.reciprocal),
                Err(err) => println!("pme_recip_charge_Eh not evaluated ({err})"),
            }
        }
        if cli.sp_gfn2 {
            let sp = compute_spin_projection_from_electronic(
                &result,
                &spin_polarization,
                SpinProjectionOptions {
                    spin_weight: cli.sp_weight,
                },
                cli.eigen_tol,
            )?;
            println!("spgfn2_n_alpha      {:.8}", sp.n_alpha);
            println!("spgfn2_n_beta       {:.8}", sp.n_beta);
            println!("spgfn2_s2_expected  {:.12}", sp.s2_expected);
            println!("spgfn2_s2_actual    {:.12}", sp.s2_actual);
            println!("spgfn2_delta_s2     {:.12}", sp.delta_s2);
            println!("spgfn2_projection_Eh {:.16}", sp.projection_energy);
        }
        if cli.tda {
            let tda_options = cli.tda_options();
            let kpoint_tda = matches!(cli.kgrid, Some(mesh) if mesh != [1, 1, 1]);
            let tda = if let Some(td_gradient) = td_gradient_result.as_ref() {
                td_gradient.td_result.result.clone()
            } else if kpoint_tda {
                solve_kpoint_td_gfn2_from_electronic(&system, &model, &result, &opts, tda_options)?
            } else if result.unpaired_electrons == 0 {
                solve_tda_from_electronic(&system, &model, &result, tda_options)?
            } else {
                solve_spin_conserving_open_shell_tda_from_electronic(
                    &system,
                    &model,
                    &result,
                    &spin_polarization,
                    tda_options,
                )?
            };
            println!("td_gfn2_states      {}", tda.states.len());
            println!("td_gfn2_iterations  {}", tda.n_iterations);
            println!("td_gfn2_converged   {}", tda.converged);
            println!("td_gfn2_spin_adaptation {}", cli.td_spin_adaptation.label());
            println!(
                "td_gfn2_reference   {}",
                td_reference_label(&result, kpoint_tda, cli.td_spin_adaptation)
            );
            for (idx, state) in tda.states.iter().enumerate() {
                println!(
                    "td_gfn2_state[{idx}]_Eh {:.12} oscillator {:.12} mu {:.8} {:.8} {:.8}",
                    state.excitation_energy,
                    state.oscillator_strength,
                    state.transition_dipole.x,
                    state.transition_dipole.y,
                    state.transition_dipole.z
                );
                if let Some((i, a, c)) = state.dominant_excitations.first() {
                    println!("td_gfn2_state[{idx}]_dominant {} {} {:.8}", i, a, c);
                }
            }
        }
        if let Some(td_gradient) = td_gradient_result.as_ref() {
            println!("td_gfn2_gradient_state {}", td_gradient.state_index + 1);
            println!(
                "td_gfn2_gradient_spin_adaptation {}",
                cli.td_spin_adaptation.label()
            );
            println!(
                "td_gfn2_gradient_reference {}",
                td_reference_label(
                    &result,
                    matches!(cli.kgrid, Some(mesh) if mesh != [1, 1, 1]),
                    cli.td_spin_adaptation,
                )
            );
            println!(
                "td_gfn2_gradient_excitation_Eh {:.12}",
                td_gradient.excitation_energy
            );
            println!("td_gfn2_gradient_total_Eh {:.16}", td_gradient.total_energy);
            println!(
                "td_gfn2_gradient_z_converged {}",
                td_gradient.z_vector.converged
            );
            println!(
                "td_gfn2_gradient_z_residual {:.8e}",
                td_gradient.z_vector.residual_norm
            );
            println!(
                "td_gfn2_gradient_max_Eh_per_bohr {:.8e}",
                td_gradient.max_gradient
            );
            println!("td_gfn2_gradient");
            for (idx, g) in td_gradient.gradient.iter().enumerate() {
                println!("{:5} {:+.12e} {:+.12e} {:+.12e}", idx + 1, g.x, g.y, g.z);
            }
        }
        if cli.gradients {
            let ng = native_gradient_result.as_ref().ok_or_else(|| {
                Gfn2Error::InvalidInput(
                    "internal error: requested gradient was not evaluated".to_string(),
                )
            })?;
            println!("analytic_response_source native-rust-scf-pulay");
            println!("analytic_response_Eh {:.16}", ng.total_energy);
            println!("analytic_grad_max_Eh_per_bohr {:.8e}", ng.max_gradient);
            if cli.stress {
                // A component along a vacuum axis is a derivative with respect
                // to stretching the vacuum, divided by a volume the input file
                // chose. Report zero there and say so, rather than hand a cell
                // optimizer a direction it must not follow.
                let periodic = system
                    .lattice
                    .as_ref()
                    .map(|l| l.periodic)
                    .unwrap_or([false; 3]);
                let (stress, masked) =
                    crate::lattice::mask_stress_to_periodic_axes(ng.stress, periodic);
                println!("analytic_stress_Eh_per_bohr3 {:.8} {:.8} {:.8} {:.8} {:.8} {:.8} {:.8} {:.8} {:.8}",
                    stress[0][0], stress[0][1], stress[0][2],
                    stress[1][0], stress[1][1], stress[1][2],
                    stress[2][0], stress[2][1], stress[2][2]);
                if masked {
                    let axes: Vec<&str> = (0..3)
                        .filter(|&a| !periodic[a])
                        .map(|a| ["x", "y", "z"][a])
                        .collect();
                    println!("stress_masked_axes  {}", axes.join(","));
                    println!(
                        "stress_masked_note  components touching a non-periodic axis are set to \
                         zero; the unmasked strain derivative is not a stress there"
                    );
                }
            }
            for (idx, g) in ng.gradient.iter().enumerate() {
                println!(
                    "analytic_gradient[{idx}]_Eh_per_bohr {:.16} {:.16} {:.16}",
                    g.x, g.y, g.z
                );
            }
            for (idx, f) in ng.forces.iter().enumerate() {
                println!(
                    "analytic_force[{idx}]_Eh_per_bohr {:.16} {:.16} {:.16}",
                    f.x, f.y, f.z
                );
            }
            println!("native_gradient_blocks electronic_pulay_scalar_shift_ies_ixc_d4_aes classical_repulsion_shell_ies_d4");
            for (idx, g) in ng.electronic_pulay_gradient.iter().enumerate() {
                println!(
                    "electronic_pulay_gradient[{idx}]_Eh_per_bohr {:.16} {:.16} {:.16}",
                    g.x, g.y, g.z
                );
            }
            for (idx, g) in ng.classical_gradient.iter().enumerate() {
                println!(
                    "classical_kernel_gradient[{idx}]_Eh_per_bohr {:.16} {:.16} {:.16}",
                    g.x, g.y, g.z
                );
            }
        }
        if !cli.molden_out.is_empty() {
            write_molden(&system, &result, &cli.molden_out)?;
            println!("molden_out          {}", cli.molden_out);
        }
        if cli.orbitals {
            report_orbitals(&result, cli.orbital_coefficients)?;
        }
        report_scc_convergence(&result, &cli.scc_trace, cli.scc_preset)?;
        report_charge_stability(&model, &result);
        if cli.stability {
            let report = crate::stability::analyze_stability(&system, &model, &result, true)?;
            println!("stability_charge_curvature_min {:.8e}", report.charge_curvature_min);
            println!("stability_integer_occupations {}", report.integer_occupations);
            match report.gap_hartree {
                Some(gap) => {
                    println!("stability_frontier_gap_Eh {gap:.12}");
                    println!("stability_frontier_gap_eV {:.8}", gap * HARTREE_TO_EV);
                }
                None => println!("stability_frontier_gap not defined (no HOMO-LUMO pair)"),
            }
            for (label, channel) in [
                ("singlet_internal", &report.singlet),
                ("triplet_external", &report.triplet),
            ] {
                match channel {
                    crate::stability::Channel::Value(v) => {
                        println!("stability_{label}_Eh {v:.12}")
                    }
                    crate::stability::Channel::Unavailable(why) => {
                        println!("stability_{label}   unavailable: {why}")
                    }
                }
            }
            println!("stability_verdict   {}", if report.is_stable() { "stable" } else { "UNSTABLE" });
            for finding in report.findings() {
                eprintln!("warning: {finding}");
            }
        }
        println!("atomic_charges");
        for (i, q) in result.atomic_charges.iter().enumerate() {
            println!("  {:>5} {:>16.8}", i + 1, q);
        }
        return Ok(());
    }

    let charges = match &cli.charges_path {
        Some(path) => Some(parse_charges_file(path, system.len())?),
        None => None,
    };
    let e = model.energy(&system, charges.as_deref())?;
    let multipole_energy = match &cli.multipoles_path {
        Some(path) => {
            let multipoles = parse_multipoles_file(path, system.len())?;
            if system.lattice.is_none() {
                let aes = direct_aes_potentials(&system, &params, &multipoles, model.cutoffs.aes)?;
                println!("mode                fixed-charge");
                println!("repulsion_Eh        {:.16}", e.repulsion);
                if charges.is_some() {
                    println!("isotropic_scc_Eh    {:.16}", e.isotropic_scc);
                } else {
                    println!("isotropic_scc_Eh    not evaluated (provide --charges)");
                }
                println!("aes_pair_direct_Eh  {:.16}", aes.pair_energy);
                println!(
                    "aes_onsite_kernel_Eh {:.16}",
                    aes.onsite_polarization_energy
                );
                println!("aes_total_Eh        {:.16}", aes.energy);
                println!("total_plus_aes_Eh   {:.16}", e.total + aes.energy);
                return Ok(());
            }
            Some(
                multipole_ewald(model.ewald, cli.charged_pbc, cli.ewald_boundary).energy(
                    &system,
                    &params,
                    &multipoles,
                )?,
            )
        }
        None => None,
    };
    println!("mode                fixed-charge");
    println!("repulsion_Eh        {:.16}", e.repulsion);
    if charges.is_some() {
        println!("isotropic_scc_Eh    {:.16}", e.isotropic_scc);
    } else {
        println!("isotropic_scc_Eh    not evaluated (provide --charges)");
    }
    if let Some(me) = multipole_energy {
        println!("aes_real_Eh         {:.16}", me.real);
        println!("aes_recip_qmu_Eh    {:.16}", me.reciprocal_q_mu);
        println!("aes_recip_mumu_Eh   {:.16}", me.reciprocal_mu_mu);
        println!("aes_recip_qtheta_Eh {:.16}", me.reciprocal_q_theta);
        println!("aes_self_Eh         {:.16}", me.self_energy);
        println!("aes_surface_Eh      {:.16}", me.surface);
        println!("aes_total_Eh        {:.16}", me.total);
        println!("total_plus_aes_Eh   {:.16}", e.total + me.total);
    } else {
        println!("aes_total_Eh        not evaluated (provide --multipoles)");
        println!("total_Eh            {:.16}", e.total);
    }
    Ok(())
}

#[derive(Debug)]
struct Cli {
    param_path: String,
    xyz_path: String,
    charges_path: Option<String>,
    multipoles_path: Option<String>,
    lattice: Option<Mat3>,
    periodic: Option<[bool; 3]>,
    cutoff: Option<f64>,
    repulsion_cutoff: Option<f64>,
    scc_cutoff: Option<f64>,
    cn_cutoff: Option<f64>,
    cn_smoothing: Option<f64>,
    integral_cutoff: Option<f64>,
    integral_screening: f64,
    d4_cutoff: Option<f64>,
    d4_cn_cutoff: Option<f64>,
    d4_atm_cutoff: Option<f64>,
    d4_smoothing: Option<f64>,
    d4_atm_smoothing: Option<f64>,
    d4_atm_workers: usize,
    aes_cutoff: Option<f64>,
    ewald_accuracy: Option<f64>,
    ewald_alpha: Option<f64>,
    ewald_recip_cutoff: Option<f64>,
    ewald_real_cutoff: Option<f64>,
    charged_pbc: ChargedCellTreatment,
    ewald_boundary: ElectrostaticBoundary,
    angstrom: bool,
    wrap: bool,
    electronic: bool,
    charge: f64,
    unpaired_electrons: Option<usize>,
    spinpol: bool,
    no_spinpol: bool,
    spin_param_path: Option<String>,
    max_scf: usize,
    scf_tol: f64,
    mix: f64,
    nprim: usize,
    eigen_tol: f64,
    etemp: f64,
    q4: f64,
    no_cn_hamiltonian: bool,
    no_d4: bool,
    allow_native_d4: bool,
    no_d4_atm: bool,
    no_aes_scf: bool,
    kgrid: Option<[usize; 3]>,
    kshift: bool,
    kpoint_trs: bool,
    ln_xtb: bool,
    /// `--ln-xtb-param PATH`. Empty means "not given"; the loader then tries
    /// `GFN2_LNXTB_PARAM` and finally errors. There is no bundled fallback.
    ln_xtb_param: String,
    scf_accelerator: crate::SccAccelerator,
    pme_grid: Option<[usize; 3]>,
    pme_order: usize,
    tda: bool,
    tda_states: usize,
    td_spin_adaptation: TdaSpinAdaptation,
    // Davidson/CPHF iteration controls; the defaults mirror TdaOptions::default()
    // and the historical hard-coded TD-gradient CPHF settings.
    td_davidson_tol: f64,
    td_max_davidson_iter: usize,
    td_guess_multiplier: usize,
    // None keeps the historical `gradient_scf_tol.max(1e-10)` coupling.
    cphf_tol: Option<f64>,
    cphf_max_iter: usize,
    td_gradient_state: Option<usize>,
    opt_excited_state: Option<usize>,
    sp_gfn2: bool,
    sp_weight: f64,
    gradients: bool,
    stress: bool,
    gradient_scf_tol: f64,
    gradient_polish: usize,
    optimize: bool,
    opt_max_iter: usize,
    opt_grad_tol: f64,
    opt_history: usize,
    opt_initial_step: f64,
    opt_max_step: f64,
    opt_min_step: f64,
    opt_armijo: f64,
    opt_max_line_search: usize,
    opt_output: String,
    opt_traj: String,
    opt_trace: String,
    opt_project_translation: bool,
    /// `--opt-cell fixed|volume|full`: how much of the unit cell relaxes
    /// alongside the atoms.
    opt_cell: CellRelaxation,
    /// `--opt-stress-tol`: convergence threshold on the free stress
    /// components, Eh/bohr^3. Only used when the cell relaxes.
    opt_stress_tol: f64,
    hessian: bool,
    hessian_out: String,
    hessian_fd: bool,
    hessian_fd_step: f64,
    hessian_mode: HessianMode,
    /// `--qpoint qx qy qz` (fractional): phonon frequencies at one wavevector
    /// through the DFPT module, printed after the Gamma-point analysis.
    qpoint: Option<[f64; 3]>,
    /// `--modes`: also print the eigenvector of every mode (the Cartesian
    /// displacement pattern), and at `--qpoint` its complex phase.
    modes: bool,
    /// `--no-scc-ladder` turns off the automatic convergence ladder. On by
    /// default: a solution that did not converge, or that is a maximum in the
    /// charges, is retried on progressively more damped settings instead of
    /// being reported as if it were the answer.
    scc_ladder: bool,
    /// `--scc-search`: walk the whole ladder even when the first answer passes,
    /// and keep the LOWEST acceptable solution. For systems with more than one
    /// stable SCC solution.
    scc_search: bool,
    /// `--stability`: run the full stability analysis (charge curvature,
    /// frontier gap, and the singlet and triplet Tamm-Dancoff channels).
    stability: bool,
    /// `--scc-trace FILE`: write the per-iteration SCC residual as a TSV, so a
    /// convergence problem can be read rather than guessed at.
    scc_trace: String,
    /// `--kerker-beta X`: strength of the Kerker-style filter on the
    /// charge-space residual. Zero (the default) is off.
    kerker_beta: f64,
    /// `--scc-preset auto|insulator|metal`: which SCC settings to start from.
    scc_preset: CliSccPreset,
    /// `--orbitals`: print the orbital energies, their occupations and the
    /// frontier levels. Costs nothing: the SCC already produced all of it.
    orbitals: bool,
    /// `--orbital-coefficients`: also print the MO coefficient matrix, which
    /// requires re-solving the final eigenproblem (the same reconstruction the
    /// Molden exporter uses). Implies `--orbitals`.
    orbital_coefficients: bool,
    molden_out: String,
    check_element_coverage: bool,
    // EXPERIMENTAL NN-xTB: path of a trained `.gfn2nn` model. Non-empty switches
    // the single point onto the NN-xTB path (molecular energy/gradient only).
    nn_weights: String,
    // Out-of-domain fallback on the NN-xTB path: reject the learned parameter
    // shift and run plain GFN2 when the network looks out of its trained
    // domain. On by default (`--nn-fallback off` disables it).
    nn_fallback: bool,
    // Use the SCF-independent EEQ-BC charges as the D4 dispersion charge source
    // (non-periodic only). False keeps the SCF Mulliken charges.
    d4_eeqbc: bool,
    // Experimental range-separated exchange (LC-omega-xTB-style) on top of GFN2.
    experimental_lc: bool,
    lc_omega: f64,
    lc_exx_sr: f64,
    lc_exx_lr: f64,
    lc_exchange_full: bool,
    lc_one_center_d: OneCenterDMode,
    lc_diagnostics: bool,
    // EXPERIMENTAL divide-and-conquer SCC (`crate::dc`). `--dc` turns it on and
    // implies `--electronic`; the three knobs below mirror the
    // `ElectronicOptions::dc_*` fields one for one.
    dc_enabled: bool,
    dc_buffer_radius: f64,
    // `None` keeps `DcPartitionScheme::default()`'s target core size.
    dc_core_atoms: Option<usize>,
    // `None` keeps the spatial-box scheme; `Some` selects explicit fragments and
    // is mutually exclusive with `dc_core_atoms`.
    dc_fragments: Option<Vec<Vec<usize>>>,
}

impl Cli {
    /// TD-GFN2/TDA solver settings shared by every TDA entry point (excitations,
    /// TD gradient, excited-state optimization).
    fn tda_options(&self) -> TdaOptions {
        TdaOptions {
            n_states: self.tda_states,
            n_guess_multiplier: self.td_guess_multiplier,
            davidson_tol: self.td_davidson_tol,
            max_davidson_iter: self.td_max_davidson_iter,
            spin_adaptation: self.td_spin_adaptation,
        }
    }

    /// Resolve the divide-and-conquer partition scheme from the CLI flags.
    /// `--dc-fragments` wins over `--dc-core-atoms`, and giving both is rejected
    /// rather than silently resolved, because they describe incompatible
    /// partitions.
    fn dc_partition_scheme(&self) -> Result<DcPartitionScheme> {
        match (self.dc_fragments.as_ref(), self.dc_core_atoms) {
            (Some(_), Some(_)) => Err(Gfn2Error::InvalidInput(
                "--dc-fragments and --dc-core-atoms select different divide-and-conquer \
                 partitions; pass only one"
                    .to_string(),
            )),
            (Some(fragments), None) => Ok(DcPartitionScheme::Fragments(fragments.clone())),
            (None, Some(target)) => Ok(DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: target,
            }),
            (None, None) => Ok(DcPartitionScheme::default()),
        }
    }

    /// CPHF/Z-vector solver settings. Without an explicit `--cphf-tol` the
    /// historical coupling to the gradient SCF tolerance is kept.
    fn cphf_options(&self) -> CphfOptions {
        CphfOptions {
            tol: self
                .cphf_tol
                .unwrap_or_else(|| self.gradient_scf_tol.max(1.0e-10)),
            max_iter: self.cphf_max_iter,
        }
    }

    /// Resolve the spin constants with the standard order
    /// `--spin-param` > `GFN2_SPIN_PARAM` > bundled `data/param_spin_gfn2.txt`.
    /// Since v0.5.0 `--spinpol` alone is enough; a single stderr note records
    /// when the bundled table is what got used.
    fn spin_polarization_options(&self) -> Result<SpinPolarizationOptions> {
        if self.spinpol {
            let source = resolve_spin_param_source(self.spin_param_path.as_deref());
            if source == SpinParamSource::Bundled {
                eprintln!(
                    "note: using the bundled spGFN2 spin constants (data/param_spin_gfn2.txt, \
transcribed from tblite src/tblite/data/spin.f90 @ 6617517, LGPL-3.0-or-later); \
override with --spin-param FILE or GFN2_SPIN_PARAM"
                );
            }
            Ok(SpinPolarizationOptions {
                enabled: true,
                parameters: SpinPolarizationParameters::load(self.spin_param_path.as_deref())?,
            })
        } else {
            Ok(SpinPolarizationOptions::default())
        }
    }

    /// Parse the argument list. `Ok(None)` means the usage text was printed
    /// (empty argument list or `-h`/`--help`) and the caller should exit with 0.
    fn parse(args: Vec<String>) -> Result<Option<Self>> {
        // `--licenses` prints every licence and attribution notice compiled
        // into this binary (see `crate::licenses`) and exits like `--help`.
        if args.iter().any(|a| a == "--licenses" || a == "--third-party-licenses") {
            crate::licenses::print_licenses();
            return Ok(None);
        }
        if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
            print_usage();
            return Ok(None);
        }
        // Whether `--dc`/`--no-dc` was given at all, and whether any `--dc-*`
        // tuning flag was: a tuning flag with the feature off is a silently
        // ignored request, which the flag audit makes an error.
        let mut dc_set = false;
        let mut dc_tuning = false;
        let tda_defaults = TdaOptions::default();
        let electronic_defaults = ElectronicOptions::default();
        let mut cli = Cli {
            param_path: String::new(),
            xyz_path: String::new(),
            charges_path: None,
            multipoles_path: None,
            lattice: None,
            periodic: None,
            cutoff: None,
            repulsion_cutoff: None,
            scc_cutoff: None,
            cn_cutoff: None,
            cn_smoothing: None,
            integral_cutoff: None,
            integral_screening: 1.0e-14,
            d4_cutoff: None,
            d4_cn_cutoff: None,
            d4_atm_cutoff: None,
            d4_smoothing: None,
            d4_atm_smoothing: None,
            d4_atm_workers: 0,
            aes_cutoff: None,
            ewald_accuracy: None,
            ewald_alpha: None,
            ewald_recip_cutoff: None,
            ewald_real_cutoff: None,
            charged_pbc: ChargedCellTreatment::Reject,
            ewald_boundary: ElectrostaticBoundary::Conducting,
            angstrom: true,
            wrap: false,
            electronic: false,
            charge: 0.0,
            unpaired_electrons: None,
            spinpol: false,
            no_spinpol: false,
            spin_param_path: None,
            max_scf: DEFAULT_MAX_SCF,
            scf_tol: DEFAULT_SCF_TOLERANCE,
            mix: 0.35,
            nprim: AUTO_NPRIM,
            eigen_tol: 1.0e-12,
            // GFN2 reference (xtb/tblite) default electronic temperature.
            etemp: 300.0,
            q4: 0.0,
            no_cn_hamiltonian: false,
            no_d4: false,
            // The native Rust D4 reference route is the only one left in this build,
            // so it is on by default; --no-native-d4-reference opts out.
            allow_native_d4: true,
            no_d4_atm: false,
            no_aes_scf: false,
            kgrid: None,
            kshift: false,
            kpoint_trs: false,
            ln_xtb: false,
            ln_xtb_param: String::new(),
            scf_accelerator: crate::SccAccelerator::default(),
            pme_grid: None,
            pme_order: 2,
            tda: false,
            tda_states: 5,
            td_spin_adaptation: TdaSpinAdaptation::SpinConserving,
            td_davidson_tol: tda_defaults.davidson_tol,
            td_max_davidson_iter: tda_defaults.max_davidson_iter,
            td_guess_multiplier: tda_defaults.n_guess_multiplier,
            cphf_tol: None,
            cphf_max_iter: 200,
            td_gradient_state: None,
            opt_excited_state: None,
            sp_gfn2: false,
            sp_weight: 0.0,
            gradients: false,
            stress: false,
            gradient_scf_tol: 1.0e-8,
            gradient_polish: 2,
            optimize: false,
            opt_max_iter: 200,
            opt_grad_tol: 1.0e-4,
            opt_history: 8,
            opt_initial_step: 1.0,
            opt_max_step: 0.25,
            opt_min_step: 1.0e-6,
            opt_armijo: 1.0e-4,
            opt_max_line_search: 20,
            opt_output: String::new(),
            opt_traj: String::new(),
            opt_trace: String::new(),
            opt_project_translation: true,
            opt_cell: CellRelaxation::Fixed,
            opt_stress_tol: 1.0e-6,
            hessian: false,
            hessian_out: String::new(),
            hessian_fd: false,
            hessian_fd_step: 1.0e-4,
            hessian_mode: HessianMode::Analytic,
            qpoint: None,
            modes: false,
            scc_ladder: true,
            scc_search: false,
            stability: false,
            scc_trace: String::new(),
            kerker_beta: 0.0,
            scc_preset: CliSccPreset::default(),
            orbitals: false,
            orbital_coefficients: false,
            molden_out: String::new(),
            check_element_coverage: false,
            nn_weights: String::new(),
            nn_fallback: true,
            d4_eeqbc: false,
            experimental_lc: false,
            lc_omega: 0.3,
            lc_exx_sr: 0.0,
            lc_exx_lr: 1.0,
            lc_exchange_full: false,
            lc_one_center_d: OneCenterDMode::Off,
            lc_diagnostics: false,
            dc_enabled: false,
            // Track the library default rather than a second literal.
            dc_buffer_radius: electronic_defaults.dc_buffer_radius,
            dc_core_atoms: None,
            dc_fragments: None,
        };
        let mut charge_set = false;
        let mut nn_fallback_set = false;
        let mut i = 0usize;
        while i < args.len() {
            match args[i].as_str() {
                "--param" => {
                    i += 1;
                    cli.param_path = take_arg(&args, i, "--param")?;
                }
                "--xyz" => {
                    i += 1;
                    cli.xyz_path = take_arg(&args, i, "--xyz")?;
                }
                "--charges" => {
                    i += 1;
                    cli.charges_path = Some(take_arg(&args, i, "--charges")?);
                }
                "--multipoles" => {
                    i += 1;
                    cli.multipoles_path = Some(take_arg(&args, i, "--multipoles")?);
                }
                "--electronic" => cli.electronic = true,
                "--experimental-corrections" | "--experimental" => {
                    // Calibrated experimental-corrections preset (v0.4.4 uniform MOR41-fit
                    // optimum): EEQ-BC D4 + LC range-separated exchange + OFX d-only + q4.
                    // Applied in place, so individual flags given AFTER this override the
                    // matching preset value.
                    use crate::experimental_corrections as ec;
                    cli.d4_eeqbc = true;
                    cli.experimental_lc = true;
                    cli.lc_omega = ec::OMEGA;
                    cli.lc_exx_sr = ec::EXX_SHORT_RANGE;
                    cli.lc_exx_lr = ec::EXX_LONG_RANGE;
                    cli.lc_one_center_d = ec::ONE_CENTER_D;
                    cli.q4 = ec::FOURTH_ORDER_C;
                }
                "--d4-eeqbc" | "--d4-charge-source-eeqbc" => cli.d4_eeqbc = true,
                "--experimental-lc" => cli.experimental_lc = true,
                "--lc-omega" => {
                    i += 1;
                    cli.lc_omega = parse_f64(&take_arg(&args, i, "--lc-omega")?, "--lc-omega")?;
                }
                "--lc-exx-sr" => {
                    i += 1;
                    cli.lc_exx_sr = parse_f64(&take_arg(&args, i, "--lc-exx-sr")?, "--lc-exx-sr")?;
                }
                "--lc-exx-lr" => {
                    i += 1;
                    cli.lc_exx_lr = parse_f64(&take_arg(&args, i, "--lc-exx-lr")?, "--lc-exx-lr")?;
                }
                "--lc-exchange-density" => {
                    i += 1;
                    let v = take_arg(&args, i, "--lc-exchange-density")?;
                    cli.lc_exchange_full = match v.as_str() {
                        "full" => true,
                        "fluctuation" => false,
                        _ => {
                            return Err(Gfn2Error::InvalidInput(format!(
                                "--lc-exchange-density must be fluctuation|full, got {v}"
                            )))
                        }
                    };
                }
                "--lc-one-center-d" => {
                    i += 1;
                    let v = take_arg(&args, i, "--lc-one-center-d")?;
                    cli.lc_one_center_d = match v.as_str() {
                        "off" => OneCenterDMode::Off,
                        "orbital-only" => OneCenterDMode::OrbitalOnlyJK,
                        "d-only" => OneCenterDMode::DOnlyJk,
                        _ => {
                            return Err(Gfn2Error::InvalidInput(format!(
                                "--lc-one-center-d must be off|orbital-only|d-only, got {v}"
                            )))
                        }
                    };
                }
                "--lc-diagnostics" => cli.lc_diagnostics = true,
                "--check-elements"
                | "--check-element-coverage"
                | "--element-coverage"
                | "--audit-elements"
                | "--check-h-rn"
                | "--audit-h-rn" => cli.check_element_coverage = true,
                "--charge" => {
                    i += 1;
                    cli.charge = parse_f64(&take_arg(&args, i, "--charge")?, "--charge")?;
                    charge_set = true;
                }
                "-c" | "--chrg" => {
                    i += 1;
                    cli.charge = take_arg(&args, i, "--chrg")?.parse::<i32>().map_err(|_| {
                        Gfn2Error::InvalidInput(
                            "--chrg must be an integer formal charge".to_string(),
                        )
                    })? as f64;
                    charge_set = true;
                }
                "-u" | "--uhf" => {
                    i += 1;
                    let val = parse_usize(&take_arg(&args, i, "--uhf")?, "--uhf")?;
                    set_unpaired(&mut cli.unpaired_electrons, val, "--uhf")?;
                }
                "--spin-multiplicity" | "--multiplicity" | "--mult" => {
                    i += 1;
                    let mult =
                        parse_usize(&take_arg(&args, i, "--multiplicity")?, "--multiplicity")?;
                    if mult == 0 {
                        return Err(Gfn2Error::InvalidInput(
                            "spin multiplicity must be >= 1".to_string(),
                        ));
                    }
                    set_unpaired(&mut cli.unpaired_electrons, mult - 1, "--multiplicity")?;
                }
                "--spinpol" | "--spin-polarized" => cli.spinpol = true,
                "--no-spinpol" | "--no-spin-polarized" | "--restricted-open-shell" => {
                    cli.no_spinpol = true
                }
                "--spin-param" | "--spin-params" | "--spinpol-param" => {
                    i += 1;
                    cli.spin_param_path = Some(take_arg(&args, i, "--spin-param")?);
                }
                "--max-scf" => {
                    i += 1;
                    cli.max_scf = parse_usize(&take_arg(&args, i, "--max-scf")?, "--max-scf")?;
                }
                "--scf-tol" => {
                    i += 1;
                    cli.scf_tol = parse_f64(&take_arg(&args, i, "--scf-tol")?, "--scf-tol")?;
                }
                "--mix" => {
                    i += 1;
                    cli.mix = parse_f64(&take_arg(&args, i, "--mix")?, "--mix")?;
                }
                "--nprim" => {
                    i += 1;
                    cli.nprim = parse_usize(&take_arg(&args, i, "--nprim")?, "--nprim")?;
                }
                "--eigen-tol" => {
                    i += 1;
                    cli.eigen_tol = parse_f64(&take_arg(&args, i, "--eigen-tol")?, "--eigen-tol")?;
                }
                "--etemp" => {
                    i += 1;
                    cli.etemp = parse_f64(&take_arg(&args, i, "--etemp")?, "--etemp")?;
                }
                "--q4" | "--fourth-order" => {
                    // Experimental on-site 4th-order charge term coefficient C.
                    // gamma4_shell = C * kappa^2 / eta (parameter-free quartic).
                    // Drives the ElectronicOptions field (the GFN2_FOURTH_ORDER_C
                    // env var still overrides it at runtime if set).
                    i += 1;
                    cli.q4 = parse_f64(&take_arg(&args, i, "--q4")?, "--q4")?;
                }
                "--no-cn-hamiltonian" => cli.no_cn_hamiltonian = true,
                "--no-d4" => cli.no_d4 = true,
                // Accepted no-op alias: the native D4 reference route is now the
                // default, so asking for it explicitly changes nothing.
                "--allow-native-d4" => cli.allow_native_d4 = true,
                "--no-native-d4-reference" | "--no-allow-native-d4" => {
                    cli.allow_native_d4 = false
                }
                "--no-d4-atm" | "--no-d4-threebody" | "--no-d4-three-body" | "--no-d4-3body" => {
                    cli.no_d4_atm = true
                }
                "--no-aes-scf" => cli.no_aes_scf = true,
                "--cutoff" => {
                    i += 1;
                    cli.cutoff = Some(parse_f64(&take_arg(&args, i, "--cutoff")?, "--cutoff")?);
                }
                "--repulsion-cutoff" => {
                    i += 1;
                    cli.repulsion_cutoff = Some(parse_f64(
                        &take_arg(&args, i, "--repulsion-cutoff")?,
                        "--repulsion-cutoff",
                    )?);
                }
                "--scc-cutoff" => {
                    i += 1;
                    cli.scc_cutoff = Some(parse_f64(
                        &take_arg(&args, i, "--scc-cutoff")?,
                        "--scc-cutoff",
                    )?);
                }
                "--cn-cutoff" => {
                    i += 1;
                    cli.cn_cutoff = Some(parse_f64(
                        &take_arg(&args, i, "--cn-cutoff")?,
                        "--cn-cutoff",
                    )?);
                }
                "--cn-smoothing" | "--cn-switch-width" => {
                    i += 1;
                    cli.cn_smoothing = Some(parse_f64(
                        &take_arg(&args, i, "--cn-smoothing")?,
                        "--cn-smoothing",
                    )?);
                }
                "--integral-cutoff" | "--ao-cutoff" => {
                    i += 1;
                    cli.integral_cutoff = Some(parse_f64(
                        &take_arg(&args, i, "--integral-cutoff")?,
                        "--integral-cutoff",
                    )?);
                }
                "--integral-screening" | "--integral-screen" | "--ao-screen" => {
                    i += 1;
                    cli.integral_screening = parse_f64(
                        &take_arg(&args, i, "--integral-screening")?,
                        "--integral-screening",
                    )?;
                }
                "--no-integral-screening" | "--no-ao-screen" => cli.integral_screening = 0.0,
                "--d4-cutoff" => {
                    i += 1;
                    cli.d4_cutoff = Some(parse_f64(
                        &take_arg(&args, i, "--d4-cutoff")?,
                        "--d4-cutoff",
                    )?);
                }
                "--d4-cn-cutoff" => {
                    i += 1;
                    cli.d4_cn_cutoff = Some(parse_f64(
                        &take_arg(&args, i, "--d4-cn-cutoff")?,
                        "--d4-cn-cutoff",
                    )?);
                }
                "--d4-atm-cutoff"
                | "--d4-threebody-cutoff"
                | "--d4-three-body-cutoff"
                | "--d4-3body-cutoff" => {
                    i += 1;
                    cli.d4_atm_cutoff = Some(parse_f64(
                        &take_arg(&args, i, "--d4-atm-cutoff")?,
                        "--d4-atm-cutoff",
                    )?);
                }
                "--d4-smoothing" | "--d4-taper-width" | "--d4-switch-width" => {
                    i += 1;
                    cli.d4_smoothing = Some(parse_f64(
                        &take_arg(&args, i, "--d4-smoothing")?,
                        "--d4-smoothing",
                    )?);
                }
                "--d4-atm-smoothing" => {
                    i += 1;
                    cli.d4_atm_smoothing = Some(parse_f64(
                        &take_arg(&args, i, "--d4-atm-smoothing")?,
                        "--d4-atm-smoothing",
                    )?);
                }
                "--d4-atm-workers" | "--d4-workers" => {
                    i += 1;
                    cli.d4_atm_workers =
                        parse_usize(&take_arg(&args, i, "--d4-atm-workers")?, "--d4-atm-workers")?;
                }
                "--d4-reference" | "--d4-pairwise-reference" | "--d4-properties-reference" => {
                    return Err(Gfn2Error::InvalidInput(
                        "external D4 reference routes are removed; native D4 is used".to_string(),
                    ));
                }
                "--reference-charges" | "--reference-moments" | "--reference-multipoles" => {
                    return Err(Gfn2Error::InvalidInput(
                        "external reference diagnostics are removed in the native-only build"
                            .to_string(),
                    ));
                }
                "--aes-cutoff" => {
                    i += 1;
                    cli.aes_cutoff = Some(parse_f64(
                        &take_arg(&args, i, "--aes-cutoff")?,
                        "--aes-cutoff",
                    )?);
                }
                "--ewald-accuracy" => {
                    i += 1;
                    cli.ewald_accuracy = Some(parse_f64(
                        &take_arg(&args, i, "--ewald-accuracy")?,
                        "--ewald-accuracy",
                    )?);
                }
                "--ewald-alpha" => {
                    i += 1;
                    cli.ewald_alpha = Some(parse_f64(
                        &take_arg(&args, i, "--ewald-alpha")?,
                        "--ewald-alpha",
                    )?);
                }
                "--ewald-real-cutoff" => {
                    i += 1;
                    cli.ewald_real_cutoff = Some(parse_f64(
                        &take_arg(&args, i, "--ewald-real-cutoff")?,
                        "--ewald-real-cutoff",
                    )?);
                }
                "--ewald-recip-cutoff" => {
                    i += 1;
                    cli.ewald_recip_cutoff = Some(parse_f64(
                        &take_arg(&args, i, "--ewald-recip-cutoff")?,
                        "--ewald-recip-cutoff",
                    )?);
                }
                "--charged-pbc" => {
                    i += 1;
                    cli.charged_pbc = parse_charged_pbc(&take_arg(&args, i, "--charged-pbc")?)?;
                }
                "--ewald-boundary" => {
                    i += 1;
                    cli.ewald_boundary =
                        parse_ewald_boundary(&take_arg(&args, i, "--ewald-boundary")?)?;
                }
                "--kgrid" => {
                    if i + 3 >= args.len() {
                        return Err(Gfn2Error::InvalidInput(
                            "--kgrid needs 3 integers".to_string(),
                        ));
                    }
                    cli.kgrid = Some([
                        parse_usize(&args[i + 1], "--kgrid")?,
                        parse_usize(&args[i + 2], "--kgrid")?,
                        parse_usize(&args[i + 3], "--kgrid")?,
                    ]);
                    i += 3;
                }
                "--kshift" => cli.kshift = true,
                "--kpoint-trs" => cli.kpoint_trs = true,
                "--modes" | "--normal-modes" | "--eigenvectors" => cli.modes = true,
                "--no-scc-ladder" => cli.scc_ladder = false,
                "--scc-ladder" => cli.scc_ladder = true,
                "--scc-search" => {
                    cli.scc_search = true;
                    cli.scc_ladder = true;
                }
                "--stability" | "--stability-analysis" => {
                    cli.stability = true;
                    cli.electronic = true;
                }
                "--scc-trace" | "--scf-trace" => {
                    i += 1;
                    cli.scc_trace = take_arg(&args, i, "--scc-trace")?;
                    cli.electronic = true;
                }
                "--scc-preset" | "--scf-preset" => {
                    i += 1;
                    cli.scc_preset = CliSccPreset::parse(&take_arg(&args, i, "--scc-preset")?)?;
                    cli.electronic = true;
                }
                "--kerker-beta" | "--kerker" => {
                    i += 1;
                    cli.kerker_beta =
                        parse_f64(&take_arg(&args, i, "--kerker-beta")?, "--kerker-beta")?;
                    if !(cli.kerker_beta.is_finite() && cli.kerker_beta >= 0.0) {
                        return Err(Gfn2Error::InvalidInput(
                            "--kerker-beta must be finite and non-negative (0 turns it off)"
                                .to_string(),
                        ));
                    }
                    cli.electronic = true;
                }
                "--orbitals" | "--print-orbitals" => {
                    cli.orbitals = true;
                    cli.electronic = true;
                }
                "--orbital-coefficients" | "--orbitals-coefficients" => {
                    cli.orbital_coefficients = true;
                    cli.orbitals = true;
                    cli.electronic = true;
                }
                "--qpoint" | "--phonon-q" => {
                    if i + 3 >= args.len() {
                        return Err(Gfn2Error::InvalidInput(
                            "--qpoint needs 3 fractional coordinates".to_string(),
                        ));
                    }
                    cli.qpoint = Some([
                        parse_f64(&args[i + 1], "--qpoint")?,
                        parse_f64(&args[i + 2], "--qpoint")?,
                        parse_f64(&args[i + 3], "--qpoint")?,
                    ]);
                    i += 3;
                }
                "--ln-xtb" | "--lnxtb" => cli.ln_xtb = true,
                "--ln-xtb-param" | "--lnxtb-param" => {
                    // `take_arg` reads args[i], so advance FIRST - the same
                    // order every other value-taking flag here uses.
                    i += 1;
                    cli.ln_xtb_param = take_arg(&args, i, "--ln-xtb-param")?;
                    cli.ln_xtb = true;
                }
                "--scf-accel" | "--scf-accelerator" => {
                    let value = args.get(i + 1).ok_or_else(|| {
                        Gfn2Error::InvalidInput("--scf-accel needs a value".to_string())
                    })?;
                    cli.scf_accelerator = crate::SccAccelerator::parse(value)?;
                    i += 1;
                }
                // EXPERIMENTAL divide-and-conquer SCC. `--dc` implies
                // `--electronic` the same way `--tda` does: the DC options are
                // only read on the electronic path.
                "--dc" | "--divide-and-conquer" => {
                    // Bare `--dc` turns it on; `--dc on|off` says so
                    // explicitly, which a script that builds its argument list
                    // from a config needs.
                    match args.get(i + 1).map(String::as_str) {
                        Some("on") | Some("true") | Some("yes") => {
                            cli.dc_enabled = true;
                            i += 1;
                        }
                        Some("off") | Some("false") | Some("no") => {
                            cli.dc_enabled = false;
                            i += 1;
                        }
                        _ => cli.dc_enabled = true,
                    }
                    if cli.dc_enabled {
                        cli.electronic = true;
                    }
                    dc_set = true;
                }
                "--no-dc" | "--no-divide-and-conquer" => {
                    cli.dc_enabled = false;
                    dc_set = true;
                }
                "--dc-buffer-radius" | "--dc-buffer" => {
                    i += 1;
                    cli.dc_buffer_radius = parse_f64(
                        &take_arg(&args, i, "--dc-buffer-radius")?,
                        "--dc-buffer-radius",
                    )?;
                    dc_tuning = true;
                }
                "--dc-core-atoms" | "--dc-target-core-atoms" => {
                    i += 1;
                    cli.dc_core_atoms = Some(parse_usize(
                        &take_arg(&args, i, "--dc-core-atoms")?,
                        "--dc-core-atoms",
                    )?);
                    dc_tuning = true;
                }
                "--dc-fragments" => {
                    i += 1;
                    cli.dc_fragments =
                        Some(parse_dc_fragments(&take_arg(&args, i, "--dc-fragments")?)?);
                    dc_tuning = true;
                }
                "--pme-grid" => {
                    if i + 3 >= args.len() {
                        return Err(Gfn2Error::InvalidInput(
                            "--pme-grid needs 3 integers".to_string(),
                        ));
                    }
                    cli.pme_grid = Some([
                        parse_usize(&args[i + 1], "--pme-grid")?,
                        parse_usize(&args[i + 2], "--pme-grid")?,
                        parse_usize(&args[i + 3], "--pme-grid")?,
                    ]);
                    i += 3;
                }
                "--pme-order" => {
                    i += 1;
                    let order = parse_usize(&take_arg(&args, i, "--pme-order")?, "--pme-order")?;
                    if !matches!(order, 2 | 4 | 6) {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "--pme-order must be 2, 4 or 6 (got {order})"
                        )));
                    }
                    cli.pme_order = order;
                }
                "--tda" | "--tda-gfn2" | "--td-gfn2" => {
                    cli.tda = true;
                    cli.electronic = true;
                }
                "--tda-states" | "--td-gfn2-states" | "--nstates" => {
                    i += 1;
                    cli.tda_states =
                        parse_usize(&take_arg(&args, i, "--tda-states")?, "--tda-states")?;
                    cli.tda = true;
                    cli.electronic = true;
                }
                "--td-spin" | "--td-gfn2-spin" | "--td-spin-adaptation" => {
                    i += 1;
                    cli.td_spin_adaptation =
                        take_arg(&args, i, "--td-spin")?.parse::<TdaSpinAdaptation>()?;
                    cli.tda = true;
                    cli.electronic = true;
                }
                "--td-davidson-tol" | "--tda-davidson-tol" => {
                    i += 1;
                    cli.td_davidson_tol = parse_f64(
                        &take_arg(&args, i, "--td-davidson-tol")?,
                        "--td-davidson-tol",
                    )?;
                }
                "--td-max-davidson-iter" | "--tda-max-davidson-iter" => {
                    i += 1;
                    cli.td_max_davidson_iter = parse_usize(
                        &take_arg(&args, i, "--td-max-davidson-iter")?,
                        "--td-max-davidson-iter",
                    )?;
                }
                "--td-guess-multiplier" | "--tda-guess-multiplier" => {
                    i += 1;
                    cli.td_guess_multiplier = parse_usize(
                        &take_arg(&args, i, "--td-guess-multiplier")?,
                        "--td-guess-multiplier",
                    )?;
                }
                "--cphf-tol" => {
                    i += 1;
                    cli.cphf_tol = Some(parse_f64(
                        &take_arg(&args, i, "--cphf-tol")?,
                        "--cphf-tol",
                    )?);
                }
                "--cphf-max-iter" => {
                    i += 1;
                    cli.cphf_max_iter =
                        parse_usize(&take_arg(&args, i, "--cphf-max-iter")?, "--cphf-max-iter")?;
                }
                "--td-gfn2-gradient-state" => {
                    i += 1;
                    let state = parse_usize(
                        &take_arg(&args, i, "--td-gfn2-gradient-state")?,
                        "--td-gfn2-gradient-state",
                    )?;
                    if state == 0 {
                        return Err(Gfn2Error::InvalidInput(
                            "--td-gfn2-gradient-state is 1-based and must be positive".to_string(),
                        ));
                    }
                    cli.td_gradient_state = Some(state - 1);
                    cli.tda = true;
                    cli.electronic = true;
                }
                "--opt-excited-state" | "--opt-state" | "--optimize-excited-state" => {
                    i += 1;
                    let state = parse_usize(
                        &take_arg(&args, i, "--opt-excited-state")?,
                        "--opt-excited-state",
                    )?;
                    if state == 0 {
                        return Err(Gfn2Error::InvalidInput(
                            "--opt-excited-state is 1-based and must be positive".to_string(),
                        ));
                    }
                    cli.opt_excited_state = Some(state - 1);
                    cli.optimize = true;
                    cli.tda = true;
                    cli.electronic = true;
                }
                "--sp-gfn2" | "--spgfn2" | "--spin-projection" => {
                    cli.sp_gfn2 = true;
                    cli.electronic = true;
                }
                "--sp-weight" | "--spin-projection-weight" => {
                    i += 1;
                    cli.sp_weight = parse_f64(&take_arg(&args, i, "--sp-weight")?, "--sp-weight")?;
                    cli.sp_gfn2 = true;
                    cli.electronic = true;
                }
                // Implies --electronic. There is no other gradient: without
                // it the run fell through to the fixed-charge path and printed
                // a repulsion-only energy and NO gradient at all, silently.
                // Every other output flag (--orbitals, --stability, --molden,
                // --hessian) already implies it; this one was the exception.
                "--gradients" | "--gradient" | "--grad" => {
                    cli.gradients = true;
                    cli.electronic = true;
                }
                "--stress" | "--grad-stress" | "--gradient-stress" => {
                    cli.gradients = true;
                    cli.electronic = true;
                    cli.stress = true;
                }
                "--no-stress" | "--no-grad-stress" => cli.stress = false,
                "--optimize" | "--opt" | "--lbfgs" | "--native-optimize" => {
                    cli.optimize = true;
                    cli.electronic = true;
                    cli.gradients = true;
                }
                "--opt-max-iter" | "--max-opt-iter" => {
                    i += 1;
                    cli.opt_max_iter =
                        parse_usize(&take_arg(&args, i, "--opt-max-iter")?, "--opt-max-iter")?;
                    cli.optimize = true;
                    cli.electronic = true;
                    cli.gradients = true;
                }
                "--opt-grad-tol" | "--opt-fmax" => {
                    i += 1;
                    cli.opt_grad_tol =
                        parse_f64(&take_arg(&args, i, "--opt-grad-tol")?, "--opt-grad-tol")?;
                    cli.optimize = true;
                    cli.electronic = true;
                    cli.gradients = true;
                }
                "--opt-history" | "--lbfgs-history" => {
                    i += 1;
                    cli.opt_history =
                        parse_usize(&take_arg(&args, i, "--opt-history")?, "--opt-history")?;
                }
                "--opt-initial-step" => {
                    i += 1;
                    cli.opt_initial_step = parse_f64(
                        &take_arg(&args, i, "--opt-initial-step")?,
                        "--opt-initial-step",
                    )?;
                }
                "--opt-max-step" | "--max-displacement" => {
                    i += 1;
                    cli.opt_max_step =
                        parse_f64(&take_arg(&args, i, "--opt-max-step")?, "--opt-max-step")?;
                }
                "--opt-min-step" => {
                    i += 1;
                    cli.opt_min_step =
                        parse_f64(&take_arg(&args, i, "--opt-min-step")?, "--opt-min-step")?;
                }
                "--opt-armijo" => {
                    i += 1;
                    cli.opt_armijo =
                        parse_f64(&take_arg(&args, i, "--opt-armijo")?, "--opt-armijo")?;
                }
                "--opt-max-line-search" => {
                    i += 1;
                    cli.opt_max_line_search = parse_usize(
                        &take_arg(&args, i, "--opt-max-line-search")?,
                        "--opt-max-line-search",
                    )?;
                }
                "--opt-output" | "--opt-out" => {
                    i += 1;
                    cli.opt_output = take_arg(&args, i, "--opt-output")?;
                }
                "--opt-traj" | "--opt-trajectory" => {
                    i += 1;
                    cli.opt_traj = take_arg(&args, i, "--opt-traj")?;
                }
                "--no-opt-traj" | "--no-trajectory" => {
                    cli.opt_traj = "-".to_string();
                }
                "--opt-trace" => {
                    i += 1;
                    cli.opt_trace = take_arg(&args, i, "--opt-trace")?;
                }
                "--hessian" | "--freq" | "--frequencies" => {
                    cli.hessian = true;
                    cli.electronic = true;
                }
                "--hessian-out" => {
                    i += 1;
                    cli.hessian_out = take_arg(&args, i, "--hessian-out")?;
                }
                "--hessian-fd-step" => {
                    i += 1;
                    cli.hessian_fd_step = parse_f64(
                        &take_arg(&args, i, "--hessian-fd-step")?,
                        "--hessian-fd-step",
                    )?;
                }
                "--hessian-mode" => {
                    i += 1;
                    cli.hessian_mode = parse_hessian_mode(&take_arg(&args, i, "--hessian-mode")?)?;
                }
                "--hessian-fd" | "--hessian-validate" => {
                    cli.hessian = true;
                    cli.electronic = true;
                    cli.hessian_fd = true;
                }
                "--molden" => {
                    i += 1;
                    cli.molden_out = take_arg(&args, i, "--molden")?;
                    cli.electronic = true;
                }
                "--nn-weights" | "--nn-xtb" => {
                    // EXPERIMENTAL NN-xTB single point with a trained `.gfn2nn`
                    // model; implies --electronic (the NN path *is* the SCC path).
                    i += 1;
                    cli.nn_weights = take_arg(&args, i, "--nn-weights")?;
                    cli.electronic = true;
                }
                "--nn-fallback" => {
                    i += 1;
                    let v = take_arg(&args, i, "--nn-fallback")?;
                    cli.nn_fallback = match v.as_str() {
                        "on" => true,
                        "off" => false,
                        _ => {
                            return Err(Gfn2Error::InvalidInput(format!(
                                "--nn-fallback must be on|off, got {v}"
                            )))
                        }
                    };
                    nn_fallback_set = true;
                }
                "--no-opt-project-translation" => cli.opt_project_translation = false,
                "--opt-cell" | "--relax-cell" => {
                    i += 1;
                    cli.opt_cell = CellRelaxation::parse(&take_arg(&args, i, "--opt-cell")?)?;
                    if cli.opt_cell != CellRelaxation::Fixed {
                        cli.optimize = true;
                    }
                }
                "--opt-stress-tol" => {
                    i += 1;
                    cli.opt_stress_tol = parse_f64(
                        &take_arg(&args, i, "--opt-stress-tol")?,
                        "--opt-stress-tol",
                    )?;
                }
                "--gradient-scf-tol" => {
                    i += 1;
                    cli.gradient_scf_tol = parse_f64(
                        &take_arg(&args, i, "--gradient-scf-tol")?,
                        "--gradient-scf-tol",
                    )?;
                }
                "--gradient-polish" => {
                    i += 1;
                    cli.gradient_polish = parse_usize(
                        &take_arg(&args, i, "--gradient-polish")?,
                        "--gradient-polish",
                    )?;
                }
                "--native-fixed-density-gradient"
                | "--native-classical-gradient"
                | "--fixed-density-gradient" => {
                    return Err(Gfn2Error::InvalidInput("fixed-density gradient mode was removed; use --gradients for the native Rust SCF analytical gradient".to_string()));
                }
                "--reference-gradients" => {
                    return Err(Gfn2Error::InvalidInput("external reference gradient routes are removed; use --gradients for the native Rust analytical gradient".to_string()));
                }
                "--reference-accuracy" | "--spin-scale" => {
                    return Err(Gfn2Error::InvalidInput(
                        "external reference options are not accepted in the native-only build"
                            .to_string(),
                    ));
                }
                "--angstrom" => cli.angstrom = true,
                "--bohr" => cli.angstrom = false,
                "--wrap" => cli.wrap = true,
                "--periodic" | "--pbc" => {
                    i += 1;
                    cli.periodic = Some(parse_periodic(&take_arg(&args, i, "--periodic")?)?);
                }
                "--lattice" => {
                    if i + 9 >= args.len() {
                        return Err(Gfn2Error::InvalidInput(
                            "--lattice needs 9 numbers".to_string(),
                        ));
                    }
                    let mut v = [0.0; 9];
                    for k in 0..9 {
                        v[k] = parse_f64(&args[i + 1 + k], "--lattice")?;
                    }
                    cli.lattice = Some(Mat3::from_columns(
                        Vec3::new(v[0], v[1], v[2]),
                        Vec3::new(v[3], v[4], v[5]),
                        Vec3::new(v[6], v[7], v[8]),
                    ));
                    i += 9;
                }
                "--cell" => {
                    if i + 6 >= args.len() {
                        return Err(Gfn2Error::InvalidInput(
                            "--cell needs 6 numbers".to_string(),
                        ));
                    }
                    let mut v = [0.0; 6];
                    for k in 0..6 {
                        v[k] = parse_f64(&args[i + 1 + k], "--cell")?;
                    }
                    cli.lattice = Some(
                        Lattice::from_lengths_angles(
                            v[0],
                            v[1],
                            v[2],
                            v[3],
                            v[4],
                            v[5],
                            cli.periodic.unwrap_or([true, true, true]),
                        )?
                        .cell,
                    );
                    i += 6;
                }
                other if !other.starts_with('-') && cli.param_path.is_empty() => {
                    cli.param_path = other.to_string()
                }
                other if !other.starts_with('-') && cli.xyz_path.is_empty() => {
                    cli.xyz_path = other.to_string()
                }
                other => {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "unknown argument: {other}"
                    )))
                }
            }
            i += 1;
        }
        if !charge_set {
            if let Some(file_charge) = read_optional_i32_file(".CHRG")? {
                cli.charge = file_charge as f64;
            }
        }
        if cli.unpaired_electrons.is_none() {
            if let Some(file_uhf) = read_optional_usize_file(".UHF")? {
                cli.unpaired_electrons = Some(file_uhf);
            }
        }
        if !cli.nn_weights.is_empty() {
            reject_unsupported_nn_combination(&cli)?;
        } else if nn_fallback_set {
            // A silently ignored flag is worse than a rejected one.
            return Err(Gfn2Error::InvalidInput(
                "--nn-fallback only applies to the NN-xTB path; pass --nn-weights FILE"
                    .to_string(),
            ));
        }
        if cli.spin_param_path.is_some() {
            cli.spinpol = true;
        }
        // The NN-xTB path is restricted-open-shell (uhf enters the network as a
        // global feature), so an open-shell NN run must not auto-enable the
        // spin-polarized SCC - that combination is rejected above.
        if !cli.no_spinpol && cli.unpaired_electrons.unwrap_or(0) > 0 && cli.nn_weights.is_empty() {
            cli.spinpol = true;
        }
        if cli.spinpol && cli.no_spinpol {
            return Err(Gfn2Error::InvalidInput(
                "--spinpol/--spin-param and --no-spinpol are mutually exclusive".to_string(),
            ));
        }
        // Since v0.5.0 the spin constants are bundled (data/param_spin_gfn2.txt),
        // so --spinpol no longer needs --spin-param; the file / GFN2_SPIN_PARAM
        // remain available as explicit overrides. Pass --no-spinpol to stay on
        // the restricted-open-shell occupation-only path.
        if !(cli.integral_screening.is_finite() && cli.integral_screening >= 0.0) {
            return Err(Gfn2Error::InvalidInput(
                "--integral-screening must be non-negative and finite".to_string(),
            ));
        }
        if !(cli.gradient_scf_tol.is_finite() && cli.gradient_scf_tol > 0.0) {
            return Err(Gfn2Error::InvalidInput(
                "--gradient-scf-tol must be positive and finite".to_string(),
            ));
        }
        if cli.gradient_polish == 0 {
            return Err(Gfn2Error::InvalidInput(
                "--gradient-polish must be positive".to_string(),
            ));
        }
        if cli.optimize {
            if !(cli.opt_grad_tol.is_finite() && cli.opt_grad_tol > 0.0) {
                return Err(Gfn2Error::InvalidInput(
                    "--opt-grad-tol must be positive and finite".to_string(),
                ));
            }
            if !(cli.opt_initial_step.is_finite() && cli.opt_initial_step > 0.0) {
                return Err(Gfn2Error::InvalidInput(
                    "--opt-initial-step must be positive and finite".to_string(),
                ));
            }
            if !(cli.opt_max_step.is_finite() && cli.opt_max_step > 0.0) {
                return Err(Gfn2Error::InvalidInput(
                    "--opt-max-step must be positive and finite".to_string(),
                ));
            }
            if !(cli.opt_min_step.is_finite() && cli.opt_min_step > 0.0) {
                return Err(Gfn2Error::InvalidInput(
                    "--opt-min-step must be positive and finite".to_string(),
                ));
            }
            if !(cli.opt_armijo.is_finite() && cli.opt_armijo > 0.0 && cli.opt_armijo < 1.0) {
                return Err(Gfn2Error::InvalidInput(
                    "--opt-armijo must be finite and in (0, 1)".to_string(),
                ));
            }
            if !(cli.opt_stress_tol.is_finite() && cli.opt_stress_tol > 0.0) {
                return Err(Gfn2Error::InvalidInput(
                    "--opt-stress-tol must be positive and finite".to_string(),
                ));
            }
            if cli.opt_cell != CellRelaxation::Fixed && cli.opt_excited_state.is_some() {
                return Err(Gfn2Error::InvalidInput(
                    "--opt-cell cannot be combined with --opt-excited-state: the analytic \
                     excited-state gradient has no stress counterpart, so there is nothing to \
                     relax the cell against"
                        .to_string(),
                ));
            }
            if cli.opt_max_line_search == 0 {
                return Err(Gfn2Error::InvalidInput(
                    "--opt-max-line-search must be positive".to_string(),
                ));
            }
        }
        if cli.tda && cli.tda_states == 0 {
            return Err(Gfn2Error::InvalidInput(
                "--tda-states must be positive".to_string(),
            ));
        }
        if !(cli.td_davidson_tol.is_finite() && cli.td_davidson_tol > 0.0) {
            return Err(Gfn2Error::InvalidInput(
                "--td-davidson-tol must be positive and finite".to_string(),
            ));
        }
        if cli.td_max_davidson_iter == 0 {
            return Err(Gfn2Error::InvalidInput(
                "--td-max-davidson-iter must be positive".to_string(),
            ));
        }
        if cli.td_guess_multiplier == 0 {
            return Err(Gfn2Error::InvalidInput(
                "--td-guess-multiplier must be positive".to_string(),
            ));
        }
        if let Some(tol) = cli.cphf_tol {
            if !(tol.is_finite() && tol > 0.0) {
                return Err(Gfn2Error::InvalidInput(
                    "--cphf-tol must be positive and finite".to_string(),
                ));
            }
        }
        if cli.cphf_max_iter == 0 {
            return Err(Gfn2Error::InvalidInput(
                "--cphf-max-iter must be positive".to_string(),
            ));
        }
        if !(cli.hessian_fd_step.is_finite() && cli.hessian_fd_step > 0.0) {
            return Err(Gfn2Error::InvalidInput(
                "--hessian-fd-step must be positive and finite".to_string(),
            ));
        }
        if !cli.molden_out.is_empty() {
            // The Molden format has no place for Bloch phases, and the exported
            // MOs are recovered from the single Gamma-point Fock matrix.
            if let Some(mesh) = cli.kgrid {
                if mesh != [1, 1, 1] {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "--molden writes a Gamma-point wavefunction and cannot represent the \
                         k-point mesh --kgrid {} {} {}; drop --kgrid or use --kgrid 1 1 1",
                        mesh[0], mesh[1], mesh[2]
                    )));
                }
            }
            if cli.spinpol {
                // -u/--uhf switches --spinpol on by itself, so an open-shell
                // Molden export hits this without the user ever typing
                // --spinpol. Say how to get the export they wanted.
                let hint = if cli.unpaired_electrons.unwrap_or(0) > 0 {
                    " (-u/--uhf turned --spinpol on for you; add --no-spinpol to export the \
                     occupation-only open-shell wavefunction, whose two spins share one set of \
                     spatial orbitals)"
                } else {
                    ""
                };
                return Err(Gfn2Error::InvalidInput(format!(
                    "--molden does not support --spinpol: the spin-polarized path has different \
                     alpha/beta spatial orbitals, which this exporter cannot recover{hint}"
                )));
            }
            if cli.optimize || cli.hessian {
                return Err(Gfn2Error::InvalidInput(
                    "--molden writes the wavefunction of a single point; run it separately (for \
                     an optimization, on the optimized geometry) instead of combining it with \
                     --optimize/--hessian"
                        .to_string(),
                ));
            }
        }
        if let Some(state) = cli.td_gradient_state {
            cli.tda_states = cli.tda_states.max(state + 1);
        }
        if let Some(state) = cli.opt_excited_state {
            cli.tda_states = cli.tda_states.max(state + 1);
        }
        if cli.sp_gfn2 && !cli.sp_weight.is_finite() {
            return Err(Gfn2Error::InvalidInput(
                "--sp-weight must be finite".to_string(),
            ));
        }
        if cli.xyz_path.is_empty() && !cli.check_element_coverage {
            return Err(Gfn2Error::InvalidInput("missing --xyz".to_string()));
        }
        if dc_tuning && !cli.dc_enabled {
            return Err(Gfn2Error::InvalidInput(format!(
                "--dc-buffer-radius / --dc-core-atoms / --dc-fragments only mean something on \
                 the divide-and-conquer path, which is {}. Add --dc, or drop the tuning flag \
                 rather than have it silently ignored.",
                if dc_set { "switched off by --no-dc" } else { "off by default" }
            )));
        }
        // The DC density is validated for energies, gradients and stress
        // (`src/dc.rs` finite-difference tests) and for nothing else. Saying so
        // beats returning a Hessian or a spectrum built on a density whose
        // response terms nobody has checked.
        if cli.dc_enabled {
            for (requested, what) in [
                (cli.hessian, "--hessian/--freq"),
                (cli.tda, "--tda/--td-gfn2"),
                (!cli.molden_out.is_empty(), "--molden"),
                (cli.orbitals, "--orbitals"),
                (cli.stability, "--stability"),
            ] {
                if requested {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "{what} is not available on the EXPERIMENTAL divide-and-conquer density: \
                         its energy, gradient and stress are finite-difference validated, its \
                         response and orbital surfaces are not. Drop --dc for this run."
                    )));
                }
            }
        }
        if cli.qpoint.is_some() && !cli.hessian {
            return Err(Gfn2Error::InvalidInput(
                "--qpoint needs --freq/--hessian (the phonon frequencies at q are computed \
                 alongside the Gamma-point analysis)"
                    .to_string(),
            ));
        }
        Ok(Some(cli))
    }
}

fn run_lbfgs_cli(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    mut gradient_options: NativeAnalyticGradientOptions,
    cli: &Cli,
) -> Result<()> {
    // The optimizer turns the stress on itself when the cell is free; leaving
    // it off here keeps a fixed-cell run from paying for a tensor nobody reads.
    gradient_options.compute_stress = false;
    let options = LbfgsOptions {
        cell_relaxation: cli.opt_cell,
        stress_tolerance: cli.opt_stress_tol,
        max_iter: cli.opt_max_iter,
        gradient_tolerance: cli.opt_grad_tol,
        history_size: cli.opt_history,
        initial_step: cli.opt_initial_step,
        max_step: cli.opt_max_step,
        min_step: cli.opt_min_step,
        armijo: cli.opt_armijo,
        max_line_search: cli.opt_max_line_search,
        project_translation: cli.opt_project_translation,
        wrap_positions: cli.wrap,
        reuse_scf_guess: true,
    };
    // Derive discoverable default output paths from the input file stem so the
    // optimized geometry is always written even without an explicit --opt-output.
    let stem = std::path::Path::new(&cli.xyz_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("gfn2_rs");
    let output_path = if cli.opt_output.is_empty() {
        format!("{stem}_opt.xyz")
    } else {
        cli.opt_output.clone()
    };
    let trace_path = if cli.opt_trace.is_empty() {
        format!("{stem}_opt.trace.tsv")
    } else {
        cli.opt_trace.clone()
    };
    let traj_path = if cli.opt_traj.is_empty() {
        format!("{stem}_opt.traj.xyz")
    } else {
        cli.opt_traj.clone()
    };
    let traj_enabled = traj_path != "-";

    println!("mode                native-lbfgs-optimization");
    println!("optimizer           L-BFGS");
    println!("opt_max_iter        {}", options.max_iter);
    println!("opt_grad_tol        {:.8e}", options.gradient_tolerance);
    println!("opt_history         {}", options.history_size);
    println!("opt_max_step_bohr   {:.8e}", options.max_step);
    println!("opt_project_translation {}", options.project_translation);
    println!("opt_cell_mode       {}", options.cell_relaxation.label());
    if options.cell_relaxation != CellRelaxation::Fixed {
        println!(
            "opt_stress_tol_Eh_per_bohr3 {:.8e}",
            options.stress_tolerance
        );
    }
    println!("opt_output_xyz      {output_path}");
    if traj_enabled {
        println!("opt_trajectory      {traj_path}");
    }

    // Stream a crash-safe checkpoint + (optional) trajectory frame every step so a
    // slow or interrupted optimization still leaves the latest geometry on disk.
    let mut frame_count: usize = 0;
    let observer = |sys: &PeriodicSystem, iter: &LbfgsIteration| {
        if let Err(err) = write_checkpoint_xyz(&output_path, sys, iter) {
            eprintln!("warning: failed to write optimization checkpoint {output_path}: {err}");
        }
        if traj_enabled {
            let truncate = frame_count == 0;
            if let Err(err) = append_trajectory_frame(&traj_path, sys, iter, truncate) {
                eprintln!("warning: failed to write optimization trajectory {traj_path}: {err}");
            }
        }
        frame_count += 1;
    };
    let result = if let Some(state_index) = cli.opt_excited_state {
        println!("opt_objective       td-gfn2-excited-state");
        println!("opt_excited_state   {} (1-based)", state_index + 1);
        println!("opt_td_spin         {}", cli.td_spin_adaptation.label());
        let td_options = TdGfn2GradientOptions {
            gradient: gradient_options,
            tda: cli.tda_options(),
            cphf: cli.cphf_options(),
            state_index,
        };
        lbfgs_optimize_excited_state_with_observer(system, model, td_options, options, observer)?
    } else {
        println!("opt_objective       ground-state");
        lbfgs_optimize_with_observer(system, model, gradient_options, options, observer)?
    };

    for row in &result.history {
        let cell = if result.cell_relaxation == CellRelaxation::Fixed {
            String::new()
        } else {
            format!(
                " stress_max {:+.8e} volume_bohr3 {:.8}",
                row.stress_max, row.volume
            )
        };
        println!(
            "opt_iter {:5} energy_Eh {:+.16e} dE_Eh {:+.8e} grad_rms {:+.8e} grad_max {:+.8e} step_bohr {:.8e} ls {:2} scf_iter {:4} scf_converged {}{cell}",
            row.iteration,
            row.energy,
            row.delta_energy,
            row.gradient_rms,
            row.gradient_max,
            row.accepted_step,
            row.line_search_trials,
            row.scf_iterations,
            row.scf_converged,
        );
    }
    println!("opt_converged       {}", result.converged);
    println!("opt_iterations      {}", result.iterations);
    println!("opt_total_Eh        {:.16}", result.energy);
    println!("opt_grad_max_Eh_per_bohr {:.8e}", result.max_gradient);
    if result.cell_relaxation != CellRelaxation::Fixed {
        println!(
            "opt_final_stress_max_Eh_per_bohr3 {:.8e}",
            result.max_stress
        );
        // Masked, exactly as the single-point `--stress` output is: a
        // component along a vacuum axis is not a stress, and printing one here
        // and not there would be two answers to the same question.
        let periodic = result
            .system
            .lattice
            .as_ref()
            .map(|l| l.periodic)
            .unwrap_or([false; 3]);
        let (stress, _) = crate::lattice::mask_stress_to_periodic_axes(result.stress, periodic);
        println!(
            "opt_final_stress_Eh_per_bohr3 {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12} {:.12}",
            stress[0][0], stress[0][1], stress[0][2],
            stress[1][0], stress[1][1], stress[1][2],
            stress[2][0], stress[2][1], stress[2][2],
        );
        if let Some(lattice) = result.system.lattice.as_ref() {
            for k in 0..3 {
                let v = lattice.cell.col[k];
                println!(
                    "opt_final_lattice_bohr[{k}] {:.12} {:.12} {:.12}",
                    v.x, v.y, v.z
                );
            }
            println!("opt_final_volume_bohr3 {:.12}", lattice.volume());
        }
    }
    // The divide-and-conquer partition is rebuilt from the geometry at every
    // step, so a `--dc-core-atoms` run can change its subsystem count as the
    // molecule moves; the count is reported so a jump in it is visible next to
    // the energy it belongs to. `--dc-fragments` pins the cores and cannot.
    println!("opt_dc_enabled      {}", result.electronic_result.used_dc);
    if let Some(dc) = result.electronic_result.dc.as_ref() {
        println!("opt_dc_subsystems   {}", dc.partition.len());
    }

    // SCF convergence audit: never let unconverged densities pass silently.
    let unconverged_steps = result.history.iter().filter(|r| !r.scf_converged).count();
    println!("opt_scf_unconverged_steps {unconverged_steps}");
    if unconverged_steps > 0 {
        eprintln!(
            "warning: {unconverged_steps} of {} optimization step(s) used an SCF that did not reach the charge tolerance; \
those forces rely on the lowest-residual density. Increase --max-scf, lower --mix, or set --etemp.",
            result.history.len()
        );
    }
    if !result.scf_converged {
        eprintln!(
            "warning: the SCF at the FINAL optimized geometry did NOT converge - the reported geometry and energy are unreliable."
        );
    }

    // Finalize: rewrite the checkpoint with the full-precision optimized geometry.
    write_optimization_xyz(&output_path, &result)?;
    write_optimization_trace(&trace_path, &result.history)?;
    println!("opt_trace           {trace_path}");
    Ok(())
}

/// The scope note every unsupported `--nn-weights` combination ends with.
///
/// Deliberately carries no release number: it describes what THIS CLI path
/// does, and a version stamped into a user-facing message goes stale the next
/// time the number changes while the sentence stays true.
const NN_SCOPE: &str = "the --nn-weights path supports molecular single-point energy, gradient, \
     analytic frequencies (--freq) and the Molden export (--molden) only";

/// `--nn-weights` is a narrow experimental path: a molecular single point, plus
/// (optionally) the exact NN gradient, the fully analytic NN Hessian and the
/// wavefunction export of the same overlaid single point. Everything else the
/// driver can do is rejected up front rather than silently ignored or silently
/// run on plain GFN2.
///
/// `--hessian/--freq` and `--molden` used to be on this list and are not any
/// more, because the library grew past the restriction:
///
/// * [`crate::nn::hessian_analytic::analytic_hessian`] is a FULLY ANALYTIC
///   molecular NN Hessian (the trainer's frequency loss runs on it, verified
///   against the semi-numerical route to 9.757e-9 on a scale of 4.055e-3), and
///   on a fallback evaluation it returns exactly the fixed-`p` analytic
///   Hessian, so that branch needs no special case.
/// * [`write_molden`] consumes the `ElectronicResult` this path already
///   produced WITH the overlaid parameters — `shell.exp` included — so the
///   exported basis exponents are the shifted ones and the file is consistent
///   with the NN energy by construction.
fn reject_unsupported_nn_combination(cli: &Cli) -> Result<()> {
    let periodic_requested = cli.lattice.is_some()
        || cli.periodic.map(|p| p.iter().any(|&x| x)).unwrap_or(false)
        || cli.kgrid.is_some()
        || cli.pme_grid.is_some();
    let experimental_corrections = cli.experimental_lc
        || cli.d4_eeqbc
        || cli.lc_one_center_d != OneCenterDMode::Off
        || cli.q4 != 0.0;
    let excited_state =
        cli.tda || cli.td_gradient_state.is_some() || cli.opt_excited_state.is_some();
    let checks: [(bool, &str); 9] = [
        (periodic_requested, "lattice/PBC input (--lattice/--cell/--periodic/--kgrid/--pme-grid)"),
        (cli.optimize, "--optimize"),
        (cli.ln_xtb, "--ln-xtb"),
        (cli.spinpol || cli.spin_param_path.is_some() || cli.sp_gfn2,
         "spin-polarization (--spinpol/--spin-param/--sp-gfn2)"),
        (experimental_corrections,
         "the experimental corrections (--experimental-corrections/--experimental-lc/--lc-one-center-d/--d4-eeqbc/--q4)"),
        (excited_state, "TDA / excited-state requests (--td-gfn2/--td-gfn2-gradient-state/--opt-excited-state)"),
        (cli.stress, "--stress"),
        // Two knobs that only mean something on the plain frequency route.
        // `--freq` itself is supported now, so a request the NN route cannot
        // honour would be silently ignored rather than rejected by the
        // `--hessian` entry that used to stand here.
        (cli.qpoint.is_some(), "--qpoint (a phonon wavevector needs a periodic cell)"),
        (cli.hessian_mode != HessianMode::Analytic,
         "--hessian-mode other than analytic (the NN Hessian is fully analytic; there is no semi-numerical or finite-difference NN route here)"),
    ];
    for (requested, what) in checks {
        if requested {
            return Err(Gfn2Error::InvalidInput(format!(
                "--nn-weights cannot be combined with {what}: {NN_SCOPE}"
            )));
        }
    }
    // `--molden` on the plain path refuses an open-shell export: -u/--uhf turns
    // --spinpol on and the exporter cannot recover separate alpha/beta spatial
    // orbitals. The NN path deliberately does NOT auto-enable --spinpol (uhf
    // enters the network as a global feature instead), so that guard can never
    // fire here and an open-shell request would slip through to a file whose
    // two spin channels this path has never been validated to produce. Refuse
    // it by name, and say why --no-spinpol is not the escape it is over there.
    if !cli.molden_out.is_empty() && cli.unpaired_electrons.unwrap_or(0) > 0 {
        return Err(Gfn2Error::InvalidInput(format!(
            "--nn-weights cannot combine --molden with an open shell (-u/--uhf {}): the NN-xTB \
             export is closed-shell, and -u/--uhf does not turn --spinpol on here, so \
             --no-spinpol is not a way round it. Drop -u/--uhf, or export the wavefunction \
             without --nn-weights",
            cli.unpaired_electrons.unwrap_or(0)
        )));
    }
    Ok(())
}

/// **EXPERIMENTAL** NN-xTB single point: the trained `.gfn2nn` model overlays the
/// GFN2 parameters, the SCC runs on the overlay, and `--gradients` adds the exact
/// analytic gradient of the NN PES (fixed-`p` gradient + parameter-response
/// correction). The plain GFN2 energy is printed next to it for comparison.
///
/// `--freq/--hessian` adds the fully analytic NN Hessian and the same frequency
/// analysis the plain route prints, and `--molden` exports the wavefunction of
/// this very single point — overlaid basis exponents included.
fn run_nn_cli(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    opts: &ElectronicOptions,
    gradient_options: &NativeAnalyticGradientOptions,
    cli: &Cli,
) -> Result<()> {
    eprintln!(
        "EXPERIMENTAL: NN-xTB single point with the trained model {} - {NN_SCOPE}.",
        cli.nn_weights
    );
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(format!(
            "--nn-weights cannot be combined with the lattice found in {}: {NN_SCOPE}",
            cli.xyz_path
        )));
    }
    // A missing or unreadable model used to surface as a bare `I/O error: ...
    // (os error 2)` that named neither the file nor the flag that asked for it.
    let calc = load_nn_calculator(std::path::Path::new(&cli.nn_weights)).map_err(|err| {
        // Where to find a model, said once and here. This binary resolves the
        // path through the OS against the working directory, so the `models/...`
        // spelling the docs use only works from a checkout or an unpacked
        // release archive. A user who reached this CLI through `pip install`
        // has neither, and the model that ships inside their package is not
        // somewhere they can guess.
        Gfn2Error::InvalidInput(format!(
            "--nn-weights {}: cannot load the trained NN-xTB model: {err}\n\
             The path is resolved against the current directory. A release archive or a \
             checkout carries models/*.gfn2nn at its root; a pip install carries one inside \
             the package instead, and `python -c \"import gfn2_rs; \
             print(gfn2_rs.bundled_model_path())\"` prints its absolute path.",
            cli.nn_weights
        ))
    })?;
    // A Hessian wants a tight reference density, and `eval` below IS the
    // reference the Hessian is built on, so the tightening has to happen before
    // it — exactly the two knobs `run_hessian_cli` turns.
    let mut nn_opts = opts.clone();
    if cli.hessian {
        nn_opts.charge_tolerance = nn_opts.charge_tolerance.min(1.0e-10);
        nn_opts.final_polish_iterations = nn_opts.final_polish_iterations.max(40);
    }
    let opts = &nn_opts;
    if !cli.param_path.is_empty() {
        eprintln!(
            "warning: --param {} is ignored on the NN-xTB path; the model overlays the GFN2 \
parameters it was trained against (GFN2_XTB_PARAM, else the bundled file).",
            cli.param_path
        );
    }
    // Keep the CLI's cutoffs/Ewald settings but pin the baseline parameters to the
    // ones the overlay shifts, so the NN and GFN2 numbers below are comparable.
    let mut template = model.clone();
    template.params = calc.base.clone();

    let policy = NnFallbackPolicy::from_enabled(cli.nn_fallback);
    let eval = calc.evaluate_with_fallback(system, &template, opts, &policy)?;
    let baseline = run_electronic_core(system, &template, opts.clone())?;
    let result = &eval.electronic;
    if eval.used_fallback {
        eprintln!(
            "WARNING: NN-xTB FALLBACK - the learned parameter correction was REJECTED for this \
geometry ({}); the numbers below are plain GFN2, not NN-xTB. The trigger is an \
out-of-domain PROXY (head saturation / unusable overlay / SCC), not proof that GFN2 is \
the more accurate answer here. Pass --nn-fallback off to force the NN correction.",
            eval.fallback_reason
        );
    }

    println!("mode                nn-xtb-single-point");
    println!("nn_weights          {}", cli.nn_weights);
    println!(
        "nn_fallback         {}",
        if eval.used_fallback {
            "USED (plain GFN2)"
        } else if cli.nn_fallback {
            "armed"
        } else {
            "off"
        }
    );
    if eval.used_fallback {
        println!("nn_fallback_reason  {}", eval.fallback_reason);
    }
    println!("nn_head_saturation  {:.4}", eval.saturation_fraction());
    println!("basis_functions     {}", result.basis.len());
    println!("formal_charge       {:.6}", cli.charge);
    println!("electrons           {:.6}", result.nelec);
    println!("uhf_unpaired        {}", result.unpaired_electrons);
    println!("scf_iterations      {}", result.iterations);
    println!("scf_converged       {}", result.converged);
    println!("NN-xTB total energy (Eh)  {:.16}", result.total_free);
    println!("GFN2 total energy (Eh)    {:.16}", baseline.total_free);
    println!(
        "NN-xTB shift (Eh)         {:+.8e}",
        result.total_free - baseline.total_free
    );
    // Backward-compatible aliases so scripts that scrape `total_Eh` still work;
    // on this path they carry the NN number.
    println!("total_free_Eh       {:.16}", result.total_free);
    println!("total_Eh            {:.16}", result.total_energy);
    if !result.converged {
        eprintln!(
            "warning: the NN-xTB SCC did not converge ({} iterations); the energy is unreliable.",
            result.iterations
        );
    }
    if cli.gradients {
        let mut grad_options = gradient_options.clone();
        grad_options.compute_stress = false;
        // Keep the gradient's own electronic settings in step with the ones
        // `eval` was converged at (`--freq` tightens them above).
        grad_options.electronic = opts.clone();
        let gradient = calc.gradient(system, &template, opts, &eval, &grad_options)?;
        let max_gradient = gradient
            .iter()
            .map(|g| g.x.abs().max(g.y.abs()).max(g.z.abs()))
            .fold(0.0_f64, f64::max);
        println!(
            "nn_gradient_source  {}",
            if eval.used_fallback {
                "plain-gfn2-analytic-fallback"
            } else {
                "exact-nn-pes-fixed-p-plus-parameter-response"
            }
        );
        println!("nn_grad_max_Eh_per_bohr {max_gradient:.8e}");
        for (idx, g) in gradient.iter().enumerate() {
            println!(
                "nn_gradient[{idx}]_Eh_per_bohr {:.16} {:.16} {:.16}",
                g.x, g.y, g.z
            );
        }
    }
    if cli.hessian {
        // Fully analytic NN Hessian: the fixed-`p` CPHF Hessian at the overlaid
        // parameters plus the parameter-response correction blocks. On a
        // fallback evaluation the helper returns the fixed-`p` Hessian alone,
        // which is bit-for-bit the plain GFN2 analytic Hessian - hence the
        // source line below, and the repeat of the fallback warning inside this
        // block: a reader who scrolls straight to `frequencies_cm-1` must not
        // be able to miss that they are plain GFN2 numbers.
        let hessian =
            crate::nn::hessian_analytic::analytic_hessian(&calc, system, &template, opts, &eval)?;
        println!(
            "nn_hessian_source   {}",
            if eval.used_fallback {
                "plain-gfn2-analytic-fallback"
            } else {
                "exact-nn-pes-analytic-cphf-plus-parameter-response"
            }
        );
        println!("hessian_dim         {}", hessian.rows());
        println!(
            "acoustic_sum_rule_max_abs {:.6e}",
            acoustic_sum_rule_max(&hessian)
        );
        // Same projection and the same reporting as `run_hessian_cli`: internal
        // modes only, the rigid-body subspace removed by diagonalising inside
        // its orthogonal complement.
        let modes = crate::vibrations::internal_modes(system, &hessian)?;
        let freqs = &modes.frequencies_cm;
        println!("n_projected_translations {}", modes.n_translations);
        println!("n_projected_rotations {}", modes.n_rotations);
        println!("n_internal_modes    {}", freqs.len());
        let n_imag = freqs.iter().filter(|&&f| f < 0.0).count();
        println!("imaginary_modes     {n_imag}");
        if eval.used_fallback {
            println!(
                "nn_frequencies_note FALLBACK - these frequencies are PLAIN GFN2, not NN-xTB \
                 ({}); the learned parameter correction was rejected for this geometry",
                eval.fallback_reason
            );
        }
        println!(
            "frequencies_cm-1    {}",
            freqs
                .iter()
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        if n_imag > 0 {
            println!(
                "imaginary_cm-1      {}",
                freqs
                    .iter()
                    .filter(|&&f| f < 0.0)
                    .map(|f| format!("{f:.2}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        if cli.modes {
            for (i, f) in freqs.iter().enumerate() {
                println!(
                    "mode[{i}]_cm-1 {f:.4} displacement {}",
                    modes.cart_directions[i]
                        .iter()
                        .map(|v| format!("{v:.8}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                );
            }
        }
        if !cli.hessian_out.is_empty() {
            write_hessian_matrix(&cli.hessian_out, &hessian)?;
            println!("hessian_out         {}", cli.hessian_out);
        }
        if cli.hessian_fd {
            eprintln!(
                "note: there is no finite-difference NN Hessian route in this driver; the \
production fully-analytic NN Hessian is reported here."
            );
        }
    }
    if !cli.molden_out.is_empty() {
        // `result` is the overlaid single point - the learned `shell.exp` shift
        // is already in `result.basis`, so the exported exponents belong to the
        // NN energy above rather than to plain GFN2.
        write_molden(system, result, &cli.molden_out)?;
        println!("molden_out          {}", cli.molden_out);
        if eval.used_fallback {
            println!(
                "nn_molden_note      FALLBACK - the exported wavefunction is PLAIN GFN2, not \
                 NN-xTB ({})",
                eval.fallback_reason
            );
        }
    }
    println!("atomic_charges");
    for (i, q) in result.atomic_charges.iter().enumerate() {
        println!("  {:>5} {:>16.8}", i + 1, q);
    }
    Ok(())
}

/// Smallest on-site charge curvature of a converged result, or `None` when it
/// cannot be computed.
fn charge_curvature_min(model: &Gfn2PbcModel, result: &ElectronicResult) -> Option<f64> {
    crate::scc_charge_curvature(&model.params, &result.basis, &result.shell_charges)
        .ok()?
        .into_iter()
        .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |m| m.min(v))))
}

/// Whether a result is one to keep: the SCC converged AND the solution is a
/// minimum in the charges rather than a maximum.
fn scc_result_is_acceptable(model: &Gfn2PbcModel, result: &ElectronicResult) -> bool {
    result.converged && charge_curvature_min(model, result).is_some_and(|c| c > 0.0)
}

/// Run the SCC and, if the answer is not a physically acceptable minimum, walk
/// the convergence ladder until one is.
///
/// Two failure modes make this necessary, and neither announces itself:
///
/// * The default Fock-space accelerator drives the commutator residual
///   `FPS - SPF` to zero, and that vanishes at ANY stationary point. On
///   titanium halides it settles, reporting success, on a charge distribution
///   whose on-site curvature `eta + 2 gamma3 q` is about -22 Eh/e^2 — a
///   MAXIMUM in the charges, several Hartree from the answer every other route
///   gives.
/// * On some transition-metal references no light rung converges at all;
///   heavy damping with a large iteration budget does. Measured on WH2, where
///   the default is 18.7 Eh out and the last rung reaches tblite to 3.8e-7.
///
/// So the acceptance test is "converged AND a minimum in the charges", and a
/// rung that fails it is not an error to report but a rung to move past. Only
/// if the whole ladder fails does the best attempt come back, with a warning
/// that says which test it failed — the caller still gets a number and the
/// reason to distrust it, rather than an abort.
fn run_electronic_with_ladder(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    options: &ElectronicOptions,
    ladder: bool,
    search: bool,
) -> Result<ElectronicResult> {
    let first = run_electronic_core(system, model, options.clone())?;
    let first_acceptable = scc_result_is_acceptable(model, &first);
    if !ladder || (first_acceptable && !search) {
        return Ok(first);
    }
    // `--scc-search` keeps going past the first acceptable answer and returns
    // the LOWEST one. Two stable solutions of the same equations are both
    // legitimate stationary points, and the variational principle picks the
    // lower; measured against tblite, this crate and it land on different
    // minima for a handful of references, sometimes above and sometimes below.
    // The search is opt-in because it costs the whole ladder on every call,
    // where the default costs it only when the first answer fails the test.
    let first_energy = first.total_energy;
    let mut lowest: Option<ElectronicResult> = if first_acceptable {
        Some(first.clone())
    } else {
        None
    };
    // Seed the retries from the EEQ-BC charges rather than from zero.
    //
    // This is the single largest difference from the reference programs: xtb
    // and tblite start their SCC from a superposition of atomic densities,
    // this crate starts from q = 0. Zero charges are the WRONG basin for a
    // polar reference — the first iterations move a large amount of charge at
    // once, which is exactly when a third-order term that goes as q^3 can
    // overshoot into the region where it is unbounded below. The NN trainer
    // already seeds its ladder this way; the CLI did not.
    // ... and try BOTH starting points on every rung. Measured: the EEQ seed
    // is what rescues a polar reference that ran away from zero charges, and
    // zero charges are what rescue WH2, where the EEQ estimate is itself a
    // poor description. Neither dominates, and a rung is cheap next to being
    // wrong.
    let seeds: Vec<(&str, Option<Vec<f64>>)> = vec![
        (
            "EEQ-BC",
            crate::eeqbc::eeqbc_charges(system, options.charge)
                .ok()
                .map(|eeq| eeq.q),
        ),
        ("zero", None),
    ];
    // Tolerance-relief tiers. A hard reference can land on the right answer and
    // still never drive its charge residual to 1e-10: measured on WH2, rung 5
    // reaches tblite to 3.8e-7 Eh and reports failure, because the residual
    // plateaus above the gate. Relaxing the GATE (not the physics) to 1e-7 and
    // then 1e-6 converges it to 1.3e-8 Eh of tblite. The relaxation is
    // reported, so a looser answer never passes for a tight one.
    let mut tolerances = vec![options.charge_tolerance];
    for relaxed in [1.0e-7_f64, 1.0e-6] {
        if relaxed > options.charge_tolerance {
            tolerances.push(relaxed);
        }
    }
    let mut best = first;
    // What KIND of failure was it? The ladder's rungs are all variations on
    // damping, and damping is the right answer to only one of the two ways an
    // SCC fails.
    //
    // A sloshing iteration is over-correcting, and every rung below damps it
    // harder, so the ladder as it stands is already the right sequence. A
    // STIFF one is the opposite case: it is converging, at a rate that will
    // not arrive, because the charge response is nearly singular. Damping a
    // stiff iteration makes it creep more slowly. What fixes it is broadening
    // the occupations until the response is well conditioned and then walking
    // the temperature back down, which is a detour the ladder cannot express.
    // So take that detour first when the residual history says to, and fall
    // through to the ladder when it does not help either.
    let verdict = crate::ResidualMonitor::from_history(&best.scc_residual_history).verdict();
    // Resolve an `auto` preset by measuring: if the failed attempt classifies
    // as metallic, try the metal settings once before the ladder. This is the
    // "classify, then choose" step, done on evidence rather than on a guess
    // made before any diagonalization existed.
    if let Ok(frontier) = best.frontier_orbitals() {
        let class = crate::classify_from_frontier(&frontier);
        if class == crate::SccClass::Metallic {
            let mut metal = options.clone();
            crate::SccPreset::Metal.apply(&mut metal);
            if let Some(warning) = crate::SccPreset::Metal.warning(&metal) {
                eprintln!("warning: {warning}");
            }
            if let Ok(candidate) = run_electronic_core(system, model, metal) {
                if scc_result_is_acceptable(model, &candidate) {
                    if search {
                        if lowest
                            .as_ref()
                            .is_none_or(|l| candidate.total_energy < l.total_energy)
                        {
                            lowest = Some(candidate);
                        }
                    } else {
                        eprintln!(
                            "note: the first SCC solution was rejected and classifies as \
                             METALLIC (gap below {:.3} Eh or fractional occupations); the \
                             metal preset (damped charge-space mixing) converged it instead.",
                            crate::METALLIC_GAP_HARTREE
                        );
                        return Ok(candidate);
                    }
                }
            }
        }
    }
    if verdict == crate::ResidualVerdict::Stiff {
        match crate::anneal_electronic_temperature(
            system,
            model,
            options,
            crate::AnnealingSchedule::default(),
        ) {
            Ok((candidate, report)) => {
                if scc_result_is_acceptable(model, &candidate) {
                    if search {
                        if lowest
                            .as_ref()
                            .is_none_or(|l| candidate.total_energy < l.total_energy)
                        {
                            lowest = Some(candidate);
                        }
                    } else {
                        eprintln!(
                            "note: the SCC residual was falling too slowly to arrive (ratios at \
                             or above 0.99 for ten iterations). Converging at a raised electronic \
                             temperature and annealing back down through {:?} K reached a \
                             converged minimum at the requested temperature.",
                            report.temperatures
                        );
                        return Ok(candidate);
                    }
                }
            }
            Err(err) => {
                eprintln!("note: the electronic-temperature annealing detour failed ({err});
 falling through to the convergence ladder.");
            }
        }
    }
    for &tolerance in &tolerances {
        for rung in 0..=crate::SCC_LADDER_TOP {
            for (seed_name, seed) in &seeds {
                let mut stepped = options.clone();
                stepped.initial_atomic_charges = seed.clone();
                stepped.charge_tolerance = tolerance;
                crate::apply_scc_rung(&mut stepped, rung);
                let Ok(candidate) = run_electronic_core(system, model, stepped) else {
                    continue;
                };
                if scc_result_is_acceptable(model, &candidate) {
                    if search {
                        if lowest
                            .as_ref()
                            .is_none_or(|l| candidate.total_energy < l.total_energy)
                        {
                            lowest = Some(candidate);
                        }
                        continue;
                    }
                    let relaxed = if tolerance > options.charge_tolerance {
                        format!(" at a relaxed charge tolerance of {tolerance:.0e}")
                    } else {
                        String::new()
                    };
                    eprintln!(
                        "note: the first SCC solution was rejected ({}); convergence-ladder rung \
                         {rung} from the {seed_name} guess{relaxed} gives a converged minimum \
                         instead. Pass --no-scc-ladder to keep the first one.",
                        rejection_reason(model, &best)
                    );
                    return Ok(candidate);
                }
                // Keep whichever attempt is closer to acceptable: a converged
                // one over an unconverged one, then the least concave.
                let rank = |r: &ElectronicResult| {
                    (
                        r.converged,
                        charge_curvature_min(model, r).unwrap_or(f64::NEG_INFINITY),
                    )
                };
                let (bc, bv) = rank(&best);
                let (cc, cv) = rank(&candidate);
                if (cc, cv) > (bc, bv) {
                    best = candidate;
                }
            }
        }
    }
    if let Some(found) = lowest {
        if !first_acceptable || found.total_energy < first_energy - 1.0e-9 {
            eprintln!(
                "note: the SCC search kept the lowest of the acceptable solutions it found \
                 ({:.12} Eh against the first attempt's {first_energy:.12}).",
                found.total_energy
            );
        }
        return Ok(found);
    }
    eprintln!(
        "warning: no rung of the SCC convergence ladder produced a converged minimum ({}). The \
         best attempt is reported; treat its energy as unconverged.",
        rejection_reason(model, &best)
    );
    Ok(best)
}

fn rejection_reason(model: &Gfn2PbcModel, result: &ElectronicResult) -> String {
    let curvature = charge_curvature_min(model, result);
    match (result.converged, curvature) {
        (false, _) => "the SCC did not reach its charge tolerance".to_string(),
        (true, Some(c)) if c <= 0.0 => format!(
            "the converged charges are a MAXIMUM of the energy, on-site curvature {c:.3e} Eh/e^2"
        ),
        _ => "unknown".to_string(),
    }
}

/// Report how the SCC got where it got.
///
/// `scf_converged true` says the residual reached its tolerance; it does not
/// say whether it got there in three iterations or nearly failed to get there
/// at all. These lines say which, and on a run that did not converge they say
/// what kind of failure it was — the three kinds have different remedies, and
/// two of them are opposites.
fn report_scc_convergence(
    result: &ElectronicResult,
    trace_path: &str,
    preset: CliSccPreset,
) -> Result<()> {
    let history = &result.scc_residual_history;
    let monitor = crate::ResidualMonitor::from_history(history);
    println!("scc_residual_iterations {}", history.len());
    if let Some(&last) = history.last() {
        println!("scc_residual_final  {last:.8e}");
    }
    if !history.is_empty() {
        println!("scc_residual_best   {:.8e}", monitor.best());
    }
    println!("scc_verdict         {}", monitor.verdict().label());
    println!("scc_preset          {}", preset.label());
    // The regime the solution turned out to be in. A metallic verdict on a
    // system that ought to be gapped is itself a finding.
    match result.frontier_orbitals() {
        Ok(frontier) => {
            println!(
                "scc_class           {}",
                crate::classify_from_frontier(&frontier).label()
            );
        }
        Err(_) => println!("scc_class           not determined (no frontier analysis)"),
    }
    if !trace_path.is_empty() {
        if let Some(parent) = std::path::Path::new(trace_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut text = String::from("iteration\tresidual\tratio_to_previous\n");
        for (index, &residual) in history.iter().enumerate() {
            let ratio = if index == 0 {
                String::from("-")
            } else {
                let previous = history[index - 1];
                if previous > 0.0 {
                    format!("{:.8e}", residual / previous)
                } else {
                    String::from("-")
                }
            };
            text.push_str(&format!("{}\t{residual:.16e}\t{ratio}\n", index + 1));
        }
        fs::write(trace_path, text)?;
        println!("scc_trace           {trace_path}");
    }
    Ok(())
}

/// Print the charge-stability diagnostic that goes with every single point.
fn report_charge_stability(model: &Gfn2PbcModel, result: &ElectronicResult) {
    if let Some(worst) = charge_curvature_min(model, result) {
        println!("min_charge_curvature_Eh_per_e2 {worst:.8e}");
    }
}

/// One line per frontier channel of `--orbitals`.
///
/// Indices are printed 1-based to match the level listing below them and the
/// `Ene=` records of a Molden export. `homo_index 0` means the channel has no
/// occupied level at all, which is why the count is printed alongside.
fn report_frontier_channel(label: &str, channel: &crate::electronic::FrontierChannel) {
    // Keys vary in length across the three channels, so pad rather than count
    // spaces by hand: a report that a script splits on whitespace should still
    // line up when a human reads it.
    let row = |key: &str, value: String| println!("{:<28} {value}", format!("{label}_{key}"));
    row(
        "occupied",
        format!(
            "{} of {}",
            channel.n_occupied,
            channel.n_bands * channel.n_kpoints
        ),
    );
    let level = |index: Option<usize>,
                 energy: Option<f64>,
                 kpoint: Option<usize>,
                 band: Option<usize>,
                 empty: &str| match (index, energy, kpoint, band) {
        (Some(index), Some(energy), Some(kpoint), Some(band)) => format!(
            "index {} kpoint {} band {} energy_Eh {:.12} energy_eV {:.8}",
            index + 1,
            kpoint + 1,
            band + 1,
            energy,
            energy * HARTREE_TO_EV
        ),
        _ => empty.to_string(),
    };
    row(
        "homo",
        level(
            channel.homo_index,
            channel.homo_energy,
            channel.homo_kpoint(),
            channel.homo_band(),
            "none (channel is empty)",
        ),
    );
    row(
        "lumo",
        level(
            channel.lumo_index,
            channel.lumo_energy,
            channel.lumo_kpoint(),
            channel.lumo_band(),
            "none (channel is full)",
        ),
    );
    match channel.gap_hartree {
        Some(gap) => {
            row("gap_Eh", format!("{gap:.12}"));
            row("gap_eV", format!("{:.8}", gap * HARTREE_TO_EV));
            if let Some(indirect) = channel.gap_is_indirect() {
                row("gap_indirect", indirect.to_string());
            }
        }
        None => row("gap", "not defined (no HOMO-LUMO pair)".to_string()),
    }
}

/// Print the orbital energies, occupations and frontier levels.
///
/// Everything here comes out of the converged SCC unchanged; only
/// `--orbital-coefficients` costs anything, because the drivers keep the
/// density rather than the coefficient matrix and it has to be recovered by
/// re-solving the final eigenproblem.
fn report_orbitals(result: &ElectronicResult, with_coefficients: bool) -> Result<()> {
    let frontier = result.frontier_orbitals()?;
    println!("orbital_bands       {}", frontier.n_bands);
    println!("orbital_kpoints     {}", frontier.n_kpoints);
    println!("orbital_spin_polarized {}", frontier.spin_polarized);
    match frontier.total.as_ref() {
        Some(total) => {
            println!("orbital_integer_occupations {}", total.integral_occupations);
            report_frontier_channel("orbital_total", total);
        }
        None => {
            println!(
                "orbital_total       not defined: the alpha and beta Hamiltonians have \
                 different orbital energies"
            );
            println!(
                "orbital_integer_occupations {}",
                frontier.alpha.integral_occupations && frontier.beta.integral_occupations
            );
        }
    }
    report_frontier_channel("orbital_alpha", &frontier.alpha);
    report_frontier_channel("orbital_beta", &frontier.beta);
    // The level listing. One block per k-point so the reader can tell a band
    // structure from a molecular ladder without counting.
    let n_bands = frontier.n_bands;
    // `occupations` is the spin sum per level only when the two spins share a
    // level ladder. On the spin-polarized paths it is either that sum over
    // different orbitals or the two channels stored back to back, so the
    // column is left blank rather than filled with a number that does not mean
    // what its heading says.
    let show_total_occupation =
        frontier.total.is_some() && result.occupations.len() == n_bands * frontier.n_kpoints;
    for k in 0..frontier.n_kpoints {
        if frontier.n_kpoints > 1 {
            println!("orbital_levels kpoint {}", k + 1);
        } else {
            println!("orbital_levels");
        }
        println!(
            "  {:>5} {:>22} {:>18} {:>14} {:>14} {:>14}",
            "index", "energy_Eh", "energy_eV", "occ_total", "occ_alpha", "occ_beta"
        );
        for band in 0..n_bands {
            let level = k * n_bands + band;
            let energy = result.alpha_orbital_energies[level];
            println!(
                "  {:>5} {:>22.12} {:>18.8} {:>14} {:>14.8} {:>14.8}",
                level + 1,
                energy,
                energy * HARTREE_TO_EV,
                if show_total_occupation {
                    format!("{:.8}", result.occupations[level])
                } else {
                    "-".to_string()
                },
                result.alpha_occupations[level],
                result.beta_occupations[level]
            );
        }
        if frontier.spin_polarized {
            println!("orbital_levels_beta");
            println!(
                "  {:>5} {:>22} {:>18} {:>14}",
                "index", "energy_Eh", "energy_eV", "occ_beta"
            );
            for band in 0..n_bands {
                let level = k * n_bands + band;
                let energy = result.beta_orbital_energies[level];
                println!(
                    "  {:>5} {:>22.12} {:>18.8} {:>14.8}",
                    level + 1,
                    energy,
                    energy * HARTREE_TO_EV,
                    result.beta_occupations[level]
                );
            }
        }
    }
    if with_coefficients {
        let (coefficients, energies) = crate::molden::recover_orbital_coefficients(result)?;
        println!(
            "orbital_coefficients rows_ao {} cols_mo {}",
            coefficients.rows(),
            coefficients.cols()
        );
        println!(
            "orbital_coefficients_note recovered by re-solving the converged Fock/overlap pair; \
             AO order is the in-tree basis order, not the Molden order"
        );
        for (mo, energy) in energies.iter().enumerate() {
            print!("  mo {:>5} energy_Eh {:>22.12}", mo + 1, energy);
            for ao in 0..coefficients.rows() {
                print!(" {:.12}", coefficients[(ao, mo)]);
            }
            println!();
        }
    }
    Ok(())
}

/// Warn when the requested net charge implies an odd electron count but no
/// open-shell (spin) treatment was requested - a closed-shell run is then
/// unphysical (the silent failure mode that hides e.g. a zwitterion's true charge).
fn warn_electron_parity(system: &PeriodicSystem, cli: &Cli) {
    let nuclear: i64 = system.atoms.iter().map(|a| a.z as i64).sum();
    let electrons = nuclear as f64 - cli.charge;
    let rounded = electrons.round();
    if (electrons - rounded).abs() > 1.0e-6 {
        return;
    }
    let n = rounded as i64;
    let has_spin = cli.unpaired_electrons.unwrap_or(0) > 0 || cli.spinpol;
    if n.rem_euclid(2) == 1 && !has_spin {
        eprintln!(
            "warning: net charge {:+} gives an ODD electron count ({n}); a closed-shell GFN2 \
calculation is unphysical here. Choose a charge with an even electron count, or specify \
-u/--uhf (open-shell occupation), which enables --spinpol with the bundled spin constants.",
            cli.charge
        );
    }
}

fn run_hessian_cli(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    mut opts: ElectronicOptions,
    cli: &Cli,
) -> Result<()> {
    // A Hessian wants a tight reference density; collapse a Gamma-only mesh.
    opts.charge_tolerance = opts.charge_tolerance.min(1.0e-10);
    opts.final_polish_iterations = opts.final_polish_iterations.max(40);
    if opts.kpoint_grid == Some([1, 1, 1]) {
        opts.kpoint_grid = None;
    }
    let electronic = run_electronic_core(system, model, opts.clone())?;
    if !electronic.converged {
        eprintln!(
            "warning: SCF did not converge ({} iterations); the Hessian and frequencies are unreliable.",
            electronic.iterations
        );
    }
    let hessian_options = HessianOptions {
        include_fixed_charge: true,
        include_d4: !cli.no_d4,
        include_aes_frozen: !cli.no_aes_scf,
        include_cphf_response: true,
        include_direct_pulay: true,
        mode: cli.hessian_mode,
        finite_difference_step: cli.hessian_fd_step,
        electronic_options: Some(opts.clone()),
        cphf: cli.cphf_options(),
    };
    let result = compute_hessian(system, model, &electronic, hessian_options.clone())?;

    let ndim = result.hessian.rows();
    println!("mode                native-hessian");
    // What actually ran, not what was asked for. `compute_hessian` routes
    // references it has no closed-form assembly for to finite differences -
    // the experimental long-range-corrected path, a spin-polarized k-point
    // mesh, and a Fermi-smeared open-shell reference whose temperature never
    // reached the solver. Printing the requested strategy and calling it a
    // day left a caller unable to tell an analytic Hessian from a differenced
    // one, which is the same class of silence `--nn-fallback` is loud about.
    println!("hessian_mode_used   {:?}", result.mode_used);
    if result.mode_used != cli.hessian_mode {
        println!(
            "hessian_mode_note   requested {:?}; the reference has no analytic assembly, so the \
             finite difference of the analytic gradient was used instead",
            cli.hessian_mode
        );
    }
    println!("relaxed             true");
    println!("basis_functions     {}", electronic.basis.len());
    println!("scf_iterations      {}", electronic.iterations);
    println!("scf_converged       {}", electronic.converged);
    println!("hessian_dim         {ndim}");
    // Only consulted on a differenced route; say so rather than printing a
    // step the analytic assembly never touched.
    if result.mode_used == HessianMode::Analytic {
        println!("hessian_fd_step_bohr not used (analytic)");
    } else {
        println!("hessian_fd_step_bohr {:.6e}", cli.hessian_fd_step);
    }
    println!(
        "acoustic_sum_rule_max_abs {:.6e}",
        acoustic_sum_rule_max(&result.hessian)
    );

    // Internal modes only: the rigid-body subspace (3 translations, plus the
    // rotations that are symmetries of this structure's periodicity) is
    // projected out by diagonalising inside its orthogonal complement, so the
    // list has exactly 3N - n entries and needs no magnitude threshold to hide
    // projected residues. Every negative value is a genuine negative
    // curvature of the internal block; on the finite-difference routes
    // |f| below ~1 cm^-1 is within the displacement noise.
    let modes = crate::vibrations::internal_modes(system, &result.hessian)?;
    let freqs = &modes.frequencies_cm;
    println!("n_projected_translations {}", modes.n_translations);
    println!("n_projected_rotations {}", modes.n_rotations);
    println!("n_internal_modes    {}", freqs.len());
    let n_imag = freqs.iter().filter(|&&f| f < 0.0).count();
    println!("imaginary_modes     {n_imag}");
    println!(
        "frequencies_cm-1    {}",
        freqs
            .iter()
            .map(|f| format!("{f:.2}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    if n_imag > 0 {
        println!(
            "imaginary_cm-1      {}",
            freqs
                .iter()
                .filter(|&&f| f < 0.0)
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    if cli.modes {
        // One line per internal mode: its wavenumber and the unit-norm
        // Cartesian displacement pattern, atom-major (x1 y1 z1 x2 y2 z2 ...).
        // These are the vectors an animation or an intensity model needs; the
        // projected rigid-body motions are absent by construction.
        for (i, f) in freqs.iter().enumerate() {
            println!(
                "mode[{i}]_cm-1 {f:.4} displacement {}",
                modes.cart_directions[i]
                    .iter()
                    .map(|v| format!("{v:.8}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
    }
    if !cli.hessian_out.is_empty() {
        write_hessian_matrix(&cli.hessian_out, &result.hessian)?;
        println!("hessian_out         {}", cli.hessian_out);
    }
    if let Some(q) = cli.qpoint {
        // Phonons at one wavevector through the DFPT module, with the SAME
        // Hessian options (so the same physics: D4 / AES flags, CPHF
        // tolerance) and the same converged reference. The library refuses,
        // by name, everything it does not cover at q != 0 (D4, AES, spin
        // polarisation, smeared occupations, 1D/2D cells, a q component
        // along a non-periodic axis); those errors propagate unchanged.
        if system.lattice.is_none() {
            return Err(Gfn2Error::InvalidInput(
                "--qpoint needs a periodic cell (--lattice / --cell / an extXYZ Lattice=): a \
                 molecule has no wavevector; use --freq alone"
                    .to_string(),
            ));
        }
        let kpoint = crate::kpoints::KPoint {
            fractional: q,
            weight: 1.0,
        };
        let branches =
            crate::dfpt::phonon_modes_dfpt(system, model, &electronic, &hessian_options, kpoint)?;
        let at_gamma = q.iter().all(|f| (f - f.round()).abs() <= 1.0e-10);
        println!(
            "qpoint_fractional   {:.6} {:.6} {:.6}",
            q[0], q[1], q[2]
        );
        println!(
            "phonon_route        {}",
            if at_gamma { "relaxed-hessian" } else { "periodic-cphf" }
        );
        println!("n_phonon_modes      {}", branches.frequencies_cm.len());
        println!(
            "phonon_cm-1         {}",
            branches
                .frequencies_cm
                .iter()
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        if cli.modes {
            // Away from Gamma the eigenvector is complex, and its phase is
            // physical: it is the relative phase between neighbouring cells,
            // so both parts are printed. Only the overall phase of a branch is
            // arbitrary. The displacements are scaled so the largest atomic
            // amplitude of each branch is 1.
            let (re, im) = branches.cartesian_displacements(system)?;
            for (k, f) in branches.frequencies_cm.iter().enumerate() {
                let row = |m: &Matrix| {
                    (0..m.rows())
                        .map(|i| format!("{:.8}", m[(i, k)]))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                println!("phonon[{k}]_cm-1 {f:.4} displacement_re {}", row(&re));
                println!("phonon[{k}]_cm-1 {f:.4} displacement_im {}", row(&im));
            }
        }
    }
    if cli.hessian_fd {
        eprintln!(
            "note: rigorous finite-difference validation of the analytic Hessian is provided by the \
dedicated `hessian_check --relaxed` tool; the production analytic Hessian is reported here."
        );
    }
    Ok(())
}

/// Translational-invariance (acoustic sum rule) residual: max over rows/axes of
/// |sum over atoms of H[row, 3*atom+axis]| (should be ~0). Shared with the
/// DFPT module through [`crate::vibrations::acoustic_sum_rule_residual`].
fn acoustic_sum_rule_max(hessian: &Matrix) -> f64 {
    crate::vibrations::acoustic_sum_rule_residual(hessian)
}

fn write_hessian_matrix(path: &str, hessian: &Matrix) -> Result<()> {
    ensure_parent_dir(path)?;
    let mut text = String::from("row\tcol\tvalue\n");
    for row in 0..hessian.rows() {
        for col in 0..hessian.cols() {
            text.push_str(&format!("{row}\t{col}\t{:.12e}\n", hessian[(row, col)]));
        }
    }
    fs::write(path, text)?;
    Ok(())
}

fn ensure_parent_dir(path: &str) -> Result<()> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

/// Build the ` Lattice="..." pbc="..."` extxyz comment-line suffix for a system
/// (empty for non-periodic systems).
fn lattice_comment_suffix(system: &PeriodicSystem) -> String {
    let Some(lattice) = system.lattice else {
        return String::new();
    };
    let mut s = String::from(" Lattice=\"");
    for i in 0..3 {
        let v = lattice.cell.col[i] * BOHR_TO_ANGSTROM;
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!("{:.12} {:.12} {:.12}", v.x, v.y, v.z));
    }
    s.push_str("\" pbc=\"");
    s.push_str(if lattice.periodic[0] { "T" } else { "F" });
    s.push(' ');
    s.push_str(if lattice.periodic[1] { "T" } else { "F" });
    s.push(' ');
    s.push_str(if lattice.periodic[2] { "T" } else { "F" });
    s.push('"');
    s
}

/// Format one xyz frame (count line, comment line, Angstrom coordinates).
fn format_xyz_frame(system: &PeriodicSystem, comment: &str) -> String {
    let mut out = format!("{}\n{}\n", system.atoms.len(), comment);
    for atom in &system.atoms {
        let sym = crate::z_to_symbol(atom.z).unwrap_or("X");
        let pos = atom.position * BOHR_TO_ANGSTROM;
        out.push_str(&format!(
            "{:<2} {:>18.10} {:>18.10} {:>18.10}\n",
            sym, pos.x, pos.y, pos.z
        ));
    }
    out
}

fn write_optimization_xyz(path: &str, result: &crate::LbfgsResult) -> Result<()> {
    ensure_parent_dir(path)?;
    let comment = format!(
        "energy_Eh={:.16} grad_max_Eh_per_bohr={:.8e} scf_iterations={} scf_converged={}{}",
        result.energy,
        result.max_gradient,
        result.scf_iterations,
        result.scf_converged,
        lattice_comment_suffix(&result.system),
    );
    fs::write(path, format_xyz_frame(&result.system, &comment))?;
    Ok(())
}

/// Overwrite a crash-safe checkpoint with the geometry at the current step.
fn write_checkpoint_xyz(
    path: &str,
    system: &PeriodicSystem,
    iter: &crate::LbfgsIteration,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let comment = format!(
        "iter={} energy_Eh={:.16} grad_max_Eh_per_bohr={:.8e} scf_converged={}{}",
        iter.iteration,
        iter.energy,
        iter.gradient_max,
        iter.scf_converged,
        lattice_comment_suffix(system),
    );
    fs::write(path, format_xyz_frame(system, &comment))?;
    Ok(())
}

/// Append (or, on the first frame, (re)create) one frame of the optimization trajectory.
fn append_trajectory_frame(
    path: &str,
    system: &PeriodicSystem,
    iter: &crate::LbfgsIteration,
    truncate: bool,
) -> Result<()> {
    ensure_parent_dir(path)?;
    let comment = format!(
        "iter={} energy_Eh={:.16} grad_max_Eh_per_bohr={:.8e} scf_converged={}{}",
        iter.iteration,
        iter.energy,
        iter.gradient_max,
        iter.scf_converged,
        lattice_comment_suffix(system),
    );
    let frame = format_xyz_frame(system, &comment);
    if truncate {
        fs::write(path, frame)?;
    } else {
        use std::io::Write;
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        file.write_all(frame.as_bytes())?;
    }
    Ok(())
}

fn write_optimization_trace(path: &str, history: &[crate::LbfgsIteration]) -> Result<()> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    // `stress_max` and `volume_bohr3` are always written, so a plotting script
    // does not need to know whether the run relaxed the cell. On a fixed cell
    // they read 0 and the constant cell volume (0 for a molecule).
    let mut out = String::from(
        "iteration\tenergy_Eh\tdelta_energy_Eh\tgradient_rms_Eh_per_bohr\tgradient_max_Eh_per_bohr\taccepted_step_bohr\tline_search_trials\tscf_iterations\tscf_converged\tstress_max_Eh_per_bohr3\tvolume_bohr3\n",
    );
    for row in history {
        out.push_str(&format!(
            "{}\t{:.16e}\t{:.8e}\t{:.8e}\t{:.8e}\t{:.8e}\t{}\t{}\t{}\t{:.8e}\t{:.8e}\n",
            row.iteration,
            row.energy,
            row.delta_energy,
            row.gradient_rms,
            row.gradient_max,
            row.accepted_step,
            row.line_search_trials,
            row.scf_iterations,
            row.scf_converged,
            row.stress_max,
            row.volume,
        ));
    }
    fs::write(path, out)?;
    Ok(())
}

fn read_optional_i32_file(path: &str) -> Result<Option<i32>> {
    match fs::read_to_string(path) {
        Ok(text) => {
            let token = text
                .split_whitespace()
                .next()
                .ok_or_else(|| Gfn2Error::InvalidInput(format!("{path} is empty")))?;
            Ok(Some(token.parse::<i32>().map_err(|_| {
                Gfn2Error::InvalidInput(format!("{path} must contain one integer"))
            })?))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(Gfn2Error::Io(err)),
    }
}

fn read_optional_usize_file(path: &str) -> Result<Option<usize>> {
    match fs::read_to_string(path) {
        Ok(text) => {
            let token = text
                .split_whitespace()
                .next()
                .ok_or_else(|| Gfn2Error::InvalidInput(format!("{path} is empty")))?;
            Ok(Some(token.parse::<usize>().map_err(|_| {
                Gfn2Error::InvalidInput(format!("{path} must contain one non-negative integer"))
            })?))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(Gfn2Error::Io(err)),
    }
}

fn set_unpaired(target: &mut Option<usize>, value: usize, source: &str) -> Result<()> {
    if let Some(prev) = *target {
        if prev != value {
            return Err(Gfn2Error::InvalidInput(format!("conflicting spin specifications: previous --uhf {prev}, {source} implies --uhf {value}")));
        }
    }
    *target = Some(value);
    Ok(())
}

fn multipole_ewald(
    ewald: EwaldOptions,
    charged_pbc: ChargedCellTreatment,
    boundary: ElectrostaticBoundary,
) -> DampedMultipoleEwald3D {
    let mp_boundary = match boundary {
        ElectrostaticBoundary::Conducting => BoundaryCondition::Conducting,
        ElectrostaticBoundary::VacuumSphere => BoundaryCondition::VacuumSphere,
    };
    DampedMultipoleEwald3D::new(ewald)
        .with_boundary(mp_boundary)
        .with_charged_cell_treatment(charged_pbc)
}

fn td_reference_label(
    result: &ElectronicResult,
    kpoint_tda: bool,
    spin_adaptation: TdaSpinAdaptation,
) -> String {
    let closed_shell = result.unpaired_electrons == 0
        && result
            .alpha_occupations
            .iter()
            .zip(result.beta_occupations.iter())
            .all(|(&a, &b)| (a - b).abs() <= 1.0e-8);
    let reference_multiplicity = result.unpaired_electrons + 1;
    match (kpoint_tda, closed_shell, spin_adaptation) {
        (true, true, TdaSpinAdaptation::SpinConserving) => "closed-shell-kpoint-bloch".to_string(),
        (true, true, TdaSpinAdaptation::Singlet) => "closed-shell-kpoint-bloch-singlet".to_string(),
        (true, true, TdaSpinAdaptation::Triplet) => "closed-shell-kpoint-bloch-triplet".to_string(),
        (true, true, TdaSpinAdaptation::Multiplicity(m)) => {
            format!("closed-shell-kpoint-bloch-multiplicity-{m}")
        }
        (true, false, TdaSpinAdaptation::SpinConserving) => {
            "open-shell-kpoint-spin-conserving".to_string()
        }
        (true, false, TdaSpinAdaptation::Singlet) => {
            "open-shell-kpoint-spin-adapted-singlet".to_string()
        }
        (true, false, TdaSpinAdaptation::Triplet) => {
            "open-shell-kpoint-spin-adapted-triplet".to_string()
        }
        (true, false, TdaSpinAdaptation::Multiplicity(m)) if m == reference_multiplicity => {
            format!("open-shell-kpoint-spin-conserving-multiplicity-{m}")
        }
        (true, false, TdaSpinAdaptation::Multiplicity(m)) => {
            format!("open-shell-kpoint-spin-adapted-multiplicity-{m}")
        }
        (false, true, TdaSpinAdaptation::SpinConserving) => {
            "closed-shell-gamma-davidson".to_string()
        }
        (false, true, TdaSpinAdaptation::Singlet) => {
            "closed-shell-gamma-davidson-singlet".to_string()
        }
        (false, true, TdaSpinAdaptation::Triplet) => {
            "closed-shell-gamma-davidson-triplet".to_string()
        }
        (false, true, TdaSpinAdaptation::Multiplicity(m)) => {
            format!("closed-shell-gamma-davidson-multiplicity-{m}")
        }
        (false, false, TdaSpinAdaptation::SpinConserving) => {
            "open-shell-gamma-spin-conserving".to_string()
        }
        (false, false, TdaSpinAdaptation::Singlet) => {
            "open-shell-gamma-spin-adapted-singlet".to_string()
        }
        (false, false, TdaSpinAdaptation::Triplet) => {
            "open-shell-gamma-spin-adapted-triplet".to_string()
        }
        (false, false, TdaSpinAdaptation::Multiplicity(m)) if m == reference_multiplicity => {
            format!("open-shell-gamma-spin-conserving-multiplicity-{m}")
        }
        (false, false, TdaSpinAdaptation::Multiplicity(m)) => {
            format!("open-shell-gamma-spin-adapted-multiplicity-{m}")
        }
    }
}

fn parse_charged_pbc(s: &str) -> Result<ChargedCellTreatment> {
    match s.to_ascii_lowercase().as_str() {
        "reject" | "error" | "neutral-only" => Ok(ChargedCellTreatment::Reject),
        "background" | "neutralizing-background" | "uniform-background" => {
            Ok(ChargedCellTreatment::UniformNeutralizingBackground)
        }
        _ => Err(Gfn2Error::InvalidInput(format!(
            "invalid --charged-pbc value: {s}"
        ))),
    }
}

fn parse_ewald_boundary(s: &str) -> Result<ElectrostaticBoundary> {
    match s.to_ascii_lowercase().as_str() {
        "conducting" | "tin-foil" | "tinfoil" => Ok(ElectrostaticBoundary::Conducting),
        "vacuum" | "vacuum-sphere" | "spherical" => Ok(ElectrostaticBoundary::VacuumSphere),
        _ => Err(Gfn2Error::InvalidInput(format!(
            "invalid --ewald-boundary value: {s}"
        ))),
    }
}

fn parse_hessian_mode(s: &str) -> Result<HessianMode> {
    match s.to_ascii_lowercase().as_str() {
        "analytic" => Ok(HessianMode::Analytic),
        "semi-numerical" => Ok(HessianMode::SemiNumerical),
        "fd" => Ok(HessianMode::FiniteDifference),
        _ => Err(Gfn2Error::InvalidInput(format!(
            "invalid --hessian-mode value: {s} (expected analytic, semi-numerical or fd)"
        ))),
    }
}

fn take_arg(args: &[String], idx: usize, flag: &str) -> Result<String> {
    args.get(idx)
        .cloned()
        .ok_or_else(|| Gfn2Error::InvalidInput(format!("{flag} needs a value")))
}
fn parse_f64(s: &str, flag: &str) -> Result<f64> {
    s.parse::<f64>()
        .map_err(|_| Gfn2Error::InvalidInput(format!("{flag} must be a number")))
}
fn parse_usize(s: &str, flag: &str) -> Result<usize> {
    s.parse::<usize>().map_err(|_| {
        Gfn2Error::InvalidInput(format!("{flag} values must be non-negative integers"))
    })
}

/// Parse a `--dc-fragments` spec into the 0-based core lists
/// [`DcPartitionScheme::Fragments`] wants.
///
/// Fragments are separated by `;` or `/`; inside a fragment, 1-based atom
/// indices are separated by `,` (or whitespace) and `a-b` denotes the inclusive
/// range. `1-3;4-6` and `1,2,3/4,5,6` are the same two-fragment partition.
/// Only the syntax is checked here — disjointness and full coverage are
/// [`crate::dc::build_partition`]'s contract and are reported from there, so the
/// CLI cannot drift away from the library's own validation.
fn parse_dc_fragments(spec: &str) -> Result<Vec<Vec<usize>>> {
    let mut fragments = Vec::new();
    for group in spec.split([';', '/']) {
        let group = group.trim();
        if group.is_empty() {
            continue;
        }
        let mut atoms = Vec::new();
        for token in group.split([',', ' ', '\t']) {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            match token.split_once('-') {
                Some((first, last)) => {
                    let first = parse_usize(first.trim(), "--dc-fragments")?;
                    let last = parse_usize(last.trim(), "--dc-fragments")?;
                    if first == 0 || last < first {
                        return Err(Gfn2Error::InvalidInput(format!(
                            "--dc-fragments range must be 1-based and ascending, got {token}"
                        )));
                    }
                    atoms.extend((first..=last).map(|a| a - 1));
                }
                None => {
                    let atom = parse_usize(token, "--dc-fragments")?;
                    if atom == 0 {
                        return Err(Gfn2Error::InvalidInput(
                            "--dc-fragments atom indices are 1-based, got 0".to_string(),
                        ));
                    }
                    atoms.push(atom - 1);
                }
            }
        }
        if atoms.is_empty() {
            return Err(Gfn2Error::InvalidInput(
                "--dc-fragments fragment is empty".to_string(),
            ));
        }
        fragments.push(atoms);
    }
    if fragments.is_empty() {
        return Err(Gfn2Error::InvalidInput(
            "--dc-fragments needs at least one fragment, e.g. 1-3;4-6".to_string(),
        ));
    }
    Ok(fragments)
}

fn parse_periodic(s: &str) -> Result<[bool; 3]> {
    let sl = s.trim().to_ascii_lowercase();
    if sl == "none" || sl == "0" || sl == "false" || sl == "fff" {
        return Ok([false, false, false]);
    }
    if sl == "all" || sl == "xyz" || sl == "abc" || sl == "111" || sl == "ttt" || sl == "true" {
        return Ok([true, true, true]);
    }
    let normalized = sl.replace(',', " ");
    let tokens = normalized.split_whitespace().collect::<Vec<_>>();
    if tokens.len() == 3 {
        let mut out = [false; 3];
        for (i, token) in tokens.iter().enumerate() {
            out[i] = match *token {
                "t" | "true" | "1" | ".true." | "yes" | "y" => true,
                "f" | "false" | "0" | ".false." | "no" | "n" => false,
                _ => {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "invalid periodic boolean token: {token}"
                    )))
                }
            };
        }
        return Ok(out);
    }
    let mut out = [false, false, false];
    for c in sl.chars() {
        match c {
            'x' | 'a' => out[0] = true,
            'y' | 'b' => out[1] = true,
            'z' | 'c' => out[2] = true,
            _ => {
                return Err(Gfn2Error::InvalidInput(format!(
                    "invalid periodic specifier: {s}"
                )))
            }
        }
    }
    Ok(out)
}

fn print_usage() {
    eprintln!("{USAGE}");
}

/// The help text, as a constant so the tests can check it against the parser.
///
/// `every_parsed_flag_appears_in_the_usage_text` and
/// `every_documented_flag_is_accepted_by_the_parser` read this and the parser's
/// own source, so neither half can gain or lose a flag without the other
/// noticing. A constant rather than a `format!`: an interpolated help string
/// cannot be checked at compile time and the one placeholder it had
/// ([`GFN2_PARAM_ENV`]) is a name that has not changed since v0.4 —
/// `param_env_name_matches_the_usage_text` pins that it still agrees.
const USAGE: &str = "Usage:
  gfn2_rs [--param FILE] --xyz structure.xyz [options]
  gfn2_rs [--param FILE] --audit-elements
  gfn2_rs --licenses        print every licence and attribution notice compiled into
                            this binary (this project, the embedded xtb/tblite/dftd4/
                            multicharge/mctc-lib data, and every linked Rust crate)

--param is optional: the parameter file is resolved as --param FILE, then
GFN2_XTB_PARAM, then the bundled param_gfn2-xtb.txt embedded in this binary.

Modes:
  fixed-charge mode is the default. Provide --charges and optionally --multipoles.
  --electronic builds the STO-nG AO basis from the parameter file, solves the native SCC core,
               and derives Mulliken q/mu/theta from the density.

Options:
  --lattice ax ay az bx by bz cx cy cz
  --cell a b c alpha beta gamma
  --periodic/--pbc xyz|xy|x|none
  --charges charges.txt
  --multipoles multipoles.txt
  --electronic
  --check-elements | --audit-elements | --check-h-rn
                                      validate native H..Rn element coverage
  --charge Q | -c, --chrg Q
  -u, --uhf N | --multiplicity M
  --spinpol                            enable native collinear spin-polarization; the spGFN2 spin
                                       constants are bundled (data/param_spin_gfn2.txt, from tblite)
  --spin-param FILE                    override the bundled spin constants (env: GFN2_SPIN_PARAM)
  --no-spinpol                         intentionally use restricted-open-shell occupation-only GFN2
  --max-scf N --scf-tol X --mix X --eigen-tol X --etemp T
  --scf-accel adiis-cdiis|charge       SCC accelerator (default adiis-cdiis: Fock-space ADIIS->CDIIS
                                       with automatic fallback to the legacy charge-space
                                       DIIS/Broyden/mixing on divergence; charge = legacy only)
                                      SCF controls (defaults: 250 iterations, 1e-7 charge
                                      tolerance - shared with the Python/ASE front end)
  --dc [on|off] | --no-dc              EXPERIMENTAL divide-and-conquer SCC density. Bare --dc
                                       turns it on; --dc on|off and --no-dc say so explicitly.
                                       Energies, gradients and stress are finite-difference
                                       validated and work under --optimize; --hessian, --tda
                                       and --molden are refused on a DC density. Reported as
                                       dc_enabled / dc_subsystems either way
  --dc | --divide-and-conquer          EXPERIMENTAL divide-and-conquer SCC density (implies
                                       --electronic). Only the eigen-solve/density build is
                                       partitioned; H, S, SCC/3rd-order, AES, D4 and the Ewald
                                       electrostatics stay exact and full-system. Closed-shell
                                       only (molecular, Gamma or --kgrid meshes via a per-k DC
                                       step), needs --etemp > 0 (300 K default)
  --dc-buffer-radius R | --dc-buffer R buffer radius in Bohr around each core (default 12)
  --dc-core-atoms N                    target atoms per spatial-box core (default 64)
  --dc-fragments SPEC                  explicit cores instead of spatial boxes; 1-based, fragments
                                       separated by ; or /, e.g. \"1-3;4-6\" (mutually exclusive
                                       with --dc-core-atoms)
  --nprim N                            STO-nG primitive count per shell (default auto)
  --no-cn-hamiltonian                  drop the CN-dependent diagonal self-energy shift (KCN*)
  --cutoff R                           set all finite real-space cutoffs
  --repulsion-cutoff R                 repulsion cutoff in Bohr
  --scc-cutoff R                       local SCC residual cutoff in Bohr
  --cn-cutoff R --cn-smoothing W       coordination-number cutoff/smooth switch in Bohr
  --integral-cutoff R | --ao-cutoff R  AO image-sum cutoff in Bohr
  --integral-screening X | --ao-screen X | --no-integral-screening
                                      AO Gaussian-product screening threshold
  --no-d4
  --no-native-d4-reference             clear ElectronicOptions.allow_native_d4_reference
                                       (on by default). The native route is the only D4
                                       implementation in this build, so the flag currently
                                       changes no numbers; --allow-native-d4 stays accepted
                                       as a no-op alias
  --d4-cutoff R --d4-cn-cutoff R
  --no-d4-atm | --no-d4-threebody
  --d4-atm-cutoff R | --d4-threebody-cutoff R
  --d4-smoothing W | --d4-taper-width W --d4-atm-smoothing W --d4-atm-workers N
  --d4-eeqbc                           use SCF-independent EEQ-BC bond-capacitor charges for D4
                                       (non-PBC only; adds analytic dq/dR force, no Fock shift)
  --no-aes-scf --aes-cutoff R
  --experimental-corrections           preset: the calibrated experimental stack as one switch =
                                       --d4-eeqbc --experimental-lc --lc-omega 0.05 --lc-exx-lr 1.0576
                                       --lc-one-center-d d-only --q4 0.6499 (MOR41-fit uniform optimum,
                                       non-PBC only; later explicit flags override the preset values)
  --experimental-lc                    experimental range-separated exchange (LC-omega-xTB-style) on GFN2;
                                      non-PBC molecules only, spin-resolved SCF + analytic gradient
  --lc-omega W                         range-separation omega in bohr^-1 (default 0.3; supported 0..=1)
  --lc-exx-sr C --lc-exx-lr C          short-/long-range exact-exchange coefficients (default 0 / 1)
  --lc-exchange-density fluctuation|full
                                      density the exchange acts on (default fluctuation keeps GFN2 consistent;
                                      full is genuine omega-B97X-style and double-counts GFN2 exchange)
  --lc-one-center-d off|orbital-only|d-only
                                       experimental omega-independent onsite Fock-exchange (OFX) correction
                                       on the dual density fluctuation (non-PBC only). orbital-only = all
                                       s/p/d + cross shells; d-only = d shells only (no s/p double-count)
  --lc-diagnostics                     print LC method, omega, and component energies
  --q4 C | --fourth-order C            experimental parameter-free on-site 4th-order charge term;
                                       gamma4 = C * kappa^2 / eta adds E4 = (1/4) gamma4 q^4 to the
                                       SCC energy/Fock/gradient (C=0 default reproduces standard GFN2)
  --kgrid NX NY NZ --kshift            native energy path; --gradients uses Gamma real or Bloch k-point analytical path
  --kpoint-trs                         fold the Monkhorst-Pack mesh onto its time-reversal-irreducible
                                       half (k merged with -k); exact for the real SCC ground state,
                                       roughly halves the diagonalization work on non-Gamma meshes
  --ln-xtb-param FILE                  use the Ln-xTB lanthanide re-parametrization (Z=57-71, Zhang,
                                       JCC 2026, DOI 10.1002/jcc.70321). The parameters are NOT
                                       bundled: generate FILE from your own copy of that article's
                                       Supporting Information with the SOURCE REPOSITORY's
                                       scripts/extract_lnxtb_params.py (that script ships in no
                                       package -- not the wheel, not the crate), or set
                                       GFN2_LNXTB_PARAM. See docs/lnxtb_licensing.md in the
                                       source repository for why (docs/ is not in the wheel).
                                       4f is f-in-core; the reference protocol sets --uhf to the
                                       Ln(III) 4f unpaired count (La/Ce/Yb/Lu 0, Pr/Nd/Er/Tm 2,
                                       Pm/Sm/Dy/Ho 4, Eu/Gd/Tb 6 after even-electron parity flooring)
  --ln-xtb                             as above, taking the file from GFN2_LNXTB_PARAM (errors if unset)
  --pme-grid NX NY NZ --pme-order 2|4|6
                                       diagnostic PME reciprocal-space charge energy print
                                       (B-spline assignment order; PME is not wired into the SCC,
                                       which always uses direct Ewald)
  --td-gfn2 --td-gfn2-states N         TD-GFN2 states; Davidson for Gamma closed-shell,
                                      closed-shell Bloch k-point, spin-conserving
                                      open-shell Gamma/Bloch k-point references, and
                                      matching-pair non-Gamma open-shell singlet/triplet
  --td-spin spin-conserving|singlet|triplet|multiplicity:N
                                      TD spin channel or target multiplicity;
                                      spin-adapted sectors are used where supported
  --td-davidson-tol X                  TD-GFN2 Davidson residual tolerance (default 1e-5)
  --td-max-davidson-iter N             TD-GFN2 Davidson iteration cap (default 100)
  --td-guess-multiplier N              TD-GFN2 Davidson guess-space size per root (default 4)
  --td-gfn2-gradient-state N           analytical TD-GFN2 excited-state gradient for 1-based state N
  --cphf-tol X                         CPHF / Z-vector residual tolerance for the TD gradient,
                                       excited-state optimization and the analytic Hessian response.
                                       Default for ALL THREE is max(--gradient-scf-tol, 1e-10), which
                                       with the default --gradient-scf-tol 1e-8 is 1e-8; loosening
                                       --gradient-scf-tol therefore loosens the Hessian response too,
                                       and the relaxed Hessian is FIRST ORDER in this error
  --cphf-max-iter N                    CPHF / Z-vector iteration cap (default 200)
  --sp-gfn2 --sp-weight W              spin-projection diagnostic/correction
  --gradients                          native Rust analytical gradient (implies --electronic)
  --stress                             also compute and print analytical stress
                                       (implies --gradients, and so --electronic); components
                                       touching a non-periodic axis are reported as zero
  --no-stress | --no-grad-stress       skip the analytical stress (the default)
  --gradient-scf-tol X --gradient-polish N
  --optimize | --lbfgs                 native L-BFGS geometry optimization (ground state)
  --opt-excited-state N                 relax on TD-GFN2 excited state N (1-based) via the
                                        analytical excited-state gradient (implies --optimize --td-gfn2;
                                        pick the channel with --td-spin singlet|triplet|...)
  --opt-max-iter N --opt-grad-tol X
  --opt-history N --opt-max-step R --opt-initial-step R --opt-min-step R
  --opt-max-line-search N --opt-armijo X
  --no-opt-project-translation         keep the net translation in the optimizer step
                                       (projection is on by default)
  --opt-cell MODE                      relax the unit cell alongside the atoms (implies
                                       --optimize): fixed (default, atoms only) | volume
                                       (shape free, volume held exactly, needs all three axes
                                       periodic) | full (shape and volume free). Only strains
                                       between periodic axes are free, so a slab relaxes in
                                       its plane and never along the vacuum
  --opt-stress-tol X                   convergence threshold on the free stress components in
                                       Eh/bohr^3 (default 1e-6). Both the force and the
                                       stress must be below their tolerances before a cell
                                       relaxation is called converged
  --opt-output FILE                    optimized geometry (default <input>_opt.xyz, written every step)
  --opt-traj FILE | --no-opt-traj      multi-frame trajectory (default <input>_opt.traj.xyz)
  --opt-trace FILE                     per-iteration TSV trace (default <input>_opt.trace.tsv)
  --hessian | --freq                   analytic relaxed Hessian + mass-weighted frequencies (cm^-1)
  --hessian-fd-step X                  displacement (Bohr) of the semi-numerical relaxed Hessian
                                       (default 1e-4; must be positive)
  --hessian-mode MODE                  relaxed Hessian strategy: analytic (default) | semi-numerical | fd
  --hessian-fd | --hessian-validate    shorthand for the fully numerical Hessian: implies
                                       --freq and takes the finite-difference route, for
                                       checking the analytic one
  --hessian-out FILE                   write the analytic Hessian matrix (row col value TSV)
                                       The frequency list holds the 3N-n INTERNAL modes only
                                       (n = 6 molecule, 5 linear, 4 1D wire, 3 slab/crystal);
                                       every negative entry is a genuine imaginary mode.
  --scc-ladder                         the default; ask for the convergence ladder explicitly,
                                       which is useful after a --no-scc-ladder earlier in a
                                       generated argument list
  --no-scc-ladder                      do not retry an SCC solution that failed to converge or
                                       that is a MAXIMUM in the charges. The ladder is on by
                                       default: it walks progressively more damped settings
                                       until one converges to a minimum, and reports which
                                       rung it used. Every rung solves the same equations to
                                       the same tolerance; only the path differs
  --scc-search                         walk the whole ladder even when the first answer passes
                                       its physical test, and keep the LOWEST acceptable
                                       solution. Some references have more than one stable SCC
                                       solution; the variational principle picks the lower
  --scc-preset MODE                    which SCC settings to start from: auto (default),
                                       insulator (Fock-space ADIIS->CDIIS, fastest on every
                                       gapped system measured) or metal (damped charge-space
                                       mixing, and a warning if --etemp is 0, because a metal
                                       at zero electronic temperature has a discontinuous SCC
                                       map that no damping can converge). `auto` starts from
                                       the insulator settings and switches only if the first
                                       attempt fails AND the solution classifies as metallic
  --kerker-beta X                      Kerker-style preconditioning of the charge-space
                                       residual, damping each eigenmode of the shell Coulomb
                                       kernel by 1/(1 + X lambda). Aimed at the long-wavelength
                                       charge sloshing of a metal; 0 (default) is off, and it
                                       applies on the k-point path only
  --scc-trace FILE                     write the per-iteration SCC residual and its ratio to
                                       the previous one as a TSV. The shape of that sequence
                                       is what separates a slow iteration from an oscillating
                                       one from a stalled one; `scc_verdict` on stdout gives
                                       the same reading in one word
  --stability                          stability analysis of the converged solution: the
                                       on-site charge curvature, whether the frontier gap is
                                       open, and the lowest singlet (internal) and triplet
                                       (external, restricted-to-unrestricted) Tamm-Dancoff
                                       eigenvalues. A negative eigenvalue means the reference
                                       is a saddle point, not a minimum
  --orbitals | --print-orbitals        orbital energies (hartree and eV), occupations, and the
                                       frontier levels: HOMO, LUMO and the gap, per spin channel
                                       and, on a k-point run, across the whole Brillouin zone
                                       (the fundamental gap, flagged when it is indirect).
                                       Implies --electronic; costs nothing, the SCC already
                                       produced all of it
  --orbital-coefficients               also print the MO coefficient matrix (AO rows in the
                                       in-tree basis order, MO columns). Implies --orbitals;
                                       needs one extra diagonalization because the drivers keep
                                       the density and not the coefficients
  --modes | --normal-modes             also print each mode's eigenvector: the unit-norm
                                       Cartesian displacement pattern, atom-major. With
                                       --qpoint the eigenvector is complex and both parts are
                                       printed (the phase between cells is physical)
  --qpoint QX QY QZ                    with --freq on a periodic cell: phonon frequencies at
                                       this fractional wavevector via DFPT (periodic CPHF at
                                       q != 0; needs --no-d4 --no-aes-scf, a 3D cell and a
                                       closed-shell reference; prints all 3N branches)
  --molden FILE                       write the converged wavefunction (structure, STO-nG AO
                                       basis, MO coefficients/energies/occupations) as a Molden
                                       file for Multiwfn/Avogadro/Molden (implies --electronic;
                                       Gamma point only, not with --kgrid/--spinpol/--optimize/
                                       --hessian)
  --nn-weights FILE                    EXPERIMENTAL NN-xTB: run the single point through the
                                       trained .gfn2nn model in FILE, printing the plain GFN2
                                       energy alongside it. Adds the exact NN gradient with
                                       --gradients, the fully analytic NN Hessian and its
                                       frequencies with --freq, and the overlaid wavefunction
                                       (shifted basis exponents included) with --molden. Implies
                                       --electronic; molecular only (no PBC/--optimize/--ln-xtb/
                                       spin-polarization/experimental corrections/TD-GFN2, and no
                                       --qpoint or non-analytic --hessian-mode)
  --nn-fallback on|off                 EXPERIMENTAL NN-xTB out-of-domain fallback (default on):
                                       reject the learned parameter correction and report plain
                                       GFN2 when the network looks out of its trained domain
                                       (head saturation >= 0.9 of the clamp bound, an overlay the
                                       physical floors reject, or an SCC that only converges
                                       without the shift). A rejection prints a WARNING and sets
                                       nn_fallback USED. These are PROXIES for out-of-domain
                                       input, not a guarantee that GFN2 is more accurate
  --ewald-accuracy X --ewald-alpha A --ewald-real-cutoff R --ewald-recip-cutoff K
  --charged-pbc reject|background
  --ewald-boundary conducting|vacuum
  --angstrom --bohr --wrap             Angstrom is the default; use --bohr for Bohr input";

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(extra: &[&str]) -> Result<Cli> {
        let mut args = vec!["--xyz".to_string(), "structure.xyz".to_string()];
        args.extend(extra.iter().map(|s| s.to_string()));
        Ok(Cli::parse(args)?.expect("argument list is neither empty nor --help"))
    }

    #[test]
    fn dc_defaults_are_off_and_track_the_library_defaults() {
        let cli = parse(&[]).unwrap();
        let defaults = ElectronicOptions::default();
        assert!(!cli.dc_enabled);
        assert_eq!(cli.dc_buffer_radius, defaults.dc_buffer_radius);
        assert_eq!(cli.dc_core_atoms, None);
        assert!(cli.dc_fragments.is_none());
        assert_eq!(cli.dc_partition_scheme().unwrap(), defaults.dc_scheme);
    }

    #[test]
    fn dc_flag_enables_dc_and_implies_electronic() {
        for flag in ["--dc", "--divide-and-conquer"] {
            let cli = parse(&[flag]).unwrap();
            assert!(cli.dc_enabled, "{flag} must set dc_enabled");
            // The DC options are only read on the electronic path, so `--dc`
            // implies `--electronic` exactly the way `--tda` does.
            assert!(cli.electronic, "{flag} must imply --electronic");
        }
    }

    #[test]
    fn dc_buffer_radius_and_core_atoms_are_parsed() {
        let cli = parse(&["--dc", "--dc-buffer-radius", "7.5", "--dc-core-atoms", "24"]).unwrap();
        assert_eq!(cli.dc_buffer_radius, 7.5);
        assert_eq!(
            cli.dc_partition_scheme().unwrap(),
            DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: 24
            }
        );
        // Both spellings of each flag reach the same field. `--dc` is now
        // required alongside them: a tuning flag with the feature off used to
        // be accepted and ignored.
        let aliased =
            parse(&["--dc", "--dc-buffer", "7.5", "--dc-target-core-atoms", "24"]).unwrap();
        assert_eq!(aliased.dc_buffer_radius, cli.dc_buffer_radius);
        assert_eq!(
            aliased.dc_partition_scheme().unwrap(),
            cli.dc_partition_scheme().unwrap()
        );
    }

    /// `--dc` takes an optional value, and `--no-dc` is its explicit opposite:
    /// a script building an argument list from a configuration needs to be
    /// able to say "off" rather than omit the flag.
    #[test]
    fn dc_can_be_switched_on_and_off_explicitly() {
        for on in ["on", "true", "yes"] {
            let cli = parse(&["--dc", on]).unwrap();
            assert!(cli.dc_enabled, "--dc {on}");
            assert!(cli.electronic, "--dc {on} must imply --electronic");
        }
        for off in ["off", "false", "no"] {
            let cli = parse(&["--dc", off, "--electronic"]).unwrap();
            assert!(!cli.dc_enabled, "--dc {off}");
        }
        assert!(!parse(&["--dc", "--no-dc", "--electronic"]).unwrap().dc_enabled);
        assert!(parse(&["--no-dc", "--dc", "--electronic"]).unwrap().dc_enabled);
        // A bare `--dc` followed by an unrelated flag still means "on".
        let cli = parse(&["--dc", "--gradients"]).unwrap();
        assert!(cli.dc_enabled && cli.gradients);
    }

    /// A `--dc-*` tuning flag without the feature is a request that would be
    /// silently ignored, so it is an error instead.
    #[test]
    fn dc_tuning_without_the_feature_is_rejected() {
        for args in [
            vec!["--dc-buffer", "7.5"],
            vec!["--dc-core-atoms", "24"],
            vec!["--dc-fragments", "1-3;4-6"],
        ] {
            let mut with_electronic = vec!["--electronic"];
            with_electronic.extend(args.iter().copied());
            let err = parse(&with_electronic).unwrap_err().to_string();
            assert!(err.contains("divide-and-conquer path"), "{args:?}: {err}");
            let mut off = vec!["--no-dc", "--electronic"];
            off.extend(args.iter().copied());
            assert!(parse(&off).is_err(), "{args:?} with --no-dc must also fail");
        }
    }

    /// `-u/--uhf` enables `--spinpol` on its own, so a user asking for an
    /// open-shell Molden file trips a rejection they did not ask for. The
    /// message has to name the way out.
    #[test]
    fn molden_with_uhf_names_the_no_spinpol_escape() {
        let err = parse(&["--molden", "out.molden", "--uhf", "1"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("--no-spinpol"), "{err}");
        assert!(err.contains("-u/--uhf turned --spinpol on"), "{err}");
        // That route works.
        assert!(parse(&["--molden", "out.molden", "--uhf", "1", "--no-spinpol"]).is_ok());
        // An explicit --spinpol gets the plain message, with no hint about a
        // flag the user did not use.
        let err = parse(&["--molden", "out.molden", "--spinpol"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not support --spinpol"), "{err}");
        assert!(!err.contains("turned --spinpol on"), "{err}");
    }

    /// Two entries left the `--nn-weights` guard when the library grew past
    /// them: the fully analytic NN Hessian and the Molden export of the
    /// overlaid single point. Both have to parse now.
    #[test]
    fn nn_weights_accepts_frequencies_and_the_molden_export() {
        for spelling in ["--freq", "--hessian", "--frequencies"] {
            let cli = parse(&["--nn-weights", "model.gfn2nn", spelling])
                .unwrap_or_else(|e| panic!("--nn-weights {spelling}: {e}"));
            assert!(cli.hessian, "--nn-weights {spelling} must set hessian");
            assert_eq!(cli.nn_weights, "model.gfn2nn");
            assert!(cli.electronic, "--nn-weights {spelling}");
        }
        // The eigenvectors and the matrix dump ride along with the frequencies,
        // so neither is a flag that parses and is then quietly dropped.
        let cli = parse(&[
            "--nn-weights",
            "model.gfn2nn",
            "--freq",
            "--modes",
            "--hessian-out",
            "h.tsv",
        ])
        .unwrap();
        assert!(cli.hessian && cli.modes);
        assert_eq!(cli.hessian_out, "h.tsv");

        let cli = parse(&["--nn-weights", "model.gfn2nn", "--molden", "out.molden"]).unwrap();
        assert_eq!(cli.molden_out, "out.molden");
        assert!(cli.electronic, "--molden implies --electronic");
    }

    /// The seven combinations the guard has always refused still are, each by
    /// name. Widening a guard is how one stops guarding by accident, so this is
    /// the test that matters more than the two capabilities above.
    #[test]
    fn nn_weights_still_refuses_every_mode_it_never_supported() {
        for (extra, needle) in [
            (
                vec!["--kgrid", "2", "1", "1"],
                "lattice/PBC input (--lattice/--cell/--periodic/--kgrid/--pme-grid)",
            ),
            (
                vec!["--pme-grid", "8", "8", "8"],
                "lattice/PBC input (--lattice/--cell/--periodic/--kgrid/--pme-grid)",
            ),
            (vec!["--optimize"], "--optimize"),
            (vec!["--ln-xtb"], "--ln-xtb"),
            (
                vec!["--spinpol"],
                "spin-polarization (--spinpol/--spin-param/--sp-gfn2)",
            ),
            (
                vec!["--sp-gfn2"],
                "spin-polarization (--spinpol/--spin-param/--sp-gfn2)",
            ),
            (vec!["--d4-eeqbc"], "the experimental corrections"),
            (vec!["--experimental-lc"], "the experimental corrections"),
            (vec!["--tda"], "TDA / excited-state requests"),
            (vec!["--stress"], "--stress"),
        ] {
            let mut args = vec!["--nn-weights", "model.gfn2nn"];
            args.extend(extra.iter().copied());
            let err = parse(&args).unwrap_err().to_string();
            assert!(err.contains(needle), "{args:?}: {err}");
            assert!(err.contains("--nn-weights cannot be combined with"), "{args:?}: {err}");
        }
    }

    /// `--freq` being available is not a licence for the knobs that only mean
    /// something on the plain frequency route: a phonon wavevector needs a
    /// cell this path does not accept, and the NN Hessian has no
    /// semi-numerical or finite-difference variant to select.
    #[test]
    fn nn_weights_refuses_the_frequency_knobs_it_cannot_honour() {
        let err = parse(&[
            "--nn-weights",
            "model.gfn2nn",
            "--freq",
            "--qpoint",
            "0.1",
            "0",
            "0",
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains("--qpoint"), "{err}");
        for mode in ["semi-numerical", "fd"] {
            let err = parse(&[
                "--nn-weights",
                "model.gfn2nn",
                "--freq",
                "--hessian-mode",
                mode,
            ])
            .unwrap_err()
            .to_string();
            assert!(err.contains("--hessian-mode other than analytic"), "{mode}: {err}");
        }
        // The default mode is the one that runs, so it must not trip the guard.
        assert!(parse(&[
            "--nn-weights",
            "model.gfn2nn",
            "--freq",
            "--hessian-mode",
            "analytic"
        ])
        .is_ok());
    }

    /// `-u/--uhf` does NOT turn `--spinpol` on for an NN run, so the plain
    /// path's open-shell Molden rejection cannot fire here. Say no anyway,
    /// rather than write a file this path has never been validated to produce.
    #[test]
    fn nn_weights_refuses_an_open_shell_molden_export() {
        let err = parse(&[
            "--nn-weights",
            "model.gfn2nn",
            "--molden",
            "out.molden",
            "--uhf",
            "1",
        ])
        .unwrap_err()
        .to_string();
        assert!(err.contains("--molden"), "{err}");
        assert!(err.contains("-u/--uhf"), "{err}");
        // ... and it must not send the user after --no-spinpol, which is the
        // plain path's escape and is not one here.
        assert!(err.contains("--no-spinpol is not a way round it"), "{err}");
        // Closed shell is fine, and so is an open shell without the export.
        assert!(parse(&["--nn-weights", "model.gfn2nn", "--molden", "out.molden"]).is_ok());
        assert!(parse(&["--nn-weights", "model.gfn2nn", "--uhf", "1"]).is_ok());
    }

    /// The scope sentence every refusal ends with has to describe what the path
    /// actually does; it named only the energy and gradient after the Hessian
    /// and the export were enabled.
    #[test]
    fn the_nn_scope_sentence_names_the_frequency_and_molden_routes() {
        for needle in ["single-point energy", "gradient", "--freq", "--molden"] {
            assert!(NN_SCOPE.contains(needle), "NN_SCOPE lacks {needle:?}: {NN_SCOPE}");
        }
    }

    // -----------------------------------------------------------------------
    // The parser and the help text must describe the same CLI
    // -----------------------------------------------------------------------

    /// This file's own source, so the two checks below compare the parser with
    /// the help text mechanically.
    ///
    /// A hand-maintained table of flags would be a third thing to keep in sync
    /// and would drift from both. Reading the source instead means a flag
    /// cannot be added to the parser, or removed from it, without one of these
    /// tests noticing.
    const THIS_SOURCE: &str = include_str!("main_cli.rs");

    /// One entry per `match` arm of the argument parser: all the spellings
    /// that arm accepts.
    ///
    /// Grouped by arm rather than flattened, because an arm is one FEATURE and
    /// its spellings are alternatives. The help documents whichever spelling
    /// reads best — `--td-gfn2-states` rather than `--tda-states`,
    /// `--freq` rather than `--frequencies` — so the useful question is
    /// whether the feature is documented at all, not whether a particular
    /// name is. Aliases exist so an old script keeps working and a plausible
    /// guess lands; listing every one would treble the help without telling
    /// anyone anything.
    fn parser_flag_arms() -> Vec<ParsedArm> {
        let lines: Vec<&str> = THIS_SOURCE.lines().collect();
        let mut out = Vec::new();
        let mut index = 0usize;
        while index < lines.len() {
            let line = lines[index];
            let trimmed = line.trim_start();
            let indent = line.len() - trimmed.len();
            // 16 spaces is the arm indentation inside `Cli::parse`'s match.
            if indent != 16 || !trimmed.starts_with("\"--") {
                index += 1;
                continue;
            }
            // The arm head may run over several lines before `=>`.
            let mut head = String::new();
            let mut cursor = index;
            while cursor < lines.len() {
                head.push(' ');
                head.push_str(lines[cursor].trim());
                if lines[cursor].contains("=>") {
                    break;
                }
                cursor += 1;
            }
            let head = head.split("=>").next().unwrap_or(&head).to_string();
            let mut flags = Vec::new();
            for piece in head.split('|') {
                let piece = piece.trim().trim_matches(',');
                if let Some(flag) = piece.strip_prefix('"').and_then(|p| p.strip_suffix('"')) {
                    // A flag is one word. Error messages that happen to start
                    // with `--` and sit at this indentation are not arms.
                    if flag.starts_with("--") && !flag.contains(char::is_whitespace) {
                        flags.push(flag.to_string());
                    }
                }
            }
            // The body, up to the next arm at the same indentation.
            let mut body = String::new();
            let mut scan = cursor + 1;
            while scan < lines.len() {
                let next = lines[scan];
                let next_trimmed = next.trim_start();
                let next_indent = next.len() - next_trimmed.len();
                if next_indent <= 16
                    && (next_trimmed.starts_with('"') || next_trimmed.starts_with("other"))
                {
                    break;
                }
                body.push_str(next);
                body.push('\n');
                scan += 1;
            }
            if !flags.is_empty() {
                // A tombstone is an arm whose whole body is an error: the flag
                // was REMOVED and its name is kept only so an old script gets
                // a sentence about the replacement instead of "unknown
                // argument". It sets no field, so it is not a feature, and
                // putting it in the help would advertise something that does
                // not work.
                let tombstone = body.contains("return Err(") && !body.contains("cli.");
                out.push(ParsedArm { flags, tombstone });
            }
            index = scan.max(index + 1);
        }
        out
    }

    /// One `match` arm of the argument parser.
    struct ParsedArm {
        flags: Vec<String>,
        tombstone: bool,
    }

    /// Every spelling of every arm, flattened.
    fn parser_flags() -> Vec<String> {
        let mut out: Vec<String> = parser_flag_arms()
            .into_iter()
            .flat_map(|arm| arm.flags)
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Every `--flag` token that appears in the usage text.
    ///
    /// The help lists alternatives as `--periodic/--pbc` and
    /// `--optimize | --lbfgs`, so tokens split on `/` and `|` as well as on
    /// whitespace; without that, `--periodic/--pbc` reads as one flag named
    /// neither of those things.
    fn usage_flags() -> Vec<String> {
        let mut out = Vec::new();
        for token in USAGE.split(|c: char| c.is_whitespace() || c == '/' || c == '|') {
            let token = token.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-');
            if token.starts_with("--") && token.len() > 2 && !token.ends_with('-') {
                out.push(token.to_string());
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// Every feature the parser accepts is in the help text under at least one
    /// of its spellings.
    ///
    /// A flag that works but is documented nowhere is a flag nobody will use,
    /// and one that gets removed without anyone noticing it was load-bearing.
    #[test]
    fn every_parsed_flag_appears_in_the_usage_text() {
        let documented = usage_flags();
        let missing: Vec<Vec<String>> = parser_flag_arms()
            .into_iter()
            .filter(|arm| !arm.tombstone)
            .filter(|arm| !arm.flags.iter().any(|flag| documented.contains(flag)))
            .map(|arm| arm.flags)
            .collect();
        assert!(
            missing.is_empty(),
            "these flags are parsed but no spelling of them is in the usage text: {missing:?}"
        );
    }

    /// A flag that was removed is refused with a sentence about what replaced
    /// it, not with "unknown argument".
    ///
    /// That is the whole reason those arms still exist. If one ever stops
    /// carrying an explanation it may as well be deleted, and this test says
    /// so.
    #[test]
    fn removed_flags_are_refused_with_an_explanation() {
        let tombstones: Vec<Vec<String>> = parser_flag_arms()
            .into_iter()
            .filter(|arm| arm.tombstone)
            .map(|arm| arm.flags)
            .collect();
        assert!(
            tombstones.len() >= 4,
            "expected the removed external-reference and fixed-density routes to still be \
             recognised, found {tombstones:?}"
        );
        for arm in &tombstones {
            for flag in arm {
                let err = parse(&[flag]).unwrap_err().to_string();
                assert!(
                    !err.contains("unknown"),
                    "{flag} is a removed flag and must say what replaced it, not \
                     \"unknown argument\": {err}"
                );
                assert!(
                    err.contains("removed") || err.contains("not accepted"),
                    "{flag}: {err}"
                );
            }
        }
    }

    /// Every flag the help text mentions is one the parser accepts.
    ///
    /// The complement of the test above, and the one that catches a rename:
    /// documenting `--foo` while the parser answers to `--bar` leaves both
    /// halves individually consistent and the CLI broken.
    #[test]
    fn every_documented_flag_is_accepted_by_the_parser() {
        let parsed = parser_flags();
        let mut undefined = Vec::new();
        for flag in usage_flags() {
            if parsed.contains(&flag) {
                continue;
            }
            // A flag may also be handled outside the main match (the
            // `--no-...` negations of value flags, say). Ask the parser
            // directly: anything it calls unknown is genuinely undefined.
            // `Cli::parse` rather than the test helper, because `--help`
            // legitimately returns `Ok(None)` and the helper unwraps it.
            let args = vec![
                "--xyz".to_string(),
                "structure.xyz".to_string(),
                flag.clone(),
            ];
            let refused = match Cli::parse(args) {
                Err(err) => err.to_string().contains("unknown"),
                Ok(_) => false,
            };
            if refused {
                undefined.push(flag);
            }
        }
        assert!(
            undefined.is_empty(),
            "the usage text documents flags the parser rejects as unknown: {undefined:?}"
        );
    }

    /// The help text names the parameter environment variable literally, so
    /// this is what keeps it agreeing with the constant.
    #[test]
    fn param_env_name_matches_the_usage_text() {
        assert!(
            USAGE.contains(crate::GFN2_PARAM_ENV),
            "the usage text must name {} as the parameter environment variable",
            crate::GFN2_PARAM_ENV
        );
    }

    /// The parser really does refuse a flag it does not know, which is what
    /// makes the test above meaningful.
    #[test]
    fn an_unknown_flag_is_refused_by_name() {
        let err = parse(&["--not-a-real-flag"]).unwrap_err().to_string();
        assert!(err.contains("unknown"), "{err}");
        assert!(err.contains("--not-a-real-flag"), "{err}");
    }

    /// `--gradients` and `--stress` turn the single point on by themselves.
    ///
    /// They did not, and a run with `--gradients` alone fell through to the
    /// fixed-charge path: a repulsion-only energy, no gradient, no warning.
    #[test]
    fn gradient_flags_imply_the_electronic_single_point() {
        for spelling in ["--gradients", "--gradient", "--grad"] {
            let cli = parse(&[spelling]).unwrap();
            assert!(cli.gradients, "{spelling}");
            assert!(cli.electronic, "{spelling} must imply --electronic");
            assert!(!cli.stress, "{spelling} must not turn the stress on");
        }
        for spelling in ["--stress", "--grad-stress", "--gradient-stress"] {
            let cli = parse(&[spelling]).unwrap();
            assert!(cli.stress && cli.gradients && cli.electronic, "{spelling}");
        }
    }

    /// The SCC convergence knobs parse, validate, and leave the defaults
    /// where they were.
    #[test]
    fn scc_convergence_flags_parse_and_default_to_off() {
        let base = parse(&["--electronic"]).unwrap();
        assert_eq!(base.scc_preset, CliSccPreset::Auto);
        assert_eq!(base.kerker_beta, 0.0);
        assert!(base.scc_trace.is_empty());

        for (text, expected) in [
            ("auto", CliSccPreset::Auto),
            ("insulator", CliSccPreset::Insulator),
            ("metal", CliSccPreset::Metal),
            ("METALLIC", CliSccPreset::Metal),
        ] {
            let cli = parse(&["--scc-preset", text]).unwrap();
            assert_eq!(cli.scc_preset, expected, "{text}");
            assert!(cli.electronic, "{text} must imply --electronic");
        }
        assert!(parse(&["--scc-preset", "semiconductor"]).is_err());

        let cli = parse(&["--kerker-beta", "1.5"]).unwrap();
        assert_eq!(cli.kerker_beta, 1.5);
        assert!(cli.electronic);
        // Zero is the documented way to switch it off, so it must parse.
        assert_eq!(parse(&["--kerker-beta", "0"]).unwrap().kerker_beta, 0.0);
        assert!(parse(&["--kerker-beta", "-1"]).is_err());
        assert!(parse(&["--kerker-beta", "nan"]).is_err());

        let cli = parse(&["--scc-trace", "out.tsv"]).unwrap();
        assert_eq!(cli.scc_trace, "out.tsv");
        assert!(cli.electronic);
    }

    /// The metal preset warns about a zero electronic temperature, because
    /// that is the one setting no amount of damping can rescue.
    #[test]
    fn the_metal_preset_warns_about_zero_electronic_temperature() {
        let mut options = ElectronicOptions {
            electronic_temperature: 0.0,
            ..ElectronicOptions::default()
        };
        assert!(CliSccPreset::Metal.warning(&options).is_some());
        options.electronic_temperature = 300.0;
        assert!(CliSccPreset::Metal.warning(&options).is_none());
        // Only the metal preset makes that claim.
        options.electronic_temperature = 0.0;
        assert!(CliSccPreset::Auto.warning(&options).is_none());
        assert!(CliSccPreset::Insulator.warning(&options).is_none());
    }

    /// `--opt-cell` turns the optimizer on by itself, refuses the combinations
    /// it cannot serve, and leaves the default alone.
    #[test]
    fn opt_cell_parses_its_modes_and_implies_the_optimizer() {
        assert_eq!(
            parse(&["--optimize"]).unwrap().opt_cell,
            CellRelaxation::Fixed,
            "the cell stays fixed unless asked"
        );
        for (text, expected) in [
            ("fixed", CellRelaxation::Fixed),
            ("volume", CellRelaxation::FixedVolume),
            ("full", CellRelaxation::Full),
        ] {
            let cli = parse(&["--opt-cell", text]).unwrap();
            assert_eq!(cli.opt_cell, expected, "{text}");
            assert_eq!(
                cli.optimize,
                expected != CellRelaxation::Fixed,
                "only a relaxing cell implies --optimize ({text})"
            );
        }
        assert!(parse(&["--opt-cell", "sometimes"]).is_err());
        // The stress tolerance is validated like every other optimizer knob.
        assert!(parse(&["--opt-cell", "full", "--opt-stress-tol", "1e-7"]).is_ok());
        assert!(parse(&["--opt-cell", "full", "--opt-stress-tol", "0"]).is_err());
        assert!(parse(&["--opt-cell", "full", "--opt-stress-tol", "-1e-6"]).is_err());
        // An excited-state surface has no stress, so there is nothing to relax
        // the cell against.
        let err = parse(&["--opt-cell", "full", "--opt-excited-state", "1"])
            .unwrap_err()
            .to_string();
        assert!(err.contains("--opt-excited-state"), "{err}");
    }

    /// `--orbitals` needs a converged density, so it turns the single point
    /// on; `--orbital-coefficients` is a superset of it.
    #[test]
    fn orbital_flags_imply_the_electronic_single_point() {
        for spelling in ["--orbitals", "--print-orbitals"] {
            let cli = parse(&[spelling]).unwrap();
            assert!(cli.orbitals, "{spelling}");
            assert!(cli.electronic, "{spelling} must imply --electronic");
            assert!(!cli.orbital_coefficients, "{spelling}");
        }
        for spelling in ["--orbital-coefficients", "--orbitals-coefficients"] {
            let cli = parse(&[spelling]).unwrap();
            assert!(cli.orbital_coefficients && cli.orbitals && cli.electronic, "{spelling}");
        }
        assert!(!parse(&["--electronic"]).unwrap().orbitals);
    }

    /// The DC density is validated for energies, gradients and stress and for
    /// nothing else; the surfaces it does not cover say so.
    #[test]
    fn dc_is_refused_on_the_unvalidated_surfaces() {
        for (flags, needle) in [
            (vec!["--dc", "--hessian"], "--hessian/--freq"),
            (vec!["--dc", "--tda"], "--tda/--td-gfn2"),
            (vec!["--dc", "--molden", "out.molden"], "--molden"),
            (vec!["--dc", "--orbitals"], "--orbitals"),
            (vec!["--dc", "--orbital-coefficients"], "--orbitals"),
            (vec!["--dc", "--stability"], "--stability"),
        ] {
            let err = parse(&flags).unwrap_err().to_string();
            assert!(err.contains(needle), "{flags:?}: {err}");
            assert!(err.contains("finite-difference validated"), "{flags:?}: {err}");
        }
        // The combinations that ARE validated stay available.
        assert!(parse(&["--dc", "--gradients"]).is_ok());
        assert!(parse(&["--dc", "--optimize"]).is_ok());
    }

    #[test]
    fn dc_fragments_accept_ranges_lists_and_both_separators() {
        let expected = vec![vec![0, 1, 2], vec![3, 4, 5]];
        for spec in ["1-3;4-6", "1,2,3/4,5,6", " 1-3 ; 4 5 6 "] {
            let cli = parse(&["--dc", "--dc-fragments", spec]).unwrap();
            assert_eq!(
                cli.dc_partition_scheme().unwrap(),
                DcPartitionScheme::Fragments(expected.clone()),
                "spec {spec:?}"
            );
        }
    }

    #[test]
    fn dc_fragments_reject_zero_based_and_descending_input() {
        // Indices are 1-based, so 0 is always a user error rather than atom 1.
        assert!(parse(&["--dc-fragments", "0-3"]).is_err());
        assert!(parse(&["--dc-fragments", "1,0"]).is_err());
        assert!(parse(&["--dc-fragments", "5-2"]).is_err());
        assert!(parse(&["--dc-fragments", ";"]).is_err());
    }

    #[test]
    fn dc_fragments_and_core_atoms_together_are_rejected() {
        let cli = parse(&["--dc", "--dc-fragments", "1-3;4-6", "--dc-core-atoms", "24"]).unwrap();
        // Parsing accepts both; resolving the scheme is where the conflict is
        // reported, so the user gets one clear message instead of a silent win.
        assert!(cli.dc_partition_scheme().is_err());
    }
}
