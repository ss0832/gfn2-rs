// SPDX-License-Identifier: GPL-3.0-or-later
extern crate gfn2_rs_core as gfn2_rs;
use gfn2_rs::electronic::{run_electronic_core, ElectronicOptions, ElectronicResult};
use gfn2_rs::math::{Mat3, Vec3};
use gfn2_rs::model::{
    ChargedCellTreatment, Cutoffs, ElectrostaticBoundary, EwaldOptions, Gfn2PbcModel,
    PeriodicElectrostatics,
};
use gfn2_rs::multipole::{parse_multipoles_file, BoundaryCondition, DampedMultipoleEwald3D};
use gfn2_rs::params::Gfn2Parameters;
use gfn2_rs::spin::{SpinPolarizationOptions, SpinPolarizationParameters};
use gfn2_rs::system::{parse_charges_file, PeriodicSystem};
use gfn2_rs::{
    compute_hessian, compute_spin_projection_from_electronic, direct_aes_potentials,
    lbfgs_optimize_excited_state_with_observer, lbfgs_optimize_with_observer,
    native_analytic_gradient, pme_reciprocal_charge_energy, resolve_param_path,
    solve_kpoint_td_gfn2_from_electronic, solve_spin_conserving_open_shell_tda_from_electronic,
    solve_tda_from_electronic, symmetric_eigen_jacobi, td_gfn2_excited_state_gradient_from_ground,
    validate_h_to_rn_coverage, CphfOptions, Gfn2Error, HessianOptions, KPointGrid, Lattice,
    LbfgsIteration, LbfgsOptions, Matrix, NativeAnalyticGradientOptions, PmeOptions, Result,
    SpinProjectionOptions, TdGfn2ExcitedStateGradientResult, TdGfn2GradientOptions, TdaOptions,
    TdaSpinAdaptation, AUTO_NPRIM, GFN2_PARAM_ENV,
};
use gfn2_rs::{
    D4ChargeSource, ExchangeDensity, OneCenterDMode, OneCenterDOptions, RangeSeparationOptions,
};
use std::{env, fs};

const BOHR_TO_ANGSTROM: f64 = 1.0 / gfn2_rs::system::ANGSTROM_TO_BOHR;

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        eprintln!();
        print_usage();
        std::process::exit(2);
    }
}

fn run() -> Result<()> {
    let _profile_guard = gfn2_rs::profile::report_on_drop();
    let cli = Cli::parse(env::args().skip(1).collect())?;
    let param_path =
        resolve_param_path((!cli.param_path.is_empty()).then_some(cli.param_path.as_str()))?;
    let params = Gfn2Parameters::from_file(&param_path)?;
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
            scf_broyden: false,
            scf_broyden_size: 8,
            level_shift: 0.0,
            level_shift_decay: 0.5,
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
            enable_cn_hamiltonian: !cli.no_cn_hamiltonian,
            enable_d4: !cli.no_d4,
            d4_charge_source: if cli.d4_eeqbc {
                D4ChargeSource::EeqBc
            } else {
                D4ChargeSource::Scf
            },
            allow_native_d4_reference: true,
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
        };
        let gradient_options = NativeAnalyticGradientOptions {
            electronic: opts.clone(),
            include_repulsion: true,
            include_scc: true,
            include_d4: !cli.no_d4,
            include_aes: !cli.no_aes_scf,
            scf_tolerance_cap: cli.gradient_scf_tol,
            compute_stress: cli.stress,
        };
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
            run_electronic_core(&system, &model, opts.clone())?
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
                        tda: TdaOptions {
                            n_states: cli.tda_states,
                            spin_adaptation: cli.td_spin_adaptation,
                            ..TdaOptions::default()
                        },
                        cphf: CphfOptions {
                            tol: cli.gradient_scf_tol.max(1.0e-10),
                            max_iter: 200,
                        },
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
        println!("electronic_Eh       {:.16}", result.electronic_energy);
        println!("repulsion_Eh        {:.16}", result.repulsion_energy);
        println!("isotropic_scc_Eh    {:.16}", result.isotropic_scc_energy);
        println!("third_order_Eh      {:.16}", result.third_order_energy);
        let q4_c = gfn2_rs::electronic::fourth_order_coefficient();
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
                    assignment_order: 2,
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
            let tda_options = TdaOptions {
                n_states: cli.tda_states,
                spin_adaptation: cli.td_spin_adaptation,
                ..TdaOptions::default()
            };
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
                println!("analytic_stress_Eh_per_bohr3 {:.8} {:.8} {:.8} {:.8} {:.8} {:.8} {:.8} {:.8} {:.8}",
                    ng.stress[0][0], ng.stress[0][1], ng.stress[0][2],
                    ng.stress[1][0], ng.stress[1][1], ng.stress[1][2],
                    ng.stress[2][0], ng.stress[2][1], ng.stress[2][2]);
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
    pme_grid: Option<[usize; 3]>,
    tda: bool,
    tda_states: usize,
    td_spin_adaptation: TdaSpinAdaptation,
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
    hessian: bool,
    hessian_out: String,
    hessian_fd: bool,
    check_element_coverage: bool,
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
}

impl Cli {
    fn spin_polarization_options(&self) -> Result<SpinPolarizationOptions> {
        if self.spinpol {
            let path = self.spin_param_path.as_deref().ok_or_else(|| Gfn2Error::InvalidInput(
                "--spinpol requires --spin-param FILE because spin-polarization constants are not in param_gfn2-xtb.txt".to_string()
            ))?;
            Ok(SpinPolarizationOptions {
                enabled: true,
                parameters: SpinPolarizationParameters::from_file(path)?,
            })
        } else {
            Ok(SpinPolarizationOptions::default())
        }
    }

    fn parse(args: Vec<String>) -> Result<Self> {
        if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
            print_usage();
            std::process::exit(0);
        }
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
            max_scf: 250,
            scf_tol: 1.0e-7,
            mix: 0.35,
            nprim: AUTO_NPRIM,
            eigen_tol: 1.0e-12,
            // GFN2 reference (xtb/tblite) default electronic temperature.
            etemp: 300.0,
            q4: 0.0,
            no_cn_hamiltonian: false,
            no_d4: false,
            allow_native_d4: false,
            no_d4_atm: false,
            no_aes_scf: false,
            kgrid: None,
            kshift: false,
            pme_grid: None,
            tda: false,
            tda_states: 5,
            td_spin_adaptation: TdaSpinAdaptation::SpinConserving,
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
            hessian: false,
            hessian_out: String::new(),
            hessian_fd: false,
            check_element_coverage: false,
            d4_eeqbc: false,
            experimental_lc: false,
            lc_omega: 0.3,
            lc_exx_sr: 0.0,
            lc_exx_lr: 1.0,
            lc_exchange_full: false,
            lc_one_center_d: OneCenterDMode::Off,
            lc_diagnostics: false,
        };
        let mut charge_set = false;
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
                    use gfn2_rs::experimental_corrections as ec;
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
                "--allow-native-d4" => cli.allow_native_d4 = true,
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
                "--gradients" | "--gradient" | "--grad" => cli.gradients = true,
                "--stress" | "--grad-stress" | "--gradient-stress" => {
                    cli.gradients = true;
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
                "--hessian-fd" | "--hessian-validate" => {
                    cli.hessian = true;
                    cli.electronic = true;
                    cli.hessian_fd = true;
                }
                "--no-opt-project-translation" => cli.opt_project_translation = false,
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
        if cli.spin_param_path.is_some() {
            cli.spinpol = true;
        }
        if !cli.no_spinpol && cli.unpaired_electrons.unwrap_or(0) > 0 {
            cli.spinpol = true;
        }
        if cli.spinpol && cli.no_spinpol {
            return Err(Gfn2Error::InvalidInput(
                "--spinpol/--spin-param and --no-spinpol are mutually exclusive".to_string(),
            ));
        }
        if cli.spinpol && cli.spin_param_path.is_none() {
            return Err(Gfn2Error::InvalidInput("open-shell spin-polarized GFN2 requires --spin-param FILE because spin-polarization constants are not stored in param_gfn2-xtb.txt; pass --no-spinpol to intentionally use restricted-open-shell occupation-only GFN2".to_string()));
        }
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
        Ok(cli)
    }
}

fn run_lbfgs_cli(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    mut gradient_options: NativeAnalyticGradientOptions,
    cli: &Cli,
) -> Result<()> {
    gradient_options.compute_stress = false;
    let options = LbfgsOptions {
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
            tda: TdaOptions {
                n_states: cli.tda_states,
                spin_adaptation: cli.td_spin_adaptation,
                ..TdaOptions::default()
            },
            cphf: CphfOptions {
                tol: cli.gradient_scf_tol.max(1.0e-10),
                max_iter: 200,
            },
            state_index,
        };
        lbfgs_optimize_excited_state_with_observer(system, model, td_options, options, observer)?
    } else {
        println!("opt_objective       ground-state");
        lbfgs_optimize_with_observer(system, model, gradient_options, options, observer)?
    };

    for row in &result.history {
        println!(
            "opt_iter {:5} energy_Eh {:+.16e} dE_Eh {:+.8e} grad_rms {:+.8e} grad_max {:+.8e} step_bohr {:.8e} ls {:2} scf_iter {:4} scf_converged {}",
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
-u/--uhf (open-shell occupation) and optionally --spinpol --spin-param FILE.",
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
    let result = compute_hessian(
        system,
        model,
        &electronic,
        HessianOptions {
            include_fixed_charge: true,
            include_d4: !cli.no_d4,
            include_aes_frozen: !cli.no_aes_scf,
            include_cphf_response: true,
            include_direct_pulay: true,
            finite_difference_step: 1.0e-4,
            electronic_options: Some(opts.clone()),
        },
    )?;

    let ndim = result.hessian.rows();
    println!("mode                native-hessian");
    println!("relaxed             true");
    println!("basis_functions     {}", electronic.basis.len());
    println!("scf_iterations      {}", electronic.iterations);
    println!("scf_converged       {}", electronic.converged);
    println!("hessian_dim         {ndim}");
    println!(
        "acoustic_sum_rule_max_abs {:.6e}",
        acoustic_sum_rule_max(&result.hessian)
    );

    let freqs = vibrational_frequencies_cm(system, &result.hessian)?;
    let n_imag = freqs.iter().filter(|&&f| f < -10.0).count();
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
                .filter(|&&f| f < -10.0)
                .map(|f| format!("{f:.2}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    if !cli.hessian_out.is_empty() {
        write_hessian_matrix(&cli.hessian_out, &result.hessian)?;
        println!("hessian_out         {}", cli.hessian_out);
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
/// |sum over atoms of H[row, 3*atom+axis]| (should be ~0).
fn acoustic_sum_rule_max(hessian: &Matrix) -> f64 {
    let nat = hessian.rows() / 3;
    let mut max_abs = 0.0_f64;
    for row in 0..hessian.rows() {
        for beta in 0..3 {
            let mut sum = 0.0;
            for atom_b in 0..nat {
                sum += hessian[(row, 3 * atom_b + beta)];
            }
            max_abs = max_abs.max(sum.abs());
        }
    }
    max_abs
}

fn matmul(a: &Matrix, b: &Matrix) -> Matrix {
    let n = a.rows();
    let k = a.cols();
    let m = b.cols();
    let mut out = Matrix::zeros(n, m);
    for i in 0..n {
        for l in 0..k {
            let ail = a[(i, l)];
            if ail == 0.0 {
                continue;
            }
            for j in 0..m {
                out[(i, j)] += ail * b[(l, j)];
            }
        }
    }
    out
}

/// Gram-Schmidt `v` against `basis`; push the normalized remainder if significant.
fn orthonormalize_push(mut v: Vec<f64>, basis: &mut Vec<Vec<f64>>) {
    for b in basis.iter() {
        let d: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
        for (vi, bi) in v.iter_mut().zip(b) {
            *vi -= d * bi;
        }
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1.0e-8 {
        for vi in v.iter_mut() {
            *vi /= norm;
        }
        basis.push(v);
    }
}

/// Mass-weighted, Eckart-projected vibrational frequencies (cm^-1) from a Cartesian
/// Hessian (Eh/bohr^2). Negative entries denote imaginary modes (saddle directions).
fn vibrational_frequencies_cm(system: &PeriodicSystem, hessian: &Matrix) -> Result<Vec<f64>> {
    const CM_PER_SQRT_AU: f64 = 5140.4848; // cm^-1 per sqrt(Eh/(bohr^2*amu))
    let n = system.atoms.len();
    let ndim = 3 * n;
    if hessian.rows() != ndim || hessian.cols() != ndim {
        return Err(Gfn2Error::InvalidInput(
            "Hessian dimension does not match the atom count".to_string(),
        ));
    }
    let masses: Vec<f64> = system
        .atoms
        .iter()
        .map(|a| gfn2_rs::data_tables::relative_atomic_mass(a.z))
        .collect();
    if masses.iter().any(|&m| m <= 0.0) {
        return Err(Gfn2Error::InvalidInput(
            "missing an atomic mass needed for the frequency analysis".to_string(),
        ));
    }
    let msqrt: Vec<f64> = (0..ndim).map(|i| masses[i / 3].sqrt()).collect();
    let mut hmw = Matrix::zeros(ndim, ndim);
    for i in 0..ndim {
        for j in 0..ndim {
            let v = 0.5 * (hessian[(i, j)] + hessian[(j, i)]);
            hmw[(i, j)] = v / (msqrt[i] * msqrt[j]);
        }
    }
    // Eckart translation/rotation vectors (mass-weighted) about the center of mass.
    let total_mass: f64 = masses.iter().sum();
    let mut com = Vec3::zero();
    for (a, atom) in system.atoms.iter().enumerate() {
        com += atom.position * masses[a];
    }
    com = com / total_mass;
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for axis in 0..3 {
        let mut t = vec![0.0; ndim];
        for a in 0..n {
            t[3 * a + axis] = msqrt[3 * a];
        }
        orthonormalize_push(t, &mut basis);
    }
    for axis in 0..3 {
        let mut r = vec![0.0; ndim];
        for (a, atom) in system.atoms.iter().enumerate() {
            let sm = msqrt[3 * a];
            let p = atom.position - com;
            let d = match axis {
                0 => Vec3::new(0.0, -p.z, p.y),
                1 => Vec3::new(p.z, 0.0, -p.x),
                _ => Vec3::new(-p.y, p.x, 0.0),
            };
            r[3 * a] = sm * d.x;
            r[3 * a + 1] = sm * d.y;
            r[3 * a + 2] = sm * d.z;
        }
        orthonormalize_push(r, &mut basis);
    }
    // Projector P = I - sum_k q_k q_k^T ; project the Hessian: Hp = P Hmw P.
    let mut p = Matrix::identity(ndim);
    for q in &basis {
        for i in 0..ndim {
            let qi = q[i];
            if qi == 0.0 {
                continue;
            }
            for j in 0..ndim {
                p[(i, j)] -= qi * q[j];
            }
        }
    }
    let hp = matmul(&matmul(&p, &hmw), &p);
    let eig = symmetric_eigen_jacobi(&hp, 1.0e-12, 100)?;
    let mut freqs: Vec<f64> = eig
        .values
        .iter()
        .map(|&lam| lam.signum() * lam.abs().sqrt() * CM_PER_SQRT_AU)
        .collect();
    freqs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Ok(freqs)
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
        let sym = gfn2_rs::z_to_symbol(atom.z).unwrap_or("X");
        let pos = atom.position * BOHR_TO_ANGSTROM;
        out.push_str(&format!(
            "{:<2} {:>18.10} {:>18.10} {:>18.10}\n",
            sym, pos.x, pos.y, pos.z
        ));
    }
    out
}

fn write_optimization_xyz(path: &str, result: &gfn2_rs::LbfgsResult) -> Result<()> {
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
    iter: &gfn2_rs::LbfgsIteration,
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
    iter: &gfn2_rs::LbfgsIteration,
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

fn write_optimization_trace(path: &str, history: &[gfn2_rs::LbfgsIteration]) -> Result<()> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut out = String::from(
        "iteration\tenergy_Eh\tdelta_energy_Eh\tgradient_rms_Eh_per_bohr\tgradient_max_Eh_per_bohr\taccepted_step_bohr\tline_search_trials\tscf_iterations\tscf_converged\n",
    );
    for row in history {
        out.push_str(&format!(
            "{}\t{:.16e}\t{:.8e}\t{:.8e}\t{:.8e}\t{:.8e}\t{}\t{}\t{}\n",
            row.iteration,
            row.energy,
            row.delta_energy,
            row.gradient_rms,
            row.gradient_max,
            row.accepted_step,
            row.line_search_trials,
            row.scf_iterations,
            row.scf_converged,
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
    eprintln!(
        "Usage:
  gfn2_rs --param FILE --xyz structure.xyz [options]
  gfn2_rs --param FILE --audit-elements

If --param is omitted, {GFN2_PARAM_ENV} is used.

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
  --spinpol --spin-param FILE          enable native collinear spin-polarization constants
  --no-spinpol                         intentionally use restricted-open-shell occupation-only GFN2
  --max-scf N --scf-tol X --mix X --eigen-tol X --etemp T
  --cutoff R                           set all finite real-space cutoffs
  --repulsion-cutoff R                 repulsion cutoff in Bohr
  --scc-cutoff R                       local SCC residual cutoff in Bohr
  --cn-cutoff R --cn-smoothing W       coordination-number cutoff/smooth switch in Bohr
  --integral-cutoff R | --ao-cutoff R  AO image-sum cutoff in Bohr
  --integral-screening X | --ao-screen X | --no-integral-screening
                                      AO Gaussian-product screening threshold
  --no-d4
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
  --pme-grid NX NY NZ
  --td-gfn2 --td-gfn2-states N         TD-GFN2 states; Davidson for Gamma closed-shell,
                                      closed-shell Bloch k-point, spin-conserving
                                      open-shell Gamma/Bloch k-point references, and
                                      matching-pair non-Gamma open-shell singlet/triplet
  --td-spin spin-conserving|singlet|triplet|multiplicity:N
                                      TD spin channel or target multiplicity;
                                      spin-adapted sectors are used where supported
  --td-gfn2-gradient-state N           analytical TD-GFN2 excited-state gradient for 1-based state N
  --sp-gfn2 --sp-weight W              spin-projection diagnostic/correction
  --gradients                          native Rust analytical gradient
  --stress                             also compute and print analytical stress
  --gradient-scf-tol X --gradient-polish N
  --optimize | --lbfgs                 native L-BFGS geometry optimization (ground state)
  --opt-excited-state N                 relax on TD-GFN2 excited state N (1-based) via the
                                        analytical excited-state gradient (implies --optimize --td-gfn2;
                                        pick the channel with --td-spin singlet|triplet|...)
  --opt-max-iter N --opt-grad-tol X
  --opt-history N --opt-max-step R --opt-initial-step R --opt-min-step R
  --opt-max-line-search N --opt-armijo X
  --opt-output FILE                    optimized geometry (default <input>_opt.xyz, written every step)
  --opt-traj FILE | --no-opt-traj      multi-frame trajectory (default <input>_opt.traj.xyz)
  --opt-trace FILE                     per-iteration TSV trace (default <input>_opt.trace.tsv)
  --hessian | --freq                   analytic relaxed Hessian + mass-weighted frequencies (cm^-1)
  --hessian-out FILE                   write the analytic Hessian matrix (row col value TSV)
  --ewald-accuracy X --ewald-alpha A --ewald-real-cutoff R --ewald-recip-cutoff K
  --charged-pbc reject|background
  --ewald-boundary conducting|vacuum
  --angstrom --bohr --wrap             Angstrom is the default; use --bohr for Bohr input"
    );
}
