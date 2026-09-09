// SPDX-License-Identifier: GPL-3.0-or-later
//! **EXPERIMENTAL** AES moment-RESPONSE third derivatives (stage S2,
//! molecular): everything the relaxed AES `E^xyz` needs BEYOND the
//! frozen-multipole block of [`super::aes3`].
//!
//! Structure of the AES sector
//! ---------------------------
//! The damped AES pair energy is EXACTLY BILINEAR in the two atomic multipole
//! sets — every term is one multipole component on `A` times one on `B`
//! (`q mu`, `mu mu`, `q Theta`); there is no monopole-monopole channel (that
//! one lives in the SCC `gamma`) and no cubic channel. So, writing `m` for the
//! CAMM multipole set (charge, dipole, traceless quadrupole per atom),
//!
//! ```text
//! E_AES(R) = Q(R)[m, m],   Q symmetric bilinear,   d^3 E_AES / dm^3 = 0.
//! ```
//!
//! This is the AES analogue of the SCC `1/2 q^T gamma q`, with two differences
//! that shape the whole assembly: the "charges" are ten-component objects, and
//! the third-order kernel `K'` — which the SCC sector needs for its
//! third/fourth-order onsite terms — is identically ZERO here.
//!
//! `Q` has TWO channels and both matter: the damped multipole PAIR kernel (the
//! one [`super::aes3`] differentiates) and the ONSITE polarization channel
//! `sum_A [dpol_A |mu_A|^2 + qpol_A <Theta_A, Theta_A>]` of
//! `aes::add_onsite_polarization`. The onsite channel is atom-diagonal and
//! GEOMETRY-INDEPENDENT, so it contributes nothing to the frozen block — every
//! geometry derivative of its kernel vanishes — but it contributes to every
//! class below whose kernel is undifferentiated (V and VI). Missing it puts a
//! ~3% error into the frozen field on water.
//!
//! `m` is a functional of the density and of the moment integrals,
//! `m = m[P(C), R]`, so with the 2n+1 differentiation operator
//! `d_a = d^R_a + d^C_a[C^a]` of [`super::cphf3`] (each `d^C` carrying a
//! FIRST-order response only, `C^a` treated as a constant direction):
//!
//! ```text
//! M^a     = d_a m       = mu^a + delta^a
//! M^{bc}  = d_c d_b m   = mu^{bc} + nu^{b,c} + nu^{c,b} + Delta^{bc}
//! M^{abc} = d_c d_b d_a m
//!         = mu^{abc} + sum_cyc nu2^{a,bc} + sum_cyc Delta1^{ab,c}
//! ```
//!
//! with (all accumulated on the KET atom with the CAMM minus sign, then
//! `gfn2_traceless`-projected, exactly like `density_multipoles`)
//!
//! | symbol            | definition                          | order in (R, C) |
//! |-------------------|-------------------------------------|-----------------|
//! | `mu^a`            | `P . dmom/da`                       | (1, 0)          |
//! | `delta^a`         | `dP^a . mom`                        | (0, 1)          |
//! | `mu^{bc}`         | `P . d2mom/dbdc`                    | (2, 0)          |
//! | `nu^{b,c}`        | `dP^b . dmom/dc`                    | (1, 1)          |
//! | `Delta^{bc}`      | `d2P[C^b, C^c] . mom`               | (0, 2)          |
//! | `mu^{abc}`        | `P . d3mom/dadbdc`                  | (3, 0)          |
//! | `nu2^{a,bc}`      | `dP^a . d2mom/dbdc`                 | (2, 1)          |
//! | `Delta1^{ab,c}`   | `d2P[C^a, C^b] . dmom/dc`           | (1, 2)          |
//!
//! Only `M^a` is needed as a stored object in full: `M^a` is exactly
//! `Cphf3Context::aes_multipole_responses` (pinned against the five-point FD
//! of the converged CAMM multipoles).
//!
//! Class decomposition of `E_AES^{abc}`
//! ------------------------------------
//! Differentiating `Q[m, m]` three times gives six classes:
//!
//! ```text
//! (I)   Q^{abc}[m, m]                     frozen multipoles      -> aes3 (S1)
//! (II)  2 sum_cyc Q^{bc}[M^a, m]          2 kernel derivatives
//! (III) 2 sum_cyc Q^{a}[M^{bc}, m]        1 kernel derivative
//! (IV)  2 sum_cyc Q^{a}[M^b, M^c]         1 kernel derivative
//! (V)   2 Q[M^{abc}, m]                   bare kernel
//! (VI)  2 sum_cyc Q[M^{bc}, M^a]          bare kernel
//! ```
//!
//! Three of the pieces are ALREADY assembled by `response3`'s dense MO
//! machinery once the CPHF context runs AES-enabled, because they are folds of
//! the second density variation `d2P[C^y, C^z]` against AES operators the
//! context already carries. Writing `trace2` for
//! `Tr(d2P[C^y, C^z] A^x)` (`response3`'s `trace2(&a_mo[x], &occ_n, y, z)`):
//!
//! * `h_eff^x`'s `-(dV_AES/dx) o mom` fold  ->  `2 Q^x[Delta^{yz}, m]`  (in III)
//! * `h_eff^x`'s `-V_AES o dmom/dx` fold    ->  `2 Q[Delta1^{yz,x}, m]` (in V)
//! * the response Fock `F_AES[M^x]`         ->  `2 Q[Delta^{yz}, M^x]`  (in VI)
//!
//! The first two ride in for free (the solver writes both explicit AES folds
//! into `h0_deriv`); the third needs `F_AES[M^x]` — the context's stored
//! `aes_response_focks` — added to `A^x`, which `response3` does. Note that
//! `A^x` is otherwise the EXPLICIT Fock derivative (metric charge response
//! only): folding the TOTAL `F_AES[M^x] = F_AES[mu^x] + F_AES[delta^x]` in is
//! deliberate, because both halves are needed with the SAME role assignment —
//! `F_AES[mu^x]` completes class (VI)'s explicit half and `F_AES[delta^x]` IS
//! the AES `L_CCC` term `2 sum_cyc Q[Delta^{bc}, delta^a]` (the analogue of
//! the SCC `(K d^x) . D^{yz}` fold).
//!
//! What is left — and what this module assembles — is therefore
//!
//! ```text
//! (II)   2 sum_cyc Q^{bc}[M^a, m]
//! (III') 2 sum_cyc Q^{a}[X^{bc}, m]           X^{bc} = mu^{bc} + nu^{b,c} + nu^{c,b}
//! (IV)   2 sum_cyc Q^{a}[M^b, M^c]
//! (V')   2 Q[mu^{abc}, m] + 2 sum_cyc Q[nu2^{a,bc}, m]
//! (VI')  2 sum_cyc Q[X^{bc}, M^a]
//! ```
//!
//! Nothing is counted twice: the `Delta`-carrying pieces of (III), (V) and
//! (VI) are exactly the three `trace2` folds above, and every other piece
//! appears once.
//!
//! Convention traps recorded here
//! ------------------------------
//! * **Bilinear factorization.** `Q` is evaluated through the nine
//!   geometry-only kernels of [`super::aes3::aes_pair_kernel_jets`], so one
//!   `Local3<5>` jet per atom pair serves every multipole-set combination.
//!   `kernel_factorization_reproduces_the_pair_energy` pins the identity.
//! * **The dual pairing.** `Q[u, v] = 1/2 sum_A u_A . V[v]_A` with
//!   `V[v] = 2 dQ/du` the multipole DUAL field; the quadrupole factor two of
//!   the contraction lives INSIDE `V` (the `aes::AesPotentials` packing), so
//!   the pairing is the plain component-wise dot of
//!   [`super::aes3::multipole_dot`].
//! * **The traceless projection is a SYMMETRIC linear map**, so contracting a
//!   projected multipole object with a field equals contracting the RAW object
//!   with the projected field. The moment objects built here are accumulated
//!   raw and projected once, exactly as `finalize_transition_multipoles` does.
//! * **The diagonal factor two.** `X^{bc}` carries `nu^{b,c} + nu^{c,b}`; the
//!   deposit loop walks (dense response index, local moment slot) pairs, so an
//!   OFF-diagonal pack `{y, z}` collects its two orderings from two loop
//!   passes while the DIAGONAL `y == z` sees only one and needs an explicit
//!   factor two. Same forensic lesson as `response3`'s mixed CN chain.

use crate::electronic::ElectronicResult;
use crate::error::{Gfn2Error, Result};
use crate::integrals_third_derivatives::{cart3_index, contracted_pair_with_third_derivatives};
use crate::math::Vec3;
use crate::model::Gfn2PbcModel;
use crate::multipole::AtomicMultipole;
use crate::pairlist::for_each_directed_short_range_pair;
use crate::params::MultipoleDamping;
use crate::system::PeriodicSystem;

use super::aes3::{
    aes_pair_bilinear_coefficients, aes_pair_kernel_jets, aes_pair_potential, damping_radius_chain,
    multipole_dot, AES_KERNEL_COUNT,
};
use super::classical::Sink;
use super::cphf3::Cphf3Context;
use super::jet3::Local3;
use super::response3::{
    add_pair_third_local, ao_indices_by_atom, cn_data_for_aes, pair_slots, slot_sign, sym_pack,
    RoleSplit,
};

const DIST_EPS: f64 = 1.0e-12;
/// Moment/density screening threshold, matching `build_aes_cphf_pairs`.
const MOMENT_EPS: f64 = 1.0e-18;
/// Number of internal variables of one AES pair kernel: three displacement
/// components plus the two damping radii.
const NVAR: usize = 5;
/// Ceiling on the `npack * nat` second-variation multipole buffer.
const MAX_MOMENT_BUFFER: usize = 20_000_000;

/// The AES moment-RESPONSE cross terms of the electronic `E^xyz`, accumulated
/// into `response3`'s cyclic-class accumulator (`role`) and, for the fully
/// symmetric `2 Q[mu^{abc}, m]` block, straight into the sink.
///
/// `ctx` must have been built with `include_aes = true` against an
/// AES-enabled reference SCF.
pub(super) fn add_aes_response_third(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    electronic: &ElectronicResult,
    ctx: &Cphf3Context,
    role: &mut RoleSplit,
    sink: &mut Sink,
) -> Result<()> {
    let _profile = crate::profile::scope("third_derivatives.electronic.aes_response");
    if system.lattice.is_some() {
        return Err(Gfn2Error::InvalidInput(
            "AES moment-response third derivatives are molecular only".to_string(),
        ));
    }
    let nat = system.atoms.len();
    let ndim = 3 * nat;
    let npack = ndim * (ndim + 1) / 2;
    let basis = &electronic.basis;
    if ctx.ndim != ndim {
        return Err(Gfn2Error::InvalidInput(
            "AES moment-response third derivatives: the CPHF context was built for a different \
             system size"
                .to_string(),
        ));
    }
    // The frozen multipole set the CONTEXT was built against, not
    // `electronic.multipoles` directly: every response object below is a
    // derivative taken around exactly this set, so reading it from the context
    // makes a mismatched reference impossible by construction.
    let frozen = ctx.frozen_multipoles.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "AES moment-response third derivatives need the CPHF context's frozen CAMM \
             multipoles; build it with include_aes"
                .to_string(),
        )
    })?;
    if frozen.len() != nat {
        return Err(Gfn2Error::InvalidInput(
            "AES moment-response third derivatives: multipole count mismatch".to_string(),
        ));
    }
    let responses = ctx.aes_multipole_responses.as_ref().ok_or_else(|| {
        Gfn2Error::InvalidInput(
            "AES moment-response third derivatives need the CPHF context's per-coordinate \
             multipole responses; build it with include_aes"
                .to_string(),
        )
    })?;
    if responses.len() != ndim || responses.iter().any(|m| m.len() != nat) {
        return Err(Gfn2Error::InvalidInput(
            "AES multipole-response dimension mismatch".to_string(),
        ));
    }
    let buffer = npack.checked_mul(nat).ok_or_else(|| {
        Gfn2Error::InvalidInput("AES moment-response buffer overflow".to_string())
    })?;
    if buffer > MAX_MOMENT_BUFFER {
        return Err(Gfn2Error::InvalidInput(format!(
            "the AES moment-response second-variation buffer needs {buffer} multipole sets \
             (3N = {ndim}); the experimental assembly caps it at {MAX_MOMENT_BUFFER}"
        )));
    }
    let damping = model.params.multipole_damping()?;
    // The SAME dexp coordination number and damping-radius chain the frozen
    // block differentiates (`aes3::add_frozen_aes_third`).
    let cn = cn_data_for_aes(system, model)?;
    let radii = aes_damping_radii(&model.params, system, &damping, &cn.values)?;

    // ---- pass A: multipole dual fields ------------------------------------
    // fields[0] = V[m] (the frozen AES potential map); fields[1 + a] = V[M^a].
    let mut sources: Vec<&[AtomicMultipole]> = Vec::with_capacity(ndim + 1);
    sources.push(frozen.as_slice());
    for response in responses.iter() {
        sources.push(response.as_slice());
    }
    let fields = aes_multipole_fields(system, model, &damping, &radii, &sources)?;
    // Adjoint-projected frozen field: the moment objects below are RAW, and
    // `gfn2_traceless` is symmetric, so the projection moves onto the field.
    // (This is exactly the projection `AesPotentials::finish` applies, so the
    // result is `electronic.aes_potential` — pinned by
    // `frozen_multipole_field_reproduces_the_scf_aes_potential`.)
    let frozen_field_weights: Vec<[f64; 10]> = fields[0]
        .iter()
        .map(|v| multipole_to_array(&project_quadrupole(v)))
        .collect();

    // ---- pass B: AO walk --------------------------------------------------
    // Builds X^{bc} (raw) and deposits class (V'): the frozen-field folds of
    // the third moment derivative and of `dP^a . d2mom`.
    let mut x_second = vec![AtomicMultipole::default(); buffer];
    let ao_by_atom = ao_indices_by_atom(nat, basis)?;
    let density = &electronic.density;
    let mut dp_column = vec![0.0_f64; ndim];
    for_each_directed_short_range_pair(system, model.cutoffs.integral, |atom_pair| {
        let (a, b) = (atom_pair.i, atom_pair.j);
        // Same-atom AO pairs carry no geometric moment derivative at any
        // order (bra and ket signs cancel), so only two-centre pairs enter.
        if a == b {
            return Ok(());
        }
        let rmu = system.atoms[a].position;
        let rnu = system.atoms[b].position;
        let slots = pair_slots(a, b);
        for &mu in &ao_by_atom[a] {
            for &nu in &ao_by_atom[b] {
                let (moments, d_bra, dd_bra, ddd_bra) = contracted_pair_with_third_derivatives(
                    &basis.aos[mu],
                    &basis.aos[nu],
                    rmu,
                    rnu,
                );
                if moments.iter().map(|v| v.abs()).fold(0.0, f64::max) <= MOMENT_EPS {
                    continue;
                }
                // CAMM density weight: `density_multipoles` reads the
                // (ket, bra) element and accumulates on the KET atom.
                let p_ref = density[(nu, mu)];
                let mut any_response = false;
                for x in 0..ndim {
                    dp_column[x] = ctx.dp[x][(nu, mu)];
                    if dp_column[x].abs() > MOMENT_EPS {
                        any_response = true;
                    }
                }
                // The frozen field folded onto this pair's ten moments; its
                // n-th d-derivative is `2 Q[.^{(n)}, m]` per unit density.
                let field_kernel = weighted_moment_local3(
                    &frozen_field_weights[b],
                    &moments,
                    &d_bra,
                    &dd_bra,
                    &ddd_bra,
                );
                if p_ref.abs() > MOMENT_EPS {
                    // (V'a) 2 Q[mu^{abc}, m] — fully symmetric, straight to
                    // the sink (the CAMM minus sign is the `-p_ref` scale).
                    add_pair_third_local(sink, &slots, &field_kernel, -p_ref);
                    // X^{bc}'s explicit half mu^{bc} = P . d2mom/dbdc.
                    for p in 0..6 {
                        let sp = slot_sign(p);
                        for q in p..6 {
                            let weight = -p_ref * sp * slot_sign(q);
                            if weight == 0.0 {
                                continue;
                            }
                            let dst = sym_pack(slots[p], slots[q]) * nat + b;
                            let (pc, qc) = (p % 3, q % 3);
                            add_scaled_moment(&mut x_second[dst], weight, |k| dd_bra[k][pc][qc]);
                        }
                    }
                }
                if !any_response {
                    continue;
                }
                // (V'b) 2 Q[nu2^{x,yz}, m] = -dP^x . (field o d2mom).
                for (x, &dp) in dp_column.iter().enumerate() {
                    if dp.abs() <= MOMENT_EPS {
                        continue;
                    }
                    for p in 0..6 {
                        let sp = slot_sign(p);
                        for q in p..6 {
                            let value =
                                -dp * sp * slot_sign(q) * field_kernel.hess[p % 3][q % 3];
                            role.add(x, slots[p], slots[q], value);
                        }
                    }
                }
                // X^{bc}'s mixed half nu^{b,c} + nu^{c,b}: a DENSE response
                // index against a LOCAL moment slot. `dmom/d(slot q)` is
                // `slot_sign(q) * (-d_bra)`, and the CAMM minus makes the
                // deposit `+dp * slot_sign(q) * d_bra`.
                for q in 0..6 {
                    let sq = slot_sign(q);
                    let qc = q % 3;
                    for (x, &dp) in dp_column.iter().enumerate() {
                        if dp.abs() <= MOMENT_EPS {
                            continue;
                        }
                        // The diagonal pack sees only ONE of the two orderings.
                        let diag = if x == slots[q] { 2.0 } else { 1.0 };
                        let dst = sym_pack(x, slots[q]) * nat + b;
                        add_scaled_moment(&mut x_second[dst], diag * dp * sq, |k| {
                            component(d_bra[k], qc)
                        });
                    }
                }
            }
        }
        Ok(())
    })?;
    // One traceless projection, exactly like `finalize_transition_multipoles`.
    for entry in x_second.iter_mut() {
        entry.quadrupole = entry.quadrupole.gfn2_traceless();
    }

    // ---- class (VI') 2 sum_cyc Q[X^{bc}, M^a] -----------------------------
    for y in 0..ndim {
        for z in y..ndim {
            let base = sym_pack(y, z) * nat;
            for a in 0..ndim {
                let field = &fields[1 + a];
                let mut value = 0.0;
                for atom in 0..nat {
                    value += multipole_dot(&x_second[base + atom], &field[atom]);
                }
                role.add(a, y, z, value);
            }
        }
    }

    // ---- pass C: kernel-derivative classes (II), (III'), (IV) -------------
    // Every class is `2 Q^{(n)}[u, v]` and the directed walk carries the 1/2
    // of `Q`, so each deposit is scaled by exactly 2 * 1/2 = 1.
    let mut scratch = vec![0.0_f64; ndim * NVAR];
    let mut u1 = vec![vec![0.0_f64; ndim]; NVAR];
    let mut u2 = [vec![0.0_f64; ndim * ndim], vec![0.0_f64; ndim * ndim]];
    for_each_directed_short_range_pair(system, model.cutoffs.aes, |pair| {
        if pair.i == pair.j || pair.r <= DIST_EPS {
            return Ok(());
        }
        let (i, j) = (pair.i, pair.j);
        let jets = pair_jets(pair.dr * -1.0, &radii, i, j, damping.dmp3, damping.dmp5);
        // Internal-variable chains, identical to the frozen block's: the three
        // displacement components are linear in the two centres, the two
        // radii are `rho(CN(R))` with dense first and second derivatives.
        for row in u1.iter_mut() {
            row.iter_mut().for_each(|v| *v = 0.0);
        }
        for comp in 0..3 {
            u1[comp][3 * i + comp] = 1.0;
            u1[comp][3 * j + comp] = -1.0;
        }
        for (slot, &atom) in [i, j].iter().enumerate() {
            let (r1, r2) = (radii[atom][1], radii[atom][2]);
            let g = &cn.grad[atom];
            let h = &cn.hess[atom];
            for c in 0..ndim {
                u1[3 + slot][c] = r1 * g[c];
            }
            let target = &mut u2[slot];
            for c1 in 0..ndim {
                for c2 in 0..ndim {
                    target[c1 * ndim + c2] = r2 * g[c1] * g[c2] + r1 * h[c1 * ndim + c2];
                }
            }
        }
        // (II) 2 sum_cyc Q^{yz}[M^a, m]: a SECOND geometric derivative per
        // response coordinate.
        for a in 0..ndim {
            let coeff = aes_pair_bilinear_coefficients(responses[a][i], frozen[j]);
            let (grad, hess) = combine_grad_hess(&jets, &coeff);
            add_second_derivative(role, a, ndim, &u1, &u2, &grad, &hess, &mut scratch);
        }
        // (III') + (IV): one FIRST geometric derivative per coordinate pair.
        for y in 0..ndim {
            for z in y..ndim {
                let base = sym_pack(y, z) * nat;
                let mut coeff = aes_pair_bilinear_coefficients(x_second[base + i], frozen[j]);
                let mixed = aes_pair_bilinear_coefficients(responses[y][i], responses[z][j]);
                for (dst, src) in coeff.iter_mut().zip(mixed.iter()) {
                    *dst += *src;
                }
                let grad = combine_grad(&jets, &coeff);
                for c in 0..ndim {
                    let mut value = 0.0;
                    for (alpha, &g) in grad.iter().enumerate() {
                        if g != 0.0 {
                            value += g * u1[alpha][c];
                        }
                    }
                    role.add(c, y, z, value);
                }
            }
        }
        Ok(())
    })?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn pair_jets(
    rvec: Vec3,
    radii: &[[f64; 4]],
    i: usize,
    j: usize,
    dmp3: f64,
    dmp5: f64,
) -> [Local3<NVAR>; AES_KERNEL_COUNT] {
    aes_pair_kernel_jets(rvec, radii[i][0], radii[j][0], dmp3, dmp5)
}

fn kernel_values(jets: &[Local3<NVAR>; AES_KERNEL_COUNT]) -> [f64; AES_KERNEL_COUNT] {
    std::array::from_fn(|n| jets[n].value)
}

/// The multipole DUAL fields `V[v]_A = 2 dQ/du_A` of a batch of source
/// multipole sets, over the SAME damped pair kernel and damping radii the
/// frozen block differentiates. One jet evaluation per atom pair serves the
/// whole batch (the kernel is bilinear, so only its VALUES are needed here).
///
/// The returned quadrupole components are the UN-adjoint-projected duals;
/// applying [`project_quadrupole`] turns them into the `aes::AesPotentials`
/// packing that contracts with RAW AO quadrupole moments.
pub(super) fn aes_multipole_fields(
    system: &PeriodicSystem,
    model: &Gfn2PbcModel,
    damping: &MultipoleDamping,
    radii: &[[f64; 4]],
    sources: &[&[AtomicMultipole]],
) -> Result<Vec<Vec<AtomicMultipole>>> {
    let nat = system.atoms.len();
    let mut fields = vec![vec![AtomicMultipole::default(); nat]; sources.len()];
    for_each_directed_short_range_pair(system, model.cutoffs.aes, |pair| {
        if pair.i == pair.j || pair.r <= DIST_EPS {
            return Ok(());
        }
        let values = kernel_values(&pair_jets(
            pair.dr * -1.0,
            radii,
            pair.i,
            pair.j,
            damping.dmp3,
            damping.dmp5,
        ));
        for (field, source) in fields.iter_mut().zip(sources.iter()) {
            let contribution = aes_pair_potential(source[pair.j], &values);
            add_multipole(&mut field[pair.i], &contribution);
        }
        Ok(())
    })?;
    // ONSITE POLARIZATION channel (`aes::add_onsite_polarization`): an
    // atom-diagonal, GEOMETRY-INDEPENDENT quadratic form
    // `sum_A [dpol_A |mu_A|^2 + qpol_A <Theta_A, Theta_A>]`. Because it has no
    // geometry dependence at frozen moments it is invisible to the frozen
    // block and to `aes_frozen_multipole_hessian` — but it is NOT invisible to
    // the moment-response classes, which contract the bare kernel against
    // multipole VARIATIONS. Leaving it out puts a ~1.4e-2 offset into the
    // frozen field (caught by
    // `frozen_multipole_field_reproduces_the_scf_aes_potential`).
    // The `GFN2_AES_DISABLE_{ONSITE,AXC}` diagnostic switches are not honoured
    // here, in line with the rest of the experimental third-derivative path.
    for (i, atom) in system.atoms.iter().enumerate() {
        let element = model.params.element_for_atom(i, atom.z)?;
        let dker = element.dipole_kernel_model();
        let qker = element.quadrupole_kernel_model();
        if dker == 0.0 && qker == 0.0 {
            continue;
        }
        for (field, source) in fields.iter_mut().zip(sources.iter()) {
            let m = source[i];
            let dst = &mut field[i];
            dst.dipole.x += 2.0 * dker * m.dipole.x;
            dst.dipole.y += 2.0 * dker * m.dipole.y;
            dst.dipole.z += 2.0 * dker * m.dipole.z;
            dst.quadrupole.xx += 2.0 * qker * m.quadrupole.xx;
            dst.quadrupole.xy += 4.0 * qker * m.quadrupole.xy;
            dst.quadrupole.yy += 2.0 * qker * m.quadrupole.yy;
            dst.quadrupole.xz += 4.0 * qker * m.quadrupole.xz;
            dst.quadrupole.yz += 4.0 * qker * m.quadrupole.yz;
            dst.quadrupole.zz += 2.0 * qker * m.quadrupole.zz;
        }
    }
    Ok(fields)
}

/// The damping radii and their first three CN derivatives, on the CN chain the
/// frozen AES block differentiates.
pub(super) fn aes_damping_radii(
    params: &crate::params::Gfn2Parameters,
    system: &PeriodicSystem,
    damping: &MultipoleDamping,
    cn_values: &[f64],
) -> Result<Vec<[f64; 4]>> {
    system
        .atoms
        .iter()
        .enumerate()
        .map(|(i, atom)| {
            damping_radius_chain(
                params,
                i,
                atom.z,
                cn_values[i],
                damping.shift,
                damping.kexp,
                damping.rmax,
            )
        })
        .collect()
}

/// Adjoint of the CAMM quadrupole projection (the map is symmetric, so it IS
/// the projection), mirroring `aes::project_quadrupole_potentials_gfn2_raw_adjoint`.
fn project_quadrupole(v: &AtomicMultipole) -> AtomicMultipole {
    AtomicMultipole {
        charge: v.charge,
        dipole: v.dipole,
        quadrupole: v.quadrupole.gfn2_traceless(),
    }
}

fn combine_grad(
    jets: &[Local3<NVAR>; AES_KERNEL_COUNT],
    coeff: &[f64; AES_KERNEL_COUNT],
) -> [f64; NVAR] {
    let mut grad = [0.0_f64; NVAR];
    for (jet, &c) in jets.iter().zip(coeff.iter()) {
        if c == 0.0 {
            continue;
        }
        for (dst, &g) in grad.iter_mut().zip(jet.grad.iter()) {
            *dst += c * g;
        }
    }
    grad
}

#[allow(clippy::type_complexity)]
fn combine_grad_hess(
    jets: &[Local3<NVAR>; AES_KERNEL_COUNT],
    coeff: &[f64; AES_KERNEL_COUNT],
) -> ([f64; NVAR], [[f64; NVAR]; NVAR]) {
    let mut grad = [0.0_f64; NVAR];
    let mut hess = [[0.0_f64; NVAR]; NVAR];
    for (jet, &c) in jets.iter().zip(coeff.iter()) {
        if c == 0.0 {
            continue;
        }
        for alpha in 0..NVAR {
            grad[alpha] += c * jet.grad[alpha];
            for beta in 0..NVAR {
                hess[alpha][beta] += c * jet.hess[alpha][beta];
            }
        }
    }
    (grad, hess)
}

/// `d^2 F / dy dz` of a pair kernel composed with the internal-variable chain,
/// deposited for every canonical coordinate pair under role `a`.
#[allow(clippy::too_many_arguments)]
fn add_second_derivative(
    role: &mut RoleSplit,
    a: usize,
    ndim: usize,
    u1: &[Vec<f64>],
    u2: &[Vec<f64>; 2],
    grad: &[f64; NVAR],
    hess: &[[f64; NVAR]; NVAR],
    scratch: &mut [f64],
) {
    // scratch[y * NVAR + beta] = sum_alpha hess[alpha][beta] u1[alpha][y]
    scratch.iter_mut().for_each(|v| *v = 0.0);
    for (alpha, row) in u1.iter().enumerate() {
        for (y, &ua) in row.iter().enumerate() {
            if ua == 0.0 {
                continue;
            }
            for beta in 0..NVAR {
                scratch[y * NVAR + beta] += hess[alpha][beta] * ua;
            }
        }
    }
    let (g3, g4) = (grad[3], grad[4]);
    for y in 0..ndim {
        let row = &scratch[y * NVAR..y * NVAR + NVAR];
        for z in y..ndim {
            let mut value = 0.0;
            for (beta, &t) in row.iter().enumerate() {
                if t != 0.0 {
                    value += t * u1[beta][z];
                }
            }
            // Only the two radius variables carry a second internal
            // derivative (the displacement components are linear).
            value += g3 * u2[0][y * ndim + z] + g4 * u2[1][y * ndim + z];
            role.add(a, y, z, value);
        }
    }
}

/// `sum_k w[k] mom_k(d)` as a `Local3<3>` in `d = R_ket - R_bra`, from the
/// BRA-referenced integral derivatives (`d/dR_bra = -d/dd`, so the odd orders
/// flip sign — the same alternation `response3::overlap_local3` uses).
fn weighted_moment_local3(
    w: &[f64; 10],
    moments: &[f64; 10],
    d_bra: &[Vec3; 10],
    dd_bra: &[[[f64; 3]; 3]; 10],
    ddd_bra: &[[f64; 10]; 10],
) -> Local3<3> {
    let mut out = Local3::<3>::constant(0.0);
    for k in 0..10 {
        let wk = w[k];
        if wk == 0.0 {
            continue;
        }
        out.value += wk * moments[k];
        for x in 0..3 {
            out.grad[x] -= wk * component(d_bra[k], x);
            for y in 0..3 {
                out.hess[x][y] += wk * dd_bra[k][x][y];
                for z in 0..3 {
                    out.third[x][y][z] -= wk * ddd_bra[k][cart3_index(x, y, z)];
                }
            }
        }
    }
    out
}

#[inline]
fn component(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn multipole_to_array(m: &AtomicMultipole) -> [f64; 10] {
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

fn add_multipole(dst: &mut AtomicMultipole, src: &AtomicMultipole) {
    dst.charge += src.charge;
    dst.dipole.x += src.dipole.x;
    dst.dipole.y += src.dipole.y;
    dst.dipole.z += src.dipole.z;
    dst.quadrupole.xx += src.quadrupole.xx;
    dst.quadrupole.xy += src.quadrupole.xy;
    dst.quadrupole.yy += src.quadrupole.yy;
    dst.quadrupole.xz += src.quadrupole.xz;
    dst.quadrupole.yz += src.quadrupole.yz;
    dst.quadrupole.zz += src.quadrupole.zz;
}

/// Accumulate `weight * moment[k]` into the ten components of `dst`, with the
/// `integrals` moment order `s, x, y, z, xx, xy, yy, xz, yz, zz`.
fn add_scaled_moment<F>(dst: &mut AtomicMultipole, weight: f64, moment: F)
where
    F: Fn(usize) -> f64,
{
    if weight == 0.0 {
        return;
    }
    dst.charge += weight * moment(0);
    dst.dipole.x += weight * moment(1);
    dst.dipole.y += weight * moment(2);
    dst.dipole.z += weight * moment(3);
    dst.quadrupole.xx += weight * moment(4);
    dst.quadrupole.xy += weight * moment(5);
    dst.quadrupole.yy += weight * moment(6);
    dst.quadrupole.xz += weight * moment(7);
    dst.quadrupole.yz += weight * moment(8);
    dst.quadrupole.zz += weight * moment(9);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electronic::{run_electronic_core, ElectronicOptions};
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

    fn aes_options() -> ElectronicOptions {
        let mut options = ElectronicOptions::default();
        options.enable_d4 = false;
        options.enable_d4_atm = false;
        options.enable_aes_scf = true;
        options.charge_tolerance = 1.0e-12;
        options.final_polish_iterations = 40;
        options.max_scf = 500;
        options
    }

    /// THE convention pin of the multipole DUAL field. The frozen field
    /// `V[m] = 2 dQ/du`, adjoint-projected onto the raw-quadrupole packing,
    /// must reproduce the SCF's own converged AES potential map
    /// `electronic.aes_potential` component for component.
    ///
    /// This single comparison pins, at once: the damped-kernel normalization
    /// of [`super::aes3::aes_pair_potential`], the quadrupole factor two of
    /// the contraction, the `AES_REAL_MUMU_SIGN` / `AES_QTHETA_COEFF`
    /// placement, the damping-radius CN chain feeding the radii, the directed
    /// pair walk's `1/2` bookkeeping, AND the fact that the GFN2 AES energy is
    /// PURELY the pair term (a nonzero onsite-polarization channel would show
    /// up as a mismatch). Every class of this module contracts something
    /// against a field built by the same routine, so a defect here is a defect
    /// everywhere.
    #[test]
    fn frozen_multipole_field_reproduces_the_scf_aes_potential() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, aes_options()).unwrap();
        assert!(electronic.converged);
        let damping = model.params.multipole_damping().unwrap();
        let cn = cn_data_for_aes(&system, &model).unwrap();
        let radii = aes_damping_radii(&model.params, &system, &damping, &cn.values).unwrap();
        let fields = aes_multipole_fields(
            &system,
            &model,
            &damping,
            &radii,
            &[electronic.multipoles.as_slice()],
        )
        .unwrap();
        let reference = &electronic.aes_potential;
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for atom in 0..system.atoms.len() {
            let mine = multipole_to_array(&project_quadrupole(&fields[0][atom]));
            let theirs = [
                reference.scalar[atom],
                reference.dipole[atom].x,
                reference.dipole[atom].y,
                reference.dipole[atom].z,
                reference.quadrupole[atom].xx,
                reference.quadrupole[atom].xy,
                reference.quadrupole[atom].yy,
                reference.quadrupole[atom].xz,
                reference.quadrupole[atom].yz,
                reference.quadrupole[atom].zz,
            ];
            for k in 0..10 {
                worst = worst.max((mine[k] - theirs[k]).abs());
                scale = scale.max(theirs[k].abs());
            }
        }
        println!(
            "AES frozen dual field vs SCF aes_potential: worst {worst:.3e} (scale {scale:.3e})"
        );
        assert!(
            worst < 1.0e-12 * scale.max(1.0),
            "the AES multipole dual field deviates from the SCF potential map: {worst:.3e}"
        );
    }

    /// Euler's identity for the quadratic AES energy: `Q[m, m] = 1/2 sum_A
    /// m_A . V[m]_A` must be the converged TOTAL AES energy (damped pair term
    /// PLUS the onsite polarization channel). Pins the directed walk's `1/2`,
    /// the traceless bookkeeping of the pairing, and the onsite normalization.
    #[test]
    fn frozen_dual_pairing_reproduces_the_aes_energy() {
        let system = water();
        let model = test_model();
        let electronic = run_electronic_core(&system, &model, aes_options()).unwrap();
        let damping = model.params.multipole_damping().unwrap();
        let cn = cn_data_for_aes(&system, &model).unwrap();
        let radii = aes_damping_radii(&model.params, &system, &damping, &cn.values).unwrap();
        let fields = aes_multipole_fields(
            &system,
            &model,
            &damping,
            &radii,
            &[electronic.multipoles.as_slice()],
        )
        .unwrap();
        let mut energy = 0.0;
        for atom in 0..system.atoms.len() {
            energy += 0.5 * multipole_dot(&electronic.multipoles[atom], &fields[0][atom]);
        }
        let reference = &electronic.aes_potential;
        println!(
            "AES dual-pairing energy {energy:.12e} vs SCF total {:.12e} \
             (pair {:.12e} + onsite {:.12e})",
            reference.energy, reference.pair_energy, reference.onsite_polarization_energy
        );
        assert!(
            reference.onsite_polarization_energy.abs() > 1.0e-12,
            "this fixture is supposed to exercise a NONZERO onsite polarization channel"
        );
        assert!(
            (energy - reference.energy).abs() < 1.0e-12 * reference.energy.abs().max(1.0),
            "the dual pairing does not reproduce the converged total AES energy"
        );
    }
}
