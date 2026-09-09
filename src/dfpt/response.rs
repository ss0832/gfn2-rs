// SPDX-License-Identifier: GPL-3.0-or-later
//! The `(k+q, k)` linear response: uncoupled density response, the Mulliken
//! charge response, the induced-potential fold and the self-consistent
//! shell-space solve.
//!
//! # The first-order density, in one formula
//!
//! With the total first-order Fock `V` and overlap `Sigma` in the `(k+q, k)`
//! block and their band-basis forms `V_pr = c_p(k+q)^H V c_r(k)` (`p` at
//! `k+q`, `r` at `k`), the response is `dP = C(k+q) D C(k)^H` with
//!
//! ```text
//! D_pr = [ (f_r - f_p) V_pr - (f_r e_r - f_p e_p) Sigma_pr ] / (e_r - e_p)
//! ```
//!
//! which covers every band pair at once: occupied `r` to virtual `p` (the
//! resonant term), occupied `p` to virtual `r` (the antiresonant one - the
//! bra at `k+q` responding, which a `k`-only occ-virt space would drop and
//! halve the answer), and two occupied bands, where the quotient is exactly
//! `-f Sigma_pr` for ANY energies (the orthonormality/metric response) and is
//! taken in that closed form so degenerate occupied pairs cause no `0/0`. The
//! energy-weighted density is the same with `f -> f e`:
//!
//! ```text
//! DW_pr = [ (f_r e_r - f_p e_p) V_pr - (f_r e_r^2 - f_p e_p^2) Sigma_pr ] / (e_r - e_p)
//! ```
//!
//! and `f [V - (e_r + e_p) Sigma]` for two occupied bands. At `q = 0` and
//! `p = r` that is `f (V_rr - 2 e_r Sigma_rr)`, i.e. the first-order orbital
//! energy plus the metric term - so the formula reduces to the `q = 0` Bloch
//! solver's occupied-metric fold without a special case.
//!
//! # Charges and the fold
//!
//! Displacing every image of atom `b` by `e^{iq.L}` makes the Mulliken shell
//! charges respond as a wave `dq_s e^{iq.L}`; the home-cell amplitude is
//!
//! ```text
//! dq_s = -1/2 sum_k w_k sum_{mu in s} [ dP S(k) + S(k+q) dP + P(k+q) Sigma + Sigma P(k) ]_{mu mu}
//! ```
//!
//! (the last two are the metric part, explicit in `Sigma` at fixed `P`), and
//! the induced potential `dv = K(q) dq` enters the Fock as
//!
//! ```text
//! V_ind(k+q, k)_{mu nu} = -1/2 [ dv_mu S(k)_{mu nu} + dv_nu S(k+q)_{mu nu} ]
//! ```
//!
//! - the bra shell sits in cell 0 and carries `S(k)`, the ket shell in cell
//! `T` carries `e^{iq.T}` and hence `S(k+q)`. At `q = 0` this is the familiar
//! `-1/2 (v_mu + v_nu) S(k)`.

use crate::basis::BasisSet;
use crate::cphf::{fermi_dirac_occupation_derivative, weight_difference_quotient};
use crate::error::{Gfn2Error, Result};

use super::bands::{KPair, ResponseBands};
use super::complex::{solve_complex_dense, C64, CMat};

/// Occupation difference below which two bands count as equally occupied.
const EQUAL_OCCUPATION_TOL: f64 = 1.0e-8;
/// Energy separation below which an occupied/virtual pair is degenerate.
const DEGENERACY_FLOOR: f64 = 1.0e-10;

/// The uncoupled density (and energy-weighted density) response of one
/// `(k, k+q)` pair to the first-order operators `v` and `sigma` in the
/// `(k+q, k)` block. Rows of the result sit at `k + q`, columns at `k`.
pub(crate) fn uncoupled_response(
    pair: &KPair,
    v: &CMat,
    sigma: &CMat,
    want_energy_weighted: bool,
) -> Result<(CMat, Option<CMat>)> {
    let vm = pair.kq.coeff.adjoint_mul(&v.mul(&pair.k.coeff)?)?;
    let sm = pair.kq.coeff.adjoint_mul(&sigma.mul(&pair.k.coeff)?)?;
    let np = pair.kq.energies.len();
    let nr = pair.k.energies.len();
    let mut d = CMat::zeros(np, nr);
    let mut dw = CMat::zeros(np, nr);
    for p in 0..np {
        let f_p = pair.kq.occupations[p];
        let e_p = pair.kq.energies[p];
        for r in 0..nr {
            let f_r = pair.k.occupations[r];
            let e_r = pair.k.energies[r];
            let vpr = vm.get(p, r);
            let spr = sm.get(p, r);
            if pair.kt > 0.0 {
                // Mermin (fractionally occupied) reference. One expression for
                // every band pair: the three difference quotients
                //   w0 = (f_r - f_p)/(e_r - e_p)
                //   w1 = (f_r e_r - f_p e_p)/(e_r - e_p)
                //   w2 = (f_r e_r^2 - f_p e_p^2)/(e_r - e_p)
                // with `D = w0 V - w1 Sigma` and `DW = w1 V - w2 Sigma`,
                // each replaced within `FT_DEGENERACY_TOL` by its analytic
                // limit `df/de`, `f' e + f`, `f' e^2 + 2 f e`. That limit is
                // what makes a metal well posed where the T = 0 branch below
                // has to refuse: two bands may cross the Fermi level with
                // `e_r - e_p -> 0`, but then `f_r - f_p -> 0` with them,
                // because both are the same smooth function of the energy.
                let f_mid = 0.5 * (f_p + f_r);
                let e_mid = 0.5 * (e_p + e_r);
                let dfde = fermi_dirac_occupation_derivative(f_mid, pair.kt);
                let w0 = weight_difference_quotient(f_r, f_p, e_r, e_p, dfde);
                let w1 = weight_difference_quotient(
                    f_r * e_r,
                    f_p * e_p,
                    e_r,
                    e_p,
                    dfde * e_mid + f_mid,
                );
                d.set(p, r, vpr.scale(w0).sub(spr.scale(w1)));
                if want_energy_weighted {
                    let w2 = weight_difference_quotient(
                        f_r * e_r * e_r,
                        f_p * e_p * e_p,
                        e_r,
                        e_p,
                        dfde * e_mid * e_mid + 2.0 * f_mid * e_mid,
                    );
                    dw.set(p, r, vpr.scale(w1).sub(spr.scale(w2)));
                }
            } else if (f_p - f_r).abs() <= EQUAL_OCCUPATION_TOL {
                if f_p.abs() <= EQUAL_OCCUPATION_TOL {
                    continue;
                }
                let f = 0.5 * (f_p + f_r);
                d.set(p, r, spr.scale(-f));
                if want_energy_weighted {
                    dw.set(p, r, vpr.sub(spr.scale(e_r + e_p)).scale(f));
                }
            } else {
                let de = e_r - e_p;
                if de.abs() <= DEGENERACY_FLOOR {
                    return Err(Gfn2Error::InvalidInput(format!(
                        "DFPT: an occupied/virtual band pair across (k, k+q) is degenerate \
                         (|e_r - e_p| = {:.3e}); linear response at T = 0 is undefined there. \
                         Give the reference an electronic temperature: the Mermin branch \
                         handles a crossing, because the occupation difference vanishes with \
                         the energy difference.",
                        de.abs()
                    )));
                }
                let num = vpr
                    .scale(f_r - f_p)
                    .sub(spr.scale(f_r * e_r - f_p * e_p));
                d.set(p, r, num.scale(1.0 / de));
                if want_energy_weighted {
                    let numw = vpr
                        .scale(f_r * e_r - f_p * e_p)
                        .sub(spr.scale(f_r * e_r * e_r - f_p * e_p * e_p));
                    dw.set(p, r, numw.scale(1.0 / de));
                }
            }
        }
    }
    let dp = pair.kq.coeff.mul(&d.mul_adjoint(&pair.k.coeff)?)?;
    let dw_ao = if want_energy_weighted {
        Some(pair.kq.coeff.mul(&dw.mul_adjoint(&pair.k.coeff)?)?)
    } else {
        None
    };
    Ok((dp, dw_ao))
}

/// The orbital part of the shell-charge response,
/// `-1/2 sum_k w_k sum_{mu in s} [dP S(k) + S(k+q) dP]_{mu mu}`.
pub(crate) fn orbital_shell_charges(
    bands: &ResponseBands,
    basis: &BasisSet,
    dps: &[CMat],
) -> Result<Vec<C64>> {
    let nshell = basis.shells.len();
    let mut out = vec![C64::zero(); nshell];
    if dps.len() != bands.pairs.len() {
        return Err(Gfn2Error::InvalidInput(
            "DFPT orbital charge response: k-pair count mismatch".to_string(),
        ));
    }
    for (pair, dp) in bands.pairs.iter().zip(dps) {
        let left = dp.mul(&pair.k.overlap)?;
        let right = pair.kq.overlap.mul(dp)?;
        for (mu, ao) in basis.aos.iter().enumerate() {
            let v = left.get(mu, mu).add(right.get(mu, mu)).scale(-0.5 * pair.weight);
            out[ao.shell_index] = out[ao.shell_index].add(v);
        }
    }
    Ok(out)
}

/// The metric part of the shell-charge response at fixed density,
/// `-1/2 sum_k w_k sum_{mu in s} [P(k+q) Sigma + Sigma P(k)]_{mu mu}`.
pub(crate) fn metric_shell_charges(
    bands: &ResponseBands,
    basis: &BasisSet,
    sigmas: &[CMat],
) -> Result<Vec<C64>> {
    let nshell = basis.shells.len();
    let mut out = vec![C64::zero(); nshell];
    if sigmas.len() != bands.pairs.len() {
        return Err(Gfn2Error::InvalidInput(
            "DFPT metric charge response: k-pair count mismatch".to_string(),
        ));
    }
    for (pair, sigma) in bands.pairs.iter().zip(sigmas) {
        let left = pair.kq.density.mul(sigma)?;
        let right = sigma.mul(&pair.k.density)?;
        for (mu, ao) in basis.aos.iter().enumerate() {
            let v = left.get(mu, mu).add(right.get(mu, mu)).scale(-0.5 * pair.weight);
            out[ao.shell_index] = out[ao.shell_index].add(v);
        }
    }
    Ok(out)
}

/// `-1/2 [dv_mu S(k) + dv_nu S(k+q)]_{mu nu}`: a per-shell potential wave
/// folded into the `(k+q, k)` Fock block.
pub(crate) fn potential_fold(pair: &KPair, basis: &BasisSet, dv: &[C64]) -> CMat {
    let n = basis.len();
    let mut out = CMat::zeros(n, n);
    for mu in 0..n {
        let v_mu = dv[basis.aos[mu].shell_index].scale(-0.5);
        for nu in 0..n {
            let v_nu = dv[basis.aos[nu].shell_index].scale(-0.5);
            let value = v_mu
                .mul(pair.k.overlap.get(mu, nu))
                .add(v_nu.mul(pair.kq.overlap.get(mu, nu)));
            out.set(mu, nu, value);
        }
    }
    out
}

/// The shell-space susceptibility `chi_st`: the orbital charge response on
/// shell `s` to a unit potential wave on shell `t`. Geometry-fixed, so it is
/// built once and shared by every perturbation column.
pub(crate) fn susceptibility(bands: &ResponseBands, basis: &BasisSet) -> Result<CMat> {
    let nshell = basis.shells.len();
    let n = basis.len();
    let mut chi = CMat::zeros(nshell, nshell);
    let zero = CMat::zeros(n, n);
    for t in 0..nshell {
        let mut unit = vec![C64::zero(); nshell];
        unit[t] = C64::real(1.0);
        let mut dps = Vec::with_capacity(bands.pairs.len());
        for pair in &bands.pairs {
            let v = potential_fold(pair, basis, &unit);
            let (dp, _) = uncoupled_response(pair, &v, &zero, false)?;
            dps.push(dp);
        }
        let col = orbital_shell_charges(bands, basis, &dps)?;
        for s in 0..nshell {
            chi.set(s, t, col[s]);
        }
    }
    Ok(chi)
}

/// Everything one perturbation's self-consistent response produces.
pub(crate) struct ResponseSolution {
    /// Full (orbital + metric) shell-charge response.
    pub dq: Vec<C64>,
    /// Total first-order shell potential: `K dq` plus the geometric
    /// derivative of the potential at fixed charges.
    pub dv: Vec<C64>,
    /// `dP(k+q, k)` per k-pair.
    pub dp: Vec<CMat>,
    /// `dW(k+q, k)` per k-pair.
    pub dw: Vec<CMat>,
    /// `|dq - (m + orbital(dP))|`: how well the solved charges reproduce
    /// themselves through the converged density.
    pub residual: f64,
}

/// Solve one perturbation column self-consistently.
///
/// `fock` is the bare first-order Fock INCLUDING the geometric potential
/// derivative fold; `sigma` the first-order overlap; `metric_charge` the
/// explicit charge response at fixed density; `potential_derivative` the
/// geometric derivative of the shell potential at fixed charges.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_perturbation(
    bands: &ResponseBands,
    basis: &BasisSet,
    kernel: &CMat,
    chi: &CMat,
    fock: &[CMat],
    sigma: &[CMat],
    metric_charge: &[C64],
    potential_derivative: &[C64],
) -> Result<ResponseSolution> {
    let nshell = basis.shells.len();
    // Bare response: the source term of the shell-space system.
    let mut bare = Vec::with_capacity(bands.pairs.len());
    for (pair, (v, s)) in bands.pairs.iter().zip(fock.iter().zip(sigma.iter())) {
        let (dp, _) = uncoupled_response(pair, v, s, false)?;
        bare.push(dp);
    }
    let orbital_bare = orbital_shell_charges(bands, basis, &bare)?;
    let source: Vec<C64> = (0..nshell)
        .map(|s| metric_charge[s].add(orbital_bare[s]))
        .collect();
    // (I - chi K) dq = source
    let chi_k = chi.mul(kernel)?;
    let mut system = CMat::zeros(nshell, nshell);
    for s in 0..nshell {
        for t in 0..nshell {
            let delta = if s == t { C64::real(1.0) } else { C64::zero() };
            system.set(s, t, delta.sub(chi_k.get(s, t)));
        }
    }
    let dq = solve_complex_dense(&system, &source)?;
    // Induced potential and the converged response.
    let mut dv_ind = vec![C64::zero(); nshell];
    for s in 0..nshell {
        for t in 0..nshell {
            dv_ind[s] = dv_ind[s].add(kernel.get(s, t).mul(dq[t]));
        }
    }
    let mut dps = Vec::with_capacity(bands.pairs.len());
    let mut dws = Vec::with_capacity(bands.pairs.len());
    for (pair, (v, s)) in bands.pairs.iter().zip(fock.iter().zip(sigma.iter())) {
        let mut total = v.clone();
        total.add_assign(&potential_fold(pair, basis, &dv_ind))?;
        let (dp, dw) = uncoupled_response(pair, &total, s, true)?;
        dps.push(dp);
        dws.push(dw.ok_or_else(|| {
            Gfn2Error::InvalidInput("DFPT: energy-weighted response missing".to_string())
        })?);
    }
    let orbital = orbital_shell_charges(bands, basis, &dps)?;
    let mut residual = 0.0_f64;
    for s in 0..nshell {
        residual = residual.max(metric_charge[s].add(orbital[s]).sub(dq[s]).norm());
    }
    let dv: Vec<C64> = (0..nshell)
        .map(|s| dv_ind[s].add(potential_derivative[s]))
        .collect();
    Ok(ResponseSolution {
        dq,
        dv,
        dp: dps,
        dw: dws,
        residual,
    })
}
