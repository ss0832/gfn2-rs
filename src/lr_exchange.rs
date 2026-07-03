// SPDX-License-Identifier: GPL-3.0-or-later
//! Density-fluctuation long-range exchange for experimental **GFN2-DeltaLRX**.
//!
//! Implements the spin-resolved Niehaus-Della Sala Eq. (37) long-range exchange
//! acting on the density-matrix fluctuation `dP^s = P^s - P0^s` away from the
//! atomic reference density `P0 = diag(reference_occ)`, `P0^s = P0/2`:
//!
//! ```text
//! K^s_mn = -1/4 sum_ab S_ma S_bn dP^s_ab (Gamma_mb + Gamma_ab + Gamma_mn + Gamma_an)
//! ```
//!
//! with `Gamma_pq = gamma_lr_{A(p)A(q)}(R, omega)` the long-range atom kernel
//! mapped onto AO pairs by atom assignment. The exchange energy is
//!
//! ```text
//! E_LRX = 1/2 sum_s Tr[dP^s K^s].
//! ```
//!
//! The four-`Gamma` contraction is evaluated in closed `O(n^3)` matrix form
//! using Hadamard products of `Gamma` with `S dP`, `dP S`, and `S dP S`. The
//! operator is self-adjoint, so the energy and Fock are variationally
//! consistent (`d/deta E[dP + eta X] = sum_s Tr[X^s K^s]`).
//!
//! Invariants: `omega = 0 => Gamma = 0 => K = 0, E = 0`; `dP^s = 0 => K = 0,
//! E = 0`; each spin channel couples only to its own `dP^s`.
//!
//! # References
//! 1. T. A. Niehaus and F. Della Sala, Phys. Status Solidi B 249, 237-244
//!    (2012). doi:10.1002/pssb.201100694. Eq. (37) and the Mulliken
//!    approximation to the long-range exchange; the closed-shell coefficient is
//!    `-1/8`, giving `-1/4` per spin channel.
//! 2. T. A. Niehaus, M. Rohlfing, F. Della Sala, A. Di Carlo, and T. Frauenheim,
//!    "Quasiparticle energies for large molecules: A tight-binding-based
//!    Green's-function approach," Phys. Rev. A 71, 022508 (2005).
//!    doi:10.1103/PhysRevA.71.022508. (Explicit one-center exchange integrals;
//!    the Mulliken form omits same-atom d-d angular exchange.)

use crate::basis::BasisSet;
use crate::error::{Gfn2Error, Result};
use crate::linalg::Matrix;
use crate::params::Gfn2Parameters;
use crate::range_separation::{
    gamma_lr, gamma_sr, tau_from_hardness, ExchangeDensity, RangeSeparationOptions,
};
use crate::system::PeriodicSystem;

/// Per-atom long-range Slater exponent `tau_A = (16/5) U_A` from the GFN2
/// hardness `GAM`.
pub fn atom_taus(system: &PeriodicSystem, params: &Gfn2Parameters) -> Result<Vec<f64>> {
    system
        .atoms
        .iter()
        .map(|atom| {
            let gam = params.element(atom.z)?.gam;
            let tau = tau_from_hardness(gam);
            if !(tau > 0.0) {
                return Err(Gfn2Error::InvalidInput(format!(
                    "non-positive long-range Slater tau for Z={} (GAM={gam}); GFN2-DeltaLRX needs a positive hardness",
                    atom.z
                )));
            }
            Ok(tau)
        })
        .collect()
}

/// Atom x atom long-range kernel matrix `Gamma_AB = gamma_lr_AB(R_AB, omega)`
/// for fixed `omega` (molecular, non-periodic distances).
pub fn build_atom_gamma_lr(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    omega: f64,
) -> Result<Matrix> {
    let nat = system.atoms.len();
    let taus = atom_taus(system, params)?;
    let mut g = Matrix::zeros(nat, nat);
    for a in 0..nat {
        for b in a..nat {
            let r = (system.atoms[a].position - system.atoms[b].position).norm();
            let val = gamma_lr(taus[a], taus[b], r, omega);
            g[(a, b)] = val;
            g[(b, a)] = val;
        }
    }
    Ok(g)
}

/// Expand an atom x atom kernel to the AO x AO matrix
/// `Gamma_mn = Gamma_{A(mu) A(nu)}`.
pub fn ao_gamma_from_atom(basis: &BasisSet, atom_gamma: &Matrix) -> Matrix {
    let n = basis.len();
    let mut g = Matrix::zeros(n, n);
    for mu in 0..n {
        let a = basis.aos[mu].atom_index;
        for nu in 0..n {
            let b = basis.aos[nu].atom_index;
            g[(mu, nu)] = atom_gamma[(a, b)];
        }
    }
    g
}

/// Atomic reference density `P0 = diag(reference_occ)` (total, both spins).
/// The per-spin reference is `P0^s = P0/2`.
pub fn reference_density(basis: &BasisSet) -> Matrix {
    let n = basis.len();
    let mut p0 = Matrix::zeros(n, n);
    for (mu, ao) in basis.aos.iter().enumerate() {
        p0[(mu, mu)] = ao.reference_occ;
    }
    p0
}

/// Spin-resolved Eq. (37) long-range exchange Fock matrix `K^s` for a single
/// spin channel, from the overlap `S`, AO long-range kernel `Gamma`, and the
/// spin density fluctuation `dP^s`. The result is symmetric.
pub fn lr_exchange_fock(overlap: &Matrix, ao_gamma: &Matrix, delta_p: &Matrix) -> Result<Matrix> {
    let _profile = crate::profile::scope("lr_exchange.fock_kernel");
    let n = overlap.rows();
    if overlap.cols() != n
        || ao_gamma.rows() != n
        || ao_gamma.cols() != n
        || delta_p.rows() != n
        || delta_p.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "LR exchange Fock shape mismatch".to_string(),
        ));
    }
    let sp = overlap.matmul(delta_p)?; // S dP
    let ps = delta_p.matmul(overlap)?; // dP S
    let sps = sp.matmul(overlap)?; // S dP S

    // K = -1/4 [ (SdP o G) S + S (dPS o G) + G o (S dP S) + S (dP o G) S ].
    // NB: this keeps S, Gamma, dP as general (unconstrained) matrices so the
    // hand-derived reverse-mode adjoint in `lr_exchange_conjugates` stays
    // consistent with this exact forward graph (validated by
    // `conjugates_match_energy_finite_difference`). Do not "simplify" via
    // S/dP/Gamma symmetry here — the gradient FD test perturbs them
    // asymmetrically.
    let term1 = hadamard(&sp, ao_gamma).matmul(overlap)?;
    let term4 = overlap.matmul(&hadamard(&ps, ao_gamma))?;
    let term3 = hadamard(ao_gamma, &sps);
    let term2 = overlap
        .matmul(&hadamard(delta_p, ao_gamma))?
        .matmul(overlap)?;

    let mut k = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            k[(i, j)] = -0.25 * (term1[(i, j)] + term2[(i, j)] + term3[(i, j)] + term4[(i, j)]);
        }
    }
    Ok(k)
}

/// Antisymmetric Frobenius norm of `K` relative to its size, a diagnostic for
/// the LR exchange Fock (should be ~machine epsilon).
pub fn antisymmetric_norm(k: &Matrix) -> f64 {
    let n = k.rows();
    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..n {
        for j in 0..n {
            let a = k[(i, j)] - k[(j, i)];
            num += a * a;
            den += k[(i, j)] * k[(i, j)];
        }
    }
    (num / den.max(1.0)).sqrt()
}

/// Long-range exchange energy `E_LRX = 1/2 sum_s Tr[dP^s K^s]`.
pub fn lr_exchange_energy(
    delta_p_alpha: &Matrix,
    k_alpha: &Matrix,
    delta_p_beta: &Matrix,
    k_beta: &Matrix,
) -> f64 {
    0.5 * (trace_product(delta_p_alpha, k_alpha) + trace_product(delta_p_beta, k_beta))
}

/// `Tr[A B] = sum_{mn} A_{nm} B_{mn}`.
pub fn trace_product(a: &Matrix, b: &Matrix) -> f64 {
    let n = a.rows();
    let mut acc = 0.0;
    for i in 0..n {
        for j in 0..n {
            acc += a[(j, i)] * b[(i, j)];
        }
    }
    acc
}

fn hadamard(a: &Matrix, b: &Matrix) -> Matrix {
    let mut out = Matrix::zeros(a.rows(), a.cols());
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            out[(i, j)] = a[(i, j)] * b[(i, j)];
        }
    }
    out
}

/// Atom x atom short-range (erfc-screened) kernel `gamma^SR = gamma_full - gamma_lr`.
pub fn build_atom_gamma_sr(
    system: &PeriodicSystem,
    params: &Gfn2Parameters,
    omega: f64,
) -> Result<Matrix> {
    let nat = system.atoms.len();
    let taus = atom_taus(system, params)?;
    let mut g = Matrix::zeros(nat, nat);
    for a in 0..nat {
        for b in a..nat {
            let r = (system.atoms[a].position - system.atoms[b].position).norm();
            let val = gamma_sr(taus[a], taus[b], r, omega);
            g[(a, b)] = val;
            g[(b, a)] = val;
        }
    }
    Ok(g)
}

/// Precomputed range-separated exact-exchange context for a fixed geometry and
/// `omega`. Bundles the SR/LR AO kernels, channel coefficients, the reference
/// density, and the exchange-density mode so the SCF can build the spin Fock
/// `K^s = c_SR K_Eq37[Gamma^SR] + c_LR K_Eq37[Gamma^LR]` and the exchange energy
/// on either `dP` (GFN2-consistent default) or the full density `P`.
#[derive(Clone, Debug)]
pub struct RangeSeparatedExchange {
    ao_gamma_lr: Option<Matrix>,
    ao_gamma_sr: Option<Matrix>,
    c_lr: f64,
    c_sr: f64,
    use_full_density: bool,
    /// Per-spin reference density `P0 / 2`.
    reference_spin_density: Matrix,
    pub omega: f64,
}

impl RangeSeparatedExchange {
    pub fn build(
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        basis: &BasisSet,
        opts: &RangeSeparationOptions,
    ) -> Result<Self> {
        let _profile = crate::profile::scope("lr_exchange.build_kernels");
        let reference_spin_density = scaled(&reference_density(basis), 0.5);
        let ao_gamma_lr = if opts.needs_long_range() {
            let atom = build_atom_gamma_lr(system, params, opts.omega)?;
            Some(ao_gamma_from_atom(basis, &atom))
        } else {
            None
        };
        let ao_gamma_sr = if opts.needs_short_range() {
            let atom = build_atom_gamma_sr(system, params, opts.omega)?;
            Some(ao_gamma_from_atom(basis, &atom))
        } else {
            None
        };
        Ok(Self {
            ao_gamma_lr,
            ao_gamma_sr,
            c_lr: opts.exx_long_range,
            c_sr: opts.exx_short_range,
            use_full_density: matches!(opts.exchange_density, ExchangeDensity::Full),
            reference_spin_density,
            omega: opts.omega,
        })
    }

    /// Exchange density `D^s` for one spin channel: `P^s` (Full) or
    /// `dP^s = P^s - P0/2` (Fluctuation).
    pub fn exchange_density(&self, p_sigma: &Matrix) -> Result<Matrix> {
        if self.use_full_density {
            Ok(p_sigma.clone())
        } else {
            subtract(p_sigma, &self.reference_spin_density)
        }
    }

    /// Range-separated exchange Fock `K^s` for one spin channel.
    pub fn fock(&self, overlap: &Matrix, p_sigma: &Matrix) -> Result<Matrix> {
        let d = self.exchange_density(p_sigma)?;
        let mut k = Matrix::zeros(overlap.rows(), overlap.cols());
        if self.c_lr != 0.0 {
            if let Some(g) = &self.ao_gamma_lr {
                accumulate_scaled(&mut k, &lr_exchange_fock(overlap, g, &d)?, self.c_lr);
            }
        }
        if self.c_sr != 0.0 {
            if let Some(g) = &self.ao_gamma_sr {
                accumulate_scaled(&mut k, &lr_exchange_fock(overlap, g, &d)?, self.c_sr);
            }
        }
        Ok(k)
    }

    /// Spin-resolved exchange Fock matrices and energy `E = 1/2 sum_s Tr[D^s K^s]`.
    pub fn energy_and_fock(
        &self,
        overlap: &Matrix,
        p_alpha: &Matrix,
        p_beta: &Matrix,
    ) -> Result<(Matrix, Matrix, f64)> {
        let _profile = crate::profile::scope("lr_exchange.energy_and_fock");
        let k_alpha = self.fock(overlap, p_alpha)?;
        let k_beta = self.fock(overlap, p_beta)?;
        let d_alpha = self.exchange_density(p_alpha)?;
        let d_beta = self.exchange_density(p_beta)?;
        let energy = 0.5 * (trace_product(&d_alpha, &k_alpha) + trace_product(&d_beta, &k_beta));
        Ok((k_alpha, k_beta, energy))
    }
}

fn scaled(m: &Matrix, s: f64) -> Matrix {
    let mut out = Matrix::zeros(m.rows(), m.cols());
    for i in 0..m.rows() {
        for j in 0..m.cols() {
            out[(i, j)] = m[(i, j)] * s;
        }
    }
    out
}

fn subtract(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    if a.rows() != b.rows() || a.cols() != b.cols() {
        return Err(Gfn2Error::InvalidInput(
            "matrix subtract shape mismatch".to_string(),
        ));
    }
    let mut out = Matrix::zeros(a.rows(), a.cols());
    for i in 0..a.rows() {
        for j in 0..a.cols() {
            out[(i, j)] = a[(i, j)] - b[(i, j)];
        }
    }
    Ok(out)
}

fn accumulate_scaled(target: &mut Matrix, src: &Matrix, scale: f64) {
    for i in 0..target.rows() {
        for j in 0..target.cols() {
            target[(i, j)] += scale * src[(i, j)];
        }
    }
}

/// Conjugate (adjoint) matrices of the single-spin exchange energy
/// `E = 1/2 Tr[D K(S, Gamma, D)]` with respect to the overlap `S` and the AO
/// kernel `Gamma`, holding the exchange density `D` fixed. Returns
/// `(dE/dS, dE/dGamma)`.
///
/// These are obtained by reverse-mode differentiation of the closed `O(n^3)`
/// matrix form of `K`. Contracting `dE/dS` with the overlap derivatives `dS/dx`
/// and `dE/dGamma` with the kernel derivatives `dGamma/dx` gives the explicit
/// nuclear gradient of the long-range exchange at fixed density.
pub fn lr_exchange_conjugates(
    overlap: &Matrix,
    ao_gamma: &Matrix,
    density: &Matrix,
) -> Result<(Matrix, Matrix)> {
    let n = overlap.rows();
    if overlap.cols() != n
        || ao_gamma.rows() != n
        || ao_gamma.cols() != n
        || density.rows() != n
        || density.cols() != n
    {
        return Err(Gfn2Error::InvalidInput(
            "LR exchange conjugate shape mismatch".to_string(),
        ));
    }
    let s = overlap;
    let g = ao_gamma;
    let x = density;
    let st = s.transpose();
    let xt = x.transpose();

    // Forward intermediates (mirrors `lr_exchange_fock`).
    let l = s.matmul(x)?; // L = S X
    let r = x.matmul(s)?; // R = X S
    let m = l.matmul(s)?; // M = S X S
    let p1 = hadamard(&l, g);
    let p2 = hadamard(&r, g);
    let p4 = hadamard(x, g);
    let v = s.matmul(&p4)?; // V = S P4

    // E = 1/2 Tr[X K], K = -1/4 (T1 + T2 + T3 + T4), so each Tbar = -1/8 X^T.
    let tbar = scaled(&xt, -0.125);

    let mut s_bar = Matrix::zeros(n, n);
    let mut g_bar = Matrix::zeros(n, n);

    // T1 = P1 S
    let p1_bar = tbar.matmul(&st)?;
    accumulate_scaled(&mut s_bar, &p1.transpose().matmul(&tbar)?, 1.0);
    // P1 = had(L, Gamma)
    let mut l_bar = hadamard(&p1_bar, g);
    accumulate_scaled(&mut g_bar, &hadamard(&p1_bar, &l), 1.0);

    // T2 = S P2
    accumulate_scaled(&mut s_bar, &tbar.matmul(&p2.transpose())?, 1.0);
    let p2_bar = st.matmul(&tbar)?;
    // P2 = had(R, Gamma)
    let r_bar = hadamard(&p2_bar, g);
    accumulate_scaled(&mut g_bar, &hadamard(&p2_bar, &r), 1.0);

    // T3 = had(Gamma, M)
    accumulate_scaled(&mut g_bar, &hadamard(&tbar, &m), 1.0);
    let m_bar = hadamard(&tbar, g);

    // T4 = V S
    let v_bar = tbar.matmul(&st)?;
    accumulate_scaled(&mut s_bar, &v.transpose().matmul(&tbar)?, 1.0);
    // V = S P4
    accumulate_scaled(&mut s_bar, &v_bar.matmul(&p4.transpose())?, 1.0);
    let p4_bar = st.matmul(&v_bar)?;
    // P4 = had(X, Gamma)
    accumulate_scaled(&mut g_bar, &hadamard(&p4_bar, x), 1.0);

    // M = L S  (completes L_bar)
    accumulate_scaled(&mut l_bar, &m_bar.matmul(&st)?, 1.0);
    accumulate_scaled(&mut s_bar, &l.transpose().matmul(&m_bar)?, 1.0);
    // R = X S
    accumulate_scaled(&mut s_bar, &xt.matmul(&r_bar)?, 1.0);
    // L = S X
    accumulate_scaled(&mut s_bar, &l_bar.matmul(&xt)?, 1.0);

    Ok((s_bar, g_bar))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small symmetric positive-definite "overlap" with unit diagonal.
    fn test_overlap(n: usize) -> Matrix {
        let mut s = Matrix::identity(n);
        for i in 0..n {
            for j in 0..i {
                let v = 0.15 / (1.0 + (i as f64 - j as f64).abs());
                s[(i, j)] = v;
                s[(j, i)] = v;
            }
        }
        s
    }

    fn test_gamma(n: usize) -> Matrix {
        let mut g = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                g[(i, j)] = 0.4 / (1.0 + 0.3 * (i as f64 - j as f64).abs());
            }
        }
        g
    }

    fn test_symmetric(n: usize, seed: f64) -> Matrix {
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = (0.37 * (i as f64 + 1.0) - 0.21 * (j as f64 + 1.0) + seed).sin();
                m[(i, j)] = v;
                m[(j, i)] = v;
            }
        }
        m
    }

    #[test]
    fn fock_is_symmetric() {
        let n = 6;
        let s = test_overlap(n);
        let g = test_gamma(n);
        let dp = test_symmetric(n, 0.0);
        let k = lr_exchange_fock(&s, &g, &dp).unwrap();
        assert!(antisymmetric_norm(&k) < 1e-12);
    }

    #[test]
    fn zero_omega_kernel_gives_zero() {
        let n = 5;
        let s = test_overlap(n);
        let g = Matrix::zeros(n, n); // omega = 0 => gamma_lr = 0
        let dp = test_symmetric(n, 1.0);
        let k = lr_exchange_fock(&s, &g, &dp).unwrap();
        let max = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| k[(i, j)].abs())
            .fold(0.0, f64::max);
        assert!(max < 1e-14);
        assert!(lr_exchange_energy(&dp, &k, &dp, &k).abs() < 1e-14);
    }

    #[test]
    fn zero_fluctuation_gives_zero() {
        let n = 5;
        let s = test_overlap(n);
        let g = test_gamma(n);
        let dp = Matrix::zeros(n, n);
        let k = lr_exchange_fock(&s, &g, &dp).unwrap();
        let max = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| k[(i, j)].abs())
            .fold(0.0, f64::max);
        assert!(max < 1e-14);
    }

    #[test]
    fn alpha_does_not_respond_to_beta() {
        let n = 5;
        let s = test_overlap(n);
        let g = test_gamma(n);
        let dp_a = test_symmetric(n, 0.0);
        let dp_b1 = test_symmetric(n, 2.0);
        let dp_b2 = test_symmetric(n, 5.0);
        let ka1 = lr_exchange_fock(&s, &g, &dp_a).unwrap();
        // Beta density changes; alpha Fock is built only from dp_a, so identical.
        let _kb1 = lr_exchange_fock(&s, &g, &dp_b1).unwrap();
        let _kb2 = lr_exchange_fock(&s, &g, &dp_b2).unwrap();
        let ka2 = lr_exchange_fock(&s, &g, &dp_a).unwrap();
        assert!(ka1.max_abs_diff(&ka2) < 1e-15);
    }

    #[test]
    fn energy_fock_directional_derivative() {
        // d/deta E[dP + eta X] = sum_s Tr[X^s K^s(dP)].
        let n = 6;
        let s = test_overlap(n);
        let g = test_gamma(n);
        let dpa = test_symmetric(n, 0.0);
        let dpb = test_symmetric(n, 1.5);
        let xa = test_symmetric(n, 3.0);
        let xb = test_symmetric(n, 4.5);

        let ka = lr_exchange_fock(&s, &g, &dpa).unwrap();
        let kb = lr_exchange_fock(&s, &g, &dpb).unwrap();
        let analytic = trace_product(&xa, &ka) + trace_product(&xb, &kb);

        let eta = 1e-6;
        let energy = |sa: f64| {
            let pa = add_scaled(&dpa, &xa, sa);
            let pb = add_scaled(&dpb, &xb, sa);
            let kfa = lr_exchange_fock(&s, &g, &pa).unwrap();
            let kfb = lr_exchange_fock(&s, &g, &pb).unwrap();
            lr_exchange_energy(&pa, &kfa, &pb, &kfb)
        };
        let fd = (energy(eta) - energy(-eta)) / (2.0 * eta);
        assert!(
            (analytic - fd).abs() < 1e-7 * (1.0 + analytic.abs()),
            "{analytic} vs {fd}"
        );
    }

    #[test]
    fn closed_shell_reduces_to_paper_minus_one_eighth() {
        // Closed shell: dP^a = dP^b = dP/2. Each spin Fock (coeff -1/4 on dP/2)
        // must equal the spin-summed paper form with coeff -1/8 on full dP.
        let n = 6;
        let s = test_overlap(n);
        let g = test_gamma(n);
        let dp = test_symmetric(n, 0.7);
        let dp_half = add_scaled(&Matrix::zeros(n, n), &dp, 0.5);
        let k_spin = lr_exchange_fock(&s, &g, &dp_half).unwrap();
        let k_paper = paper_minus_one_eighth(&s, &g, &dp);
        assert!(k_spin.max_abs_diff(&k_paper) < 1e-12);
    }

    fn add_scaled(base: &Matrix, x: &Matrix, scale: f64) -> Matrix {
        let n = base.rows();
        let mut out = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                out[(i, j)] = base[(i, j)] + scale * x[(i, j)];
            }
        }
        out
    }

    /// Direct O(n^4) closed-shell reference: K = -1/8 sum_ab S_ma S_bn dP_ab
    /// (G_mb + G_ab + G_mn + G_an).
    fn paper_minus_one_eighth(s: &Matrix, g: &Matrix, dp: &Matrix) -> Matrix {
        let n = s.rows();
        let mut k = Matrix::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let mut acc = 0.0;
                for a in 0..n {
                    for b in 0..n {
                        acc += s[(mu, a)]
                            * s[(b, nu)]
                            * dp[(a, b)]
                            * (g[(mu, b)] + g[(a, b)] + g[(mu, nu)] + g[(a, nu)]);
                    }
                }
                k[(mu, nu)] = -0.125 * acc;
            }
        }
        k
    }

    fn test_general(n: usize, seed: f64) -> Matrix {
        let mut m = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                m[(i, j)] = (0.31 * (i as f64 + 1.0) - 0.17 * (j as f64 + 2.0) + seed).cos();
            }
        }
        m
    }

    fn frob(a: &Matrix, b: &Matrix) -> f64 {
        let mut acc = 0.0;
        for i in 0..a.rows() {
            for j in 0..a.cols() {
                acc += a[(i, j)] * b[(i, j)];
            }
        }
        acc
    }

    #[test]
    fn conjugates_match_energy_finite_difference() {
        // dE = sum_ij (dE/dS)_ij dS_ij + sum_ij (dE/dGamma)_ij dGamma_ij.
        let n = 6;
        let s = test_overlap(n);
        let g = test_gamma(n);
        let x = test_symmetric(n, 0.3);
        let (gs, gg) = lr_exchange_conjugates(&s, &g, &x).unwrap();
        let ds = test_general(n, 1.1);
        let dg = test_general(n, 2.2);
        let analytic = frob(&gs, &ds) + frob(&gg, &dg);
        let energy = |eps: f64| {
            let sp = add_scaled(&s, &ds, eps);
            let gp = add_scaled(&g, &dg, eps);
            let k = lr_exchange_fock(&sp, &gp, &x).unwrap();
            0.5 * trace_product(&x, &k)
        };
        let h = 1e-6;
        let fd = (energy(h) - energy(-h)) / (2.0 * h);
        assert!(
            (analytic - fd).abs() < 1e-7 * (1.0 + analytic.abs()),
            "conjugate gradient {analytic} vs FD {fd}"
        );
    }
}
