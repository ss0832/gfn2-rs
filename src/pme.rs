// SPDX-License-Identifier: GPL-3.0-or-later
use crate::error::{Gfn2Error, Result};
use crate::math::{reciprocal_vectors_2pi, Vec3};
use crate::model::EwaldOptions;
use crate::system::PeriodicSystem;
use std::f64::consts::PI;

const DIST_EPS: f64 = 1.0e-12;

#[derive(Clone, Copy, Debug)]
pub enum LongRangeBackend {
    DirectEwald,
    Pme(PmeOptions),
    Nfft(NfftOptions),
}

impl Default for LongRangeBackend {
    fn default() -> Self {
        LongRangeBackend::DirectEwald
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PmeOptions {
    pub grid: [usize; 3],
    /// Cardinal B-spline charge-assignment order. 2 is cloud-in-cell; 4 and 6
    /// are smoother P3M-style assignments with lower aliasing.
    pub assignment_order: usize,
}

impl Default for PmeOptions {
    fn default() -> Self {
        Self {
            grid: [32, 32, 32],
            assignment_order: 2,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NfftOptions {
    pub grid: [usize; 3],
    pub oversampling: f64,
}

impl Default for NfftOptions {
    fn default() -> Self {
        Self {
            grid: [32, 32, 32],
            oversampling: 2.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct MeshEwaldEnergy {
    pub reciprocal: f64,
    pub assigned_charge: f64,
    pub grid: [usize; 3],
}

pub fn pme_reciprocal_charge_energy(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    options: PmeOptions,
) -> Result<MeshEwaldEnergy> {
    if charges.len() != system.atoms.len() {
        return Err(Gfn2Error::InvalidInput(format!(
            "got {} charges for {} atoms",
            charges.len(),
            system.atoms.len()
        )));
    }
    let lattice = system
        .lattice
        .as_ref()
        .ok_or_else(|| Gfn2Error::InvalidInput("PME needs a periodic lattice".to_string()))?;
    if !lattice.is_fully_periodic() {
        return Err(Gfn2Error::InvalidInput(
            "PME currently requires 3D periodicity".to_string(),
        ));
    }
    if !matches!(options.assignment_order, 2 | 4 | 6) {
        return Err(Gfn2Error::InvalidInput(
            "PME supports assignment_order 2, 4, or 6".to_string(),
        ));
    }
    if options.grid.iter().any(|&n| n < 2) {
        return Err(Gfn2Error::InvalidInput(
            "PME grid dimensions must be >= 2".to_string(),
        ));
    }

    let dims = options.grid;
    let ngrid = dims[0] * dims[1] * dims[2];
    let mut rho = vec![Complex::zero(); ngrid];
    for (atom, &q) in system.atoms.iter().zip(charges.iter()) {
        let frac = lattice.wrap_frac(lattice.frac_of(atom.position));
        assign_bspline(&mut rho, dims, frac, q, options.assignment_order);
    }
    let assigned_charge: f64 = rho.iter().map(|c| c.re).sum();

    fft3d(&mut rho, dims, false)?;
    let recip = reciprocal_vectors_2pi(lattice.cell);
    let volume = lattice.volume();
    let alpha = ewald.alpha.max(1.0e-12);
    let kcut2 = ewald.reciprocal_cutoff * ewald.reciprocal_cutoff;
    let mut energy = 0.0;

    for ix in 0..dims[0] {
        let hx = signed_index(ix, dims[0]);
        for iy in 0..dims[1] {
            let hy = signed_index(iy, dims[1]);
            for iz in 0..dims[2] {
                let hz = signed_index(iz, dims[2]);
                if hx == 0 && hy == 0 && hz == 0 {
                    continue;
                }
                let g = recip[0] * hx as f64 + recip[1] * hy as f64 + recip[2] * hz as f64;
                let g2 = g.norm2();
                if g2 <= DIST_EPS * DIST_EPS || g2 > kcut2 {
                    continue;
                }
                let mut green = 4.0 * PI / volume * (-g2 / (4.0 * alpha * alpha)).exp() / g2;
                green /= assignment_structure_factor(ix, dims[0], options.assignment_order).powi(2)
                    * assignment_structure_factor(iy, dims[1], options.assignment_order).powi(2)
                    * assignment_structure_factor(iz, dims[2], options.assignment_order).powi(2);
                energy += 0.5 * green * rho[grid_index(dims, ix, iy, iz)].abs2() / ngrid as f64;
            }
        }
    }

    Ok(MeshEwaldEnergy {
        reciprocal: energy,
        assigned_charge,
        grid: dims,
    })
}

/// NFFT-style wrapper. It oversamples the reciprocal PME grid before applying the
/// same FFT path. The API boundary is intentionally separate so a production NUFFT
/// backend can replace this routine without changing callers.
pub fn nfft_reciprocal_charge_energy(
    system: &PeriodicSystem,
    charges: &[f64],
    ewald: EwaldOptions,
    options: NfftOptions,
) -> Result<MeshEwaldEnergy> {
    let os = options.oversampling.max(1.0);
    let grid = [
        ((options.grid[0] as f64) * os).round().max(2.0) as usize,
        ((options.grid[1] as f64) * os).round().max(2.0) as usize,
        ((options.grid[2] as f64) * os).round().max(2.0) as usize,
    ];
    pme_reciprocal_charge_energy(
        system,
        charges,
        ewald,
        PmeOptions {
            grid,
            assignment_order: 4,
        },
    )
}

fn assign_bspline(rho: &mut [Complex], dims: [usize; 3], frac: Vec3, q: f64, order: usize) {
    let x = frac.x * dims[0] as f64;
    let y = frac.y * dims[1] as f64;
    let z = frac.z * dims[2] as f64;
    let (i0, wx) = assignment_axis_weights(x, order);
    let (j0, wy) = assignment_axis_weights(y, order);
    let (k0, wz) = assignment_axis_weights(z, order);
    for (dx, &vx) in wx.iter().enumerate() {
        for (dy, &vy) in wy.iter().enumerate() {
            for (dz, &vz) in wz.iter().enumerate() {
                let ix = wrap_index(i0 + dx as isize, dims[0]);
                let iy = wrap_index(j0 + dy as isize, dims[1]);
                let iz = wrap_index(k0 + dz as isize, dims[2]);
                let idx = grid_index(dims, ix, iy, iz);
                rho[idx].re += q * vx * vy * vz;
            }
        }
    }
}

fn assignment_axis_weights(x: f64, order: usize) -> (isize, Vec<f64>) {
    if order == 2 {
        let i0 = x.floor() as isize;
        let t = x - i0 as f64;
        return (i0, vec![1.0 - t, t]);
    }
    let center = x.floor() as isize - (order as isize / 2) + 1;
    let mut weights = Vec::with_capacity(order);
    for k in 0..order {
        let grid = center + k as isize;
        let u = x - grid as f64 + 0.5 * order as f64;
        weights.push(cardinal_bspline(order, u));
    }
    let norm = weights.iter().sum::<f64>();
    if norm > 0.0 {
        for w in &mut weights {
            *w /= norm;
        }
    }
    (center, weights)
}

pub fn bspline_coefficients(order: usize, t: f64) -> Result<Vec<f64>> {
    if !matches!(order, 2 | 4 | 6) {
        return Err(Gfn2Error::InvalidInput(
            "B-spline order must be 2, 4, or 6".to_string(),
        ));
    }
    let (_, weights) = assignment_axis_weights(t, order);
    Ok(weights)
}

fn cardinal_bspline(order: usize, x: f64) -> f64 {
    if order == 1 {
        return if (0.0..1.0).contains(&x) { 1.0 } else { 0.0 };
    }
    let p = (order - 1) as f64;
    let left = if x == 0.0 {
        0.0
    } else {
        x / p * cardinal_bspline(order - 1, x)
    };
    let right_arg = x - 1.0;
    let right = if (p + 1.0 - x) == 0.0 {
        0.0
    } else {
        (p + 1.0 - x) / p * cardinal_bspline(order - 1, right_arg)
    };
    left + right
}

fn assignment_structure_factor(i: usize, n: usize, order: usize) -> f64 {
    let m = signed_index(i, n) as f64;
    if m.abs() < 1.0e-14 {
        return 1.0;
    }
    let x = PI * m / n as f64;
    let s = x.sin() / x;
    s.abs().powi(order as i32).max(1.0e-6)
}

fn fft3d(data: &mut [Complex], dims: [usize; 3], inverse: bool) -> Result<()> {
    let [nx, ny, nz] = dims;
    if data.len() != nx * ny * nz {
        return Err(Gfn2Error::InvalidInput(
            "FFT grid size does not match data length".to_string(),
        ));
    }
    if nx.is_power_of_two() && ny.is_power_of_two() && nz.is_power_of_two() {
        let mut line = Vec::new();
        for iy in 0..ny {
            for iz in 0..nz {
                line.clear();
                for ix in 0..nx {
                    line.push(data[grid_index(dims, ix, iy, iz)]);
                }
                fft_radix2(&mut line, inverse);
                for ix in 0..nx {
                    data[grid_index(dims, ix, iy, iz)] = line[ix];
                }
            }
        }
        for ix in 0..nx {
            for iz in 0..nz {
                line.clear();
                for iy in 0..ny {
                    line.push(data[grid_index(dims, ix, iy, iz)]);
                }
                fft_radix2(&mut line, inverse);
                for iy in 0..ny {
                    data[grid_index(dims, ix, iy, iz)] = line[iy];
                }
            }
        }
        for ix in 0..nx {
            for iy in 0..ny {
                line.clear();
                for iz in 0..nz {
                    line.push(data[grid_index(dims, ix, iy, iz)]);
                }
                fft_radix2(&mut line, inverse);
                for iz in 0..nz {
                    data[grid_index(dims, ix, iy, iz)] = line[iz];
                }
            }
        }
        Ok(())
    } else {
        dft3d(data, dims, inverse)
    }
}

fn fft_radix2(a: &mut [Complex], inverse: bool) {
    let n = a.len();
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = 2.0 * PI / len as f64 * if inverse { 1.0 } else { -1.0 };
        let wlen = Complex::exp_i(angle);
        for start in (0..n).step_by(len) {
            let mut w = Complex::one();
            for k in 0..len / 2 {
                let u = a[start + k];
                let v = a[start + k + len / 2] * w;
                a[start + k] = u + v;
                a[start + k + len / 2] = u - v;
                w = w * wlen;
            }
        }
        len <<= 1;
    }
    if inverse {
        for x in a {
            *x = *x / n as f64;
        }
    }
}

fn dft3d(data: &mut [Complex], dims: [usize; 3], inverse: bool) -> Result<()> {
    let [nx, ny, nz] = dims;
    let mut out = vec![Complex::zero(); data.len()];
    let sign = if inverse { 1.0 } else { -1.0 };
    for kx in 0..nx {
        for ky in 0..ny {
            for kz in 0..nz {
                let mut sum = Complex::zero();
                for x in 0..nx {
                    for y in 0..ny {
                        for z in 0..nz {
                            let phase = sign
                                * 2.0
                                * PI
                                * ((kx * x) as f64 / nx as f64
                                    + (ky * y) as f64 / ny as f64
                                    + (kz * z) as f64 / nz as f64);
                            sum = sum + data[grid_index(dims, x, y, z)] * Complex::exp_i(phase);
                        }
                    }
                }
                if inverse {
                    sum = sum / (nx * ny * nz) as f64;
                }
                out[grid_index(dims, kx, ky, kz)] = sum;
            }
        }
    }
    data.copy_from_slice(&out);
    Ok(())
}

fn signed_index(i: usize, n: usize) -> isize {
    if i <= n / 2 {
        i as isize
    } else {
        i as isize - n as isize
    }
}
fn wrap_index(i: isize, n: usize) -> usize {
    i.rem_euclid(n as isize) as usize
}
fn grid_index(dims: [usize; 3], i: usize, j: usize, k: usize) -> usize {
    (i * dims[1] + j) * dims[2] + k
}

#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f64,
    im: f64,
}
impl Complex {
    const fn zero() -> Self {
        Self { re: 0.0, im: 0.0 }
    }
    const fn one() -> Self {
        Self { re: 1.0, im: 0.0 }
    }
    fn exp_i(x: f64) -> Self {
        Self {
            re: x.cos(),
            im: x.sin(),
        }
    }
    fn abs2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}
impl std::ops::Add for Complex {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}
impl std::ops::Sub for Complex {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}
impl std::ops::Mul for Complex {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}
impl std::ops::Div<f64> for Complex {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self {
            re: self.re / rhs,
            im: self.im / rhs,
        }
    }
}
