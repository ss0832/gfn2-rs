// SPDX-License-Identifier: GPL-3.0-or-later
use crate::coordination::{
    d4_covcn_numbers_with_options, d4_covcn_with_derivatives, CoordinationOptions,
};
use crate::cutoff::{all_center_neighbors, CenterNeighbor, SmoothCutoff};
use crate::d4_reference;
use crate::error::{Gfn2Error, Result};
use crate::math::Vec3;
use crate::pairlist::for_each_unique_short_range_pair;
use crate::params::Gfn2Parameters;
use crate::system::PeriodicSystem;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};
use std::{env, thread};

const DIST_EPS: f64 = 1.0e-12;

const D4_ATM_GEOMETRY_CACHE_LIMIT: usize = 8;
const D4_ATM_PARALLEL_MIN_TRIPLES: usize = 4096;
const D4_PAIR_PARALLEL_MIN_PAIRS: usize = 4096;
/// Below this atom count the (nat x nat) charge-dependent C6 table is built serially.
/// Above it, rows are filled across rayon's persistent pool (one dispatch per call,
/// so no per-call OS-thread spawn - the cost that sank the thread::scope attempts).
const D4_ATOM_PAIR_PARALLEL_MIN_ATOMS: usize = 64;

/// Fill one row `i` of the (nat x nat) D4 pair atom-contribution table in place.
/// Pure function of the precomputed per-atom `weights` + prefetched element-pair C6
/// tables (`tables`, indexed by `elem_idx[z]*ne + elem_idx[z']`), so it touches no
/// global lock and rows are independent - safe to fill concurrently.
#[inline]
fn fill_d4_pair_atom_row(
    i: usize,
    nat: usize,
    constants: D4PairConstants,
    z: &[u8],
    r4r2: &[f64],
    weights: &[d4_reference::D4AtomWeights],
    elem_idx: &[usize; 128],
    tables: &[d4_reference::D4C6PairTable],
    ne: usize,
    row: &mut [D4PairAtomContribution],
) {
    debug_assert_eq!(row.len(), nat);
    let ti = elem_idx[z[i] as usize] * ne;
    for (j, slot) in row.iter_mut().enumerate() {
        let table = &tables[ti + elem_idx[z[j] as usize]];
        let (c6, dc6_dqi, dc6_dqj, dc6_dcni, dc6_dcnj) =
            d4_reference::d4_c6_from_atom_weights_with_table(
                z[i],
                z[j],
                &weights[i],
                &weights[j],
                table,
            );
        let r2r4 = (r4r2[i] * r4r2[j]).sqrt().max(0.5);
        let c8_scale = 3.0 * r2r4 * r2r4;
        let c8 = c8_scale * c6;
        let r0 = constants.a1 * (c8.abs() / c6.abs().max(1.0e-16)).sqrt() + constants.a2;
        *slot = D4PairAtomContribution {
            c6,
            c8,
            c8_scale,
            r0,
            denergy_dqi_scale: dc6_dqi,
            denergy_dqj_scale: dc6_dqj,
            denergy_dcni_scale: dc6_dcni,
            denergy_dcnj_scale: dc6_dcnj,
        };
    }
}

#[derive(Clone, Debug, Eq)]
struct D4AtmGeometryKey {
    bits: Vec<u64>,
}

impl PartialEq for D4AtmGeometryKey {
    fn eq(&self, rhs: &Self) -> bool {
        self.bits == rhs.bits
    }
}

impl Hash for D4AtmGeometryKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.bits.hash(state);
    }
}

#[derive(Clone, Copy, Debug)]
struct D4AtmEnergyGroup {
    i: usize,
    j: usize,
    k: usize,
    weight: f64,
}

#[derive(Clone, Debug)]
struct D4AtmEnergyGeometry {
    raw_triple_count: usize,
    energy_groups: Vec<D4AtmEnergyGroup>,
}

#[derive(Clone, Copy, Debug)]
struct D4PairGeometryEntry {
    i: usize,
    j: usize,
    r: f64,
    dr: Vec3,
    switch: (f64, f64),
}

#[derive(Clone, Debug)]
struct D4PairGeometry {
    pairs: Vec<D4PairGeometryEntry>,
}

#[derive(Clone, Debug)]
struct D4PairEnergyPotentialAccum {
    energy: f64,
    potential: Vec<f64>,
}

#[derive(Clone, Debug)]
struct D4PairForceAccum {
    energy: f64,
    forces: Vec<Vec3>,
    virial: [[f64; 3]; 3],
    denergy_dcn: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
struct D4PairConstants {
    a1: f64,
    a2: f64,
    s8: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct D4PairAtomContribution {
    c6: f64,
    c8: f64,
    c8_scale: f64,
    r0: f64,
    denergy_dqi_scale: f64,
    denergy_dqj_scale: f64,
    denergy_dcni_scale: f64,
    denergy_dcnj_scale: f64,
}

#[derive(Clone, Debug)]
struct D4AtmEnergyPotentialAccum {
    energy: f64,
    potential: Vec<f64>,
}

#[derive(Clone, Debug)]
struct D4AtmForceAccum {
    energy: f64,
    forces: Vec<Vec3>,
    virial: [[f64; 3]; 3],
    denergy_dcn: Vec<f64>,
}

static D4_ATM_ENERGY_GEOMETRY_CACHE: OnceLock<
    Mutex<HashMap<D4AtmGeometryKey, Arc<D4AtmEnergyGeometry>>>,
> = OnceLock::new();
static D4_PAIR_GEOMETRY_CACHE: OnceLock<Mutex<HashMap<D4AtmGeometryKey, Arc<D4PairGeometry>>>> =
    OnceLock::new();

fn d4_atm_geometry_key(
    system: &PeriodicSystem,
    cutoff: f64,
    smoothing: f64,
    no_cutoff_molecule: bool,
) -> D4AtmGeometryKey {
    let mut bits = Vec::with_capacity(8 + 4 * system.atoms.len() + 16);
    bits.push(system.atoms.len() as u64);
    bits.push(cutoff.to_bits());
    bits.push(smoothing.to_bits());
    bits.push(no_cutoff_molecule as u64);
    for atom in &system.atoms {
        bits.push(atom.z as u64);
        bits.push(atom.position.x.to_bits());
        bits.push(atom.position.y.to_bits());
        bits.push(atom.position.z.to_bits());
    }
    if let Some(lat) = system.lattice.as_ref() {
        bits.push(1);
        for p in lat.periodic {
            bits.push(p as u64);
        }
        for col in lat.cell.col {
            bits.push(col.x.to_bits());
            bits.push(col.y.to_bits());
            bits.push(col.z.to_bits());
        }
    } else {
        bits.push(0);
    }
    D4AtmGeometryKey { bits }
}

fn cached_d4_pair_geometry(
    system: &PeriodicSystem,
    cutoff: f64,
    smoothing: f64,
    no_cutoff_molecule: bool,
) -> Result<Arc<D4PairGeometry>> {
    let key = d4_atm_geometry_key(system, cutoff, smoothing, no_cutoff_molecule);
    let cache = D4_PAIR_GEOMETRY_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(found) = cache
        .lock()
        .map_err(|_| Gfn2Error::InvalidInput("D4 pair geometry cache lock poisoned".to_string()))?
        .get(&key)
        .cloned()
    {
        return Ok(found);
    }
    let geometry = Arc::new(build_d4_pair_geometry(
        system,
        cutoff,
        smoothing,
        no_cutoff_molecule,
    )?);
    let mut guard = cache
        .lock()
        .map_err(|_| Gfn2Error::InvalidInput("D4 pair geometry cache lock poisoned".to_string()))?;
    if let Some(found) = guard.get(&key).cloned() {
        return Ok(found);
    }
    if guard.len() >= D4_ATM_GEOMETRY_CACHE_LIMIT {
        guard.clear();
    }
    guard.insert(key, geometry.clone());
    Ok(geometry)
}

fn build_d4_pair_geometry(
    system: &PeriodicSystem,
    cutoff: f64,
    smoothing: f64,
    no_cutoff_molecule: bool,
) -> Result<D4PairGeometry> {
    let sw = if no_cutoff_molecule {
        None
    } else {
        Some(SmoothCutoff::new(cutoff, smoothing)?)
    };
    let mut pairs = Vec::new();
    for_each_unique_short_range_pair(system, cutoff, |pair| {
        let switch = sw.map(|s| s.value_derivative(pair.r)).unwrap_or((1.0, 0.0));
        if switch.0 > 0.0 {
            pairs.push(D4PairGeometryEntry {
                i: pair.i,
                j: pair.j,
                r: pair.r,
                dr: pair.dr,
                switch,
            });
        }
        Ok(())
    })?;
    Ok(D4PairGeometry { pairs })
}

fn cached_d4_atm_energy_geometry(
    system: &PeriodicSystem,
    cutoff: f64,
    smoothing: f64,
    no_cutoff_molecule: bool,
    a1: f64,
    a2: f64,
    alp3: f64,
) -> Result<Arc<D4AtmEnergyGeometry>> {
    let mut key = d4_atm_geometry_key(system, cutoff, smoothing, no_cutoff_molecule);
    key.bits.push(a1.to_bits());
    key.bits.push(a2.to_bits());
    key.bits.push(alp3.to_bits());
    let cache = D4_ATM_ENERGY_GEOMETRY_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(found) = cache
        .lock()
        .map_err(|_| {
            Gfn2Error::InvalidInput("D4 ATM energy geometry cache lock poisoned".to_string())
        })?
        .get(&key)
        .cloned()
    {
        return Ok(found);
    }
    let geometry = Arc::new(build_d4_atm_energy_geometry(
        system,
        cutoff,
        smoothing,
        no_cutoff_molecule,
        a1,
        a2,
        alp3,
    )?);
    let mut guard = cache.lock().map_err(|_| {
        Gfn2Error::InvalidInput("D4 ATM energy geometry cache lock poisoned".to_string())
    })?;
    if let Some(found) = guard.get(&key).cloned() {
        return Ok(found);
    }
    if guard.len() >= D4_ATM_GEOMETRY_CACHE_LIMIT {
        guard.clear();
    }
    guard.insert(key, geometry.clone());
    Ok(geometry)
}

fn d4_atm_groups_from_weights(nat: usize, group_weights: &[f64]) -> Vec<D4AtmEnergyGroup> {
    let mut energy_groups = Vec::new();
    for i in 0..nat {
        for j in 0..nat {
            for k in 0..nat {
                let weight = group_weights[(i * nat + j) * nat + k];
                if weight != 0.0 {
                    energy_groups.push(D4AtmEnergyGroup { i, j, k, weight });
                }
            }
        }
    }
    energy_groups
}

fn build_d4_atm_energy_geometry(
    system: &PeriodicSystem,
    cutoff: f64,
    smoothing: f64,
    no_cutoff_molecule: bool,
    a1: f64,
    a2: f64,
    alp3: f64,
) -> Result<D4AtmEnergyGeometry> {
    let sw = if no_cutoff_molecule {
        None
    } else {
        Some(SmoothCutoff::new(cutoff, smoothing)?)
    };
    let cutoff2 = if no_cutoff_molecule {
        f64::INFINITY
    } else {
        cutoff * cutoff
    };
    let all_neigh = all_center_neighbors(system, cutoff)?;
    let nat = system.atoms.len();
    let mut atom_r4r2 = Vec::with_capacity(nat);
    for atom in &system.atoms {
        atom_r4r2.push(reference_r4r2_atom(atom.z)?);
    }
    let mut r0_base_pair = vec![0.0_f64; nat * nat];
    for i in 0..nat {
        for j in 0..nat {
            r0_base_pair[i * nat + j] = (3.0 * atom_r4r2[i] * atom_r4r2[j]).sqrt();
        }
    }
    // Pre-filter neighbours (outer switch) once, then stream triples in parallel
    // over the flattened (center, neighbor) units, accumulating per-thread
    // `nat^3` group-weight tables. This keeps the (previously serial) periodic
    // three-body geometry build from dominating the single-point energy time.
    let filtered: Vec<Vec<(CenterNeighbor, (f64, f64))>> = (0..nat)
        .map(|i| {
            let mut v = Vec::new();
            for n in &all_neigh[i] {
                if n.r2 > cutoff2 || n.r2 <= DIST_EPS * DIST_EPS {
                    continue;
                }
                let switch = sw.map(|s| s.value_derivative(n.r)).unwrap_or((1.0, 0.0));
                if switch.0 <= 0.0 {
                    continue;
                }
                v.push((*n, switch));
            }
            v
        })
        .collect();
    let mut work: Vec<(usize, usize)> = Vec::new();
    for (i, neigh) in filtered.iter().enumerate() {
        for a_idx in 0..neigh.len() {
            work.push((i, a_idx));
        }
    }
    let est_triples: usize = filtered
        .iter()
        .map(|v| {
            let l = v.len();
            l.saturating_mul(l.saturating_sub(1)) / 2
        })
        .sum();
    let workers = d4_atm_worker_count(0, est_triples);
    let (group_weights, raw_triple_count) = if workers <= 1 {
        d4_atm_energy_weight_chunk(
            &work,
            &filtered,
            &r0_base_pair,
            cutoff2,
            sw,
            nat,
            a1,
            a2,
            alp3,
        )
    } else {
        let chunk = (work.len() + workers - 1) / workers;
        let mut partials = Vec::new();
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for part in work.chunks(chunk) {
                let filtered_ref = &filtered;
                let r0_ref = &r0_base_pair;
                handles.push(scope.spawn(move || {
                    d4_atm_energy_weight_chunk(
                        part,
                        filtered_ref,
                        r0_ref,
                        cutoff2,
                        sw,
                        nat,
                        a1,
                        a2,
                        alp3,
                    )
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(value) => partials.push(value),
                    Err(_) => panic!("D4 ATM energy worker thread panicked"),
                }
            }
        });
        let mut gw = vec![0.0_f64; nat * nat * nat];
        let mut count = 0usize;
        for (part_gw, part_count) in partials {
            for (acc, v) in gw.iter_mut().zip(part_gw.iter()) {
                *acc += *v;
            }
            count += part_count;
        }
        (gw, count)
    };
    Ok(D4AtmEnergyGeometry {
        raw_triple_count,
        energy_groups: d4_atm_groups_from_weights(nat, &group_weights),
    })
}

/// Accumulate the `nat^3` three-body geometric group weights for a slice of
/// outer `(center, neighbor)` work units. Returns the partial weight table and
/// the triple count so callers can sum across threads.
#[allow(clippy::too_many_arguments)]
fn d4_atm_energy_weight_chunk(
    work: &[(usize, usize)],
    filtered: &[Vec<(CenterNeighbor, (f64, f64))>],
    r0_base_pair: &[f64],
    cutoff2: f64,
    sw: Option<SmoothCutoff>,
    nat: usize,
    a1: f64,
    a2: f64,
    alp3: f64,
) -> (Vec<f64>, usize) {
    let mut group_weights = vec![0.0_f64; nat * nat * nat];
    let mut raw_triple_count = 0usize;
    for &(i, a_idx) in work {
        let neigh_i = &filtered[i];
        let (n_j, swij) = neigh_i[a_idx];
        for b_idx in (a_idx + 1)..neigh_i.len() {
            let (n_k, swik) = neigh_i[b_idx];
            if n_j.atom == n_k.atom && n_j.offset == n_k.offset {
                continue;
            }
            let vjk = n_k.dr - n_j.dr;
            let r2jk = vjk.norm2();
            if r2jk > cutoff2 || r2jk <= DIST_EPS * DIST_EPS {
                continue;
            }
            let rjk = r2jk.sqrt();
            let swjk = sw.map(|s| s.value_derivative(rjk)).unwrap_or((1.0, 0.0));
            if swjk.0 <= 0.0 {
                continue;
            }
            let r1 = n_j.r * n_k.r * rjk;
            let r2prod = n_j.r2 * n_k.r2 * r2jk;
            let r3 = r2prod * r1;
            let r5 = r3 * r2prod;
            if r1 <= DIST_EPS || r3 <= DIST_EPS || r5 <= DIST_EPS {
                continue;
            }
            let angular = 0.375
                * (n_j.r2 + r2jk - n_k.r2)
                * (n_j.r2 - r2jk + n_k.r2)
                * (-n_j.r2 + r2jk + n_k.r2)
                / r5
                + 1.0 / r3;
            let smooth = swij.0 * swik.0 * swjk.0;
            if smooth <= 0.0 {
                continue;
            }
            let j = n_j.atom;
            let k = n_k.atom;
            let r0ij_base = r0_base_pair[i * nat + j];
            let r0ik_base = r0_base_pair[i * nat + k];
            let r0jk_base = r0_base_pair[j * nat + k];
            let r0 = (a1 * r0ij_base + a2) * (a1 * r0ik_base + a2) * (a1 * r0jk_base + a2);
            let fdmp = 1.0 / (1.0 + 6.0 * (r0 / r1).powf(alp3));
            group_weights[(i * nat + j) * nat + k] += -angular * fdmp * smooth;
            raw_triple_count += 1;
        }
    }
    (group_weights, raw_triple_count)
}

thread_local! {
    static D4_FORCE_SERIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Force the D4 pair/ATM thread pools to run single-threaded on the calling thread. The
/// finite-difference Hessian already parallelizes over the 3N displacement columns, so the
/// inner per-column D4 must stay serial to avoid nested-thread oversubscription (outer columns
/// x inner D4 threads, which measured ~25% slower on a metal Gamma-PBC Hessian).
pub(crate) fn set_d4_force_serial(value: bool) {
    D4_FORCE_SERIAL.with(|c| c.set(value));
}

fn d4_force_serial() -> bool {
    D4_FORCE_SERIAL.with(|c| c.get())
}

/// Default D4 thread count when neither an explicit request nor an env override
/// is given. Previously this fell back to 1 (serial), which left the three-body
/// term single-threaded on multi-core machines; use the full machine parallelism
/// so large periodic triple sums are not artificially serial.
fn default_d4_threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

fn d4_pair_worker_count(requested: usize, npairs: usize) -> usize {
    if d4_force_serial() || npairs < D4_PAIR_PARALLEL_MIN_PAIRS {
        return 1;
    }
    let requested = if requested > 0 {
        requested
    } else {
        env::var("GFN2_D4_PAIR_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(default_d4_threads)
    };
    requested.max(1).min(npairs.max(1))
}

fn d4_atm_worker_count(requested: usize, ntriples: usize) -> usize {
    if d4_force_serial() || ntriples < D4_ATM_PARALLEL_MIN_TRIPLES {
        return 1;
    }
    let requested = if requested > 0 {
        requested
    } else {
        env::var("GFN2_D4_ATM_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(default_d4_threads)
    };
    requested.max(1).min(ntriples.max(1))
}

/// Source of the atomic partial charges fed to the D4 dispersion model.
///
/// `Scf` (default) uses the self-consistent Mulliken charges, preserving the
/// established GFN2 behaviour. `EeqBc` instead uses the SCF-independent
/// bond-capacitor electronegativity-equilibration charges
/// ([`crate::eeqbc::eeqbc_charges`], non-periodic only); because those charges
/// do not depend on the electronic density, the D4 term contributes no Fock
/// shift and its nuclear gradient picks up an explicit `dq/dR` contribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum D4ChargeSource {
    #[default]
    Scf,
    EeqBc,
}

#[derive(Clone, Copy, Debug)]
pub struct D4Options {
    pub enabled: bool,
    /// Two-body dispersion cutoff in Bohr.
    pub cutoff: f64,
    /// Coordination-number cutoff in Bohr.
    pub cn_cutoff: f64,
    /// Smooth switching width below the D4 coordination cutoff in Bohr.
    pub cn_smoothing: f64,
    /// Include the D4 ATM / three-body contribution controlled by s9.
    pub atm_enabled: bool,
    /// Three-body cutoff in Bohr.
    pub atm_cutoff: f64,
    /// Smooth switching width for two-body terms in Bohr. Zero means a hard cutoff.
    pub cutoff_smoothing: f64,
    /// Smooth switching width for ATM terms in Bohr. Zero means a hard cutoff.
    pub atm_smoothing: f64,
    /// Chai--Head-Gordon zero-damping exponent used by the native ATM.
    pub atm_damping_exponent: f64,
    /// Number of worker threads used by the ATM geometry loop. 0 means single-threaded unless
    /// overridden by GFN2_D4_ATM_THREADS; callers such as the PBC optimizer may set this explicitly.
    pub atm_workers: usize,
    /// Native D4 route.  Kept for CLI compatibility; no opt-in gate is applied.
    pub native_reference_enabled: bool,
}

impl Default for D4Options {
    fn default() -> Self {
        Self {
            enabled: true,
            cutoff: 60.0,
            cn_cutoff: 30.0,
            cn_smoothing: 0.0,
            atm_enabled: true,
            atm_cutoff: 40.0,
            cutoff_smoothing: 0.0,
            atm_smoothing: 0.0,
            atm_damping_exponent: 16.0,
            atm_workers: 0,
            native_reference_enabled: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct D4Energy {
    pub energy: f64,
    pub pair_energy: f64,
    pub atm_energy: f64,
    pub atomic_potential: Vec<f64>,
    pub coordination_numbers: Vec<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct D4PairContribution {
    pub energy: f64,
    pub denergy_dr: f64,
    /// Analytic derivative of the two-body native D4 term with respect to q_i.
    pub denergy_dqi: f64,
    /// Analytic derivative of the two-body native D4 term with respect to q_j.
    pub denergy_dqj: f64,
    /// Analytic derivative with respect to the fixed coordination number of atom i.
    pub denergy_dcni: f64,
    /// Analytic derivative with respect to the fixed coordination number of atom j.
    pub denergy_dcnj: f64,
}

#[derive(Clone, Debug)]
pub struct D4SelfConsistent {
    pub options: D4Options,
}

impl D4SelfConsistent {
    pub fn new(options: D4Options) -> Self {
        Self { options }
    }

    fn ensure_native_reference_allowed(&self) -> Result<()> {
        // Native D4 is now the standard route.  The boolean is retained only so
        // old callers keep compiling; it no longer disables the D4 expression.
        let _ = self.options.native_reference_enabled;
        Ok(())
    }

    pub fn energy_and_potential(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
    ) -> Result<D4Energy> {
        if charges.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(format!(
                "got {} charges for {} atoms",
                charges.len(),
                system.atoms.len()
            )));
        }
        let cn_cutoff = if system.lattice.is_none()
            && (self.options.cn_cutoff <= 0.0 || !self.options.cn_cutoff.is_finite())
        {
            self.options.cn_cutoff
        } else {
            self.options.cn_cutoff.max(1.0)
        };
        let cn = if self.options.enabled {
            d4_covcn_numbers_with_options(
                system,
                CoordinationOptions {
                    cutoff: cn_cutoff,
                    smooth_width: self.options.cn_smoothing.max(0.0),
                    ..CoordinationOptions::default()
                },
            )?
        } else {
            vec![0.0; charges.len()]
        };
        self.energy_and_potential_with_cn(system, params, charges, &cn)
    }

    /// D4 energy and SCC potential for a supplied, fixed CN vector.
    ///
    /// This path is used both in SCF finalization and in derivative validation.
    /// Keeping the CN vector fixed is intentional: the charge derivative returned
    /// to the electronic SCC loop is the derivative with respect to charges at the
    /// current geometry/CN state, not a geometry-response derivative.
    /// DFT-D4 covalent coordination number (erf counting + EN weighting). The D4
    /// reference C6 (`d4_reference::REFCOVCN`) are keyed to THIS CN, which is
    /// distinct from the GFN2 H0 `dexp` CN. Callers historically share the dexp
    /// CN vector for both H0 and D4; recomputing the covCN here makes every D4
    /// entry point correct regardless of what CN the caller passes.
    pub(crate) fn d4_covcn(&self, system: &PeriodicSystem) -> Result<Vec<f64>> {
        let cn_cutoff = if system.lattice.is_none()
            && (self.options.cn_cutoff <= 0.0 || !self.options.cn_cutoff.is_finite())
        {
            self.options.cn_cutoff
        } else {
            self.options.cn_cutoff.max(1.0)
        };
        d4_covcn_numbers_with_options(
            system,
            CoordinationOptions {
                cutoff: cn_cutoff,
                smooth_width: self.options.cn_smoothing.max(0.0),
                ..CoordinationOptions::default()
            },
        )
    }

    pub fn energy_and_potential_with_cn(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        _cn: &[f64],
    ) -> Result<D4Energy> {
        let (pair_energy, atm_energy, potential) =
            self.energy_potential_parts_with_cn(system, params, charges, _cn)?;
        let covcn = self.d4_covcn(system)?;
        Ok(D4Energy {
            energy: pair_energy + atm_energy,
            pair_energy,
            atm_energy,
            atomic_potential: potential,
            coordination_numbers: covcn,
        })
    }

    pub fn energy_potential_parts_with_cn(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        cn: &[f64],
    ) -> Result<(f64, f64, Vec<f64>)> {
        if charges.len() != system.atoms.len() || cn.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "D4 charge/CN dimension mismatch".to_string(),
            ));
        }
        if !self.options.enabled {
            return Ok((0.0, 0.0, vec![0.0; charges.len()]));
        }
        self.ensure_native_reference_allowed()?;
        // Ignore the (possibly dexp) CN supplied by the caller and use the D4 covCN.
        let covcn = self.d4_covcn(system)?;
        let cn: &[f64] = &covcn;
        let (pair_energy, mut potential) =
            self.pairwise_energy_potential_with_cn(system, params, charges, cn)?;
        let atm_energy =
            self.atm_energy_potential_with_cn(system, params, charges, cn, &mut potential)?;
        Ok((pair_energy, atm_energy, potential))
    }

    pub fn energy_with_cn(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        cn: &[f64],
    ) -> Result<f64> {
        Ok(self
            .energy_breakdown_with_cn(system, params, charges, cn)?
            .0)
    }

    pub fn energy_breakdown_with_cn(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        cn: &[f64],
    ) -> Result<(f64, f64, f64)> {
        if !self.options.enabled {
            return Ok((0.0, 0.0, 0.0));
        }
        self.ensure_native_reference_allowed()?;
        if charges.len() != system.atoms.len() || cn.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "D4 charge/CN dimension mismatch".to_string(),
            ));
        }
        // Use the D4 covCN, not the (possibly dexp) CN supplied by the caller.
        let covcn = self.d4_covcn(system)?;
        let cn: &[f64] = &covcn;
        let pair = self.pairwise_energy_with_cn(system, params, charges, cn)?;
        let atm = self.atm_energy_with_cn(system, params, charges, cn)?;
        Ok((pair + atm, pair, atm))
    }

    fn pairwise_energy_with_cn(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        cn: &[f64],
    ) -> Result<f64> {
        Ok(self
            .pairwise_energy_potential_with_cn(system, params, charges, cn)?
            .0)
    }

    fn pairwise_energy_potential_with_cn(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        cn: &[f64],
    ) -> Result<(f64, Vec<f64>)> {
        if charges.len() != system.atoms.len() || cn.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "D4 charge/CN dimension mismatch".to_string(),
            ));
        }
        let cutoff = self.options.cutoff;
        let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
        if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
            return Err(Gfn2Error::InvalidInput("D4 pair cutoff must be positive and finite for periodic systems; use a finite cutoff or a non-periodic molecule with cutoff <= 0 for all-pair D4".to_string()));
        }
        let geometry = {
            let _profile = crate::profile::scope("d4.pair.geometry_cache");
            cached_d4_pair_geometry(
                system,
                cutoff,
                self.options.cutoff_smoothing,
                no_cutoff_molecule,
            )?
        };
        crate::profile::event("d4.pair_count", geometry.pairs.len());
        let constants = Self::d4_pair_constants(params)?;
        let r4r2 = Self::d4_r4r2_for_system(system)?;
        let workers = d4_pair_worker_count(self.options.atm_workers, geometry.pairs.len());
        let z = Self::atomic_numbers(system);
        let atom_pair = {
            let _profile = crate::profile::scope("d4.pair.atom_c6_derivatives");
            Self::d4_pair_atom_contributions(constants, &z, charges, cn, &r4r2)?
        };
        let accum = {
            let _profile = crate::profile::scope("d4.pair.energy_potential_eval");
            Self::evaluate_d4_pair_energy_potential_parallel(
                &geometry.pairs,
                charges.len(),
                workers,
                constants,
                &atom_pair,
            )?
        };
        Ok((accum.energy, accum.potential))
    }

    fn atomic_numbers(system: &PeriodicSystem) -> Vec<u8> {
        system.atoms.iter().map(|atom| atom.z).collect()
    }

    fn d4_r4r2_for_system(system: &PeriodicSystem) -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(system.atoms.len());
        for atom in &system.atoms {
            out.push(reference_r4r2_atom(atom.z)?);
        }
        Ok(out)
    }

    fn d4_pair_constants(params: &Gfn2Parameters) -> Result<D4PairConstants> {
        // Provenance: these are the GFN2-xTB D4 damping/global parameters read
        // from the loaded GFN2 text parameter file at runtime.  The
        // charge/CN-dependent C6
        // reference-state interpolation used below is not embedded here; it is
        // translated from DFT-D4 reference data in src/d4_reference.rs.
        let a1 = params.required_global("a1")?;
        let a2 = params.required_global("a2")?;
        let s8 = params.required_global("s8")?;
        let _s9 = params.required_global("s9")?;
        Ok(D4PairConstants { a1, a2, s8 })
    }

    fn d4_pair_atom_contributions(
        constants: D4PairConstants,
        z: &[u8],
        charges: &[f64],
        cn: &[f64],
        r4r2: &[f64],
    ) -> Result<Vec<D4PairAtomContribution>> {
        let nat = z.len();
        // The reference-state weights depend only on a single atom's (Z, q, CN), but
        // the C6 interpolation needs them for both members of every (i, j) pair.
        // Precompute them once per atom (nat builds) instead of rebuilding inside the
        // O(nat^2) loop (which recomputed each atom's weights nat times). Bit-identical.
        let mut weights = Vec::with_capacity(nat);
        for i in 0..nat {
            weights.push(d4_reference::d4_atom_reference_weights(
                z[i], charges[i], cn[i],
            )?);
        }
        // Prefetch the C6 reference table for each DISTINCT element pair ONCE (this is
        // the only place that takes the global pair-table cache lock). The inner C6 loop
        // - and its parallel workers - then read these Arc handles lock-free, which is
        // what makes parallelizing the table build actually pay off. `tables` holds only
        // ne*ne Arc pointers into the shared cache (no table data is copied).
        let mut elem_idx = [usize::MAX; 128];
        let mut elems: Vec<u8> = Vec::new();
        for &zz in z {
            let slot = &mut elem_idx[zz as usize];
            if *slot == usize::MAX {
                *slot = elems.len();
                elems.push(zz);
            }
        }
        let ne = elems.len();
        let mut tables = Vec::with_capacity(ne * ne);
        for &za in &elems {
            for &zb in &elems {
                tables.push(d4_reference::d4_c6_pair_table(za, zb));
            }
        }
        let mut out = vec![D4PairAtomContribution::default(); nat * nat];
        // This (nat x nat) charge-dependent C6 table is rebuilt every SCF iteration.
        // Rows are independent; above a size threshold fill them across rayon's
        // persistent pool (one dispatch per call, threads reused = no per-call OS-thread
        // spawn). Numerically identical: each entry is written once, no reduction.
        if nat < D4_ATOM_PAIR_PARALLEL_MIN_ATOMS {
            for (i, row) in out.chunks_exact_mut(nat).enumerate() {
                fill_d4_pair_atom_row(
                    i, nat, constants, z, r4r2, &weights, &elem_idx, &tables, ne, row,
                );
            }
        } else {
            use rayon::prelude::*;
            out.par_chunks_exact_mut(nat)
                .enumerate()
                .for_each(|(i, row)| {
                    fill_d4_pair_atom_row(
                        i, nat, constants, z, r4r2, &weights, &elem_idx, &tables, ne, row,
                    );
                });
        }
        Ok(out)
    }

    #[inline]
    fn d4_pair_contribution_from_atom_data(
        data: D4PairAtomContribution,
        r: f64,
        constants: D4PairConstants,
    ) -> D4PairContribution {
        let r2 = r * r;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let r8 = r4 * r4;
        let d2 = data.r0 * data.r0;
        let d4 = d2 * d2;
        let d6 = d4 * d2;
        let d8 = d4 * d4;
        let denom6 = r6 + d6;
        let denom8 = r8 + d8;
        let e6 = -data.c6 / denom6;
        let e8 = -constants.s8 * data.c8 / denom8;
        let de6_dr = 6.0 * data.c6 * r * r4 / (denom6 * denom6);
        let de8_dr = 8.0 * constants.s8 * data.c8 * r * r6 / (denom8 * denom8);
        let de_dc6 = -1.0 / denom6 - constants.s8 * data.c8_scale / denom8;
        D4PairContribution {
            energy: e6 + e8,
            denergy_dr: de6_dr + de8_dr,
            denergy_dqi: de_dc6 * data.denergy_dqi_scale,
            denergy_dqj: de_dc6 * data.denergy_dqj_scale,
            denergy_dcni: de_dc6 * data.denergy_dcni_scale,
            denergy_dcnj: de_dc6 * data.denergy_dcnj_scale,
        }
    }

    #[inline]
    fn d4_pair_contribution_fast(
        zi: u8,
        zj: u8,
        qi: f64,
        qj: f64,
        cni: f64,
        cnj: f64,
        r: f64,
        constants: D4PairConstants,
        r4r2_i: f64,
        r4r2_j: f64,
    ) -> Result<D4PairContribution> {
        let (c6, dc6_dqi, dc6_dqj, dc6_dcni, dc6_dcnj) =
            reference_c6_by_element_with_all_derivatives(zi, zj, qi, qj, cni, cnj)?;
        let r2r4 = (r4r2_i * r4r2_j).sqrt().max(0.5);
        let c8_scale = 3.0 * r2r4 * r2r4;
        let c8 = c8_scale * c6;
        let r0 = constants.a1 * (c8.abs() / c6.abs().max(1.0e-16)).sqrt() + constants.a2;
        let r2 = r * r;
        let r4 = r2 * r2;
        let r6 = r4 * r2;
        let r8 = r4 * r4;
        let d2 = r0 * r0;
        let d4 = d2 * d2;
        let d6 = d4 * d2;
        let d8 = d4 * d4;
        let denom6 = r6 + d6;
        let denom8 = r8 + d8;
        let e6 = -c6 / denom6;
        let e8 = -constants.s8 * c8 / denom8;
        let de6_dr = 6.0 * c6 * r * r4 / (denom6 * denom6);
        let de8_dr = 8.0 * constants.s8 * c8 * r * r6 / (denom8 * denom8);
        let de_dc6 = -1.0 / denom6 - constants.s8 * c8_scale / denom8;
        Ok(D4PairContribution {
            energy: e6 + e8,
            denergy_dr: de6_dr + de8_dr,
            denergy_dqi: de_dc6 * dc6_dqi,
            denergy_dqj: de_dc6 * dc6_dqj,
            denergy_dcni: de_dc6 * dc6_dcni,
            denergy_dcnj: de_dc6 * dc6_dcnj,
        })
    }

    fn evaluate_d4_pair_energy_potential_chunk(
        pairs: &[D4PairGeometryEntry],
        nat: usize,
        constants: D4PairConstants,
        atom_pair: &[D4PairAtomContribution],
    ) -> Result<D4PairEnergyPotentialAccum> {
        let mut energy = 0.0;
        let mut potential = vec![0.0; nat];
        for pair in pairs {
            let switch = pair.switch.0;
            if switch <= 0.0 {
                continue;
            }
            let value = Self::d4_pair_contribution_from_atom_data(
                atom_pair[pair.i * nat + pair.j],
                pair.r,
                constants,
            );
            energy += switch * value.energy;
            if pair.i == pair.j {
                potential[pair.i] += switch * (value.denergy_dqi + value.denergy_dqj);
            } else {
                potential[pair.i] += switch * value.denergy_dqi;
                potential[pair.j] += switch * value.denergy_dqj;
            }
        }
        Ok(D4PairEnergyPotentialAccum { energy, potential })
    }

    fn evaluate_d4_pair_energy_potential_parallel(
        pairs: &[D4PairGeometryEntry],
        nat: usize,
        workers: usize,
        constants: D4PairConstants,
        atom_pair: &[D4PairAtomContribution],
    ) -> Result<D4PairEnergyPotentialAccum> {
        if workers <= 1 || pairs.len() < D4_PAIR_PARALLEL_MIN_PAIRS {
            return Self::evaluate_d4_pair_energy_potential_chunk(pairs, nat, constants, atom_pair);
        }
        let chunk = (pairs.len() + workers - 1) / workers;
        let mut partials = Vec::new();
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for part in pairs.chunks(chunk) {
                handles.push(scope.spawn(move || {
                    Self::evaluate_d4_pair_energy_potential_chunk(part, nat, constants, atom_pair)
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(value) => partials.push(value),
                    Err(_) => panic!("D4 pair worker thread panicked"),
                }
            }
        });
        let mut out = D4PairEnergyPotentialAccum {
            energy: 0.0,
            potential: vec![0.0; nat],
        };
        for part in partials {
            let part = part?;
            out.energy += part.energy;
            for i in 0..nat {
                out.potential[i] += part.potential[i];
            }
        }
        Ok(out)
    }

    fn evaluate_d4_pair_force_chunk(
        pairs: &[D4PairGeometryEntry],
        nat: usize,
        constants: D4PairConstants,
        z: &[u8],
        charges: &[f64],
        cn: &[f64],
        r4r2: &[f64],
        compute_stress: bool,
    ) -> Result<D4PairForceAccum> {
        let mut energy = 0.0;
        let mut forces = vec![Vec3::zero(); nat];
        let mut virial = [[0.0_f64; 3]; 3];
        let mut denergy_dcn = vec![0.0_f64; nat];
        for pair_img in pairs {
            let pair = Self::d4_pair_contribution_fast(
                z[pair_img.i],
                z[pair_img.j],
                charges[pair_img.i],
                charges[pair_img.j],
                cn[pair_img.i],
                cn[pair_img.j],
                pair_img.r,
                constants,
                r4r2[pair_img.i],
                r4r2[pair_img.j],
            )?;
            let (s, ds_dr) = pair_img.switch;
            if s <= 0.0 {
                continue;
            }
            energy += s * pair.energy;
            let de_dr = s * pair.denergy_dr + ds_dr * pair.energy;
            let f_i = pair_img.dr * (de_dr / pair_img.r);
            if pair_img.i != pair_img.j {
                forces[pair_img.i] += f_i;
                forces[pair_img.j] -= f_i;
                denergy_dcn[pair_img.i] += s * pair.denergy_dcni;
                denergy_dcn[pair_img.j] += s * pair.denergy_dcnj;
            } else {
                denergy_dcn[pair_img.i] += s * (pair.denergy_dcni + pair.denergy_dcnj);
            }
            if compute_stress {
                add_virial(&mut virial, pair_img.dr, f_i);
            }
        }
        Ok(D4PairForceAccum {
            energy,
            forces,
            virial,
            denergy_dcn,
        })
    }

    fn evaluate_d4_pair_force_parallel(
        pairs: &[D4PairGeometryEntry],
        nat: usize,
        workers: usize,
        constants: D4PairConstants,
        z: &[u8],
        charges: &[f64],
        cn: &[f64],
        r4r2: &[f64],
        compute_stress: bool,
    ) -> Result<D4PairForceAccum> {
        if workers <= 1 || pairs.len() < D4_PAIR_PARALLEL_MIN_PAIRS {
            return Self::evaluate_d4_pair_force_chunk(
                pairs,
                nat,
                constants,
                z,
                charges,
                cn,
                r4r2,
                compute_stress,
            );
        }
        let chunk = (pairs.len() + workers - 1) / workers;
        let mut partials = Vec::new();
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for part in pairs.chunks(chunk) {
                handles.push(scope.spawn(move || {
                    Self::evaluate_d4_pair_force_chunk(
                        part,
                        nat,
                        constants,
                        z,
                        charges,
                        cn,
                        r4r2,
                        compute_stress,
                    )
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(value) => partials.push(value),
                    Err(_) => panic!("D4 pair force worker thread panicked"),
                }
            }
        });
        let mut out = D4PairForceAccum {
            energy: 0.0,
            forces: vec![Vec3::zero(); nat],
            virial: [[0.0; 3]; 3],
            denergy_dcn: vec![0.0; nat],
        };
        for part in partials {
            let part = part?;
            out.energy += part.energy;
            for i in 0..nat {
                out.forces[i] += part.forces[i];
                out.denergy_dcn[i] += part.denergy_dcn[i];
            }
            if compute_stress {
                add_virial_matrix(&mut out.virial, &part.virial);
            }
        }
        Ok(out)
    }

    pub fn pair(
        &self,
        params: &Gfn2Parameters,
        zi: u8,
        zj: u8,
        qi: f64,
        qj: f64,
        cni: f64,
        cnj: f64,
        r: f64,
    ) -> Result<D4PairContribution> {
        self.ensure_native_reference_allowed()?;
        let a1 = params.required_global("a1")?;
        let a2 = params.required_global("a2")?;
        let s8 = params.required_global("s8")?;
        // Required for a valid GFN2 D4 parametrization; the value is used by ATM.
        let _s9 = params.required_global("s9")?;
        let (c6, dc6_dqi, dc6_dqj, dc6_dcni, dc6_dcnj) =
            reference_c6_with_all_derivatives(params, zi, zj, qi, qj, cni, cnj)?;
        let r2r4 = reference_r2r4_pair(zi, zj)?;
        let c8_scale = 3.0 * r2r4 * r2r4;
        let c8 = c8_scale * c6;
        let r0 = a1 * (c8.abs() / c6.abs().max(1.0e-16)).sqrt() + a2;
        let r6 = r.powi(6);
        let r8 = r.powi(8);
        let d6 = r0.powi(6);
        let d8 = r0.powi(8);
        let denom6 = r6 + d6;
        let denom8 = r8 + d8;
        let e6 = -c6 / denom6;
        let e8 = -s8 * c8 / denom8;
        let de6_dr = 6.0 * c6 * r.powi(5) / denom6.powi(2);
        let de8_dr = 8.0 * s8 * c8 * r.powi(7) / denom8.powi(2);
        let de_dc6 = -1.0 / denom6 - s8 * c8_scale / denom8;
        Ok(D4PairContribution {
            energy: e6 + e8,
            denergy_dr: de6_dr + de8_dr,
            denergy_dqi: de_dc6 * dc6_dqi,
            denergy_dqj: de_dc6 * dc6_dqj,
            denergy_dcni: de_dc6 * dc6_dcni,
            denergy_dcnj: de_dc6 * dc6_dcnj,
        })
    }

    fn atm_energy_with_cn(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        cn: &[f64],
    ) -> Result<f64> {
        let mut potential = vec![0.0; charges.len()];
        self.atm_energy_potential_with_cn(system, params, charges, cn, &mut potential)
    }

    /// Native D4 Axilrod--Teller--Muto three-body contribution.
    ///
    /// Uses the same C9 construction and rational damping form as the D4
    /// three-body expression, together with charge/CN derivatives from the
    /// native reference-state C6 interpolation.
    fn atm_energy_potential_with_cn(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        cn: &[f64],
        potential: &mut [f64],
    ) -> Result<f64> {
        if !self.options.atm_enabled {
            return Ok(0.0);
        }
        if charges.len() != system.atoms.len()
            || cn.len() != system.atoms.len()
            || potential.len() != system.atoms.len()
        {
            return Err(Gfn2Error::InvalidInput(
                "D4 ATM dimension mismatch".to_string(),
            ));
        }
        let s9 = params.required_global("s9")?;
        if s9.abs() <= 1.0e-16 {
            return Ok(0.0);
        }
        let nat = system.atoms.len();
        if nat == 0 {
            return Ok(0.0);
        }
        let cutoff = self.options.atm_cutoff;
        let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
        if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
            return Err(Gfn2Error::InvalidInput("D4 ATM cutoff must be positive and finite for periodic systems; use a finite cutoff or a non-periodic molecule with cutoff <= 0 for all-pair ATM".to_string()));
        }
        let a1 = params.required_global("a1")?;
        let a2 = params.required_global("a2")?;
        let alp3 = self.options.atm_damping_exponent / 3.0;

        let (c6, dc_first, dc_second) = {
            let _profile = crate::profile::scope("d4.atm.c6_derivatives");
            // Per-atom reference weights depend only on that atom's (Z, q, CN); build
            // them once and reuse for every pair instead of recomputing inside the
            // O(nat^2) C6 loop. Bit-identical to the per-pair d4_c6_with_derivatives.
            let mut weights = Vec::with_capacity(nat);
            for i in 0..nat {
                weights.push(d4_reference::d4_atom_reference_weights(
                    system.atoms[i].z,
                    charges[i],
                    cn[i],
                )?);
            }
            let mut c6 = vec![0.0_f64; nat * nat];
            let mut dc_first = vec![0.0_f64; nat * nat];
            let mut dc_second = vec![0.0_f64; nat * nat];
            for i in 0..nat {
                for j in 0..=i {
                    let (cij, di, dj, _dcni, _dcnj) = d4_reference::d4_c6_from_atom_weights(
                        system.atoms[i].z,
                        system.atoms[j].z,
                        &weights[i],
                        &weights[j],
                    );
                    let ij = i * nat + j;
                    let ji = j * nat + i;
                    c6[ij] = cij;
                    c6[ji] = cij;
                    dc_first[ij] = di;
                    dc_second[ij] = dj;
                    dc_first[ji] = dj;
                    dc_second[ji] = di;
                }
            }
            (c6, dc_first, dc_second)
        };
        // Exact PBC ATM is retained.  The expensive geometry-only neighbor/triple
        // enumeration is cached per geometry/cell/cutoff and reused across all SCC
        // iterations for this structure; charge/CN-dependent C6 factors remain live.
        let unordered_center_weight = 1.0 / 3.0;
        let geometry = {
            let _profile = crate::profile::scope("d4.atm.geometry_cache");
            cached_d4_atm_energy_geometry(
                system,
                cutoff,
                self.options.atm_smoothing,
                no_cutoff_molecule,
                a1,
                a2,
                alp3,
            )?
        };
        crate::profile::event("d4.atm_triple_count", geometry.raw_triple_count);
        crate::profile::event("d4.atm_group_count", geometry.energy_groups.len());
        let workers = d4_atm_worker_count(self.options.atm_workers, geometry.energy_groups.len());
        let accum = {
            let _profile = crate::profile::scope("d4.atm.energy_potential_eval");
            evaluate_d4_atm_energy_potential_parallel(
                &geometry.energy_groups,
                nat,
                workers,
                s9,
                unordered_center_weight,
                &c6,
                &dc_first,
                &dc_second,
            )
        };
        for i in 0..nat {
            potential[i] += accum.potential[i];
        }
        Ok(accum.energy)
    }

    pub fn forces_and_stress(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
    ) -> Result<(f64, Vec<Vec3>, [[f64; 3]; 3])> {
        self.forces_impl(system, params, charges, true)
    }

    pub fn forces(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
    ) -> Result<(f64, Vec<Vec3>)> {
        let (energy, forces, _) = self.forces_impl(system, params, charges, false)?;
        Ok((energy, forces))
    }

    fn forces_impl(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        compute_stress: bool,
    ) -> Result<(f64, Vec<Vec3>, [[f64; 3]; 3])> {
        if self.options.enabled {
            self.ensure_native_reference_allowed()?;
        }
        if charges.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "D4 force charge dimension mismatch".to_string(),
            ));
        }
        let nat = system.atoms.len();
        if nat == 0 {
            return Ok((0.0, Vec::new(), [[0.0; 3]; 3]));
        }

        let cn_cutoff = if system.lattice.is_none()
            && (self.options.cn_cutoff <= 0.0 || !self.options.cn_cutoff.is_finite())
        {
            self.options.cn_cutoff
        } else {
            self.options.cn_cutoff.max(1.0)
        };
        let cn_deriv = d4_covcn_with_derivatives(
            system,
            CoordinationOptions {
                cutoff: cn_cutoff,
                smooth_width: self.options.cn_smoothing.max(0.0),
                ..CoordinationOptions::default()
            },
        )?;
        let cn = cn_deriv.cn;
        let cutoff = self.options.cutoff;
        let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
        if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
            return Err(Gfn2Error::InvalidInput(
                "D4 pair gradient cutoff must be positive and finite for periodic systems"
                    .to_string(),
            ));
        }
        let geometry = cached_d4_pair_geometry(
            system,
            cutoff,
            self.options.cutoff_smoothing,
            no_cutoff_molecule,
        )?;
        let constants = Self::d4_pair_constants(params)?;
        let r4r2 = Self::d4_r4r2_for_system(system)?;
        let workers = d4_pair_worker_count(self.options.atm_workers, geometry.pairs.len());
        let z = Self::atomic_numbers(system);
        let pair_accum = Self::evaluate_d4_pair_force_parallel(
            &geometry.pairs,
            nat,
            workers,
            constants,
            &z,
            charges,
            &cn,
            &r4r2,
            compute_stress,
        )?;
        let mut energy = pair_accum.energy;
        let mut forces = pair_accum.forces;
        let mut virial = pair_accum.virial;
        let mut denergy_dcn = pair_accum.denergy_dcn;

        if self.options.atm_enabled {
            let (atm_e, atm_forces, atm_virial, atm_dcn) =
                self.atm_forces_virial_with_cn(system, params, charges, &cn, compute_stress)?;
            energy += atm_e;
            for i in 0..nat {
                forces[i] += atm_forces[i];
                denergy_dcn[i] += atm_dcn[i];
            }
            if compute_stress {
                add_virial_matrix(&mut virial, &atm_virial);
            }
        }

        apply_coordination_response_forces(
            &cn_deriv.pairs,
            &denergy_dcn,
            &mut forces,
            &mut virial,
            compute_stress,
        );
        let stress = if compute_stress {
            virial_to_stress(system, virial)
        } else {
            [[0.0; 3]; 3]
        };
        Ok((energy, forces, stress))
    }

    fn atm_forces_virial_with_cn(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
        cn: &[f64],
        compute_stress: bool,
    ) -> Result<(f64, Vec<Vec3>, [[f64; 3]; 3], Vec<f64>)> {
        if !self.options.atm_enabled {
            return Ok((
                0.0,
                vec![Vec3::zero(); system.atoms.len()],
                [[0.0; 3]; 3],
                vec![0.0; system.atoms.len()],
            ));
        }
        let s9 = params.required_global("s9")?;
        if s9.abs() <= 1.0e-16 {
            return Ok((
                0.0,
                vec![Vec3::zero(); system.atoms.len()],
                [[0.0; 3]; 3],
                vec![0.0; system.atoms.len()],
            ));
        }
        let nat = system.atoms.len();
        let cutoff = self.options.atm_cutoff;
        let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
        if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
            return Err(Gfn2Error::InvalidInput(
                "D4 ATM cutoff must be positive and finite for periodic systems".to_string(),
            ));
        }
        let a1 = params.required_global("a1")?;
        let a2 = params.required_global("a2")?;
        let alp3 = self.options.atm_damping_exponent / 3.0;

        let mut c6 = vec![0.0_f64; nat * nat];
        let mut dc_first_cn = vec![0.0_f64; nat * nat];
        let mut dc_second_cn = vec![0.0_f64; nat * nat];
        for i in 0..nat {
            for j in 0..=i {
                let (cij, _dqi, _dqj, dcni, dcnj) = reference_c6_with_all_derivatives(
                    params,
                    system.atoms[i].z,
                    system.atoms[j].z,
                    charges[i],
                    charges[j],
                    cn[i],
                    cn[j],
                )?;
                let ij = i * nat + j;
                let ji = j * nat + i;
                c6[ij] = cij;
                c6[ji] = cij;
                dc_first_cn[ij] = dcni;
                dc_second_cn[ij] = dcnj;
                dc_first_cn[ji] = dcnj;
                dc_second_cn[ji] = dcni;
            }
        }
        let unordered_center_weight = 1.0 / 3.0;
        // Stream the three-body triples directly into force/virial/CN-derivative
        // accumulators instead of materialising a `Vec<D4AtmTriple>`. For a small
        // unit cell with a large ATM cutoff the triple count is O(10^8), so the
        // materialised list (~176 B/triple) reaches tens of GiB and OOMs, while
        // the energy path has always streamed. This keeps memory at O(nat * Nimage).
        let accum = streaming_d4_atm_forces(
            system,
            cutoff,
            self.options.atm_smoothing,
            no_cutoff_molecule,
            a1,
            a2,
            nat,
            s9,
            alp3,
            unordered_center_weight,
            &c6,
            &dc_first_cn,
            &dc_second_cn,
            self.options.atm_workers,
            compute_stress,
        )?;
        Ok((accum.energy, accum.forces, accum.virial, accum.denergy_dcn))
    }
}

/// Process a slice of outer work units `(center i, neighbor index a_idx)`, looping
/// the inner neighbor `b_idx > a_idx` and accumulating the three-body force, virial
/// and CN-derivative contributions on the fly. This is the force-side analogue of
/// the streaming energy build: no per-triple storage, so memory stays at
/// `O(nat * Nimage)` regardless of the (potentially O(10^8)) triple count.
#[allow(clippy::too_many_arguments)]
fn d4_atm_force_stream_chunk(
    work: &[(usize, usize)],
    filtered: &[Vec<(CenterNeighbor, (f64, f64))>],
    r0_pair: &[f64],
    cutoff2: f64,
    sw: Option<SmoothCutoff>,
    nat: usize,
    s9: f64,
    alp3: f64,
    unordered_center_weight: f64,
    c6: &[f64],
    dc_first_cn: &[f64],
    dc_second_cn: &[f64],
    compute_stress: bool,
) -> D4AtmForceAccum {
    let mut energy = 0.0;
    let mut forces = vec![Vec3::zero(); nat];
    let mut virial = [[0.0_f64; 3]; 3];
    let mut denergy_dcn = vec![0.0_f64; nat];
    for &(i, a_idx) in work {
        let neigh_i = &filtered[i];
        let (n_j, swij) = neigh_i[a_idx];
        for b_idx in (a_idx + 1)..neigh_i.len() {
            let (n_k, swik) = neigh_i[b_idx];
            if n_j.atom == n_k.atom && n_j.offset == n_k.offset {
                continue;
            }
            let vjk = n_k.dr - n_j.dr;
            let r2jk = vjk.norm2();
            if r2jk > cutoff2 || r2jk <= DIST_EPS * DIST_EPS {
                continue;
            }
            let rjk = r2jk.sqrt();
            let swjk = sw.map(|s| s.value_derivative(rjk)).unwrap_or((1.0, 0.0));
            if swjk.0 <= 0.0 {
                continue;
            }
            let r1 = n_j.r * n_k.r * rjk;
            let smooth = swij.0 * swik.0 * swjk.0;
            if r1 <= DIST_EPS || smooth <= 0.0 {
                continue;
            }
            let j = n_j.atom;
            let k = n_k.atom;
            let r0 = r0_pair[i * nat + j] * r0_pair[i * nat + k] * r0_pair[j * nat + k];
            let ij = i * nat + j;
            let ik = i * nat + k;
            let jk = j * nat + k;
            let c6ij = c6[ij];
            let c6ik = c6[ik];
            let c6jk = c6[jk];
            let root = (c6ij * c6ik * c6jk).abs().sqrt();
            if root <= 1.0e-30 {
                continue;
            }
            let c9 = -s9 * root;
            let (e, de_drij, de_drik, de_drjk) = atm_energy_distance_derivatives(
                n_j.r,
                n_k.r,
                rjk,
                c9,
                r0,
                alp3,
                unordered_center_weight,
                swij,
                swik,
                swjk,
            );
            energy += e;
            let uij = n_j.dr / n_j.r;
            let uik = n_k.dr / n_k.r;
            let ujk = vjk / rjk;
            let fi = uij * de_drij + uik * de_drik;
            let fj = uij * (-de_drij) + ujk * de_drjk;
            let fk = uik * (-de_drik) + ujk * (-de_drjk);
            forces[i] += fi;
            forces[j] += fj;
            forces[k] += fk;
            if compute_stress {
                add_virial(&mut virial, n_j.dr, fj);
                add_virial(&mut virial, n_k.dr, fk);
            }
            let dcij = if c6ij.abs() > 1.0e-30 {
                0.5 * e / c6ij
            } else {
                0.0
            };
            let dcik = if c6ik.abs() > 1.0e-30 {
                0.5 * e / c6ik
            } else {
                0.0
            };
            let dcjk = if c6jk.abs() > 1.0e-30 {
                0.5 * e / c6jk
            } else {
                0.0
            };
            denergy_dcn[i] += dcij * dc_first_cn[ij] + dcik * dc_first_cn[ik];
            denergy_dcn[j] += dcij * dc_second_cn[ij] + dcjk * dc_first_cn[jk];
            denergy_dcn[k] += dcik * dc_second_cn[ik] + dcjk * dc_second_cn[jk];
        }
    }
    D4AtmForceAccum {
        energy,
        forces,
        virial,
        denergy_dcn,
    }
}

/// Memory-light replacement for `cached_d4_atm_geometry` + `evaluate_d4_atm_force_parallel`.
/// Builds the per-center neighbour lists once (O(nat * Nimage)), then streams the
/// three-body triples through `d4_atm_force_stream_chunk`. Parallelism is over the
/// flattened `(center, neighbor)` outer-loop units, so it scales even for a tiny cell
/// (few atoms, many images) where atom-level parallelism would leave cores idle.
#[allow(clippy::too_many_arguments)]
fn streaming_d4_atm_forces(
    system: &PeriodicSystem,
    cutoff: f64,
    smoothing: f64,
    no_cutoff_molecule: bool,
    a1: f64,
    a2: f64,
    nat: usize,
    s9: f64,
    alp3: f64,
    unordered_center_weight: f64,
    c6: &[f64],
    dc_first_cn: &[f64],
    dc_second_cn: &[f64],
    atm_workers: usize,
    compute_stress: bool,
) -> Result<D4AtmForceAccum> {
    let sw = if no_cutoff_molecule {
        None
    } else {
        Some(SmoothCutoff::new(cutoff, smoothing)?)
    };
    let cutoff2 = if no_cutoff_molecule {
        f64::INFINITY
    } else {
        cutoff * cutoff
    };
    let all_neigh = all_center_neighbors(system, cutoff)?;
    let mut atom_r4r2 = Vec::with_capacity(nat);
    for atom in &system.atoms {
        atom_r4r2.push(reference_r4r2_atom(atom.z)?);
    }
    let mut r0_pair = vec![0.0_f64; nat * nat];
    for i in 0..nat {
        for j in 0..nat {
            r0_pair[i * nat + j] = a1 * (3.0 * atom_r4r2[i] * atom_r4r2[j]).sqrt() + a2;
        }
    }
    // Apply the outer radial switch once so the hot triple loop is branch-light.
    let filtered: Vec<Vec<(CenterNeighbor, (f64, f64))>> = (0..nat)
        .map(|i| {
            let mut v = Vec::new();
            for n in &all_neigh[i] {
                if n.r2 > cutoff2 || n.r2 <= DIST_EPS * DIST_EPS {
                    continue;
                }
                let switch = sw.map(|s| s.value_derivative(n.r)).unwrap_or((1.0, 0.0));
                if switch.0 <= 0.0 {
                    continue;
                }
                v.push((*n, switch));
            }
            v
        })
        .collect();
    let mut work: Vec<(usize, usize)> = Vec::new();
    for (i, neigh) in filtered.iter().enumerate() {
        for a_idx in 0..neigh.len() {
            work.push((i, a_idx));
        }
    }
    let est_triples: usize = filtered
        .iter()
        .map(|v| {
            let l = v.len();
            l.saturating_mul(l.saturating_sub(1)) / 2
        })
        .sum();
    let workers = d4_atm_worker_count(atm_workers, est_triples);
    if workers <= 1 {
        return Ok(d4_atm_force_stream_chunk(
            &work,
            &filtered,
            &r0_pair,
            cutoff2,
            sw,
            nat,
            s9,
            alp3,
            unordered_center_weight,
            c6,
            dc_first_cn,
            dc_second_cn,
            compute_stress,
        ));
    }
    let chunk = (work.len() + workers - 1) / workers;
    let mut partials = Vec::new();
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for part in work.chunks(chunk) {
            let filtered_ref = &filtered;
            let r0_ref = &r0_pair;
            handles.push(scope.spawn(move || {
                d4_atm_force_stream_chunk(
                    part,
                    filtered_ref,
                    r0_ref,
                    cutoff2,
                    sw,
                    nat,
                    s9,
                    alp3,
                    unordered_center_weight,
                    c6,
                    dc_first_cn,
                    dc_second_cn,
                    compute_stress,
                )
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(value) => partials.push(value),
                Err(_) => panic!("D4 ATM streaming worker thread panicked"),
            }
        }
    });
    let mut out = D4AtmForceAccum {
        energy: 0.0,
        forces: vec![Vec3::zero(); nat],
        virial: [[0.0; 3]; 3],
        denergy_dcn: vec![0.0; nat],
    };
    for part in partials {
        out.energy += part.energy;
        for i in 0..nat {
            out.forces[i] += part.forces[i];
            out.denergy_dcn[i] += part.denergy_dcn[i];
        }
        if compute_stress {
            add_virial_matrix(&mut out.virial, &part.virial);
        }
    }
    Ok(out)
}

fn evaluate_d4_atm_energy_potential_chunk(
    groups: &[D4AtmEnergyGroup],
    nat: usize,
    s9: f64,
    unordered_center_weight: f64,
    c6: &[f64],
    dc_first: &[f64],
    dc_second: &[f64],
) -> D4AtmEnergyPotentialAccum {
    let mut energy = 0.0;
    let mut potential = vec![0.0_f64; nat];
    for group in groups {
        let i = group.i;
        let j = group.j;
        let k = group.k;
        let ij = i * nat + j;
        let ik = i * nat + k;
        let jk = j * nat + k;
        let c6ij = c6[ij];
        let c6ik = c6[ik];
        let c6jk = c6[jk];
        let root = (c6ij * c6ik * c6jk).abs().sqrt();
        if root <= 1.0e-30 {
            continue;
        }
        let c9 = -s9 * root;
        let contrib = group.weight * c9 * unordered_center_weight;
        energy += contrib;
        let dcij = if c6ij.abs() > 1.0e-30 {
            0.5 * contrib / c6ij
        } else {
            0.0
        };
        let dcik = if c6ik.abs() > 1.0e-30 {
            0.5 * contrib / c6ik
        } else {
            0.0
        };
        let dcjk = if c6jk.abs() > 1.0e-30 {
            0.5 * contrib / c6jk
        } else {
            0.0
        };
        potential[i] += dcij * dc_first[ij] + dcik * dc_first[ik];
        potential[j] += dcij * dc_second[ij] + dcjk * dc_first[jk];
        potential[k] += dcik * dc_second[ik] + dcjk * dc_second[jk];
    }
    D4AtmEnergyPotentialAccum { energy, potential }
}

fn evaluate_d4_atm_energy_potential_parallel(
    groups: &[D4AtmEnergyGroup],
    nat: usize,
    workers: usize,
    s9: f64,
    unordered_center_weight: f64,
    c6: &[f64],
    dc_first: &[f64],
    dc_second: &[f64],
) -> D4AtmEnergyPotentialAccum {
    if workers <= 1 || groups.len() < D4_ATM_PARALLEL_MIN_TRIPLES {
        return evaluate_d4_atm_energy_potential_chunk(
            groups,
            nat,
            s9,
            unordered_center_weight,
            c6,
            dc_first,
            dc_second,
        );
    }
    let chunk = (groups.len() + workers - 1) / workers;
    let mut partials = Vec::new();
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for part in groups.chunks(chunk) {
            handles.push(scope.spawn(move || {
                evaluate_d4_atm_energy_potential_chunk(
                    part,
                    nat,
                    s9,
                    unordered_center_weight,
                    c6,
                    dc_first,
                    dc_second,
                )
            }));
        }
        for handle in handles {
            match handle.join() {
                Ok(value) => partials.push(value),
                Err(_) => panic!("D4 ATM worker thread panicked"),
            }
        }
    });
    let mut out = D4AtmEnergyPotentialAccum {
        energy: 0.0,
        potential: vec![0.0; nat],
    };
    for part in partials {
        out.energy += part.energy;
        for i in 0..nat {
            out.potential[i] += part.potential[i];
        }
    }
    out
}

fn apply_coordination_response_forces(
    pairs: &[crate::coordination::CoordinationPairDerivative],
    denergy_dcn: &[f64],
    forces: &mut [Vec3],
    virial: &mut [[f64; 3]; 3],
    compute_stress: bool,
) {
    for pair in pairs {
        if pair.i >= denergy_dcn.len() || pair.j >= denergy_dcn.len() {
            continue;
        }
        let r = pair.r_ij.norm();
        if r <= DIST_EPS {
            continue;
        }
        if pair.i == pair.j {
            if !compute_stress {
                continue;
            }
            // Periodic self-image CN terms have no Cartesian force on the home
            // atom because the atom and its images translate together.  They do
            // have a strain derivative through the image vector, so keep only
            // the virial-style contribution here.  The derivative stored by
            // coordination_with_derivatives is already the doubled +/-T CN
            // contribution, so do not add dE/dCN twice.
            let de_dr = denergy_dcn[pair.i] * pair.dcn_dr;
            let f = pair.r_ij * (de_dr / r);
            add_virial(virial, pair.r_ij, f);
        } else {
            let de_dr = (denergy_dcn[pair.i] + denergy_dcn[pair.j]) * pair.dcn_dr;
            let f_i = pair.r_ij * (de_dr / r);
            forces[pair.i] += f_i;
            forces[pair.j] -= f_i;
            if compute_stress {
                add_virial(virial, pair.r_ij, f_i);
            }
        }
    }
}

fn add_virial_matrix(dst: &mut [[f64; 3]; 3], src: &[[f64; 3]; 3]) {
    for a in 0..3 {
        for b in 0..3 {
            dst[a][b] += src[a][b];
        }
    }
}

fn atm_energy_distance_derivatives(
    rij: f64,
    rik: f64,
    rjk: f64,
    c9: f64,
    r0: f64,
    alp3: f64,
    weight: f64,
    swij: (f64, f64),
    swik: (f64, f64),
    swjk: (f64, f64),
) -> (f64, f64, f64, f64) {
    let x = rij * rij;
    let y = rik * rik;
    let z = rjk * rjk;
    let a = x + z - y;
    let b = x - z + y;
    let c = -x + z + y;
    let p = a * b * c;
    let dp_dx = b * c + a * c - a * b;
    let dp_dy = -b * c + a * c + a * b;
    let dp_dz = b * c - a * c + a * b;
    let dp_drij = 2.0 * rij * dp_dx;
    let dp_drik = 2.0 * rik * dp_dy;
    let dp_drjk = 2.0 * rjk * dp_dz;

    let r1 = rij * rik * rjk;
    let inv_r1 = 1.0 / r1;
    let inv_r3 = inv_r1 * inv_r1 * inv_r1;
    let inv_r5 = inv_r3 * inv_r1 * inv_r1;
    let angular = 0.375 * p * inv_r5 + inv_r3;
    let dangular =
        |dp_dr: f64, r: f64| 0.375 * (dp_dr * inv_r5 - 5.0 * p * inv_r5 / r) - 3.0 * inv_r3 / r;

    let damp_pow = (r0 * inv_r1).powf(alp3);
    let fdmp = 1.0 / (1.0 + 6.0 * damp_pow);
    let fdmp2 = fdmp * fdmp;
    let dfdmp = |r: f64| 6.0 * alp3 * damp_pow * fdmp2 / r;

    let smooth = swij.0 * swik.0 * swjk.0;
    let dsmooth_drij = swij.1 * swik.0 * swjk.0;
    let dsmooth_drik = swij.0 * swik.1 * swjk.0;
    let dsmooth_drjk = swij.0 * swik.0 * swjk.1;
    let pref = -c9 * weight;
    let energy = pref * angular * fdmp * smooth;
    let deriv = |da: f64, df: f64, ds: f64| {
        pref * (da * fdmp * smooth + angular * df * smooth + angular * fdmp * ds)
    };
    (
        energy,
        deriv(dangular(dp_drij, rij), dfdmp(rij), dsmooth_drij),
        deriv(dangular(dp_drik, rik), dfdmp(rik), dsmooth_drik),
        deriv(dangular(dp_drjk, rjk), dfdmp(rjk), dsmooth_drjk),
    )
}

fn reference_c6_with_all_derivatives(
    _params: &Gfn2Parameters,
    zi: u8,
    zj: u8,
    qi: f64,
    qj: f64,
    cni: f64,
    cnj: f64,
) -> Result<(f64, f64, f64, f64, f64)> {
    reference_c6_by_element_with_all_derivatives(zi, zj, qi, qj, cni, cnj)
}

fn reference_c6_by_element_with_all_derivatives(
    zi: u8,
    zj: u8,
    qi: f64,
    qj: f64,
    cni: f64,
    cnj: f64,
) -> Result<(f64, f64, f64, f64, f64)> {
    // GFN2-D4 C6 interpolation with reference states, GFN2 reference charges,
    // Gaussian CN weights, charge-scaling zeta, and Casimir--Polder
    // trapezoidal integration. Values are not taken from
    // param_gfn2-xtb.txt because that file contains only damping parameters.
    // See src/d4_reference.rs for the translated DFT-D4 reference-state tables.
    d4_reference::d4_c6_with_derivatives(zi, zj, qi, qj, cni, cnj)
}

fn reference_r4r2_atom(z: u8) -> Result<f64> {
    d4_reference::d4_r4r2_atom(z)
}

fn reference_r2r4_pair(zi: u8, zj: u8) -> Result<f64> {
    let ri = reference_r4r2_atom(zi)?;
    let rj = reference_r4r2_atom(zj)?;
    Ok((ri * rj).sqrt().max(0.5))
}

fn add_virial(virial: &mut [[f64; 3]; 3], dr: Vec3, force: Vec3) {
    let r = dr.to_array();
    let f = force.to_array();
    for a in 0..3 {
        for b in 0..3 {
            virial[a][b] += r[a] * f[b];
        }
    }
}

fn virial_to_stress(system: &PeriodicSystem, virial: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let volume = system
        .lattice
        .as_ref()
        .map(|l| l.volume())
        .unwrap_or(1.0)
        .max(1.0e-30);
    let mut stress = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            stress[a][b] = virial[a][b] / volume;
        }
    }
    stress
}

pub fn default_d4_options_from_system(system: &PeriodicSystem) -> D4Options {
    let periodic = system
        .lattice
        .as_ref()
        .map(|l| l.is_fully_periodic())
        .unwrap_or(false);
    D4Options {
        cutoff: if periodic { 80.0 } else { 60.0 },
        // Three-body (ATM, ~1/r^9) decays fast; 40 bohr is the dftd4 default and
        // matches the molecular path. The previous periodic value of 60 bohr made
        // the triple count (~cutoff^6) ~9x larger for little accuracy gain (the
        // d4_atm energy shifts only ~2e-5 Eh, far below the SCF tolerance).
        atm_cutoff: 40.0,
        cn_cutoff: 30.0,
        ..D4Options::default()
    }
}
