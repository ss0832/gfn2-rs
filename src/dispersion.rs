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
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::thread;

const DIST_EPS: f64 = 1.0e-12;

const D4_ATM_GEOMETRY_CACHE_LIMIT: usize = 8;
const D4_ATM_PARALLEL_MIN_TRIPLES: usize = 4096;
const D4_PAIR_PARALLEL_MIN_PAIRS: usize = 4096;
/// Largest number of distinct three-body groups that will be cached as a
/// geometry table. Caching pays for itself when many image-resolved triples
/// collapse onto few `(i, j, k)` groups - a small periodic cell with a large ATM
/// cutoff - and there the group count is bounded by `nat^3` with a tiny `nat`.
/// A dense molecular cluster instead has one group per triple, so the count
/// grows as `nat^3 / 2` and the table would dwarf the rest of the calculation;
/// past this cap the energy path streams the triples instead (see
/// [`streaming_d4_atm_energy_potential`]). Up to [`D4_ATM_GEOMETRY_CACHE_LIMIT`]
/// tables are held at once, so the cap also bounds the cache as a whole.
/// Override with `GFN2_D4_ATM_MAX_GROUPS`.
const D4_ATM_MAX_CACHED_GROUPS: usize = 2_000_000;
/// Below this atom count the (nat x nat) charge-dependent C6 table is built serially.
/// Above it, rows are filled across rayon's persistent pool (one dispatch per call,
/// so no per-call OS-thread spawn - the cost that sank the thread::scope attempts).
const D4_ATOM_PAIR_PARALLEL_MIN_ATOMS: usize = 64;

/// Per-element-pair C6 reference tables prefetched once per structure.
/// Building this takes the global pair-table cache lock once per distinct
/// element pair; every later lookup is lock-free. Independent of geometry and
/// charges, so it can be hoisted out of the SCC loop entirely.
struct D4C6Prefetch {
    elem_idx: Box<[usize; 128]>,
    ne: usize,
    tables: Vec<d4_reference::D4C6PairTable>,
}

impl D4C6Prefetch {
    fn new(z: &[u8]) -> Self {
        let mut elem_idx = Box::new([usize::MAX; 128]);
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
        Self {
            elem_idx,
            ne,
            tables,
        }
    }

    #[inline]
    fn table(&self, zi: u8, zj: u8) -> &d4_reference::D4C6PairTable {
        &self.tables[self.elem_idx[zi as usize] * self.ne + self.elem_idx[zj as usize]]
    }
}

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

/// One distinct three-body group and its purely geometric weight. The atom
/// indices are `u32` because the group list is the dominant allocation of the
/// cached ATM geometry (one entry per retained triple for a molecule), and no
/// system this crate can diagonalise comes close to `u32::MAX` atoms.
#[derive(Clone, Copy, Debug)]
struct D4AtmEnergyGroup {
    i: u32,
    j: u32,
    k: u32,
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

// The two D4 geometry memos below are PER THREAD, not process-global.
//
// They are consulted on every D4 evaluation, i.e. once per SCC iteration, and
// a process-global `Mutex<HashMap>` made that a serialization point every
// rayon worker had to pass through - the dominant cost when many small
// structures are evaluated concurrently (the NN trainer), where it also
// destroyed the hit rate: each worker holds a DIFFERENT structure, so with a
// shared `D4_ATM_GEOMETRY_CACHE_LIMIT` of 8 the workers evicted each other's
// entries and then paid the lock to rebuild them.
//
// Thread-local is observationally identical - the memo is a pure function of
// the key - and strictly better placed: rayon runs one structure per worker
// at a time, so a worker's own SCC iterations hit its own cache every time.
thread_local! {
    /// `None` records a geometry whose group count exceeds
    /// [`D4_ATM_MAX_CACHED_GROUPS`]: the verdict is cached so every later SCC
    /// iteration goes straight to the streaming evaluator instead of
    /// rebuilding the neighbour lists only to rediscover it is too large.
    static D4_ATM_ENERGY_GEOMETRY_CACHE:
        RefCell<HashMap<D4AtmGeometryKey, Option<Arc<D4AtmEnergyGeometry>>>> =
        RefCell::new(HashMap::new());
    static D4_PAIR_GEOMETRY_CACHE:
        RefCell<HashMap<D4AtmGeometryKey, Arc<D4PairGeometry>>> =
        RefCell::new(HashMap::new());
}

/// Geometry-only D4 state hoisted out of an SCC loop; built once per structure
/// by [`D4SelfConsistent::scf_context`] and consumed per iteration by
/// [`D4SelfConsistent::energy_potential_parts_with_context`]. Opaque to callers.
pub struct D4ScfContext {
    enabled: bool,
    covcn: Vec<f64>,
    z: Vec<u8>,
    r4r2: Vec<f64>,
    constants: D4PairConstants,
    prefetch: D4C6Prefetch,
    pair_geometry: Option<Arc<D4PairGeometry>>,
    atm: Option<D4AtmScfContext>,
}

/// ATM channel of a [`D4ScfContext`]. `geometry == None` means the triple
/// group table exceeded the cache cap and each iteration streams the triples.
struct D4AtmScfContext {
    s9: f64,
    a1: f64,
    a2: f64,
    alp3: f64,
    cutoff: f64,
    no_cutoff_molecule: bool,
    geometry: Option<Arc<D4AtmEnergyGeometry>>,
}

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
    if let Some(found) =
        D4_PAIR_GEOMETRY_CACHE.with(|c| c.borrow().get(&key).cloned())
    {
        return Ok(found);
    }
    // Built OUTSIDE the borrow: the builder must not re-enter the cache.
    let geometry = Arc::new(build_d4_pair_geometry(
        system,
        cutoff,
        smoothing,
        no_cutoff_molecule,
    )?);
    D4_PAIR_GEOMETRY_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() >= D4_ATM_GEOMETRY_CACHE_LIMIT {
            map.clear();
        }
        map.insert(key, geometry.clone());
    });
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
) -> Result<Option<Arc<D4AtmEnergyGeometry>>> {
    let mut key = d4_atm_geometry_key(system, cutoff, smoothing, no_cutoff_molecule);
    key.bits.push(a1.to_bits());
    key.bits.push(a2.to_bits());
    key.bits.push(alp3.to_bits());
    if let Some(found) =
        D4_ATM_ENERGY_GEOMETRY_CACHE.with(|c| c.borrow().get(&key).cloned())
    {
        return Ok(found);
    }
    // Built OUTSIDE the borrow: the builder must not re-enter the cache.
    let geometry = build_d4_atm_energy_geometry(
        system,
        cutoff,
        smoothing,
        no_cutoff_molecule,
        a1,
        a2,
        alp3,
    )?
    .map(Arc::new);
    D4_ATM_ENERGY_GEOMETRY_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() >= D4_ATM_GEOMETRY_CACHE_LIMIT {
            map.clear();
        }
        map.insert(key, geometry.clone());
    });
    Ok(geometry)
}

fn d4_atm_max_cached_groups() -> usize {
    crate::defaults::cached_env("GFN2_D4_ATM_MAX_GROUPS", |v| {
        v.and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(D4_ATM_MAX_CACHED_GROUPS)
    })
}

/// Upper bound on the number of distinct `(i, j, k)` groups a cached table would
/// hold, computed from the filtered neighbour lists alone - i.e. without walking
/// the (potentially `O(10^8)`) triples.
///
/// Per center the count is bounded both by the raw triple count and by the
/// square of the neighbour count, because every group is one ordered pair of
/// distinct neighbour *atoms* however many periodic images produced it. The
/// second bound is what separates the two regimes: a small cell with many images
/// stays tiny, a dense molecular cluster does not.
fn d4_atm_group_count_bound(filtered: &[Vec<(CenterNeighbor, (f64, f64))>], nat: usize) -> usize {
    filtered.iter().fold(0_usize, |acc, neigh| {
        let len = neigh.len();
        let triples = len.saturating_mul(len.saturating_sub(1)) / 2;
        let distinct = len.min(nat);
        acc.saturating_add(triples.min(distinct.saturating_mul(distinct)))
    })
}

/// Per-center accumulator that collapses image-resolved triples onto distinct
/// `(j, k)` atom pairs.
///
/// `slot_of_atom` maps a global atom index to a dense slot, so the plane is
/// `m^2` in the number of *distinct* neighbour atoms of the current center. That
/// is at most twice the center's own triple count, which is what lets the whole
/// build track the retained triples instead of the `nat^3` cube it replaces (at
/// 768 atoms that cube alone asked for 3.6 GB, per worker thread).
struct D4AtmCenterAccumulator {
    slot_of_atom: Vec<u32>,
    atoms: Vec<u32>,
    plane: Vec<f64>,
}

impl D4AtmCenterAccumulator {
    const UNASSIGNED: u32 = u32::MAX;

    fn new(nat: usize) -> Self {
        Self {
            slot_of_atom: vec![Self::UNASSIGNED; nat],
            atoms: Vec::new(),
            plane: Vec::new(),
        }
    }

    /// Assign a dense slot to every distinct neighbour atom of the next center
    /// and clear the accumulator plane.
    fn begin(&mut self, neigh: &[(CenterNeighbor, (f64, f64))]) {
        for &atom in &self.atoms {
            self.slot_of_atom[atom as usize] = Self::UNASSIGNED;
        }
        self.atoms.clear();
        for (n, _) in neigh {
            if self.slot_of_atom[n.atom] == Self::UNASSIGNED {
                self.slot_of_atom[n.atom] = self.atoms.len() as u32;
                self.atoms.push(n.atom as u32);
            }
        }
        let m = self.atoms.len();
        self.plane.clear();
        self.plane.resize(m * m, 0.0);
    }

    #[inline]
    fn add(&mut self, j: usize, k: usize, weight: f64) {
        let m = self.atoms.len();
        let cell = self.slot_of_atom[j] as usize * m + self.slot_of_atom[k] as usize;
        self.plane[cell] += weight;
    }

    /// Emit the distinct groups accumulated for `center`. The plane is left
    /// dirty; [`Self::begin`] clears it before the next center.
    fn flush(&self, center: usize, groups: &mut Vec<D4AtmEnergyGroup>) {
        let m = self.atoms.len();
        for (j_slot, &j) in self.atoms.iter().enumerate() {
            for (k_slot, &weight) in self.plane[j_slot * m..(j_slot + 1) * m].iter().enumerate() {
                if weight != 0.0 {
                    groups.push(D4AtmEnergyGroup {
                        i: center as u32,
                        j,
                        k: self.atoms[k_slot],
                        weight,
                    });
                }
            }
        }
    }
}

/// Purely geometric three-body weight of the triple `(i, j, k)` - everything in
/// the ATM term that survives when the charge/CN-dependent `C9` prefactor is
/// factored out. `None` means the triple is screened away by the `jk` cutoff,
/// the radial switch, or a degenerate separation.
///
/// `r0_pair` carries the BJ damping radii with `a1`/`a2` already folded in. This
/// is the single source of truth for the ATM geometry shared by the cached
/// group build and the streaming evaluator, so the two can never drift apart.
#[allow(clippy::too_many_arguments)]
#[inline]
fn d4_atm_triple_weight(
    i: usize,
    nat: usize,
    n_j: &CenterNeighbor,
    n_k: &CenterNeighbor,
    swij: (f64, f64),
    swik: (f64, f64),
    cutoff2: f64,
    sw: Option<SmoothCutoff>,
    r0_pair: &[f64],
    alp3: f64,
) -> Option<f64> {
    if n_j.atom == n_k.atom && n_j.offset == n_k.offset {
        return None;
    }
    let vjk = n_k.dr - n_j.dr;
    let r2jk = vjk.norm2();
    if r2jk > cutoff2 || r2jk <= DIST_EPS * DIST_EPS {
        return None;
    }
    let rjk = r2jk.sqrt();
    let swjk = sw.map(|s| s.value_derivative(rjk)).unwrap_or((1.0, 0.0));
    if swjk.0 <= 0.0 {
        return None;
    }
    let r1 = n_j.r * n_k.r * rjk;
    let r2prod = n_j.r2 * n_k.r2 * r2jk;
    let r3 = r2prod * r1;
    let r5 = r3 * r2prod;
    if r1 <= DIST_EPS || r3 <= DIST_EPS || r5 <= DIST_EPS {
        return None;
    }
    let angular = 0.375
        * (n_j.r2 + r2jk - n_k.r2)
        * (n_j.r2 - r2jk + n_k.r2)
        * (-n_j.r2 + r2jk + n_k.r2)
        / r5
        + 1.0 / r3;
    let smooth = swij.0 * swik.0 * swjk.0;
    if smooth <= 0.0 {
        return None;
    }
    let r0 = r0_pair[i * nat + n_j.atom] * r0_pair[i * nat + n_k.atom]
        * r0_pair[n_j.atom * nat + n_k.atom];
    let fdmp = 1.0 / (1.0 + 6.0 * (r0 / r1).powf(alp3));
    Some(-angular * fdmp * smooth)
}

/// Per-center BJ damping radii with the two BJ constants folded in, shared by
/// every ATM walk so the damping product is built identically everywhere.
fn d4_atm_r0_pair_table(system: &PeriodicSystem, nat: usize, a1: f64, a2: f64) -> Result<Vec<f64>> {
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
    Ok(r0_pair)
}

/// Per-center neighbour lists with the outer radial switch already applied, so
/// the hot triple loops stay branch-light. Shared by every ATM walk.
fn d4_atm_filtered_neighbors(
    system: &PeriodicSystem,
    cutoff: f64,
    cutoff2: f64,
    sw: Option<SmoothCutoff>,
    nat: usize,
) -> Result<Vec<Vec<(CenterNeighbor, (f64, f64))>>> {
    let all_neigh = all_center_neighbors(system, cutoff)?;
    Ok((0..nat)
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
        .collect())
}

/// Flattened `(center, neighbor)` outer-loop units and the estimated triple
/// count used to size the thread pool. Parallelising over these rather than over
/// centers keeps every core busy for a tiny cell with many periodic images,
/// where there are only a handful of centers to go around.
fn d4_atm_outer_work_units(
    filtered: &[Vec<(CenterNeighbor, (f64, f64))>],
) -> (Vec<(usize, usize)>, usize) {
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
    (work, est_triples)
}

fn build_d4_atm_energy_geometry(
    system: &PeriodicSystem,
    cutoff: f64,
    smoothing: f64,
    no_cutoff_molecule: bool,
    a1: f64,
    a2: f64,
    alp3: f64,
) -> Result<Option<D4AtmEnergyGeometry>> {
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
    let nat = system.atoms.len();
    let r0_pair = d4_atm_r0_pair_table(system, nat, a1, a2)?;
    // Pre-filter neighbours (outer switch) once, then stream triples in parallel
    // over the flattened (center, neighbor) units, collapsing them onto distinct
    // `(i, j, k)` groups as they are produced. This keeps the (previously serial)
    // periodic three-body geometry build from dominating the single-point energy
    // time.
    let filtered = d4_atm_filtered_neighbors(system, cutoff, cutoff2, sw, nat)?;
    let (work, est_triples) = d4_atm_outer_work_units(&filtered);
    // A dense cluster has one group per triple, so the table would grow as
    // `nat^3 / 2` and swamp the machine long before the SCC does. Decline to
    // build it and let the caller stream instead; the decision is made from the
    // neighbour list lengths alone, without walking a single triple.
    if d4_atm_group_count_bound(&filtered, nat) > d4_atm_max_cached_groups() {
        return Ok(None);
    }
    let workers = d4_atm_worker_count(0, est_triples);
    let (energy_groups, raw_triple_count) = if workers <= 1 {
        d4_atm_energy_group_chunk(&work, &filtered, &r0_pair, cutoff2, sw, nat, alp3)
    } else {
        let chunk = (work.len() + workers - 1) / workers;
        // rayon's persistent pool (see `defaults::map_chunks`).
        let filtered_ref = &filtered;
        let r0_ref = &r0_pair;
        let partials = crate::defaults::map_chunks(&work, chunk, |part| {
            d4_atm_energy_group_chunk(part, filtered_ref, r0_ref, cutoff2, sw, nat, alp3)
        });
        // Chunk boundaries can split a center across workers, and every worker
        // that touched it emits its own partial groups for the same `(i, j, k)`
        // keys. In a small cell with many images a center spans MANY chunks, so
        // the duplication scales with the worker count and would break the
        // `<= nat^3` distinct-group bound that `d4_atm_group_count_bound`
        // promised the cache gate. Merge by key instead of concatenating: a
        // linear hash merge over the already-collapsed partial lists, not a
        // walk over raw triples.
        let mut count = 0usize;
        let mut groups: Vec<D4AtmEnergyGroup> = Vec::new();
        let mut index: HashMap<(u32, u32, u32), usize> = HashMap::new();
        for (part_groups, part_count) in partials {
            count += part_count;
            for group in part_groups {
                match index.entry((group.i, group.j, group.k)) {
                    std::collections::hash_map::Entry::Occupied(entry) => {
                        groups[*entry.get()].weight += group.weight;
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(groups.len());
                        groups.push(group);
                    }
                }
            }
        }
        (groups, count)
    };
    Ok(Some(D4AtmEnergyGeometry {
        raw_triple_count,
        energy_groups,
    }))
}

/// Collapse a slice of outer `(center, neighbor)` work units into distinct
/// three-body groups. Returns the partial group list and the raw triple count so
/// callers can sum across threads.
///
/// `work` is ordered by center and each worker gets a contiguous slice of it, so
/// one [`D4AtmCenterAccumulator`] suffices: it is flushed whenever the center
/// advances, which bounds the live scratch by a single center's distinct
/// neighbour atoms.
fn d4_atm_energy_group_chunk(
    work: &[(usize, usize)],
    filtered: &[Vec<(CenterNeighbor, (f64, f64))>],
    r0_pair: &[f64],
    cutoff2: f64,
    sw: Option<SmoothCutoff>,
    nat: usize,
    alp3: f64,
) -> (Vec<D4AtmEnergyGroup>, usize) {
    let mut energy_groups = Vec::new();
    let mut raw_triple_count = 0usize;
    let mut accum = D4AtmCenterAccumulator::new(nat);
    let mut center: Option<usize> = None;
    for &(i, a_idx) in work {
        if center != Some(i) {
            if let Some(previous) = center {
                accum.flush(previous, &mut energy_groups);
            }
            accum.begin(&filtered[i]);
            center = Some(i);
        }
        let neigh_i = &filtered[i];
        let (n_j, swij) = neigh_i[a_idx];
        for b_idx in (a_idx + 1)..neigh_i.len() {
            let (n_k, swik) = neigh_i[b_idx];
            let Some(weight) = d4_atm_triple_weight(
                i, nat, &n_j, &n_k, swij, swik, cutoff2, sw, r0_pair, alp3,
            ) else {
                continue;
            };
            accum.add(n_j.atom, n_k.atom, weight);
            raw_triple_count += 1;
        }
    }
    if let Some(previous) = center {
        accum.flush(previous, &mut energy_groups);
    }
    (energy_groups, raw_triple_count)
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
    // Cached: `available_parallelism` is a syscall, and this sits on the
    // per-D4-evaluation path (so, per SCC iteration) of every worker.
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    })
}

fn d4_pair_worker_count(requested: usize, npairs: usize) -> usize {
    if d4_force_serial()
        || npairs < D4_PAIR_PARALLEL_MIN_PAIRS
        || crate::defaults::run_inner_sections_serially()
    {
        return 1;
    }
    let requested = if requested > 0 {
        requested
    } else {
        crate::defaults::cached_env("GFN2_D4_PAIR_THREADS", |v| {
            v.and_then(|v| v.parse::<usize>().ok()).unwrap_or(0)
        })
    };
    let requested = if requested > 0 {
        requested
    } else {
        default_d4_threads()
    };
    requested.max(1).min(npairs.max(1))
}

fn d4_atm_worker_count(requested: usize, ntriples: usize) -> usize {
    if d4_force_serial()
        || ntriples < D4_ATM_PARALLEL_MIN_TRIPLES
        || crate::defaults::run_inner_sections_serially()
    {
        return 1;
    }
    let requested = if requested > 0 {
        requested
    } else {
        crate::defaults::cached_env("GFN2_D4_ATM_THREADS", |v| {
            v.and_then(|v| v.parse::<usize>().ok()).unwrap_or(0)
        })
    };
    let requested = if requested > 0 {
        requested
    } else {
        default_d4_threads()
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
        cn: &[f64],
    ) -> Result<D4Energy> {
        if charges.len() != system.atoms.len() || cn.len() != system.atoms.len() {
            return Err(Gfn2Error::InvalidInput(
                "D4 charge/CN dimension mismatch".to_string(),
            ));
        }
        if !self.options.enabled {
            // Mirror the historical contract: zero dispersion, real covCN.
            return Ok(D4Energy {
                energy: 0.0,
                pair_energy: 0.0,
                atm_energy: 0.0,
                atomic_potential: vec![0.0; charges.len()],
                coordination_numbers: self.d4_covcn(system)?,
            });
        }
        let ctx = self.scf_context(system, params)?;
        self.energy_and_potential_with_context(system, charges, &ctx)
    }

    /// One-shot form of the hoisted-context evaluation: build a
    /// [`D4ScfContext`] and evaluate it once, so the per-iteration and the
    /// per-call routes share a single assembly. The supplied `cn` is ignored
    /// (D4 always uses its own covCN); it is kept for signature compatibility
    /// and dimension validation.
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
        let ctx = self.scf_context(system, params)?;
        self.energy_potential_parts_with_context(system, charges, &ctx)
    }

    /// Build the geometry-only D4 state for one structure's SCC loop: covCN,
    /// pair/ATM neighbour enumerations, prefetched C6 reference tables, and the
    /// global/damping constants. None of it depends on the SCF charges, so an
    /// SCC driver builds this ONCE before the loop and calls
    /// [`Self::energy_potential_parts_with_context`] per iteration - the old
    /// per-iteration route re-derived the covCN and took the global
    /// geometry-cache mutexes (plus, in the ATM channel, the C6 table mutex
    /// nat(nat+1)/2 times) on every iteration of every concurrently-training
    /// rayon worker.
    pub fn scf_context(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
    ) -> Result<D4ScfContext> {
        if !self.options.enabled {
            return Ok(D4ScfContext {
                enabled: false,
                covcn: Vec::new(),
                z: Vec::new(),
                r4r2: Vec::new(),
                constants: D4PairConstants {
                    a1: 0.0,
                    a2: 0.0,
                    s8: 0.0,
                },
                prefetch: D4C6Prefetch::new(&[]),
                pair_geometry: None,
                atm: None,
            });
        }
        self.ensure_native_reference_allowed()?;
        let covcn = self.d4_covcn(system)?;
        let z = Self::atomic_numbers(system);
        let r4r2 = Self::d4_r4r2_for_system(system)?;
        let constants = Self::d4_pair_constants(params)?;
        let prefetch = D4C6Prefetch::new(&z);
        let cutoff = self.options.cutoff;
        let pair_no_cutoff_molecule =
            system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
        if (cutoff <= 0.0 || !cutoff.is_finite()) && !pair_no_cutoff_molecule {
            return Err(Gfn2Error::InvalidInput("D4 pair cutoff must be positive and finite for periodic systems; use a finite cutoff or a non-periodic molecule with cutoff <= 0 for all-pair D4".to_string()));
        }
        let pair_geometry = cached_d4_pair_geometry(
            system,
            cutoff,
            self.options.cutoff_smoothing,
            pair_no_cutoff_molecule,
        )?;
        crate::profile::event("d4.pair_count", pair_geometry.pairs.len());
        let atm = if self.options.atm_enabled {
            let s9 = params.required_global("s9")?;
            if s9.abs() <= 1.0e-16 {
                None
            } else {
                let atm_cutoff = self.options.atm_cutoff;
                let atm_no_cutoff_molecule =
                    system.lattice.is_none() && (atm_cutoff <= 0.0 || !atm_cutoff.is_finite());
                if (atm_cutoff <= 0.0 || !atm_cutoff.is_finite()) && !atm_no_cutoff_molecule {
                    return Err(Gfn2Error::InvalidInput("D4 ATM cutoff must be positive and finite for periodic systems; use a finite cutoff or a non-periodic molecule with cutoff <= 0 for all-pair ATM".to_string()));
                }
                let a1 = params.required_global("a1")?;
                let a2 = params.required_global("a2")?;
                let alp3 = self.options.atm_damping_exponent / 3.0;
                let geometry = cached_d4_atm_energy_geometry(
                    system,
                    atm_cutoff,
                    self.options.atm_smoothing,
                    atm_no_cutoff_molecule,
                    a1,
                    a2,
                    alp3,
                )?;
                if let Some(geometry) = geometry.as_ref() {
                    crate::profile::event("d4.atm_triple_count", geometry.raw_triple_count);
                    crate::profile::event("d4.atm_group_count", geometry.energy_groups.len());
                }
                Some(D4AtmScfContext {
                    s9,
                    a1,
                    a2,
                    alp3,
                    cutoff: atm_cutoff,
                    no_cutoff_molecule: atm_no_cutoff_molecule,
                    geometry,
                })
            }
        } else {
            None
        };
        Ok(D4ScfContext {
            enabled: true,
            covcn,
            z,
            r4r2,
            constants,
            prefetch,
            pair_geometry: Some(pair_geometry),
            atm,
        })
    }

    /// Per-SCC-iteration D4 energy/potential from a hoisted [`D4ScfContext`].
    /// Only the charge-dependent reference-state weights (and everything
    /// downstream of them) are recomputed; geometry-derived state comes from
    /// the context. One weight build is shared between the pair and ATM
    /// channels (the legacy per-call route computed it twice). Bit-identical
    /// to [`Self::energy_potential_parts_with_cn`].
    pub fn energy_potential_parts_with_context(
        &self,
        system: &PeriodicSystem,
        charges: &[f64],
        ctx: &D4ScfContext,
    ) -> Result<(f64, f64, Vec<f64>)> {
        if !ctx.enabled {
            return Ok((0.0, 0.0, vec![0.0; charges.len()]));
        }
        let nat = system.atoms.len();
        if charges.len() != nat || ctx.covcn.len() != nat || ctx.z.len() != nat {
            return Err(Gfn2Error::InvalidInput(
                "D4 SCF context does not match this structure".to_string(),
            ));
        }
        let cn: &[f64] = &ctx.covcn;
        let weights = Self::d4_atom_weights(&ctx.z, charges, cn)?;
        let atom_pair = {
            let _profile = crate::profile::scope("d4.pair.atom_c6_derivatives");
            Self::d4_pair_atom_contributions_with(
                ctx.constants,
                &ctx.z,
                &ctx.r4r2,
                &weights,
                &ctx.prefetch,
            )
        };
        let pair_geometry = ctx.pair_geometry.as_ref().ok_or_else(|| {
            Gfn2Error::InvalidInput("D4 SCF context missing pair geometry".to_string())
        })?;
        let workers = d4_pair_worker_count(self.options.atm_workers, pair_geometry.pairs.len());
        let accum = {
            let _profile = crate::profile::scope("d4.pair.energy_potential_eval");
            Self::evaluate_d4_pair_energy_potential_parallel(
                &pair_geometry.pairs,
                nat,
                workers,
                ctx.constants,
                &atom_pair,
            )?
        };
        let pair_energy = accum.energy;
        let mut potential = accum.potential;
        let atm_energy = if let Some(atm) = ctx.atm.as_ref() {
            let (c6, dc_first, dc_second) = {
                let _profile = crate::profile::scope("d4.atm.c6_derivatives");
                Self::atm_c6_matrices(&ctx.z, &weights, &ctx.prefetch)
            };
            self.atm_eval_with_geometry(
                system,
                &atm.geometry,
                atm.cutoff,
                atm.no_cutoff_molecule,
                atm.a1,
                atm.a2,
                atm.alp3,
                atm.s9,
                &c6,
                &dc_first,
                &dc_second,
                &mut potential,
            )?
        } else {
            0.0
        };
        Ok((pair_energy, atm_energy, potential))
    }

    /// [`Self::energy_and_potential_with_cn`] over a hoisted [`D4ScfContext`].
    pub fn energy_and_potential_with_context(
        &self,
        system: &PeriodicSystem,
        charges: &[f64],
        ctx: &D4ScfContext,
    ) -> Result<D4Energy> {
        let (pair_energy, atm_energy, potential) =
            self.energy_potential_parts_with_context(system, charges, ctx)?;
        Ok(D4Energy {
            energy: pair_energy + atm_energy,
            pair_energy,
            atm_energy,
            atomic_potential: potential,
            coordination_numbers: ctx.covcn.clone(),
        })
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

    /// The reference-state weights depend only on a single atom's (Z, q, CN), but
    /// the C6 interpolation needs them for both members of every (i, j) pair.
    /// Precompute them once per atom (nat builds) instead of rebuilding inside the
    /// O(nat^2) loop (which recomputed each atom's weights nat times). Bit-identical.
    fn d4_atom_weights(
        z: &[u8],
        charges: &[f64],
        cn: &[f64],
    ) -> Result<Vec<d4_reference::D4AtomWeights>> {
        let mut weights = Vec::with_capacity(z.len());
        for i in 0..z.len() {
            weights.push(d4_reference::d4_atom_reference_weights(
                z[i], charges[i], cn[i],
            )?);
        }
        Ok(weights)
    }

    fn d4_pair_atom_contributions(
        constants: D4PairConstants,
        z: &[u8],
        charges: &[f64],
        cn: &[f64],
        r4r2: &[f64],
    ) -> Result<Vec<D4PairAtomContribution>> {
        let weights = Self::d4_atom_weights(z, charges, cn)?;
        let prefetch = D4C6Prefetch::new(z);
        Ok(Self::d4_pair_atom_contributions_with(
            constants, z, r4r2, &weights, &prefetch,
        ))
    }

    /// Charge-dependent (nat x nat) pair contribution table from precomputed
    /// weights and prefetched element-pair C6 tables. The inner loop - and its
    /// parallel workers - read the `Arc` table handles lock-free, which is what
    /// makes parallelizing the table build actually pay off.
    fn d4_pair_atom_contributions_with(
        constants: D4PairConstants,
        z: &[u8],
        r4r2: &[f64],
        weights: &[d4_reference::D4AtomWeights],
        prefetch: &D4C6Prefetch,
    ) -> Vec<D4PairAtomContribution> {
        let nat = z.len();
        let mut out = vec![D4PairAtomContribution::default(); nat * nat];
        // This (nat x nat) charge-dependent C6 table is rebuilt every SCF iteration.
        // Rows are independent; above a size threshold fill them across rayon's
        // persistent pool (one dispatch per call, threads reused = no per-call OS-thread
        // spawn). Numerically identical: each entry is written once, no reduction.
        if nat < D4_ATOM_PAIR_PARALLEL_MIN_ATOMS {
            for (i, row) in out.chunks_exact_mut(nat).enumerate() {
                fill_d4_pair_atom_row(
                    i,
                    nat,
                    constants,
                    z,
                    r4r2,
                    weights,
                    &prefetch.elem_idx,
                    &prefetch.tables,
                    prefetch.ne,
                    row,
                );
            }
        } else {
            use rayon::prelude::*;
            out.par_chunks_exact_mut(nat)
                .enumerate()
                .for_each(|(i, row)| {
                    fill_d4_pair_atom_row(
                        i,
                        nat,
                        constants,
                        z,
                        r4r2,
                        weights,
                        &prefetch.elem_idx,
                        &prefetch.tables,
                        prefetch.ne,
                        row,
                    );
                });
        }
        out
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
        // Rayon's persistent pool instead of scoped OS threads: this runs once
        // per SCC iteration, and spawning `workers` OS threads per iteration
        // from every concurrently-training rayon worker oversubscribed the
        // machine. Chunking and the sequential in-order merge below are
        // unchanged, so the result is bit-identical.
        let chunk = (pairs.len() + workers - 1) / workers;
        let partials: Vec<Result<D4PairEnergyPotentialAccum>> = {
            use rayon::prelude::*;
            pairs
                .par_chunks(chunk)
                .map(|part| {
                    Self::evaluate_d4_pair_energy_potential_chunk(part, nat, constants, atom_pair)
                })
                .collect()
        };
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
        // rayon's persistent pool (see `defaults::map_chunks`).
        let partials = crate::defaults::map_chunks(&pairs, chunk, |part| {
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
            let z = Self::atomic_numbers(system);
            let weights = Self::d4_atom_weights(&z, charges, cn)?;
            let prefetch = D4C6Prefetch::new(&z);
            Self::atm_c6_matrices(&z, &weights, &prefetch)
        };
        // Exact PBC ATM is retained.  The expensive geometry-only neighbor/triple
        // enumeration is cached per geometry/cell/cutoff and reused across all SCC
        // iterations for this structure; charge/CN-dependent C6 factors remain live.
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
        self.atm_eval_with_geometry(
            system,
            &geometry,
            cutoff,
            no_cutoff_molecule,
            a1,
            a2,
            alp3,
            s9,
            &c6,
            &dc_first,
            &dc_second,
            potential,
        )
    }

    /// Charge/CN-dependent ATM C6 matrices from precomputed per-atom weights and
    /// prefetched element-pair tables. Lock-free: the old per-pair
    /// `d4_c6_from_atom_weights` route took the global C6 table `Mutex`
    /// nat(nat+1)/2 times per SCC iteration, which serialized concurrently
    /// training rayon workers.
    fn atm_c6_matrices(
        z: &[u8],
        weights: &[d4_reference::D4AtomWeights],
        prefetch: &D4C6Prefetch,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let nat = z.len();
        let mut c6 = vec![0.0_f64; nat * nat];
        let mut dc_first = vec![0.0_f64; nat * nat];
        let mut dc_second = vec![0.0_f64; nat * nat];
        for i in 0..nat {
            for j in 0..=i {
                let (cij, di, dj, _dcni, _dcnj) = d4_reference::d4_c6_from_atom_weights_with_table(
                    z[i],
                    z[j],
                    &weights[i],
                    &weights[j],
                    prefetch.table(z[i], z[j]),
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
    }

    /// Evaluate the ATM energy/potential from prebuilt C6 matrices and a
    /// (possibly cached or hoisted) triple-group geometry. `geometry == None`
    /// means the group table exceeded the cache cap: stream the triples.
    #[allow(clippy::too_many_arguments)]
    fn atm_eval_with_geometry(
        &self,
        system: &PeriodicSystem,
        geometry: &Option<Arc<D4AtmEnergyGeometry>>,
        cutoff: f64,
        no_cutoff_molecule: bool,
        a1: f64,
        a2: f64,
        alp3: f64,
        s9: f64,
        c6: &[f64],
        dc_first: &[f64],
        dc_second: &[f64],
        potential: &mut [f64],
    ) -> Result<f64> {
        let nat = system.atoms.len();
        let unordered_center_weight = 1.0 / 3.0;
        let accum = match geometry {
            Some(geometry) => {
                crate::profile::event("d4.atm_triple_count", geometry.raw_triple_count);
                crate::profile::event("d4.atm_group_count", geometry.energy_groups.len());
                let workers =
                    d4_atm_worker_count(self.options.atm_workers, geometry.energy_groups.len());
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
            }
            // Too many distinct groups to cache the geometry: stream the triples
            // instead. Costs one geometry rebuild per SCC iteration, but is the
            // only route that keeps memory bounded for a large cluster.
            None => {
                let _profile = crate::profile::scope("d4.atm.energy_potential_stream");
                streaming_d4_atm_energy_potential(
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
                    &dc_first,
                    &dc_second,
                    self.options.atm_workers,
                )?
            }
        };
        for i in 0..nat {
            potential[i] += accum.potential[i];
        }
        Ok(accum.energy)
    }

    /// Exact partials of the D4 energy with respect to the four learnable GFN2
    /// globals, in the order `[a1, a2, s8, s9]`, at the supplied (frozen)
    /// atomic charges and this instance's covCN.
    ///
    /// `a1`/`a2` reach the energy only through the BJ radius
    /// `R0 = a1 sqrt(C8/C6) + a2` (two-body) and its triple product (ATM);
    /// `s8` and `s9` scale their terms linearly. The walks mirror
    /// [`Self::pairwise_energy_potential_with_cn`] and
    /// [`Self::atm_energy_potential_with_cn`] term for term so the derivative
    /// can never drift from the energy it differentiates.
    pub(crate) fn global_parameter_partials(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
    ) -> Result<[f64; 4]> {
        let nat = system.atoms.len();
        if charges.len() != nat {
            return Err(Gfn2Error::InvalidInput(format!(
                "got {} charges for {nat} atoms",
                charges.len()
            )));
        }
        let mut out = [0.0_f64; 4];
        if !self.options.enabled || nat == 0 {
            return Ok(out);
        }
        self.ensure_native_reference_allowed()?;
        let cn = self.d4_covcn(system)?;
        let constants = Self::d4_pair_constants(params)?;
        let r4r2 = Self::d4_r4r2_for_system(system)?;
        let z = Self::atomic_numbers(system);

        let cutoff = self.options.cutoff;
        let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
        if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
            return Err(Gfn2Error::InvalidInput(
                "D4 pair cutoff must be positive and finite for periodic systems".to_string(),
            ));
        }
        let geometry = cached_d4_pair_geometry(
            system,
            cutoff,
            self.options.cutoff_smoothing,
            no_cutoff_molecule,
        )?;
        let atom_pair = Self::d4_pair_atom_contributions(constants, &z, charges, &cn, &r4r2)?;
        for pair in &geometry.pairs {
            let switch = pair.switch.0;
            if switch <= 0.0 {
                continue;
            }
            let data = atom_pair[pair.i * nat + pair.j];
            let r2 = pair.r * pair.r;
            let r4 = r2 * r2;
            let r6 = r4 * r2;
            let r8 = r4 * r4;
            let d2 = data.r0 * data.r0;
            let d4 = d2 * d2;
            let d6 = d4 * d2;
            let d8 = d4 * d4;
            let denom6 = r6 + d6;
            let denom8 = r8 + d8;
            out[2] += switch * (-data.c8 / denom8);
            let de_dr0 = data.c6 * 6.0 * d4 * data.r0 / (denom6 * denom6)
                + constants.s8 * data.c8 * 8.0 * d6 * data.r0 / (denom8 * denom8);
            let dr0_da1 = (data.c8.abs() / data.c6.abs().max(1.0e-16)).sqrt();
            out[0] += switch * de_dr0 * dr0_da1;
            out[1] += switch * de_dr0;
        }

        if !self.options.atm_enabled {
            return Ok(out);
        }
        let s9 = params.required_global("s9")?;
        if s9.abs() <= 1.0e-16 {
            return Ok(out);
        }
        let atm_cutoff = self.options.atm_cutoff;
        let atm_no_cutoff_molecule =
            system.lattice.is_none() && (atm_cutoff <= 0.0 || !atm_cutoff.is_finite());
        if (atm_cutoff <= 0.0 || !atm_cutoff.is_finite()) && !atm_no_cutoff_molecule {
            return Err(Gfn2Error::InvalidInput(
                "D4 ATM cutoff must be positive and finite for periodic systems".to_string(),
            ));
        }
        // C9 = -s9 sqrt(C6ij C6ik C6jk) enters linearly.
        let mut potential = vec![0.0_f64; nat];
        out[3] += self.atm_energy_potential_with_cn(system, params, charges, &cn, &mut potential)?
            / s9;
        let mut c6 = vec![0.0_f64; nat * nat];
        {
            let mut weights = Vec::with_capacity(nat);
            for i in 0..nat {
                weights.push(d4_reference::d4_atom_reference_weights(
                    z[i], charges[i], cn[i],
                )?);
            }
            for i in 0..nat {
                for j in 0..=i {
                    let (cij, ..) = d4_reference::d4_c6_from_atom_weights(
                        z[i],
                        z[j],
                        &weights[i],
                        &weights[j],
                    );
                    c6[i * nat + j] = cij;
                    c6[j * nat + i] = cij;
                }
            }
        }
        let (da1, da2) = d4_atm_r0_parameter_partials(
            system,
            atm_cutoff,
            self.options.atm_smoothing,
            atm_no_cutoff_molecule,
            constants.a1,
            constants.a2,
            self.options.atm_damping_exponent / 3.0,
            nat,
            s9,
            1.0 / 3.0,
            &c6,
        )?;
        out[0] += da1;
        out[1] += da2;
        Ok(out)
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

    /// Analytic Cartesian derivatives of the D4 *atomic potential*
    /// `V_A = dE_D4 / dq_A` at FIXED atomic charges — the mixed second
    /// derivative `d^2 E_D4 / dq_A dR`.
    ///
    /// The covalent-CN geometry dependence is included (the potential is
    /// re-evaluated at the displaced covCN, exactly like the finite-difference
    /// oracle), so the returned quantity is the total coordinate derivative.
    ///
    /// Decomposition (see [`D4PotentialDerivatives`]): every D4 term is a
    /// product of a reference-interpolation factor `C6(q, CN)` and a purely
    /// geometric radial/angular factor, so
    ///
    /// * `dV_A/dR` picks up `(dC6/dq_A) x d(radial)/dR` (the existing radial
    ///   derivative reweighted by the charge-derivative factor), and
    /// * `dV_A/dCN_B x dCN_B/dR` picks up the MIXED
    ///   `d^2 C6/(dq_A dCN_B)` factor, chained through the covCN Cartesian
    ///   derivatives.
    pub(crate) fn atomic_potential_derivatives(
        &self,
        system: &PeriodicSystem,
        params: &Gfn2Parameters,
        charges: &[f64],
    ) -> Result<D4PotentialDerivatives> {
        let nat = system.atoms.len();
        if charges.len() != nat {
            return Err(Gfn2Error::InvalidInput(format!(
                "got {} charges for {} atoms",
                charges.len(),
                nat
            )));
        }
        let ndim = 3 * nat;
        let mut acc = D4PotentialDerivatives {
            potential: vec![0.0; nat],
            derivatives: vec![vec![0.0; nat]; ndim],
        };
        if !self.options.enabled || nat == 0 {
            return Ok(acc);
        }
        self.ensure_native_reference_allowed()?;

        // covCN and its Cartesian pair derivatives (same options as `d4_covcn`).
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
        let cn = &cn_deriv.cn;

        let z = Self::atomic_numbers(system);
        let r4r2 = Self::d4_r4r2_for_system(system)?;
        let constants = Self::d4_pair_constants(params)?;
        let mixed = d4_c6_mixed_table(&z, charges, cn)?;

        // dV_A / dCN_B adjoint, chained to Cartesians once at the end.
        let mut dv_dcn = vec![0.0_f64; nat * nat];

        // ---- two-body term -------------------------------------------------
        let cutoff = self.options.cutoff;
        let no_cutoff_molecule = system.lattice.is_none() && (cutoff <= 0.0 || !cutoff.is_finite());
        if (cutoff <= 0.0 || !cutoff.is_finite()) && !no_cutoff_molecule {
            return Err(Gfn2Error::InvalidInput(
                "D4 potential-derivative pair cutoff must be positive and finite for periodic systems"
                    .to_string(),
            ));
        }
        let geometry = cached_d4_pair_geometry(
            system,
            cutoff,
            self.options.cutoff_smoothing,
            no_cutoff_molecule,
        )?;
        for pair in &geometry.pairs {
            let (s, ds_dr) = pair.switch;
            if s <= 0.0 {
                continue;
            }
            let (i, j) = (pair.i, pair.j);
            let m = mixed[i * nat + j];
            let r2r4 = (r4r2[i] * r4r2[j]).sqrt().max(0.5);
            let c8_scale = 3.0 * r2r4 * r2r4;
            let c6 = m.c6;
            let c8 = c8_scale * c6;
            let r0 = constants.a1 * (c8.abs() / c6.abs().max(1.0e-16)).sqrt() + constants.a2;
            let r = pair.r;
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
            // e_pair = C6 * radial(r); the D4 pair energy is exactly linear in C6
            // (r0 depends only on the element-pair r4r2 ratio), so `radial` is the
            // full charge-derivative prefactor `de/dC6`.
            let radial = -1.0 / denom6 - constants.s8 * c8_scale / denom8;
            let dradial_dr = 6.0 * r * r4 / (denom6 * denom6)
                + 8.0 * constants.s8 * c8_scale * r * r6 / (denom8 * denom8);
            let w = s * radial;
            let dw_dr = ds_dr * radial + s * dradial_dr;
            if i == j {
                // Periodic self-image: both C6 slots belong to the same atom and
                // the image translates with it (no Cartesian force).
                acc.potential[i] += w * (m.dc6_dqi + m.dc6_dqj);
                dv_dcn[i * nat + i] += w
                    * (m.d2c6_dqi_dcni
                        + m.d2c6_dqi_dcnj
                        + m.d2c6_dqj_dcni
                        + m.d2c6_dqj_dcnj);
                continue;
            }
            acc.potential[i] += w * m.dc6_dqi;
            acc.potential[j] += w * m.dc6_dqj;
            dv_dcn[i * nat + i] += w * m.d2c6_dqi_dcni;
            dv_dcn[i * nat + j] += w * m.d2c6_dqi_dcnj;
            dv_dcn[j * nat + i] += w * m.d2c6_dqj_dcni;
            dv_dcn[j * nat + j] += w * m.d2c6_dqj_dcnj;
            if r <= DIST_EPS {
                continue;
            }
            // dr/dx_i = -dr_vec/r, dr/dx_j = +dr_vec/r (dr_vec = R_j - R_i).
            let u = (pair.dr * (1.0 / r)).to_array();
            for axis in 0..3 {
                let gi = -u[axis] * dw_dr;
                acc.derivatives[3 * i + axis][i] += gi * m.dc6_dqi;
                acc.derivatives[3 * i + axis][j] += gi * m.dc6_dqj;
                acc.derivatives[3 * j + axis][i] -= gi * m.dc6_dqi;
                acc.derivatives[3 * j + axis][j] -= gi * m.dc6_dqj;
            }
        }

        // ---- three-body (ATM) term ----------------------------------------
        if self.options.atm_enabled {
            let s9 = params.required_global("s9")?;
            if s9.abs() > 1.0e-16 {
                let atm_cutoff = self.options.atm_cutoff;
                let atm_no_cutoff_molecule =
                    system.lattice.is_none() && (atm_cutoff <= 0.0 || !atm_cutoff.is_finite());
                if (atm_cutoff <= 0.0 || !atm_cutoff.is_finite()) && !atm_no_cutoff_molecule {
                    return Err(Gfn2Error::InvalidInput(
                        "D4 potential-derivative ATM cutoff must be positive and finite for periodic systems"
                            .to_string(),
                    ));
                }
                atm_potential_derivative_stream(
                    system,
                    atm_cutoff,
                    self.options.atm_smoothing,
                    atm_no_cutoff_molecule,
                    constants.a1,
                    constants.a2,
                    nat,
                    s9,
                    self.options.atm_damping_exponent / 3.0,
                    1.0 / 3.0,
                    &mixed,
                    &mut acc,
                    &mut dv_dcn,
                )?;
            }
        }

        // ---- covCN chain ---------------------------------------------------
        // dV_A/dx += sum_B (dV_A/dCN_B) (dCN_B/dx).
        for pair in &cn_deriv.pairs {
            if pair.i == pair.j {
                // Self-image CN terms carry no Cartesian force (atom and images
                // translate together); they contribute to strain only.
                continue;
            }
            let r = pair.r_ij.norm();
            if r <= DIST_EPS {
                continue;
            }
            let comp = (pair.r_ij * (pair.dcn_dr / r)).to_array();
            for axis in 0..3 {
                let ci = 3 * pair.i + axis;
                let cj = 3 * pair.j + axis;
                let c = comp[axis];
                if c == 0.0 {
                    continue;
                }
                for &b in &[pair.i, pair.j] {
                    // dCN_b/dx_(pair.i, axis) = -c, dCN_b/dx_(pair.j, axis) = +c
                    for a in 0..nat {
                        let v = dv_dcn[a * nat + b];
                        if v == 0.0 {
                            continue;
                        }
                        acc.derivatives[ci][a] -= c * v;
                        acc.derivatives[cj][a] += c * v;
                    }
                }
            }
        }
        Ok(acc)
    }
}

/// Analytic D4 atomic potential together with its Cartesian derivatives.
/// `derivatives[coord][atom] = d(dE_D4/dq_atom) / dx_coord` at fixed charges.
/// `potential` is returned so callers (and tests) can confirm the analytic
/// decomposition reproduces the production `atomic_potential` exactly.
#[derive(Clone, Debug)]
pub(crate) struct D4PotentialDerivatives {
    pub potential: Vec<f64>,
    pub derivatives: Vec<Vec<f64>>,
}

/// Build the (nat x nat) table of pair C6 values with first-order charge/CN
/// derivatives and the four mixed `d^2 C6/(dq dCN)` derivatives. Mirrors the
/// element-table prefetch of [`D4SelfConsistent::d4_pair_atom_contributions`]
/// so the global C6 pair-table cache lock is taken once per distinct element
/// pair.
fn d4_c6_mixed_table(
    z: &[u8],
    charges: &[f64],
    cn: &[f64],
) -> Result<Vec<d4_reference::D4C6MixedDerivatives>> {
    let nat = z.len();
    let mut weights = Vec::with_capacity(nat);
    for i in 0..nat {
        weights.push(d4_reference::d4_atom_reference_weights(
            z[i], charges[i], cn[i],
        )?);
    }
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
    let mut out = vec![d4_reference::D4C6MixedDerivatives::default(); nat * nat];
    for i in 0..nat {
        let ti = elem_idx[z[i] as usize] * ne;
        for j in 0..nat {
            out[i * nat + j] = d4_reference::d4_c6_mixed_from_atom_weights_with_table(
                z[i],
                z[j],
                &weights[i],
                &weights[j],
                &tables[ti + elem_idx[z[j] as usize]],
            );
        }
    }
    Ok(out)
}

/// Streaming three-body contribution to the D4 atomic potential and its
/// Cartesian/CN derivatives.
///
/// Per triple the energy is `e = W(geometry) * C9` with
/// `C9 = -s9 sqrt(C6ij C6ik C6jk)`, so
///
/// * `V_A = e * L_A` with `L_A = 1/2 sum_p (dC6_p/dq_A)/C6_p`,
/// * `de/dCN_B = e * M_B` with `M_B = 1/2 sum_p (dC6_p/dCN_B)/C6_p`,
/// * `dV_A/dR = (de/dR) * L_A` (the existing ATM distance derivatives), and
/// * `dV_A/dCN_B = e * (M_B L_A + dL_A/dCN_B)`.
///
/// The three slots (`i`, `j`, `k`) are kept as *slot* indices so periodic
/// triples where two slots map to the same home atom accumulate every cross
/// term correctly.
#[allow(clippy::too_many_arguments)]
fn atm_potential_derivative_stream(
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
    mixed: &[d4_reference::D4C6MixedDerivatives],
    acc: &mut D4PotentialDerivatives,
    dv_dcn: &mut [f64],
) -> Result<()> {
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

    const SLOT_PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    for i in 0..nat {
        let neigh_i = &filtered[i];
        for a_idx in 0..neigh_i.len() {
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
                let atoms = [i, j, k];
                let entries = [
                    mixed[i * nat + j],
                    mixed[i * nat + k],
                    mixed[j * nat + k],
                ];
                let root = (entries[0].c6 * entries[1].c6 * entries[2].c6).abs().sqrt();
                if root <= 1.0e-30 {
                    continue;
                }
                let r0 = r0_pair[i * nat + j] * r0_pair[i * nat + k] * r0_pair[j * nat + k];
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
                // Reference-interpolation factors, accumulated per slot.
                let mut lq = [0.0_f64; 3];
                let mut mcn = [0.0_f64; 3];
                let mut dl = [[0.0_f64; 3]; 3];
                for (p, &(sa, sb)) in SLOT_PAIRS.iter().enumerate() {
                    let ent = entries[p];
                    if ent.c6.abs() <= 1.0e-30 {
                        continue;
                    }
                    let inv = 1.0 / ent.c6;
                    let inv2 = inv * inv;
                    lq[sa] += 0.5 * ent.dc6_dqi * inv;
                    lq[sb] += 0.5 * ent.dc6_dqj * inv;
                    mcn[sa] += 0.5 * ent.dc6_dcni * inv;
                    mcn[sb] += 0.5 * ent.dc6_dcnj * inv;
                    dl[sa][sa] +=
                        0.5 * (ent.d2c6_dqi_dcni * inv - ent.dc6_dqi * ent.dc6_dcni * inv2);
                    dl[sa][sb] +=
                        0.5 * (ent.d2c6_dqi_dcnj * inv - ent.dc6_dqi * ent.dc6_dcnj * inv2);
                    dl[sb][sa] +=
                        0.5 * (ent.d2c6_dqj_dcni * inv - ent.dc6_dqj * ent.dc6_dcni * inv2);
                    dl[sb][sb] +=
                        0.5 * (ent.d2c6_dqj_dcnj * inv - ent.dc6_dqj * ent.dc6_dcnj * inv2);
                }
                for sa in 0..3 {
                    acc.potential[atoms[sa]] += e * lq[sa];
                }
                // Geometric chain: dE/dx = -force, reweighted by L_A.
                let uij = n_j.dr * (1.0 / n_j.r);
                let uik = n_k.dr * (1.0 / n_k.r);
                let ujk = vjk * (1.0 / rjk);
                let forces = [
                    (uij * de_drij + uik * de_drik).to_array(),
                    (uij * (-de_drij) + ujk * de_drjk).to_array(),
                    (uik * (-de_drik) + ujk * (-de_drjk)).to_array(),
                ];
                for (sc, f) in forces.iter().enumerate() {
                    let base = 3 * atoms[sc];
                    for axis in 0..3 {
                        let coeff = -f[axis];
                        if coeff == 0.0 {
                            continue;
                        }
                        let row = &mut acc.derivatives[base + axis];
                        for sa in 0..3 {
                            row[atoms[sa]] += coeff * lq[sa];
                        }
                    }
                }
                for sa in 0..3 {
                    for sb in 0..3 {
                        dv_dcn[atoms[sa] * nat + atoms[sb]] +=
                            e * (mcn[sb] * lq[sa] + dl[sa][sb]);
                    }
                }
            }
        }
    }
    Ok(())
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
    let r0_pair = d4_atm_r0_pair_table(system, nat, a1, a2)?;
    // The neighbour build applies the outer radial switch once so the hot triple
    // loop is branch-light.
    let filtered = d4_atm_filtered_neighbors(system, cutoff, cutoff2, sw, nat)?;
    let (work, est_triples) = d4_atm_outer_work_units(&filtered);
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
    // rayon's persistent pool (see `defaults::map_chunks`).
    let filtered_ref = &filtered;
    let r0_ref = &r0_pair;
    let partials = crate::defaults::map_chunks(&work, chunk, |part| {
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
        let i = group.i as usize;
        let j = group.j as usize;
        let k = group.k as usize;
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
    // Rayon's persistent pool instead of scoped OS threads: this runs once per
    // SCC iteration, and spawning `workers` OS threads per iteration from every
    // concurrently-training rayon worker oversubscribed the machine. Chunking
    // and the sequential in-order merge below are unchanged (bit-identical).
    let chunk = (groups.len() + workers - 1) / workers;
    let partials: Vec<D4AtmEnergyPotentialAccum> = {
        use rayon::prelude::*;
        groups
            .par_chunks(chunk)
            .map(|part| {
                evaluate_d4_atm_energy_potential_chunk(
                    part,
                    nat,
                    s9,
                    unordered_center_weight,
                    c6,
                    dc_first,
                    dc_second,
                )
            })
            .collect()
    };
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

/// Energy/potential analogue of [`d4_atm_force_stream_chunk`]: rebuild each
/// triple's geometric weight on the fly and fold it straight into the
/// accumulators, so nothing per-triple is ever stored.
#[allow(clippy::too_many_arguments)]
fn d4_atm_energy_potential_stream_chunk(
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
    dc_first: &[f64],
    dc_second: &[f64],
) -> (D4AtmEnergyPotentialAccum, usize) {
    let mut energy = 0.0;
    let mut potential = vec![0.0_f64; nat];
    let mut raw_triple_count = 0usize;
    for &(i, a_idx) in work {
        let neigh_i = &filtered[i];
        let (n_j, swij) = neigh_i[a_idx];
        for b_idx in (a_idx + 1)..neigh_i.len() {
            let (n_k, swik) = neigh_i[b_idx];
            let Some(weight) = d4_atm_triple_weight(
                i, nat, &n_j, &n_k, swij, swik, cutoff2, sw, r0_pair, alp3,
            ) else {
                continue;
            };
            raw_triple_count += 1;
            // Identical term for term to `evaluate_d4_atm_energy_potential_chunk`
            // with `weight` standing in for the cached group weight.
            let j = n_j.atom;
            let k = n_k.atom;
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
            let contrib = weight * c9 * unordered_center_weight;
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
    }
    (
        D4AtmEnergyPotentialAccum { energy, potential },
        raw_triple_count,
    )
}

/// Memory-light replacement for `cached_d4_atm_energy_geometry` +
/// [`evaluate_d4_atm_energy_potential_parallel`], used when the distinct group
/// count is too large to cache (see [`D4_ATM_MAX_CACHED_GROUPS`]).
///
/// A dense cluster has one group per triple - 768 atoms inside the default
/// 40 bohr three-body cutoff give 2.3e8 of them - so *any* materialised
/// per-triple table is measured in gigabytes. Streaming trades that for
/// recomputing the geometry once per SCC iteration and keeps memory at
/// `O(nat * Nimage)`.
#[allow(clippy::too_many_arguments)]
fn streaming_d4_atm_energy_potential(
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
    dc_first: &[f64],
    dc_second: &[f64],
    atm_workers: usize,
) -> Result<D4AtmEnergyPotentialAccum> {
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
    let r0_pair = d4_atm_r0_pair_table(system, nat, a1, a2)?;
    let filtered = d4_atm_filtered_neighbors(system, cutoff, cutoff2, sw, nat)?;
    let (work, est_triples) = d4_atm_outer_work_units(&filtered);
    let workers = d4_atm_worker_count(atm_workers, est_triples);
    let (out, raw_triple_count) = if workers <= 1 {
        d4_atm_energy_potential_stream_chunk(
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
            dc_first,
            dc_second,
        )
    } else {
        let chunk = (work.len() + workers - 1) / workers;
        // rayon's persistent pool (see `defaults::map_chunks`).
        let filtered_ref = &filtered;
        let r0_ref = &r0_pair;
        let partials = crate::defaults::map_chunks(&work, chunk, |part| {
            d4_atm_energy_potential_stream_chunk(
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
                dc_first,
                dc_second,
            )
        });
        let mut out = D4AtmEnergyPotentialAccum {
            energy: 0.0,
            potential: vec![0.0; nat],
        };
        let mut count = 0usize;
        for (part, part_count) in partials {
            out.energy += part.energy;
            for i in 0..nat {
                out.potential[i] += part.potential[i];
            }
            count += part_count;
        }
        (out, count)
    };
    crate::profile::event("d4.atm_triple_count", raw_triple_count);
    crate::profile::event("d4.atm_group_count", "streamed");
    Ok(out)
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

/// `dE_ATM/da1` and `dE_ATM/da2` at frozen C6, for NN-xTB parameter training.
/// The two BJ constants reach the three-body term only through the damping
/// radius product `R0_ijk = prod (a1 sqrt(3 r4r2 r4r2') + a2)`. The triple walk
/// and every guard mirror [`d4_atm_triple_weight`] followed by
/// [`evaluate_d4_atm_energy_potential_chunk`]; per-triple accumulation is
/// equivalent to the production per-group sum because `C9` depends on the
/// group `(i, j, k)` alone.
#[allow(clippy::too_many_arguments)]
fn d4_atm_r0_parameter_partials(
    system: &PeriodicSystem,
    cutoff: f64,
    smoothing: f64,
    no_cutoff_molecule: bool,
    a1: f64,
    a2: f64,
    alp3: f64,
    nat: usize,
    s9: f64,
    unordered_center_weight: f64,
    c6: &[f64],
) -> Result<(f64, f64)> {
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
    let mut atom_r4r2 = Vec::with_capacity(nat);
    for atom in &system.atoms {
        atom_r4r2.push(reference_r4r2_atom(atom.z)?);
    }
    // Unlike the energy/force walks this keeps the *undamped* radii, because a1
    // and a2 are exactly what is being differentiated here.
    let mut r0_base_pair = vec![0.0_f64; nat * nat];
    for i in 0..nat {
        for j in 0..nat {
            r0_base_pair[i * nat + j] = (3.0 * atom_r4r2[i] * atom_r4r2[j]).sqrt();
        }
    }
    let filtered = d4_atm_filtered_neighbors(system, cutoff, cutoff2, sw, nat)?;
    let mut da1 = 0.0_f64;
    let mut da2 = 0.0_f64;
    for i in 0..nat {
        let neigh_i = &filtered[i];
        for a_idx in 0..neigh_i.len() {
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
                let root = (c6[i * nat + j] * c6[i * nat + k] * c6[j * nat + k])
                    .abs()
                    .sqrt();
                if root <= 1.0e-30 {
                    continue;
                }
                let bij = a1 * r0_base_pair[i * nat + j] + a2;
                let bik = a1 * r0_base_pair[i * nat + k] + a2;
                let bjk = a1 * r0_base_pair[j * nat + k] + a2;
                let r0 = bij * bik * bjk;
                if r0.abs() <= DIST_EPS {
                    continue;
                }
                let damp_pow = (r0 / r1).powf(alp3);
                let fdmp = 1.0 / (1.0 + 6.0 * damp_pow);
                let dfdmp_dr0 = -6.0 * alp3 * damp_pow * fdmp * fdmp / r0;
                let dr0_da1 = r0_base_pair[i * nat + j] * bik * bjk
                    + bij * r0_base_pair[i * nat + k] * bjk
                    + bij * bik * r0_base_pair[j * nat + k];
                let dr0_da2 = bik * bjk + bij * bjk + bij * bik;
                // triple energy = (-angular fdmp smooth) * C9 * weight
                let pref =
                    -angular * smooth * (-s9 * root) * unordered_center_weight * dfdmp_dr0;
                da1 += pref * dr0_da1;
                da2 += pref * dr0_da2;
            }
        }
    }
    Ok((da1, da2))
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
    // Any periodic axis at all, not all three. A slab is periodic in two
    // directions and its image sums need the periodic cutoff just as much as a
    // crystal's do; testing for `is_fully_periodic` gave slabs and wires the
    // molecular 60 bohr, which is a shorter sum over an infinite lattice.
    let periodic = system
        .lattice
        .as_ref()
        .map(|l| l.periodic.iter().any(|&p| p))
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

#[cfg(test)]
mod atm_geometry_tests {
    use super::*;
    use crate::lattice::Lattice;
    use crate::math::Mat3;
    use crate::system::Atom;

    const TEST_A1: f64 = 0.52;
    const TEST_A2: f64 = 5.0;
    const TEST_ALP3: f64 = 16.0 / 3.0;
    const TEST_S9: f64 = 1.0;
    const TEST_CUTOFF: f64 = 40.0;
    const UNORDERED_CENTER_WEIGHT: f64 = 1.0 / 3.0;

    /// `nmol` waters on a jittered cubic lattice, in bohr. Deterministic.
    fn water_cluster(nmol: usize) -> Vec<Atom> {
        let side = (nmol as f64).cbrt().ceil() as usize + 1;
        let spacing = 5.95_f64; // ~3.15 A
        let local = [
            (8_u8, Vec3::new(0.0, 0.0, 0.0)),
            (1_u8, Vec3::new(1.43, 1.11, 0.0)),
            (1_u8, Vec3::new(-1.43, 1.11, 0.0)),
        ];
        let mut atoms = Vec::with_capacity(3 * nmol);
        let mut placed = 0usize;
        for ix in 0..side {
            for iy in 0..side {
                for iz in 0..side {
                    if placed == nmol {
                        return atoms;
                    }
                    // Cheap deterministic jitter so no two triples are degenerate.
                    let seed = (ix * 7 + iy * 13 + iz * 29) as f64;
                    let jitter = Vec3::new(
                        0.4 * (seed * 0.7).sin(),
                        0.4 * (seed * 1.1).cos(),
                        0.4 * (seed * 1.9).sin(),
                    );
                    let origin = Vec3::new(
                        ix as f64 * spacing,
                        iy as f64 * spacing,
                        iz as f64 * spacing,
                    ) + jitter;
                    for (z, offset) in local {
                        atoms.push(Atom {
                            z,
                            position: origin + offset,
                        });
                    }
                    placed += 1;
                }
            }
        }
        atoms
    }

    /// Deterministic, symmetric stand-ins for the reference C6 tables. Both walks
    /// consume the same numbers, so any consistent filling exercises the walk
    /// itself - which is what these tests are about.
    fn synthetic_c6_tables(nat: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut c6 = vec![0.0_f64; nat * nat];
        let mut dc_first = vec![0.0_f64; nat * nat];
        let mut dc_second = vec![0.0_f64; nat * nat];
        for i in 0..nat {
            for j in 0..nat {
                let s = 1.0 + 0.25 * ((i + 1) as f64).ln() + 0.25 * ((j + 1) as f64).ln();
                c6[i * nat + j] = 8.0 * s;
                dc_first[i * nat + j] = 0.3 * s + 0.01 * i as f64;
                dc_second[i * nat + j] = 0.3 * s + 0.01 * j as f64;
            }
        }
        (c6, dc_first, dc_second)
    }

    fn cached_energy_potential(
        system: &PeriodicSystem,
        cutoff: f64,
        c6: &[f64],
        dc_first: &[f64],
        dc_second: &[f64],
    ) -> (D4AtmEnergyGeometry, D4AtmEnergyPotentialAccum) {
        let nat = system.atoms.len();
        let geometry =
            build_d4_atm_energy_geometry(system, cutoff, 0.0, false, TEST_A1, TEST_A2, TEST_ALP3)
                .expect("geometry build")
                .expect("system is small enough to stay on the cached path");
        let accum = evaluate_d4_atm_energy_potential_chunk(
            &geometry.energy_groups,
            nat,
            TEST_S9,
            UNORDERED_CENTER_WEIGHT,
            c6,
            dc_first,
            dc_second,
        );
        (geometry, accum)
    }

    fn streamed_energy_potential(
        system: &PeriodicSystem,
        cutoff: f64,
        c6: &[f64],
        dc_first: &[f64],
        dc_second: &[f64],
        workers: usize,
    ) -> D4AtmEnergyPotentialAccum {
        streaming_d4_atm_energy_potential(
            system,
            cutoff,
            0.0,
            false,
            TEST_A1,
            TEST_A2,
            system.atoms.len(),
            TEST_S9,
            TEST_ALP3,
            UNORDERED_CENTER_WEIGHT,
            c6,
            dc_first,
            dc_second,
            workers,
        )
        .expect("streaming ATM energy")
    }

    fn assert_close(label: &str, got: f64, want: f64, tol: f64) {
        let scale = want.abs().max(1.0);
        assert!(
            (got - want).abs() <= tol * scale,
            "{label}: got {got:.17e}, want {want:.17e}, diff {:.3e}",
            (got - want).abs()
        );
    }

    /// The streaming evaluator must reproduce the cached group table term for
    /// term. For a molecule there are no periodic images, so every triple is its
    /// own group and the two walks differ only in summation order.
    #[test]
    fn streamed_atm_energy_matches_cached_groups_for_a_molecule() {
        // 36 atoms puts the geometry build over D4_ATM_PARALLEL_MIN_TRIPLES, so this
        // also covers the multi-worker merge.
        let system = PeriodicSystem::new(water_cluster(12), None);
        let nat = system.atoms.len();
        let (c6, dc_first, dc_second) = synthetic_c6_tables(nat);
        let (_geometry, cached) =
            cached_energy_potential(&system, TEST_CUTOFF, &c6, &dc_first, &dc_second);
        assert!(
            cached.energy.abs() > 1.0e-12,
            "test system must produce a non-trivial ATM energy"
        );
        for workers in [1_usize, 4] {
            let streamed =
                streamed_energy_potential(&system, TEST_CUTOFF, &c6, &dc_first, &dc_second, workers);
            assert_close(
                &format!("energy (workers={workers})"),
                streamed.energy,
                cached.energy,
                1.0e-13,
            );
            for i in 0..nat {
                assert_close(
                    &format!("potential[{i}] (workers={workers})"),
                    streamed.potential[i],
                    cached.potential[i],
                    1.0e-13,
                );
            }
        }
    }

    /// Every triple of a molecule inside the cutoff is a distinct group, so the
    /// collapsed table must hold exactly `nat * (nat-1) * (nat-2) / 2` of them -
    /// the accumulator may neither merge distinct triples nor invent one.
    #[test]
    fn molecular_atm_groups_are_one_per_triple() {
        let system = PeriodicSystem::new(water_cluster(5), None);
        let nat = system.atoms.len();
        let (c6, dc_first, dc_second) = synthetic_c6_tables(nat);
        let (geometry, _accum) =
            cached_energy_potential(&system, TEST_CUTOFF, &c6, &dc_first, &dc_second);
        let expected = nat * (nat - 1) * (nat - 2) / 2;
        assert_eq!(
            geometry.raw_triple_count, expected,
            "every triple inside the cutoff must be walked"
        );
        // The parallel join merges by key, so the stored list is already
        // distinct; comparing distinct keys here keeps the assertion valid
        // even if that merge ever regressed to concatenation.
        let mut merged: HashMap<(u32, u32, u32), f64> = HashMap::new();
        for group in &geometry.energy_groups {
            *merged.entry((group.i, group.j, group.k)).or_insert(0.0) += group.weight;
        }
        assert_eq!(
            merged.len(),
            expected,
            "expected one distinct group per molecular triple"
        );
        assert!(
            merged.values().all(|w| *w != 0.0),
            "a retained group must carry a non-zero weight"
        );
    }

    /// The reason the cached table is worth keeping: in a small cell the
    /// image-resolved triples collapse onto far fewer distinct groups. If that
    /// collapse ever regressed, the table would grow with the image count.
    #[test]
    fn periodic_atm_groups_collapse_images() {
        let atoms = water_cluster(2);
        let nat = atoms.len();
        let cell = Mat3::from_columns(
            Vec3::new(11.0, 0.0, 0.0),
            Vec3::new(0.0, 11.5, 0.0),
            Vec3::new(0.0, 0.0, 12.0),
        );
        let lattice = Lattice::new(cell, [true, true, true]).expect("cell");
        let system = PeriodicSystem::new(atoms, Some(lattice));
        let cutoff = 18.0;
        let (c6, dc_first, dc_second) = synthetic_c6_tables(nat);
        let (geometry, cached) =
            cached_energy_potential(&system, cutoff, &c6, &dc_first, &dc_second);
        assert!(
            geometry.energy_groups.len() <= nat * nat * nat,
            "distinct groups ({}) cannot exceed nat^3 ({})",
            geometry.energy_groups.len(),
            nat * nat * nat
        );
        assert!(
            geometry.raw_triple_count > 20 * geometry.energy_groups.len(),
            "expected heavy image collapse: {} triples onto {} groups",
            geometry.raw_triple_count,
            geometry.energy_groups.len()
        );
        // Same total either way. The cached path sums the image weights of a
        // group before scaling by C9 and the streaming path scales each image
        // separately, so this is a reassociation, not a bit-for-bit identity.
        let streamed = streamed_energy_potential(&system, cutoff, &c6, &dc_first, &dc_second, 4);
        assert_close("periodic energy", streamed.energy, cached.energy, 1.0e-12);
        for i in 0..nat {
            assert_close(
                &format!("periodic potential[{i}]"),
                streamed.potential[i],
                cached.potential[i],
                1.0e-12,
            );
        }
    }

    /// Past the cap the builder must decline *before* walking any triples, so the
    /// caller streams instead of materialising a table that grows as `nat^3 / 2`.
    /// This is what keeps a large cluster from asking for gigabytes.
    #[test]
    fn oversized_group_table_declines_to_cache() {
        let system = PeriodicSystem::new(water_cluster(60), None);
        let nat = system.atoms.len();
        let bound = nat * (nat - 1) * (nat - 2) / 2;
        assert!(
            bound > d4_atm_max_cached_groups(),
            "test system ({nat} atoms, {bound} groups) must exceed the cap ({}); \
             lower GFN2_D4_ATM_MAX_GROUPS or grow the cluster",
            d4_atm_max_cached_groups()
        );
        let geometry = build_d4_atm_energy_geometry(
            &system,
            TEST_CUTOFF,
            0.0,
            false,
            TEST_A1,
            TEST_A2,
            TEST_ALP3,
        )
        .expect("geometry build");
        assert!(
            geometry.is_none(),
            "builder must decline a table of {bound} groups"
        );
        // And the streaming route still produces a usable energy for it.
        let (c6, dc_first, dc_second) = synthetic_c6_tables(nat);
        let streamed =
            streamed_energy_potential(&system, TEST_CUTOFF, &c6, &dc_first, &dc_second, 4);
        assert!(
            streamed.energy.is_finite() && streamed.energy.abs() > 1.0e-12,
            "streamed energy {} is not a usable number",
            streamed.energy
        );
    }
}
