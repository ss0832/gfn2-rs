// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared front-end defaults.
//!
//! Single source of truth for the SCF controls the *front ends* apply when the
//! user does not ask for anything specific: the `gfn2_rs` CLI and the
//! PyO3/ASE bindings. The two front ends used to disagree - the CLI defaulted
//! to 250 iterations with a 1e-7 charge tolerance while the Python bindings
//! defaulted to 200 with 1e-8 - so the same structure converged to a different
//! SCF setting depending on which front end ran it.
//!
//! The *library* default ([`crate::electronic::ElectronicOptions::default`],
//! 80 iterations / 1e-7) is deliberately left alone: it is the default for
//! direct Rust API callers, not a front-end default.

/// Default maximum number of SCF iterations used by the CLI and the Python /
/// ASE front ends.
pub const DEFAULT_MAX_SCF: usize = 250;

/// Default SCF charge-convergence tolerance used by the CLI and the Python /
/// ASE front ends.
pub const DEFAULT_SCF_TOLERANCE: f64 = 1.0e-7;

/// Whether an inner parallel section should run SERIALLY because the caller
/// is already one task among many on rayon's pool.
///
/// This library parallelizes at two levels: inside a single calculation (AO
/// pair blocks, Pulay walkers, CPHF columns, D4 triples) and — for callers
/// with many independent calculations, above all the NN trainer — across
/// whole structures. Nesting the two adds no parallelism, since both draw on
/// the same pool, but it does multiply scheduling work and oversubscribe the
/// machine.
///
/// Measured on the trainer's prenormalize energies phase (500 items, 16
/// cores) with inner parallelism left on: 107.5 s at one thread, 66.6 s at
/// two, 97.0 s at four, 121.9 s at eight. Throughput PEAKS at two threads and
/// then falls — the outer level already has 1606 independent structures and
/// needs no help, while every inner section it spawns contends for the same
/// cores. (Those inner sections also used `std::thread::scope`, paying the
/// OS's process-wide thread-creation locks on top; that is fixed separately,
/// and this is the other half of the same problem.)
///
/// A calculation driven from the CLI or the Python bindings is not on a pool
/// thread and keeps the full inner parallelism it has always had.
///
/// # Reproducibility
///
/// Every one of these sections merges its partial results in a FIXED order
/// ([`map_chunks`] and [`map_index_chunks`] preserve input order), so for a
/// given worker count the result is deterministic and does not depend on how
/// the pool happens to schedule the chunks.
///
/// It does NOT follow that the serial and chunked paths agree bit for bit.
/// The sections that build a LIST (the AO image-integral pair walk, the CPHF
/// column solves, the response-density reconstruction) do: they concatenate,
/// never add. The sections that REDUCE do not. A chunked reduction sums each
/// chunk into a private accumulator and then adds the chunk totals, whereas
/// the serial path sums straight through in task order; floating-point
/// addition is not associative, so the two differ in the last bits. That
/// applies to the Pulay/overlap-derivative gradient and Hessian walkers and to
/// the D4 two-body and ATM accumulators.
///
/// The worker count was ALREADY an input to those sums - it comes from
/// `available_parallelism` and the `GFN2_*_THREADS` knobs, so results were
/// already reproducible per machine and per thread setting rather than
/// absolutely. This predicate adds one more axis to that same set: whether the
/// caller is nested on the pool. Compare energies across nesting contexts at
/// the tolerance you would use across machines, not with `==`.
#[inline]
pub(crate) fn run_inner_sections_serially() -> bool {
    rayon::current_thread_index().is_some()
}

/// Read a `GFN2_*` process knob ONCE and reuse the parsed value.
///
/// Every `GFN2_*` environment variable in this crate is a process-level
/// diagnostic or tuning knob: nothing supported changes one while a
/// calculation is running. Reading them uncached is nonetheless expensive in
/// a way that does not show up single-threaded - `std::env::var` takes a
/// process-wide lock (a critical section around the environment block on
/// Windows) and allocates a `String` per call. Several of these knobs sit in
/// per-SCC-iteration code (the quartic coefficient, the D4 thread/cache
/// controls, the AES component masks), so uncached reads put a handful of
/// GLOBAL serialization points inside the inner loop of every rayon worker.
/// That is what capped the NN trainer at roughly two cores' throughput and
/// made it scale NEGATIVELY past four threads.
///
/// The memo is PER THREAD, and deliberately so: a process-global cache would
/// only trade the environment's lock for its own, and this is read from the
/// inner loop. Each thread pays at most one environment read per key, and
/// every later call is a lock-free hash lookup. The values are pure functions
/// of the environment, so per-thread copies are observationally identical.
///
/// `init` may read several variables; then `key` is just a cache name, not an
/// environment variable (use [`cached_env`] for the one-variable case).
/// Values are `Copy` so they come back by value - no boxing, no leak.
pub(crate) fn cached_by_key<T, F>(key: &'static str, init: F) -> T
where
    T: Copy + 'static,
    F: FnOnce() -> T,
{
    use std::any::{Any, TypeId};
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        // Keyed by (type, name), not name alone: the same short name is a
        // legitimate cache key for values of different types (the AES
        // sections key both a component mask and a disable flag), and a
        // name-only map would hand one back as the other.
        static CACHE: RefCell<HashMap<(TypeId, &'static str), Box<dyn Any>>> =
            RefCell::new(HashMap::new());
    }
    let id = (TypeId::of::<T>(), key);
    if let Some(hit) = CACHE.with(|c| {
        c.borrow()
            .get(&id)
            .map(|v| *v.downcast_ref::<T>().expect("cached_by_key type mismatch"))
    }) {
        return hit;
    }
    // Run `init` OUTSIDE the borrow: it reads the environment and must not
    // re-enter the cache.
    let value = init();
    CACHE.with(|c| {
        c.borrow_mut().insert(id, Box::new(value));
    });
    value
}

/// Cached read of ONE `GFN2_*` variable, parsed by `parse`.
pub(crate) fn cached_env<T, F>(key: &'static str, parse: F) -> T
where
    T: Copy + 'static,
    F: FnOnce(Option<&str>) -> T,
{
    cached_by_key(key, || parse(std::env::var(key).ok().as_deref()))
}


/// Map `f` over `items` in `chunk`-sized slices on rayon's PERSISTENT pool,
/// preserving order.
///
/// Replaces the `std::thread::scope` + `spawn` + `join` pattern this crate
/// used in ~25 places. Those spawned a fresh set of OS threads on every call,
/// and thread creation/teardown takes process-wide locks in the OS: when many
/// calculations run concurrently (the NN trainer evaluating a dataset across a
/// rayon pool) the callers serialized on those locks. Measured on the
/// trainer's pre-normalization pass, converting the sites on the Hessian path
/// alone took the frequency phase from 869.5 s to 372.9 s.
///
/// `collect` preserves input order, so callers that previously tagged each
/// chunk with its start index and sorted afterwards no longer need to - the
/// merge is bit-identical either way.
pub(crate) fn map_chunks<T, R, F>(items: &[T], chunk: usize, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&[T]) -> R + Sync + Send,
{
    use rayon::prelude::*;
    items.par_chunks(chunk.max(1)).map(f).collect()
}

/// [`map_chunks`] for callers that walk an index range rather than a slice.
/// `f` receives each `(start, end)` half-open sub-range of `0..n`, in order.
pub(crate) fn map_index_chunks<R, F>(n: usize, chunk: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize, usize) -> R + Sync + Send,
{
    use rayon::prelude::*;
    let chunk = chunk.max(1);
    let starts: Vec<usize> = (0..n).step_by(chunk).collect();
    starts
        .into_par_iter()
        .map(|start| f(start, (start + chunk).min(n)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `#[pyo3(signature = ...)]` only accepts literals, so `src/python.rs`
    /// spells `max_scf = 250` / `scf_tol = 1.0e-7` out by hand next to a comment
    /// pointing back here. This test is the tripwire: if these constants change,
    /// that attribute has to be updated in lockstep.
    #[test]
    fn front_end_defaults_match_the_python_signature_literals() {
        assert_eq!(DEFAULT_MAX_SCF, 250);
        assert_eq!(DEFAULT_SCF_TOLERANCE, 1.0e-7);
    }

    /// Same tripwire for the EXPERIMENTAL divide-and-conquer keywords: the
    /// `#[pyo3(signature = ...)]` block in `src/python.rs` spells
    /// `dc_buffer_radius = 12.0` / `dc_core_atoms = 64` out by hand, and the
    /// `--dc-buffer-radius` / `--dc-core-atoms` help text in `src/cli/main_cli.rs`
    /// quotes the same two numbers.
    #[test]
    fn dc_front_end_defaults_match_the_python_signature_literals() {
        assert_eq!(crate::dc::DEFAULT_DC_BUFFER_RADIUS, 12.0);
        assert_eq!(crate::dc::DEFAULT_DC_TARGET_CORE_ATOMS, 64);
        // ...and the library defaults the two front ends fall back to are the
        // same constants, so a change on either side breaks this test.
        let electronic = crate::electronic::ElectronicOptions::default();
        assert!(!electronic.dc_enabled);
        assert_eq!(
            electronic.dc_buffer_radius,
            crate::dc::DEFAULT_DC_BUFFER_RADIUS
        );
        assert_eq!(
            electronic.dc_scheme,
            crate::dc::DcPartitionScheme::SpatialBoxes {
                target_atoms_per_core: crate::dc::DEFAULT_DC_TARGET_CORE_ATOMS,
            }
        );
    }
}
