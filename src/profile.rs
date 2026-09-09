// SPDX-License-Identifier: GPL-3.0-or-later
//! Lightweight, env-gated scope profiler.
//!
//! Enable with `GFN2_PROFILE=1`. Scopes created via [`scope`] accumulate their
//! elapsed time into a global registry keyed by label; a sorted summary (total,
//! calls, mean, max) is printed to stderr when [`report`] is called or when a
//! [`ReportGuard`] from [`report_on_drop`] is dropped (e.g. at the end of a
//! binary's `main`). Per-drop trace lines (the old behaviour) are emitted only
//! when `GFN2_PROFILE_TRACE=1`, so loops no longer flood the log.
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

fn flag(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn enabled_cached() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| flag("GFN2_PROFILE"))
}

fn trace_cached() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| flag("GFN2_PROFILE_TRACE"))
}

pub fn enabled() -> bool {
    enabled_cached()
}

#[derive(Default, Clone, Copy)]
struct Stat {
    total_ns: u128,
    count: u64,
    max_ns: u128,
}

fn registry() -> &'static Mutex<HashMap<&'static str, Stat>> {
    static REGISTRY: OnceLock<Mutex<HashMap<&'static str, Stat>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Aggregated statistics for [`event`] values (counter-style diagnostics such
/// as pair/triple counts). Numeric details fold into (sum, max); non-numeric
/// ones only count occurrences.
#[derive(Default, Clone, Copy)]
struct EventStat {
    count: u64,
    numeric: u64,
    sum: f64,
    max: f64,
}

fn event_registry() -> &'static Mutex<HashMap<&'static str, EventStat>> {
    static REGISTRY: OnceLock<Mutex<HashMap<&'static str, EventStat>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn record_event(label: &'static str, value: Option<f64>) {
    let mut reg = event_registry().lock().unwrap_or_else(|e| e.into_inner());
    let stat = reg.entry(label).or_default();
    stat.count += 1;
    if let Some(v) = value {
        if stat.numeric == 0 || v > stat.max {
            stat.max = v;
        }
        stat.numeric += 1;
        stat.sum += v;
    }
}

fn record(label: &'static str, ns: u128) {
    // Recover from a poisoned lock so a panic in one scope never disables
    // profiling for the rest of the run.
    let mut reg = registry().lock().unwrap_or_else(|e| e.into_inner());
    let stat = reg.entry(label).or_default();
    stat.total_ns = stat.total_ns.saturating_add(ns);
    stat.count += 1;
    if ns > stat.max_ns {
        stat.max_ns = ns;
    }
}

pub fn scope(label: &'static str) -> Scope {
    Scope {
        label,
        start: enabled().then(Instant::now),
    }
}

/// Record a counter-style diagnostic (pair counts, worker counts, ...).
///
/// Aggregated into the summary table instead of printed per call: some call
/// sites sit inside per-SCC-iteration hot loops, and the old per-call
/// `eprintln!` serialized every rayon worker on the stderr lock — flooding the
/// log AND inflating the *enclosing* profile scopes by the write/wait time
/// (measured as ~88 ms/iteration attributed to `electronic.scf.d4_energy_potential`
/// that no sub-scope could account for). Per-call lines are still available
/// under `GFN2_PROFILE_TRACE=1`.
pub fn event(label: &'static str, detail: impl std::fmt::Display) {
    if !enabled() {
        return;
    }
    if trace_cached() {
        eprintln!("profile_event\t{label}\t{detail}");
    }
    let text = detail.to_string();
    record_event(label, text.trim().parse::<f64>().ok());
}

pub struct Scope {
    label: &'static str,
    start: Option<Instant>,
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let ns = start.elapsed().as_nanos();
            if trace_cached() {
                eprintln!("profile_ms\t{}\t{:.3}", self.label, ns as f64 / 1.0e6);
            }
            record(self.label, ns);
        }
    }
}

/// Drop every accumulated scope statistic.
///
/// Used by the opt-in benchmarks (`crate::hessian::perf`) so that each measured
/// system prints its own breakdown instead of a running total across the whole
/// test binary. No-op unless `GFN2_PROFILE` is enabled.
pub fn reset() {
    if !enabled() {
        return;
    }
    registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    event_registry()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

/// Print the aggregated profile summary to stderr (sorted by total time).
///
/// No-op unless `GFN2_PROFILE` is enabled. Safe to call multiple times.
pub fn report() {
    if !enabled() {
        return;
    }
    let snapshot: Vec<(&'static str, Stat)> = {
        let reg = registry().lock().unwrap_or_else(|e| e.into_inner());
        reg.iter().map(|(k, v)| (*k, *v)).collect()
    };
    if snapshot.is_empty() {
        return;
    }
    let mut rows = snapshot;
    rows.sort_by(|a, b| b.1.total_ns.cmp(&a.1.total_ns));
    let grand_total_ns: u128 = rows.iter().map(|(_, s)| s.total_ns).sum();
    let grand_total_ms = grand_total_ns as f64 / 1.0e6;
    eprintln!();
    eprintln!("=== GFN2 profile summary (GFN2_PROFILE) — sorted by total time ===");
    eprintln!(
        "{:<52} {:>9} {:>13} {:>12} {:>12}",
        "scope", "calls", "total_ms", "mean_ms", "max_ms"
    );
    eprintln!("{}", "-".repeat(52 + 9 + 13 + 12 + 12 + 4));
    for (label, s) in &rows {
        let total_ms = s.total_ns as f64 / 1.0e6;
        let mean_ms = if s.count > 0 {
            total_ms / s.count as f64
        } else {
            0.0
        };
        let max_ms = s.max_ns as f64 / 1.0e6;
        eprintln!(
            "{:<52} {:>9} {:>13.3} {:>12.4} {:>12.3}",
            label, s.count, total_ms, mean_ms, max_ms
        );
    }
    eprintln!("{}", "-".repeat(52 + 9 + 13 + 12 + 12 + 4));
    eprintln!(
        "(summed scope time = {grand_total_ms:.3} ms across {} scopes; nested scopes overlap, so this exceeds wall time)",
        rows.len()
    );
    let events: Vec<(&'static str, EventStat)> = {
        let reg = event_registry().lock().unwrap_or_else(|e| e.into_inner());
        reg.iter().map(|(k, v)| (*k, *v)).collect()
    };
    if !events.is_empty() {
        let mut rows = events;
        rows.sort_by(|a, b| b.1.count.cmp(&a.1.count));
        eprintln!();
        eprintln!("=== GFN2 profile events — sorted by call count ===");
        eprintln!(
            "{:<52} {:>9} {:>13} {:>12}",
            "event", "calls", "mean_value", "max_value"
        );
        for (label, s) in &rows {
            if s.numeric > 0 {
                eprintln!(
                    "{:<52} {:>9} {:>13.2} {:>12.1}",
                    label,
                    s.count,
                    s.sum / s.numeric as f64,
                    s.max
                );
            } else {
                eprintln!("{:<52} {:>9} {:>13} {:>12}", label, s.count, "-", "-");
            }
        }
    }
}

/// Guard that prints the profile [`report`] when dropped.
///
/// Create one near the top of `main` (`let _g = profile::report_on_drop();`) to
/// get a summary on every exit path without threading a manual call through.
#[must_use]
pub fn report_on_drop() -> ReportGuard {
    ReportGuard
}

pub struct ReportGuard;

impl Drop for ReportGuard {
    fn drop(&mut self) {
        report();
    }
}
