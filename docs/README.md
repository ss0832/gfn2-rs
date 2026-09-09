# gfn2-rs documentation

Eight documents. Start with the row that matches what you are doing.

| I want to… | Read |
| --- | --- |
| call gfn2-rs from Rust | [`rust-api.md`](rust-api.md) |
| call it from Python or ASE | [`python-api.md`](python-api.md) |
| know what changed in this release, and what is still broken | [`whats-new-0.6.1.md`](whats-new-0.6.1.md) |
| use, train or distil the NN-xTB overlay | [`nn-xtb.md`](nn-xtb.md) |
| know how the bundled model scores, per family | [`../models/README.md`](../models/README.md) |
| know whether a `pip install` can reach a feature | [`pip_reachability.md`](pip_reachability.md) |
| see what was measured, and what was measured and rejected | [`measurements.md`](measurements.md) |

`CHANGELOG.md` at the repository root is the release record and links into
these. It carries the measurement behind every entry, so it is the place to
look for a change older than this release.

## What kind of document each one is

The two API references are kept current with the code. Everything else is
pinned to the release it was written for and is not maintained afterwards —
`measurements.md` says so in its own header, and so does each section inside it.

`nn-xtb.md` and `measurements.md` are merged documents: nine separate files in
v0.6.0 that nobody could navigate. Their contents are unchanged, one `##`
section per original file.

## Two things worth knowing before you trust a number here

**Measurement.** This machine normally has a live NN training run and several
`cargo` builds competing for the same 16 hardware threads, so absolute wall
times drift by roughly a factor of two between quiet and busy periods. Every
performance claim in these documents is a RELATIVE before/after measured
back-to-back, with an unchanged control scope quoted alongside it. A comparison
without a control has been wrong here before: one run read as a 3× regression
while the untouched half of the same table had moved 76%.

**Scope.** Where a later measurement overturned an earlier conclusion, the
earlier one is kept with the refutation next to it — the rejected hypotheses
are the most reusable part of these documents, because they are the ones a
reader would otherwise try again.
