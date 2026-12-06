# tnbt-refactor project instructions (Consolidation)

This repository is in **Consolidation** mode (hardening, benchmarking, and publication).

## Code and verification

- **Correctness over speed; prove production-matched equivalence.**
  - Never treat an optimization or refactor as lossless based only on unit tests or degenerate cases (e.g., toy problem sizes, single-item batches, single-step/zero-evolution slices, or unresumed runs).
  - Before scaling up compute, verify outputs against the unoptimized reference on a production-matched matrix that exercises every active code path (full multi-step/multi-axis execution, real batching/sharding, target hardware shapes/precision, and checkpoint/resume).
  - If outputs differ above machine precision, isolate and explain the exact cause (real bug vs. floating-point order or randomized-algorithm variance) before proceeding. Never rationalize unexplained drift.

## Root-cause debugging (shrink complexity in time and space)

- **Understand before touching:** Never edit on a guess. Trace the failure to its exact mechanism and ask *why the invalid state was representable at all* before writing code.
- **Zoom out in space (system & algorithm, not the crash site):** Treat a local failure as one projection of a wider representation or algorithmic mismatch. Map all sibling call sites, modes, and regimes sharing that assumption, and fix the contract or data representation once at the layer that owns it.
- **Decrease entropy over time (shrink the state space):** Remove the wrong assumption so the entire bug class becomes structurally impossible—never paper over it with special cases, guards, dual paths, or empirical multipliers.
- **Stop-sign test:** If your fix adds a new branch, magic constant, or fallback instead of simplifying the abstraction and leaving the codebase slimmer, treat that as proof you have not found the root cause yet and look one layer deeper.

## Large-scale execution and resource discipline

- **Active inspection, never pretend-monitoring:** Do not just poll `RUNNING`. As soon as the first shard, step, or checkpoint lands, inspect actual outputs, invariants, per-stage timing, memory/utilization, and hot-path code before scaling up.
- **Resumable, stop-anytime pipelines and free telemetry:** Keep long runs atomic, resumable, and prefix/shard-complete on the full target scope, and record free diagnostics and cost breakdowns (startup/compile vs. compute time, peak VRAM/RSS, exact FLOPs/cost) along the way.
- **Qualify before scaling and balance tiers:** Measure real quality, throughput, memory headroom, and unit cost on a production-matched slice first, then balance standard and priority tiers dynamically to optimize spend and turnaround.
