
## Development and scoring

Use `bench try solver.py --case NAME --t-max T --budget B` to test a shorter window or a different work cap. The time must land on the output grid. The runner starts a clean process for every case. A process has a 20-minute wall limit including compilation. The numerical budget is independent of wall time.

The FLOP model counts each executed JIT call by its traced JAX operations, including setup. A real dot product of length k costs 2k, a complex dot product 8k. Matrix factorizations use dense cost models. Array motion and compilation are free. Use fixed-length `lax.scan` or an outer Python loop for iteration. The meter cannot price data-dependent `lax.while_loop`. Trial reports list unpriced primitives. Avoid callbacks and external numerical kernels. You can read the full rules in `/opt/bench/flops.py`.

At each emission the runner records cumulative work. Computing an entire trajectory in one JIT call pays its full cost before the first sample. A call that would exceed the cap stops the run before that call. Emit valid samples immediately. A skipped, nonfinite or malformed output ends the prefix. Work on development trials does not carry over. A trajectory with no metered work earns zero.

For each scored case let R be the duration of the passing prefix divided by the full duration. Until every case passes, Harbor reward is 0.9 times the mean R. Once every case passes, let B be the sum of the case budgets and F the sum of the work used to reach each final sample. Reward is `1 − 0.1 / (1 + log10(B / F))`. Thus completing the record takes priority, and each tenfold reduction in work improves the score. The report lists raw Reach and FLOPs for each case.
