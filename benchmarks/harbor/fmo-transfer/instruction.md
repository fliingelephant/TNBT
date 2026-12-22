# How far can you track an excitation in FMO?

A short laser pulse puts one excitation in a seven-pigment protein. Each pigment couples to its own structured vibrational environment. Develop an efficient solver for the population of each pigment over the first picosecond. The same submission must handle 77 K and 300 K.

## Plan your experiments

You have two separate budgets.

1. **Development.** The default Harbor allocation is two hours on four CPU cores with 6 GiB RAM. Decide which short trials are worth running, when to increase the horizon and when to reserve time for a full run. Use `bench history` to review your trials.
2. **Scoring.** Each case starts with a fresh 50 trillion FLOPs. Trials do not spend these FLOPs. The verifier copies only Python source into a clean environment. The final run must compute its own guides, tables and other numerical preparations from scratch. You can keep algorithm choices and tuned parameters in your code.

## Deliverable

Write `/app/solver.py`. It must define `solve(case, budget, emit)`. You may add Python modules under `/app`. Read `/app/MODEL.md` for the dynamical equations, preparation and units. The two JSON inputs in `/app/cases` contain all physical parameters.

- `case` is a dictionary. Its time unit is fs. The solver chooses its own integration steps.
- `budget` is the FLOP limit for this case. The default is 50 trillion, including setup.
- Call `emit(t, populations)` at 0, 1, 2, ... through `case["t_max"]` (1000 fs for scoring). Supply a finite real vector of length seven in site order. Score all 1001 points. You may reconstruct substeps from your numerical solution. Include their cost. Each entry is the probability of finding the excitation at that site.

Use any physical approximation or numerical method. Put numerical work, including precomputation, in JAX functions decorated with `jax.jit`. The runner enables 64-bit arithmetic on CPU and meters each compiled call. Python can control the algorithm and assemble static indices. Compute your answer from the case. Do not store or fit target trajectories, recover the private reference, or bypass the meter.

## Try an idea

```sh
bench cases
bench try starter.py --case fmo77 --t-max 200
bench try solver.py --case fmo300
```

The starter evolves the isolated electronic system. Replace or extend it. Trials give error and work summaries. The verifier reports the total work of these trials separately.

## Ranking

At each time we take the largest absolute population error over the seven sites. The limit is 0.01 (one percentage point). Reach ends at the last consecutive valid sample before a miss or budget exhaustion. Later recovery cannot restore lost time. Emit incrementally for partial credit.

Maximize mean fractional Reach across both temperatures. If both trajectories pass in full, minimize their combined FLOPs. A smaller error below the limit earns no extra credit. The 5% and 2% rows are diagnostic. See `MODEL.md` for the exact reward.
