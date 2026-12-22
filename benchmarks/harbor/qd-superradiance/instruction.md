# Predict a collective emission burst

Fully excited quantum dots emit into the same waveguide. Coherent radiation speeds up emission. Independent acoustic phonons disturb that coherence. Develop an efficient solver for the entire emission waveform at 4 K. Use one submission for arrays of 4, 8 and 12 dots.

## Plan your experiments

You have two separate budgets.

1. **Development.** The default Harbor allocation is two hours on four CPU cores with 6 GiB RAM. Decide which short trials are worth running, when to increase the horizon and when to reserve time for a full run. Use `bench history` to review your trials.
2. **Scoring.** Each case starts with a fresh 50 trillion FLOPs. Trials do not spend these FLOPs. The verifier copies only Python source into a clean environment. The final run must compute its own guides, tables and other numerical preparations from scratch. You can keep algorithm choices and tuned parameters in your code.

## Deliverable

Write `/app/solver.py` defining `solve(case, budget, emit)`. You may add Python modules under `/app`. Read `/app/MODEL.md` for the generator, phonon spectrum, constants and units. The physical inputs are in `/app/cases`.

- `case` is a dictionary. Its time unit is ps. You choose the internal steps.
- `budget` is the FLOP limit for this case. The default is 50 trillion, including setup.
- Call `emit(t, intensity)` in order at **right edges** 0.5, 1.0, ... through `case["t_max"]` (28 ps for scoring). Emit one finite real scalar in photons per ps, averaged over the preceding bin. The first value covers [0, 0.5] ps. Skip t = 0.
- For example, if your solver tracks total excitation number, divide its decrease over the bin by the bin width. Use the total over all dots. The scorer handles normalization.

Use any physical approximation or numerical method. Put numerical work, including precomputation, in JAX functions decorated with `jax.jit`. The runner enables 64-bit arithmetic on CPU and meters each compiled call. Python can control the algorithm and assemble static indices. Compute your answer from the case. Do not store or fit target trajectories, recover the private reference, or bypass the meter.

## Try an idea

```sh
bench cases
bench try starter.py --case qd4 --t-max 5
bench try solver.py --case qd12
```

The starter treats each dot as an independent emitter. Replace or extend it. Trials give error and work summaries. The verifier reports the total work of these trials separately. Larger arrays are available for diagnostics. Their grids differ, so read `case["dt_out"]`.

## Ranking

The tolerance is 1% of the peak emission rate of an ideal phonon-free Dicke ladder of the same size. Reach ends at the last consecutive valid bin before a miss or budget exhaustion. Later recovery cannot restore lost time. Emit incrementally for partial credit.

Maximize mean fractional Reach across the three scored sizes. If all three pass in full, minimize their combined FLOPs. A smaller error below the limit earns no extra credit. The 5% and 2% rows are diagnostic. See `MODEL.md` for the exact reward.
