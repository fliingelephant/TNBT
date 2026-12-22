# Open quantum dynamics

Two [Harbor](https://github.com/harbor-framework/harbor) tasks for numerical algorithm design. The entrant gets a physical model, an observable and a budget. It chooses the state representation, integration scheme and approximations. The verifier measures how much of a trajectory stays accurate and what it costs to produce.

| Task | Main instances | Required output | Error scale |
| --- | --- | --- | --- |
| [FMO transfer](fmo-transfer/instruction.md) | Seven sites at 77 K and 300 K | Seven populations every 1 fs through 1 ps | One unit of population |
| [QD superradiance](qd-superradiance/instruction.md) | 4, 8 and 12 dots at 4 K, lifetime 50 ps | Total emission averaged over each 0.5 ps bin through 28 ps | Continuous phonon-free Dicke peak for that N |

The **1%** score uses the largest absolute component error divided by the case scale. The first violation ends the valid prefix. For example, an FMO run with its first miss at 311 fs has Reach 310 fs even if every remaining sample passes.

## Quick start

Python 3.12, CPU JAX and NumPy suffice for local trials. Run these commands in this directory.

```sh
./bench cases
./bench try fmo-transfer/starter.py --case fmo77 --t-max 200
./bench try qd-superradiance/starter.py --case qd12 --t-max 5
./bench history
./bench score qd-superradiance/solver.py --task qd-superradiance --report .runs/qd/report.json
```

Build the standalone Harbor packages from the project checkout. The script includes the TNBT library with the FMO example solution only. Competitors get the model and a small starter in the task image. Note that the bundled `qd-superradiance/solver.py` example uses a permutation-invariant polaron expansion (`~2.7e-7` TFLOPs on `qd12`) as a fast harness smoke baseline rather than the general $2^N$-space TNBT operator comb benchmarked in the paper.

```sh
python3 build.py
uvx --from harbor==0.28.0 harbor run -p ../../output/quantum-bench/tasks -a oracle --n-concurrent 1
```

An existing release already contains both ready-to-run task directories. Each has an instruction, a resource configuration, a Docker environment, an example solution and a private verification step. The two tasks have separate rankings. A single average across FMO and QD can hide distinct algorithms and cost scales.

## Offline results viewer

Generate a local page from one or more verifier reports. Use the same label to group the two tasks for a solver. The case selector and work slider use the stored output grid. A comparison table ranks complete submissions by total cost. The viewer accepts public cases from this checkout. Add the matching public metadata and regenerate the page when a family changes.

```sh
python3 report/render.py --out results.html "Worked example=path/to/fmo/report.json" "Worked example=path/to/qd/report.json"
```

## Submission contract

```python
def solve(case, budget, emit):
    # Build the solver from the physical input.
    # Call emit(t, values) at each requested time.
    ...
```

The solver receives a dictionary, a scalar FLOP limit and a callback. FMO starts at t = 0. QD starts at the first right bin edge. The integration grid is free. Interpolation and observable extraction count toward the cost. Use JAX functions wrapped in `jax.jit` for the numerical work. The runner meters the executed calls, including numerical setup. It starts a clean process per instance. See the [protocol](common/protocol.md) and [FLOP model](flops.py).

**Development and scoring have separate limits.** The default task gives the agent two hours on four CPU cores with 6 GiB of RAM. Agents decide how to spend that time across short tests, comparisons and longer runs. The feedback service returns summary errors and work. `bench history` lists trial costs. The research log covers the work submitted to that service. It cannot measure arbitrary exploratory commands.

Only Python sources transfer to the clean verifier. Each final case has 50 trillion FLOPs and a 20-minute wall limit. The solver must regenerate numerical guides and precomputations. Code may specialize to these fixed problems. Hardcoded or fitted target trajectories and bypassing the meter are outside the contract.

## How to read a result

1. Compare mean **Reach / duration** within one task. Longer accurate prefixes win.
2. When every case passes, compare the total work to the last required output. Lower wins. Accuracy beyond the threshold carries no bonus.
3. Use the 2% and 5% rows to study the accuracy tradeoff. The JSON records cumulative work per emission. Replaying a smaller budget gives an exact prefix of that recorded run. A solver that adapts its settings to the budget needs a fresh run.

The default scalar Harbor reward is 0.9 × mean fractional Reach on incomplete tasks. A complete task scores `1 - 0.1 / (1 + log10(total budget / total work))`. The raw costs remain available in the verifier report. CPU JAX versions, compiler settings and backend-specific primitives can change metered work. No adversarial integrity guarantee is assumed for a submitted Python program.

## References and extensions

[Reference checks](REFERENCES.md) identify the scoring arrays, published comparisons and the limits of interpretation. The numerical targets ship as plain JSON and never enter the solver arguments. The public pilot uses no hidden instances. QD additionally supports diagnostic trials at N = 16, 20, 24, 30, 32 and 40. The available method and resolution checks vary with size.

To add another physical instance, place matching JSON files in `cases/` and `references/`. A case specifies its task, title, time unit, grid spacing, first index (0 for point samples or 1 for intervals), final time, real output shape, positive error scale, tolerances, primary tolerance, FLOP budget, ranking flag and arbitrary physical inputs. The target is a time-ordered array of that shape. A per-channel error scale can broadcast across the output. Each instance starts its own budget. The runtime and grader contain no FMO or QD equations.

For a new family, add a sibling directory with `task.toml`, `instruction.md`, `MODEL.md`, `starter.py` and `solver.py`. The builder discovers it from its TOML file. Use the [optional heldout directory](heldout/README.md) for unpublished instances. It is absent from the agent image. Rebuild into a fresh directory if the list of instances changes.

`freeze.py` is a maintainer tool for deliberate updates from the original research archives. No archive, HPC account or paper checkout is needed to run the packaged tasks. The offline results page can read a new `report.json` with **Open report**. All numerical data stay local.
