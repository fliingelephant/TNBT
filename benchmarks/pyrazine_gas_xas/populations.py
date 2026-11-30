"""Impulsive vacuum ML-MCTDH population control on the published vertex grids."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from tnbt.checkpoint import OpticalCheckpoint
from tnbt.vibronic import VibronicHamiltonian, bond_ranks, electronic_density, product_state
from .model import DATA, SOURCES, TREE_ORDER, V, build_model, primitive_dimensions, rows


def population_scores(times, populations):
    source = rows("freibert_impulsive_MLMCTDH_populations.tsv")
    scores = {}
    for j in range(4):
        label = f"S{j + 1}"
        points = [(float(r["delay_fs"]), float(r["population_vector_vertex"])) for r in source
                  if r["valence_label"] == label and float(r["delay_fs"]) <= times[-1] + 1.e-10]
        t, y = np.asarray(points).T
        delta = np.interp(t, times, populations[:, j]) - y
        scores[label] = dict(n=len(t), rms=float(np.sqrt(delta @ delta / len(delta))),
                             max_abs=float(np.max(np.abs(delta))),
                             max_abs_at_fs=float(t[np.argmax(np.abs(delta))]))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=SOURCES, default="literal")
    parser.add_argument("--modes", default="tree", help="tree, natural, or comma-separated operator indices")
    parser.add_argument("--dimensions", help="One dimension for all modes, or one dimension per selected mode")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--rank", type=int, default=32)
    budget.add_argument("--bond-ranks", dest="rank", type=lambda s: tuple(map(int, s.split(","))),
                        help="Comma-separated caps before successive modes, starting at the electronic bond.")
    parser.add_argument("--dt", type=float, default=.25)
    parser.add_argument("--tmax", type=float, default=200.)
    parser.add_argument("--grid-scale", type=float, default=1.)
    parser.add_argument("--dim-cap", type=int)
    parser.add_argument("--expansion", type=int, default=4)
    parser.add_argument("--krylov", type=int, default=8)
    parser.add_argument("--method", choices=("one-site", "two-site"), default="one-site")
    parser.add_argument("--checkpoint-stride", type=int, default=20)
    args = parser.parse_args()
    if not jax.config.x64_enabled:
        raise RuntimeError("The pyrazine benchmark requires JAX x64.")
    if args.dt <= 0:
        raise ValueError("The time step must be positive.")
    steps = int(round(args.tmax / args.dt))
    if args.tmax < 0 or not np.isclose(steps * args.dt, args.tmax):
        raise ValueError("The final time must be a nonnegative integer multiple of the step.")
    if args.checkpoint_stride < 1:
        raise ValueError("The checkpoint interval must be positive.")
    modes = TREE_ORDER if args.modes == "tree" else (
        tuple(range(1, 25)) if args.modes == "natural" else tuple(map(int, args.modes.split(","))))
    caps = bond_ranks(args.rank, len(modes))
    args.rank = caps[0] if len(set(caps)) == 1 else caps
    if args.dimensions:
        dimensions = tuple(map(int, args.dimensions.split(",")))
        dimensions = dimensions * len(modes) if len(dimensions) == 1 else dimensions
    else:
        dimensions = primitive_dimensions(modes, args.grid_scale, args.dim_cap)
    m = build_model(args.variant, modes=modes, dimensions=dimensions, temperature=0.)
    offset = np.mean(np.diag(m.operator.electronic.real)[list(V)]) + np.sum(m.frequencies) / 2
    h = VibronicHamiltonian(*m.block(V, shift=offset))
    dipole = m.pump[:, 1:, 0].sum(axis=0)
    state = product_state(dipole / np.linalg.norm(dipole), m.thermal)
    options = dict(variant=args.variant, modes=list(m.modes), dimensions=list(dimensions),
                   rank=args.rank, step_fs=args.dt, method=args.method, expansion=args.expansion,
                   krylov=args.krylov, energy_origin_eV=float(offset),
                   source_sha256=hashlib.sha256((DATA / SOURCES[args.variant]).read_bytes()).hexdigest())
    checkpoint = OpticalCheckpoint(args.output.with_suffix(".npz"), json.dumps(options, sort_keys=True))
    with checkpoint.locked():
        previous = checkpoint.load(array=jnp.asarray)
        if previous is None:
            populations = [np.diag(np.asarray(electronic_density(state))).real.tolist()]
            step_times = []
        else:
            state, populations, step_times = previous
        if steps < len(populations) - 1:
            raise ValueError("The checkpoint extends beyond the requested final time.")
        for k in range(len(populations), steps + 1):
            start = time.perf_counter()
            state = h.step(state, args.dt, args.rank, expansion=args.expansion,
                           krylov=args.krylov, method=args.method)
            p = np.diag(np.asarray(electronic_density(state))).real
            if not np.isfinite(p).all():
                raise FloatingPointError(f"Nonfinite populations at step {k}.")
            populations.append(p.tolist())
            step_times.append(time.perf_counter() - start)
            if k % args.checkpoint_stride == 0 or k == steps:
                checkpoint.save((state, populations, step_times))
                print(f"step={k}/{steps} delay_fs={k * args.dt:g} norm={p.sum():.10g}", flush=True)
        times = args.dt * np.arange(len(populations))
        p = np.asarray(populations)
        device = jax.devices()[0]
        stats = device.memory_stats() or {}
        result = dict(options, delay_fs=times.tolist(), populations=populations,
                      max_norm_error=float(np.abs(p.sum(axis=1) - 1.).max()),
                      published_scores=population_scores(times, p),
                      rank_profile=[int(a.shape[-1]) for a in state[:-1]],
                      step_seconds=step_times, device=str(device.device_kind), dtype=str(state[0].dtype),
                      peak_device_bytes=stats.get("peak_bytes_in_use"))
        tmp = args.output.with_suffix(".json.partial")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(args.output)
        print(json.dumps(result["published_scores"]), flush=True)


if __name__ == "__main__":
    main()
