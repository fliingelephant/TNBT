"""Execute a submission in a fresh Python process with public inputs only."""
import json
import math
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flops

case = json.load(sys.stdin)
budget = case.pop("budget")
jax.config.update("jax_enable_x64", True)
flops.install(budget)
solver = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(solver.parent))
report = sys.stdout
first = case["first_index"]
last = round(case["t_max"] / case["dt_out"])
shape = tuple(case["shape"])
index = first


def emit(t, observable):
    global index
    expected = index * case["dt_out"]
    if index > last or not math.isclose(float(t), expected, abs_tol=1e-8, rel_tol=1e-9):
        raise ValueError(f"Expected t={expected:g} {case['unit']} in order, got {t!r}.")
    y = np.asarray(observable)
    if y.shape != shape or y.dtype.kind not in "iuf" or not np.isfinite(y).all():
        raise ValueError(f"At t={expected:g}, emit finite real data of shape {shape}, got {y.shape} {y.dtype}.")
    print(json.dumps([expected, y.tolist(), flops.total()], allow_nan=False), file=report, flush=True)
    index += 1


with redirect_stdout(sys.stderr):
    try:
        runpy.run_path(str(solver))["solve"](case, budget, emit)
        status = "complete" if index > last else "stopped"
    except flops.BudgetReached:
        status = "budget"
    finally:
        print(json.dumps({"flops": flops.total(), "unpriced": sorted(flops.UNKNOWN)}), file=report)
    print(json.dumps({"status": status}), file=report)
