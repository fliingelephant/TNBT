"""Assemble portable Harbor tasks from frozen public data and optional private cases."""
import argparse
import json
from pathlib import Path
import shutil
import tomllib

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def assemble(out, heldout=None):
    tasks = {p.parent.name: p for p in HERE.glob("*/task.toml")}
    for task, spec in tasks.items():
        src = spec.parent
        dest = out / task
        env = dest / "environment"
        runtime = env / "runtime"
        sol = dest / "solution/submission"
        if (dest/"tests/heldout").exists():
            raise ValueError("Use a fresh output directory for a new private evaluation.")
        for d in (runtime/"cases", env/"feedback", dest/"tests", sol):
            d.mkdir(parents=True, exist_ok=True)
        for name in ("instruction.md", "task.toml"):
            shutil.copy2(src/name, dest/name)
        config = tomllib.loads(spec.read_text())
        shutil.copy2(HERE/"common/Dockerfile", env/"Dockerfile")
        shutil.copy2(HERE/"common/test.sh", dest/"tests/test.sh")
        shutil.copy2(HERE/"common/solve.sh", dest/"solution/solve.sh")
        shutil.copy2(src/"solver.py", sol/"solver.py")
        for package in config["metadata"].get("solution_sources", []):
            for f in (REPO/package).rglob("*.py"):
                target = sol / f.relative_to(REPO)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)
        shutil.copy2(src/"starter.py", env/"starter.py")
        (env/"MODEL.md").write_text((src/"MODEL.md").read_text() + (HERE/"common/protocol.md").read_text())
        for name in ("bench", "worker.py", "flops.py", "grade.py"):
            shutil.copy2(HERE/name, runtime/name)

    ids = set()
    for folder in ([HERE, heldout] if heldout else [HERE]):
        private = folder != HERE
        for f in sorted((folder/"cases").glob("*.json")):
            c = json.loads(f.read_text())
            if c["id"] != f.stem or f.stem in ids or c["task"] not in tasks:
                raise ValueError(f"Inconsistent case ID or task in {f}")
            ids.add(f.stem)
            ref = folder/"references"/f.name
            y = np.asarray(json.loads(ref.read_text()), dtype=float)
            times = c["t_max"]/c["dt_out"]
            scale = np.asarray(c["error_scale"])
            if (not np.isclose(times, round(times)) or not np.isfinite(y).all()
                    or y.shape != (round(times)+1-c["first_index"], *c["shape"])
                    or np.broadcast_shapes(scale.shape, tuple(c["shape"])) != tuple(c["shape"])
                    or not np.all(np.isfinite(scale) & (scale > 0))
                    or c["eps"] not in c["tolerances"] or c["budget"] <= 0):
                raise ValueError(f"Invalid grid, targets, scale or budget for {f.stem}")
            dest = out/c["task"]
            if private:
                inputs = dest/"tests/heldout/cases"
                targets = dest/"tests/heldout/references"
                inputs.mkdir(parents=True, exist_ok=True)
                targets.mkdir(parents=True, exist_ok=True)
            else:
                inputs = dest/"environment/runtime/cases"
                targets = dest/"environment/feedback"
            shutil.copy2(f, inputs/f.name)
            shutil.copy2(ref, targets/f.name)
    for task in tasks:
        files = sorted((out/task/"environment/runtime/cases").glob("*.json"))
        if not any(json.loads(p.read_text())["ranked"] for p in files):
            raise ValueError(f"Missing public scoring cases for {task}")
        print(out/task, " | ", ", ".join(f.stem for f in files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO/"output/quantum-bench/tasks")
    parser.add_argument("--heldout", type=Path, help="Private cases/ and references/ for the verifier only")
    args = parser.parse_args()
    assemble(args.out, args.heldout)
