"""Scientific scoring invariants and the public/private case boundary."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))
from build import assemble
from grade import reward, score


def test_reach_uses_a_prefix_and_the_worst_observable():
    c = dict(id="independent", dt_out=2., t_max=6., unit="s", first_index=0,
             shape=[2], eps=.01, tolerances=[.05, .01], error_scale=[1., 2.], budget=30)
    ref = [[0., 0.]] * 4
    rows = [(0, [0,0], 0), (2, [0,.02], 9), (4, [0,.03], 18), (6, [0,0], 27)]
    a = score(c, rows, 27, "complete", ref)
    assert (a["reach"], a["flops_at_reach"], a["first_error_time"]) == (2., 9, 4.)
    assert a["tiers"][0]["reach"] == 6.
    assert score(dict(c,budget=8), rows, 9, "budget", ref)["reach"] == 0
    assert score(c, rows[:2]+rows[3:], 27, "complete", ref)["reach"] == 2.
    assert score(c, [(t,y,0) for t,y,_ in rows], 0, "complete", ref)["reach"] == 0


def test_completion_precedes_economy():
    fast = dict(reach=1000., t_max=1000., budget=100., flops_at_reach=10., max_error=.009)
    accurate = dict(fast, flops_at_reach=100., max_error=.006)
    almost = dict(fast, reach=999.)
    assert reward([fast]) > reward([accurate]) > reward([almost])
    assert reward([fast]) == reward([dict(fast, max_error=.001)])
    assert reward([fast,almost]) < reward([accurate,accurate])


def test_fixed_inputs_and_references():
    for f in (HOME/"cases").glob("*.json"):
        c = json.loads(f.read_text())
        y = np.asarray(json.loads((HOME/"references"/f.name).read_text()))
        if c["task"] == "fmo-transfer":
            np.testing.assert_allclose(y[0], np.diag(c["rho0"]), atol=1e-12)
            np.testing.assert_allclose(y.sum(axis=1), 1, atol=1e-8)
            assert y.shape == (1001,7)
        elif c["task"] == "qd-superradiance":
            assert np.all(y > 0)
            assert y.sum() * c["dt_out"] < c["n_sites"]
            if c["id"] == "qd12":
                assert len(y) == 56
                assert y.max()/c["error_scale"] == pytest.approx(.8953443235, abs=1e-9)


def test_private_case_and_online_budget(tmp_path):
    private = tmp_path/"heldout"
    for d in ("cases", "references"):
        (private/d).mkdir(parents=True)
    case = json.loads((HOME/"cases/qd4.json").read_text())
    case.update(id="private-check", t_max=1.)
    (private/"cases/private-check.json").write_text(json.dumps(case))
    (private/"references/private-check.json").write_text("[0.0, 0.0]")
    dest = tmp_path/"tasks"
    assemble(dest, private)
    task = dest/"qd-superradiance"
    assert (task/"tests/heldout/cases/private-check.json").exists()
    assert not list((task/"environment").rglob("*private-check*"))
    listing = subprocess.check_output([sys.executable, HOME/"bench", "cases"], text=True)
    assert case["id"] not in listing
    # Measure exact two-bin cost on the active JAX version, then verify the next step is rejected before dispatch.
    probe = tmp_path/"probe.json"
    subprocess.run([sys.executable, HOME/"bench", "try", HOME/"qd-superradiance/solver.py",
                    "--case", "qd12", "--budget", "50000", "--report", probe], check=True)
    c_flops = json.loads(probe.read_text())["cases"][0]["cumulative_flops"]
    assert len(c_flops) >= 3 and c_flops[1] < c_flops[2]
    budget2 = int(round(c_flops[1]))
    f = tmp_path/"report.json"
    subprocess.run([sys.executable, HOME/"bench", "try", HOME/"qd-superradiance/solver.py",
                    "--case", "qd12", "--budget", str(budget2), "--report", f], check=True)
    r = json.loads(f.read_text())["cases"][0]
    assert (r["status"], r["samples"], r["reach"]) == ("budget", 2, 1.)
    assert r["flops"] == r["flops_at_reach"] == budget2
