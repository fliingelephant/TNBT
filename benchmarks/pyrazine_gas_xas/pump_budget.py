"""Attribute the four-mode order-two trace defect to individual production updates."""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import vibronic
from tnbt.checkpoint import OpticalCheckpoint
from tnbt.vibronic import electronic_apply, inner, product_state
from tnbt.vibronic_response import GaussianPump, PumpHierarchy, order_statistics
from .model import G, GV, HBAR, V, build_model
from .score import DELAYS


@jax.jit
def statistics(orders, moment):
    g, e, h = orders
    source = electronic_apply(g, moment)
    return jnp.array([jnp.vdot(e[0], e[0]).real if e is not None else 0.,
                      2*inner(g, h).real if h is not None else 0.,
                      inner(e, source) if e is not None else 0., jnp.vdot(source[0], source[0]).real])


@jax.jit
def loss(center, bond, iso, weight):
    matrix = center.reshape(center.shape[0], -1)
    residual = matrix - bond @ iso.reshape(len(iso), -1)
    singular = jnp.linalg.svd(matrix, compute_uv=False)
    optimal = jnp.sum(singular[len(iso):]**2)
    if weight is None:
        weighted_loss = measured = 0.
    else:
        weighted_loss = jnp.linalg.norm(residual @ weight.conj().T)**2
        measured = jnp.linalg.norm(matrix @ weight.conj().T)**2
    return jnp.array([jnp.vdot(residual, residual).real, optimal, weighted_loss, measured])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reduced", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--case", type=int, choices=range(8),
                        default=int(os.environ.get("SLURM_PROCID", 0)), help="Three fitted guides and SVD, each for x and y.")
    args = parser.parse_args()
    method, guide_dir = (("svd4", None), ("bt4", "guides4"), ("bt4-half", "guides4-half"),
                         ("bt4-quarter", "guides4-quarter"))[args.case // 2]
    axis = "xy"[args.case % 2]
    with np.load(args.reduced / method / f"probe-{axis}-x-c1-t0.npz") as data:
        settings = json.loads(str(data["settings"]))
    model = build_model(settings["variant"], modes=settings["modes"], dimensions=settings["dimensions"],
                        temperature=settings["temperature"], thermal_tail=settings["thermal_tail"])
    pulse = GaussianPump(settings["pump_eV"], settings["pump_fwhm_fs"], settings["intensity_W_cm2"])
    pump = PumpHierarchy.from_manifolds(model.block(GV), G, V, model.pump["xy".index(axis)], pulse)
    rank, dt, start = (settings[key] for key in ("rank", "dt", "start_fs"))
    options = {key: settings[key] for key in ("expansion", "krylov", "method")}
    guide = (None,) * 3
    if guide_dir:
        file = args.reduced / guide_dir / f"guides-{axis}.npz"
        with np.load(file) as archive:
            _, identity, _ = json.loads(str(archive["manifest"]))
        guide = OpticalCheckpoint(file, identity).load(array=jax.device_put)["valence"]
    state = (product_state([1.], model.thermal), None, None)
    current = statistics(state, pump.moment)
    cumulative = np.zeros(4)
    output = {}
    discrepancies = []
    records, cuts = [], []
    by_mode = np.zeros((len(model.modes), 4))
    right_split = vibronic._right_split

    def record_cut(center, cap, weight):
        bond, iso = right_split(center, cap, weight)
        cuts.append(loss(center, bond, iso, weight))
        return bond, iso

    for k in range(round((DELAYS[-1] - start)/dt)):
        t = start + k*dt
        first = pump.kick(state, t, dt/2, rank, guide)
        ground = pump.ground.step(first[0], dt, rank, guide=guide[0], **options)
        with patch.object(vibronic, "_right_split", record_cut):
            excited = pump.excited.step(first[1], dt, rank, guide=guide[1], **options)
        second = pump.ground.step(first[2], dt, rank, guide=guide[2], **options)
        free = (ground, excited, second)
        state = pump.kick(free, t+dt, dt/2, rank, guide)
        a, b, c = (statistics(s, pump.moment) for s in (first, free, state))
        records.append((current, a, b, c))
        current = c
        delay = t+dt
        if delay not in DELAYS:
            continue
        before, first, free, last = np.asarray(jax.device_get(records)).transpose(1, 0, 2)
        times = delay - dt*np.arange(len(records), 0, -1)
        # Each exact half-kick adds q to the excited norm and -q to the signed ground correction.
        # A free substep preserves both. Omit roundoff in neither budget.
        free_change = (free[:, :2] - first[:, :2]).real.sum(axis=0)
        kick_change = np.zeros(2)
        for old, new, at in ((before, first, times), (free, last, times+dt)):
            up = .5j * dt/HBAR * pulse.coupling(at)
            q = 2*(up * old[:, 2]).real + abs(up)**2 * old[:, 3].real
            kick_change += (new[:, :2] - old[:, :2]).real.sum(axis=0) + np.array([-q.sum(), q.sum()])
        cumulative += np.r_[free_change, kick_change]
        # Return cuts run from the last mode towards the electronic site.
        by_mode += np.asarray(jax.device_get(cuts)).reshape(len(records), len(model.modes), 4).sum(axis=0)[::-1]
        np.testing.assert_allclose(by_mode[:, 0].sum(), -cumulative[0], rtol=1e-7, atol=2e-13)
        orders = order_statistics(state, 4)
        trace = float(orders[1:].sum())
        np.testing.assert_allclose(cumulative.sum(), trace, rtol=1e-9, atol=1e-14)
        with np.load(args.reduced / method / f"probe-{axis}-x-c1-t{delay:g}.npz") as saved:
            expected = np.r_[saved["excited_populations"], saved["ground_order_two"]]
        discrepancies.append(float(np.max(np.abs(orders[1:] - expected))))
        output[str(int(delay))] = dict(excited=orders[1:5].tolist(), ground=float(orders[5]), trace=trace,
                                      free_excited=cumulative[0], free_ground=cumulative[1],
                                      kick_excited=cumulative[2], kick_ground=cumulative[3],
                                      free_cut_loss=by_mode[:, 0].tolist(),
                                      optimal_svd_loss_on_same_centers=by_mode[:, 1].tolist(),
                                      relative_action_loss=float(np.sqrt(by_mode[:, 2].sum()/by_mode[:, 3].sum()))
                                      if guide_dir else None)
        records.clear()
        cuts.clear()

    report = dict(pump=axis, method=method, modes=model.modes, maximum_archived_order_difference=max(discrepancies),
                  delays=output)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"{method}-{axis}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(method, axis, max(discrepancies), output["90"], flush=True)


if __name__ == "__main__":
    main()
