"""CCTEMPO with an adjoint guide and 1 fs population readout."""
from math import ceil

import jax
import jax.numpy as jnp
import numpy as np

from tnbt.cctempo import CCTEMPO, SingleExcitation


def solve(case, budget, emit):
    dt = 8.
    count = round(dt / case["dt_out"])
    system = SingleExcitation(np.asarray(case["hamiltonian"]), np.asarray(case["rho0"]))
    bath = {k: np.asarray(v) for k, v in case["bath"].items()}
    sim = CCTEMPO(system, bath, step_fs=dt, t_max_fs=dt * ceil(case["t_max"] / dt))
    guide = sim.observability(
        guide_lags=list(range(1, min(sim.steps, 31) + 1, 2)),
        shadows=2, seed=0, dual_arm_rank=6, dual_back_rank=4,
        bundle_rank=16, backbone_bundle_rank=16,
    )

    @jax.jit
    def dense(previous, current, h):
        # Site-projector couplings commute with population. Its derivative
        # depends only on the electronic coherence at the same instant.
        rho = jnp.stack((previous, current))
        slope = 2 * dt * 1.8836515661233488e-4 * jnp.einsum("ij,bji->bi", h, rho.imag)
        left, right = jnp.diagonal(rho.real, axis1=1, axis2=2)
        s = jnp.arange(1, count + 1)[:, None] / count
        u = 1 - s
        return (u*u*(1+2*s)*left + s*s*(1+2*u)*right
                + s*u*(u*slope[0] - s*slope[1]))

    h = jnp.asarray(system.hamiltonian)
    previous = None

    def readout(t, rho):
        nonlocal previous
        if t == 0:
            emit(0., rho.diagonal().real)
        else:
            values = np.asarray(dense(previous, rho, h))
            for i, p in enumerate(values, start=1):
                time = t - dt + i * case["dt_out"]
                if time <= case["t_max"]:
                    emit(time, p)
        previous = rho

    sim.evolve(arm_rank=6, back_rank=6, observability="full", guide=guide, emit=readout)
