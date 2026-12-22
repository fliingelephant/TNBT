"""Permutation-invariant polaron expansion for collective emission."""

from math import comb

import jax
import jax.numpy as jnp


def solve(case, budget, emit):
    n = case["n_sites"]
    dt = case["dt_out"]
    steps = round(case["t_max"] / dt)
    # k excitons on each side of the density matrix, q on the ket alone.
    states = [(k, q) for q in range(n // 2 + 1) for k in range(q, n - q + 1)]
    index = {state: i for i, state in enumerate(states)}
    shifts = [(0, -1), (0, 1), (1, 0), (1, -1), (1, 1)]
    # Every absent source has zero coefficient.
    src = [[index.get((k + dk, q + dq), 0) for k, q in states] for dk, dq in shifts]

    @jax.jit
    def prepare(p, temp, lifetime):
        # Thermal displacement spectrum J(w) coth(hbar w / 2 k_B T) / w^2.
        hbar, kb, ev = 1.054571817e-34, 1.380649e-23, 1.602176634e-19
        dw = 10e12 / 32
        w = (jnp.arange(32) + 0.5) * dw
        u = (w / (2 * p["c_s"])) ** 2
        form = ev * (p["D_e_eV"] * jnp.exp(-u * p["a_e_m"] ** 2)
                     - p["D_h_eV"] * jnp.exp(-u * p["a_h_m"] ** 2))
        s = dw * w * form**2 / (4 * jnp.pi**2 * p["rho_m"] * hbar * p["c_s"]**5)
        s = s / jnp.tanh(w * hbar / (2 * kb * temp))
        z = jnp.exp(-s.sum())

        # The integrated correlation has reached its plateau by 10 ps at 4 K.
        t = jnp.arange(min(2 * steps, round(20 / dt)) + 1) * (dt / 2)
        w = w * 1e-12
        h = (2 / dt) * (jnp.sin(t[:, None] * w) @ (s / w))
        memory = h[jnp.minimum(2 * jnp.arange(steps)[:, None] + jnp.arange(3), h.size - 1)]

        k, q = jnp.array(states, dtype=float).T
        a, d = k - q, n - k - q
        local, cross = dt / lifetime, z * dt / lifetime
        cd, ch = cross * d, cross * (a + d) / 2
        coeff = (local * k, local * d, q, cross * q, cd, ch,
                 q * cd, q * ch, cd * (d - 1), cd * a)
        weight = jnp.arange(n + 1, dtype=float) * jnp.array([comb(n, k) for k in range(n + 1)])
        return coeff, memory, weight, jnp.zeros(len(states)).at[n].set(1.)

    @jax.jit
    def step(rho, coeff, h, weight):
        lk, ld, q, cq, cd, ch, qd, qh, dd, da = coeff
        qm, qp, kp, kpm, kpp = jnp.array(src)

        def apply(x, lag):
            # The connected pair of radiative vertices contributes 2 H P M.
            m = cq * (x[kpm] - x[qm]) + cd * x[kp] - ch * x
            y = x + lag * m
            p = qd * y[kp] - qh * y + dd * y[kpp] - da * y[qp]
            return ld * x[kp] - lk * x + q * m + p

        k1 = apply(rho, h[0])
        k2 = apply(rho + k1 / 2, h[1])
        k3 = apply(rho + k2 / 2, h[1])
        k4 = apply(rho + k3, h[2])
        delta = (k1 + 2 * (k2 + k3) + k4) / 6
        return rho + delta, -(weight @ delta[:n + 1]) / dt

    coeff, memory, weight, rho = prepare(case["gaas"], case["temp_k"], case["lifetime_ps"])
    for i, h in enumerate(memory, 1):
        rho, intensity = step(rho, coeff, h, weight)
        emit(i * dt, float(intensity))
