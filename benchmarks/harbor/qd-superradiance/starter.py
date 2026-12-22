"""Independent radiative decay. Add correlations and phonons to improve Reach."""
import jax
import jax.numpy as jnp


def solve(case, budget, emit):
    @jax.jit
    def advance(number, dt, lifetime):
        loss = -number * jnp.expm1(-dt / lifetime)
        return number - loss, loss / dt

    number = float(case['n_sites'])
    dt = case['dt_out']
    for i in range(1, round(case['t_max'] / dt) + 1):
        number, intensity = advance(number, dt, case['lifetime_ps'])
        emit(i * dt, intensity)
