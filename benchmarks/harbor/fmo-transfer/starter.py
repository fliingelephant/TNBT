"""An isolated electronic system. Add the structured environment to improve Reach."""
import jax
import jax.numpy as jnp


def solve(case, budget, emit):
    @jax.jit
    def prepare(hamiltonian, dt):
        energy, u = jnp.linalg.eigh(hamiltonian)
        return (u * jnp.exp(-1j * energy * dt * 1.8836515661233488e-4)) @ u.T

    @jax.jit
    def advance(rho, step):
        return step @ rho @ step.conj().T

    dt = case['dt_out']
    rho = jnp.asarray(case['rho0'], dtype=complex)
    emit(0., rho.diagonal().real)
    step = prepare(jnp.asarray(case['hamiltonian']), dt)
    for i in range(1, round(case['t_max'] / dt) + 1):
        rho = advance(rho, step)
        emit(i * dt, rho.diagonal().real)
