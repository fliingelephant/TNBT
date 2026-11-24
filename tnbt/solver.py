"""Standalone Tensor Network Balanced Truncation solver.

Compatible with both FMO's benchmark harness (`solve(case, emit)`) and direct
Python dict/object invocations (`times, rhos, info = solve(case)`).
"""
from math import floor

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import comb, future, gaussian, tdvp

jax.config.update('jax_enable_x64', True)


@jax.jit
def spectral_maps(hamiltonian, durations_fs):
    """Unitary electronic propagators exp(-i H t) for an array of durations (fs)."""
    values, vectors = jnp.linalg.eigh(hamiltonian)
    return jax.vmap(
        lambda duration: (vectors * jnp.exp(-1j * values * duration * gaussian.CM_TO_RAD_FS)) @ vectors.T.conj()
    )(durations_fs)


def output_schedule(t_max, dt_out, step_fs):
    """Return [(time_fs, coarse_index, offset_fs), ...] for the output grid."""
    n_steps = int(round(t_max / dt_out))
    schedule = []
    for index in range(n_steps + 1):
        time_fs = index * dt_out
        coarse = floor(round(time_fs / step_fs, 12))
        offset = round(time_fs - coarse * step_fs, 12) + 0.0
        schedule.append((time_fs, coarse, offset))
    return schedule


def _unpack_case(case):
    if isinstance(case, dict):
        hamiltonian = jnp.asarray(case['hamiltonian'], dtype=jnp.float64)
        rho0 = jnp.asarray(case['rho0'], dtype=jnp.complex128)
        bath = case['bath']
        times = case.get('times', case)
        dt_out, t_max = float(times['dt_out']), float(times['t_max'])
    else:
        hamiltonian = jnp.asarray(case.hamiltonian, dtype=jnp.float64)
        rho0 = jnp.asarray(case.rho0, dtype=jnp.complex128)
        bath = case.bath
        dt_out, t_max = float(case.dt_out), float(case.t_max)
    n_sites = hamiltonian.shape[0]
    if hamiltonian.shape != (n_sites, n_sites) or rho0.shape != (n_sites, n_sites):
        raise ValueError(f'Incompatible shapes: H {hamiltonian.shape}, rho0 {rho0.shape}.')
    return n_sites, hamiltonian, rho0, bath, dt_out, t_max


def solve(
    case,
    emit=None,
    *,
    step_fs=8.0,
    degree=6,
    arm_rank=16,
    back_rank=16,
    metric='full',
    propagator=None,
    k_exp=2,
    krylov_dim=6,
    expander=tdvp.expand_bond_cbe,
    observables=2,
    max_lags=75,
    stop_tol=2e-3,
    dual_arm_rank=6,
    dual_back_rank=6,
    bundle_rank=16,
    backbone_bt=True,
    backbone_bundle_rank=16,
    observable=comb.shadow_observable_network,
    dual_guide=False,
    seed=0,
    basis='bargmann',
    custom_gates=None,
    skip_whitening=False,
    protect_trace=True,
    future_metric=None,
    dual_metric='biorthogonal',
    dual_transform=None,
):
    """Evolve an open quantum system with trace-preserving balanced truncation.

    When `emit` is given, calls `emit(t, rho)` at every output time and returns
    a summary info dict. When `emit` is None, returns `(times, rhos, info)`.
    """
    if basis not in ('bargmann', 'wh', 'fock'):
        raise ValueError(f"basis must be 'bargmann', 'wh', or 'fock', got {basis!r}.")
    if basis == 'wh' and degree % 2 != 0:
        raise ValueError(f"basis='wh' requires an even degree for exact trace preservation, got {degree}.")
    if metric != 'plain' and not protect_trace:
        raise ValueError('Balanced truncation requires protect_trace=True to separate the trace mode.')
    if (basis == 'wh' or skip_whitening) and metric == 'local':
        raise ValueError("metric='local' requires single-mode whitening.")
    n_sites, hamiltonian, rho0, bath, dt_out, t_max = _unpack_case(case)
    if custom_gates is not None:
        site_params, shared_bath = None, isinstance(custom_gates[0], jnp.ndarray)
    else:
        raw_baths, shared_bath = gaussian.normalize_bath(bath, n_sites)
        site_params = [gaussian.bath_parameters(raw) for raw in raw_baths]
    if basis == 'wh':
        trace_vec = gaussian.wh_trace_vector(degree)
        bundle_scale = float(jnp.linalg.norm(trace_vec))
        max_modes = max(p.shape[0] for p in site_params) if site_params is not None else 0
        if protect_trace and max_modes > 0 and (bundle_scale ** max_modes) > 1e12:
            raise ValueError(
                f"basis='wh' with protect_trace=True has trace condition number "
                f"||t||^M = {bundle_scale ** max_modes:.2e} > 1e12 (M={max_modes}, D={degree}); "
                f"use basis='bargmann' (thermal-weighted orthonormal Hermite, ||t||=1) for large mode counts."
            )
    else:
        trace_vec, bundle_scale = None, 1.0
    if propagator is None:
        propagator = tdvp.make_propagator(
            hamiltonian, k_exp=k_exp, krylov_dim=krylov_dim, expander=expander,
            protect_trace=protect_trace,
        )

    if future_metric is not None:
        fut = future_metric
    else:
        guide = None
        if dual_guide and metric != 'plain':
            pilot_lags = min(max_lags, max(20, int(round(120.0 / step_fs))))
            guide = future.build_future(
                hamiltonian, site_params, shared_bath, step_fs,
                degree=degree, metric=metric, max_lags=pilot_lags, stop_tol=stop_tol,
                dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=backbone_bundle_rank,
                propagator=propagator, seed=seed, adjoint=False, basis=basis,
                custom_gates=custom_gates, skip_whitening=skip_whitening,
                dual_metric=dual_metric, dual_transform=dual_transform,
                initial=(
                    comb.matrix_network(rho0),
                    comb.matrix_network(jnp.eye(n_sites, dtype=jnp.complex128) / n_sites),
                ),
            )

        fut = future.build_future(
            hamiltonian, site_params, shared_bath, step_fs,
            degree=degree, metric=metric, observables=observables,
            max_lags=max_lags, stop_tol=stop_tol,
            dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
            bundle_rank=bundle_rank, backbone_bt=backbone_bt,
            backbone_bundle_rank=backbone_bundle_rank,
            observable=observable, propagator=propagator, guide=guide, seed=seed, basis=basis,
            custom_gates=custom_gates, skip_whitening=skip_whitening,
            dual_metric=dual_metric, dual_transform=dual_transform,
        )
    bundles = fut['bundles']
    back_bundle = fut['back_bundle']
    schedule = output_schedule(t_max, dt_out, step_fs)
    offsets = tuple(sorted({offset for _, _, offset in schedule if offset > 0.0}))

    step_arr = jnp.asarray(step_fs, dtype=jnp.float64)
    offsets_arr = jnp.asarray(offsets, dtype=jnp.float64) if offsets else jnp.zeros((0,), dtype=jnp.float64)
    gate_fn, row_fn = {
        'bargmann': (gaussian.mode_gates, gaussian.coherence_rows),
        'wh': (gaussian.wh_mode_gates, gaussian.wh_coherence_rows),
        'fock': (gaussian.fock_mode_gates, gaussian.fock_coherence_rows),
    }[basis]
    if custom_gates is not None:
        if offsets:
            raise ValueError('custom_gates requires dt_out to be an integer multiple of step_fs.')
        cg_fwd = custom_gates[0]
        raw_gates_list = [cg_fwd] * n_sites if isinstance(cg_fwd, jnp.ndarray) else list(cg_fwd)
        raw_rows_list = [
            jnp.zeros((0, g.shape[0], g.shape[-1]), dtype=jnp.complex128) for g in raw_gates_list
        ]
    elif shared_bath:
        raw_gates_shared = gate_fn(site_params[0], step_arr, degree, adjoint=False)
        raw_rows_shared = (row_fn(site_params[0], offsets_arr, degree)
                           if offsets else jnp.zeros((0, site_params[0].shape[0], raw_gates_shared.shape[-1]), dtype=jnp.complex128))
        raw_gates_list = [raw_gates_shared] * n_sites
        raw_rows_list = [raw_rows_shared] * n_sites
    else:
        raw_gates_list = [gate_fn(p, step_arr, degree, adjoint=False) for p in site_params]
        raw_rows_list = [
            row_fn(p, offsets_arr, degree)
            if offsets else jnp.zeros((0, p.shape[0], g.shape[-1]), dtype=jnp.complex128)
            for p, g in zip(site_params, raw_gates_list)
        ]

    gates = []
    rows = {offset: [] for offset in offsets}
    for site in range(n_sites):
        if fut['whitening'] is not None:
            site_gates, site_rows = gaussian.transform_site_maps(
                raw_gates_list[site], raw_rows_list[site], fut['whitening'][site], fut['inverse'][site],
            )
        else:
            site_gates, site_rows = raw_gates_list[site], raw_rows_list[site]
        m = site_gates.shape[0]
        gates.append(tuple(site_gates[k] for k in range(m)))
        for idx, offset in enumerate(offsets):
            rows[offset].append(tuple(site_rows[idx, k] for k in range(m)))
    gates = tuple(gates)
    rows = {offset: tuple(per_site) for offset, per_site in rows.items()}

    durations = tuple(sorted(
        {0.0, step_fs / 2, step_fs}
        | {round(offset / 2, 12) for offset in offsets}
        | {round((step_fs + offset) / 2, 12) for offset in offsets}
    ))
    rotations = dict(zip(durations, spectral_maps(hamiltonian, jnp.asarray(durations, dtype=jnp.float64))))

    roots = comb.canonicalize(comb.matrix_network(rho0), protect_trace=protect_trace)
    site_dims = tuple(tuple(g.shape[-1] for g in site_gates) for site_gates in gates)
    arms = comb.initial_arms(site_dims, n_sites, bond=arm_rank)
    roots = comb.pad_roots(roots, arm_rank, back_rank, site_dims, protect_trace=protect_trace)
    eff_bundle_rank = fut['info'].get('bundle_rank') or 0
    arm_transfers = ([jnp.zeros((eff_bundle_rank, arms[s][0].shape[0]), dtype=jnp.float64) for s in range(n_sites)]
                     if back_bundle is not None else None)
    frame = comb.output_frame(roots) if protect_trace else comb.output_frame(roots, arms, trace_vec)

    site_idx = [jnp.asarray(s, dtype=jnp.int64) for s in range(n_sites)]
    times, rhos = [], []
    coarse, center = 0, 0
    for time_fs, target, offset in schedule:
        advanced = coarse < target
        while coarse < target:
            duration = step_fs / 2 if coarse == 0 else step_fs
            roots = propagator(
                roots, duration, center, back_rank,
                back_bundle=back_bundle, arm_transfers=arm_transfers,
            )
            for site in range(n_sites):
                if site:
                    roots[site - 1], roots[site] = comb.shift_right(
                        roots[site - 1], roots[site], protect_trace=protect_trace, prefix_sites=site_idx[site],
                    )
                if bundles is not None:
                    roots[site], arms[site], transfer = comb.update_arm(
                        roots[site], arms[site], gates[site], arm_rank, *bundles[site],
                        trace_vec=trace_vec, bundle_scale=bundle_scale, protect_trace=protect_trace, pad_arm=True,
                    )
                    if arm_transfers is not None:
                        arm_transfers[site] = transfer
                else:
                    roots[site], arms[site], _ = comb.update_arm(
                        roots[site], arms[site], gates[site], arm_rank,
                        trace_vec=trace_vec, bundle_scale=bundle_scale, protect_trace=protect_trace, pad_arm=True,
                    )
            center, coarse = n_sites - 1, coarse + 1
        if advanced:
            frame = comb.output_frame(roots) if protect_trace else comb.output_frame(roots, arms, trace_vec)
        if offset == 0.0:
            rotation = rotations[0.0] if coarse == 0 else rotations[step_fs / 2]
            rho = comb.observe(frame, rotation)
        else:
            entrance = offset / 2 if coarse == 0 else (step_fs + offset) / 2
            rho = comb.observe_interior(
                roots, arms, frame, rows[offset],
                rotations[round(entrance, 12)], rotations[round(offset / 2, 12)],
            )
        if emit is not None:
            emit(time_fs, rho)
        else:
            times.append(time_fs)
            rhos.append(np.asarray(rho))

    info = dict(
        step_fs=step_fs,
        degree=degree,
        arm_rank=arm_rank,
        back_rank=back_rank,
        shared_bath=shared_bath,
        protect_trace=protect_trace,
        **fut['info'],
    )
    if emit is not None:
        return info
    return np.asarray(times, dtype=np.float64), np.stack(rhos), info
