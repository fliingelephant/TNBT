"""Unified high-level open-quantum-system drivers built on `tnbt.bt`.

Three general drivers — zero problem-specific wrappers:
  - `solve`:          Single-exciton Hermitian sparse comb (`comb_1ex`).
  - `solve_2des`:     Multi-sector 2D electronic spectroscopy (`comb_multi`).
  - `solve_manybody`: General `2^N` Pauli comb for any MPO and any bath
                      (`None`, Gaussian `bargmann`/`wh`/`fock`, or coupled bosonic MPOs).

Every solver exposes one observability control:
  - `observability='none'`:  Plain SVD (`Q = empty`, unconstrained truncation).
  - `observability='trace'`: Zero-lag BT (`Q = {I}`, exact trace preservation).
  - `observability='full'`:  Full BT (`Q = {I} U Q_future`, or `Q_future` for traceless 2DES),
                             refined with `dual_iters: int = 0` primal-dual iterations.
"""
from math import floor
import time

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bath as bath_mod, bt
from tnbt.tn import arm as arm_ops, comb_1ex, comb_multi, comb_pauli

jax.config.update('jax_enable_x64', True)


def _observability_exact(observability):
    if observability not in ('none', 'trace', 'full'):
        raise ValueError(f"observability must be 'none', 'trace', or 'full', got {observability!r}.")
    return None if observability == 'none' else 'e0'


@jax.jit
def spectral_maps(hamiltonian, durations_fs):
    """Unitary electronic propagators `exp(-i H t)` for durations in fs."""
    values, vectors = jnp.linalg.eigh(hamiltonian)
    return jax.vmap(
        lambda duration: (vectors * jnp.exp(-1j * values * duration * bath_mod.CM_TO_RAD_FS)) @ vectors.T.conj()
    )(durations_fs)


def output_schedule(t_max, dt_out, step_fs):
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
        bath_spec = case['bath']
        times = case.get('times', case)
        dt_out, t_max = float(times['dt_out']), float(times['t_max'])
    else:
        hamiltonian = jnp.asarray(case.hamiltonian, dtype=jnp.float64)
        rho0 = jnp.asarray(case.rho0, dtype=jnp.complex128)
        bath_spec = case.bath
        dt_out, t_max = float(case.dt_out), float(case.t_max)
    n_sites = hamiltonian.shape[0]
    if hamiltonian.shape != (n_sites, n_sites) or rho0.shape != (n_sites, n_sites):
        raise ValueError(f'Incompatible shapes: H {hamiltonian.shape}, rho0 {rho0.shape}.')
    return n_sites, hamiltonian, rho0, bath_spec, dt_out, t_max


# ---------------------------------------------------------------------------
# 1. Single-exciton open comb solver
# ---------------------------------------------------------------------------

def solve(
    case,
    emit=None,
    *,
    step_fs=8.0,
    degree=6,
    arm_rank=16,
    back_rank=16,
    observability='full',
    dual_iters=0,
    propagator=None,
    k_exp=2,
    krylov_dim=6,
    expander=comb_1ex.expand_bond_cbe,
    observables=2,
    max_lags=75,
    stop_tol=2e-3,
    dual_arm_rank=6,
    dual_back_rank=6,
    bundle_rank=16,
    backbone_bt=True,
    backbone_bundle_rank=16,
    observable=comb_1ex.shadow_observable_network,
    seed=0,
    basis='bargmann',
    custom_gates=None,
    custom_metric=None,
    future_metric=None,
):
    """Evolve a single-exciton open quantum system on `comb_1ex`."""
    back_exact = _observability_exact(observability)
    gate_fn, row_fn = bath_mod.gate_fn_for(basis)
    n_sites, hamiltonian, rho0, bath_spec, dt_out, t_max = _unpack_case(case)
    if custom_gates is not None:
        site_params, shared_bath = None, isinstance(custom_gates[0], jnp.ndarray)
    else:
        raw_baths, shared_bath = bath_mod.normalize_bath(bath_spec, n_sites)
        site_params = [bath_mod.bath_parameters(raw) for raw in raw_baths]

    leg_metric0 = bath_mod.metric(
        basis, site_params, shared_bath, degree, n_sites=n_sites, custom_metric=custom_metric,
    )[0]
    trace_vec, bundle_scale = leg_metric0.trace_vec, float(leg_metric0.trace_norm)
    arm_exact = None if back_exact is None else ('e0' if trace_vec is None else trace_vec)
    bath_mod.check_wh_limits(basis, degree, site_params, bundle_scale, exact=back_exact)

    if propagator is None:
        propagator = comb_1ex.make_tdvp_propagator(
            hamiltonian, k_exp=k_exp, krylov_dim=krylov_dim, expander=expander,
        )

    if future_metric is not None:
        fut = future_metric
    else:
        pilot_lags = min(max_lags, max(20, int(round(120.0 / step_fs))))
        pilot_init = (
            comb_1ex.matrix_network(rho0),
            comb_1ex.matrix_network(jnp.eye(n_sites, dtype=jnp.complex128) / n_sites),
        )

        def _run_pass(adjoint, guide):
            return comb_1ex.build_future(
                hamiltonian, site_params, shared_bath, step_fs,
                degree=degree, observables=observables,
                max_lags=(max_lags if adjoint else pilot_lags), stop_tol=stop_tol,
                dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=backbone_bundle_rank,
                observable=observable, propagator=propagator,
                seed=seed, adjoint=adjoint,
                initial=(None if adjoint else pilot_init),
                guide=guide, basis=basis,
                custom_gates=custom_gates, custom_metric=custom_metric,
            )

        fut = bt.build_observability(_run_pass, observability=observability, dual_iters=dual_iters)

    bundles, back_bundle = fut['bundles'], fut['back_bundle']
    schedule = output_schedule(t_max, dt_out, step_fs)
    offsets = tuple(sorted({offset for _, _, offset in schedule if offset > 0.0}))

    step_arr = jnp.asarray(step_fs, dtype=jnp.float64)
    offsets_arr = jnp.asarray(offsets, dtype=jnp.float64) if offsets else jnp.zeros((0,), dtype=jnp.float64)
    if custom_gates is not None:
        if offsets:
            raise ValueError('custom_gates requires dt_out to be an integer multiple of step_fs.')
        cg_fwd = custom_gates[0]
        raw_gates_list = [cg_fwd] * n_sites if isinstance(cg_fwd, jnp.ndarray) else list(cg_fwd)
        raw_rows_list = [jnp.zeros((0, g.shape[0], g.shape[-1]), dtype=jnp.complex128) for g in raw_gates_list]
    elif shared_bath:
        raw_g = gate_fn(site_params[0], step_arr, degree, adjoint=False)
        raw_r = (row_fn(site_params[0], offsets_arr, degree)
                 if offsets else jnp.zeros((0, site_params[0].shape[0], raw_g.shape[-1]), dtype=jnp.complex128))
        raw_gates_list, raw_rows_list = [raw_g] * n_sites, [raw_r] * n_sites
    else:
        raw_gates_list = [gate_fn(p, step_arr, degree, adjoint=False) for p in site_params]
        raw_rows_list = [
            row_fn(p, offsets_arr, degree) if offsets else jnp.zeros((0, p.shape[0], g.shape[-1]), dtype=jnp.complex128)
            for p, g in zip(site_params, raw_gates_list)
        ]

    gates = tuple(tuple(g[k] for k in range(g.shape[0])) for g in raw_gates_list)
    rows = {
        offset: tuple(tuple(raw_rows_list[site][idx, k] for k in range(raw_gates_list[site].shape[0]))
                      for site in range(n_sites))
        for idx, offset in enumerate(offsets)
    }

    durations = tuple(sorted(
        {0.0, step_fs / 2, step_fs}
        | {round(offset / 2, 12) for offset in offsets}
        | {round((step_fs + offset) / 2, 12) for offset in offsets}
    ))
    rotations = dict(zip(durations, spectral_maps(hamiltonian, jnp.asarray(durations, dtype=jnp.float64))))

    roots = comb_1ex.canonicalize(comb_1ex.matrix_network(rho0), exact=back_exact)
    site_dims = tuple(tuple(g.shape[-1] for g in site_gates) for site_gates in gates)
    arms = arm_ops.initial_arms(site_dims, n_sites, bond=arm_rank)
    roots = comb_1ex.pad_roots(roots, arm_rank, back_rank, site_dims, exact=back_exact)
    eff_bundle_rank = fut['info'].get('bundle_rank') or 0
    arm_transfers = ([jnp.zeros((eff_bundle_rank, arms[s][0].shape[0]), dtype=jnp.float64) for s in range(n_sites)]
                     if back_bundle is not None else None)
    frame = comb_1ex.output_frame(roots) if back_exact is not None else comb_1ex.output_frame(roots, arms, trace_vec)

    site_idx = [jnp.asarray(s, dtype=jnp.int64) for s in range(n_sites)]
    times, rhos = [], []
    coarse, center = 0, 0
    for time_fs, target, offset in schedule:
        advanced = coarse < target
        while coarse < target:
            duration = step_fs / 2 if coarse == 0 else step_fs
            roots = propagator(
                roots, duration, center, back_rank,
                exact=back_exact, back_bundle=back_bundle, arm_transfers=arm_transfers,
            )
            for site in range(n_sites):
                if site:
                    roots[site - 1], roots[site] = comb_1ex.shift_right(
                        roots[site - 1], roots[site], exact=back_exact, prefix_sites=site_idx[site],
                    )
                b_s, h_s = bundles[site] if bundles is not None else (None, None)
                roots[site], arms[site], tr = comb_1ex.update_arm(
                    roots[site], arms[site], gates[site], arm_rank,
                    bundle=b_s, heads=h_s, exact=arm_exact, bundle_scale=bundle_scale, pad_arm=True,
                )
                if arm_transfers is not None and bundles is not None:
                    arm_transfers[site] = tr
            center, coarse = n_sites - 1, coarse + 1
        if advanced:
            frame = comb_1ex.output_frame(roots) if back_exact is not None else comb_1ex.output_frame(roots, arms, trace_vec)
        if offset == 0.0:
            rotation = rotations[0.0] if coarse == 0 else rotations[step_fs / 2]
            rho = comb_1ex.observe(frame, rotation)
        else:
            entrance = offset / 2 if coarse == 0 else (step_fs + offset) / 2
            rho = comb_1ex.observe_interior(
                roots, arms, frame, rows[offset],
                rotations[round(entrance, 12)], rotations[round(offset / 2, 12)],
            )
        if emit is not None:
            emit(time_fs, rho)
        else:
            times.append(time_fs)
            rhos.append(np.asarray(rho))

    info = {
        'step_fs': step_fs, 'degree': degree, 'arm_rank': arm_rank, 'back_rank': back_rank,
        'shared_bath': shared_bath, 'basis': basis,
        **fut['info'],
    }
    return info if emit is not None else (np.asarray(times, dtype=np.float64), np.stack(rhos), info)


# ---------------------------------------------------------------------------
# 2. 2DES multi-exciton spectroscopy entrypoint
# ---------------------------------------------------------------------------

solve_2des = comb_multi.response_2des


# ---------------------------------------------------------------------------
# 3. Unified 2^N many-body open comb solver (any MPO, any bath)
# ---------------------------------------------------------------------------

def solve_manybody(
    mpo_fwd,
    mpo_adj,
    init_roots,
    t_max,
    step,
    *,
    bath=None,
    observables=None,
    observe=comb_pauli.trace_frame,
    degree=4,
    arm_rank=8,
    arm_tdvp_rank=None,
    back_rank=16,
    observability='full',
    dual_iters=0,
    arm_bt=True,
    backbone_bt=True,
    max_lags=60,
    stop_tol=2e-3,
    dual_arm_rank=6,
    dual_back_rank=12,
    bundle_rank=12,
    backbone_bundle_rank=16,
    k_exp=4,
    krylov_dim=10,
    arm_krylov_dim=10,
    n_substeps=1,
    seed=0,
    basis='bargmann',
    future_metric=None,
    emit=None,
):
    """Evolve any `2^N` Pauli-comb Liouvillian MPO with no bath, Gaussian bath, or coupled bosonic bath.

    Parameters
    ----------
    mpo_fwd, mpo_adj : tuple of 4D MPO cores (primal `B^(alpha)` and dual `Sigma` bases).
    init_roots : list of initial 4D Pauli-comb roots (normalized trace = 1).
    t_max, step : total propagation horizon and coarse step size (same time units as MPO).
    bath : `None`, Gaussian bath dict/list (`freq`, `rate`, `hr`, `temp`), or coupled bosonic bath
           dict (`omega`, `gamma`, `c`, `nfs`, optional `eig_vals`/`gamma_up`/`basis`/`n_bars`).
    observables : list of dual target observable roots for `observability='full'` (optional).
    observe : callable `frame -> PyTree` evaluated at every coarse time point.

    Returns
    -------
    `(times, readouts, info)` where `readouts` stacks `observe(frame)` across time.
    """
    t_start = time.perf_counter()
    back_exact = _observability_exact(observability)
    n_sites = len(mpo_fwd)
    alpha_sys = comb_pauli.pauli_alpha(n_sites)
    is_coupled = isinstance(bath, dict) and 'omega' in bath

    built, scale_prod = None, 1.0
    site_params, shared_bath = None, True
    if is_coupled:
        built = bath_mod.build_coupled_mpos(
            bath['omega'], bath['gamma'], bath['c'], bath['nfs'],
            eig_vals=bath.get('eig_vals', (-1.0, +1.0)),
            gamma_up=bath.get('gamma_up'),
            basis=bath.get('basis', 'fock'),
            n_bars=bath.get('n_bars'),
        )
        scale_prod = float(np.prod(built['scales']))
        has_bath = True
    elif bath is not None:
        raw_baths, shared_bath = bath_mod.normalize_bath(bath, n_sites)
        site_params = [bath_mod.bath_parameters(raw) for raw in raw_baths]
        has_bath = site_params[0].shape[0] > 0
    else:
        has_bath = False

    t_bt_s = time.perf_counter()
    if is_coupled:
        if future_metric is not None:
            fut = future_metric
        else:
            def _run_coupled_pass(adjoint, guide):
                return comb_pauli.build_coupled_future(
                    n_sites, mpo_adj if adjoint else mpo_fwd, built, step,
                    observables=(observables if adjoint else [init_roots]),
                    max_lags=max_lags, dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
                    bundle_rank=bundle_rank, arm_bt=arm_bt, backbone_bt=backbone_bt,
                    backbone_bundle_rank=backbone_bundle_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, arm_krylov_dim=arm_krylov_dim,
                    n_substeps=n_substeps, seed=seed, adjoint=adjoint, guide=guide,
                )

            fut = bt.build_observability(_run_coupled_pass, observability=observability, dual_iters=dual_iters)
        trace_vec = bundle_scale = arm_exact = None
    else:
        gate_fn, _ = bath_mod.gate_fn_for(basis)
        leg_metric0 = (bath_mod.metric(basis, site_params, shared_bath, degree, n_sites=n_sites)[0]
                       if has_bath else bt.LocalMetric())
        trace_vec, bundle_scale = leg_metric0.trace_vec, float(leg_metric0.trace_norm)
        arm_exact = None if back_exact is None else ('e0' if trace_vec is None else trace_vec)
        if has_bath:
            bath_mod.check_wh_limits(basis, degree, site_params, bundle_scale, exact=back_exact)
        if future_metric is not None:
            fut = future_metric
        else:
            def _run_gaussian_pass(adjoint, guide):
                return comb_pauli.build_future(
                    n_sites, mpo_adj if adjoint else mpo_fwd, site_params, shared_bath, step,
                    degree=degree, observables=(observables if adjoint else [init_roots]),
                    max_lags=max_lags, stop_tol=stop_tol,
                    dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
                    bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                    backbone_bundle_rank=backbone_bundle_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps, seed=seed,
                    basis=basis, adjoint_bath=adjoint, guide=guide,
                )

            fut = bt.build_observability(_run_gaussian_pass, observability=observability, dual_iters=dual_iters)

    wall_bt = time.perf_counter() - t_bt_s
    bundles, back_bundle = fut['bundles'], fut['back_bundle']
    n_steps = int(round(t_max / step))
    sub_half = max(1, n_substeps // 2)
    times, traces, obs_hist, max_bonds = [], [], [], []
    t_fwd_s = time.perf_counter()

    def _record(t_val, tr_val, obs_val, b_max):
        tr_f = float(tr_val)
        obs_np = jax.tree_util.tree_map(np.asarray, obs_val)
        times.append(t_val)
        traces.append(tr_f)
        obs_hist.append(obs_np)
        max_bonds.append(b_max)
        if emit is not None:
            emit(t_val, obs_np, tr_f, b_max)

    if is_coupled:
        roots = comb_pauli.canonicalize(init_roots, exact=back_exact)
        arms = [tuple(v[None, :, None] for v in built['v_vac']) for _ in range(n_sites)]
        eff_b_rank = (fut['info'].get('bundle_rank') or 0) if bundles is not None else 0
        arm_transfers = (
            [jnp.zeros((eff_b_rank, 1), dtype=jnp.float64) for _ in range(n_sites)]
            if back_bundle is not None else None
        )
        a_tcap = arm_rank if arm_tdvp_rank is None else arm_tdvp_rank

        def _coupled_frame(r_cur, a_cur):
            if back_exact is not None:
                return comb_pauli.vacuum_frame(r_cur)
            return tuple(
                jnp.einsum('lpib,i->lpb', r_cur[s], arm_ops.contract_arm(a_cur[s], built['t_vecs']))
                for s in range(n_sites)
            )

        f0 = _coupled_frame(roots, arms)
        _record(0.0, comb_pauli.trace_frame(f0), observe(f0), max(int(t.shape[3]) for t in roots))
        for step_idx in range(1, n_steps + 1):
            roots = comb_pauli.apply_tdvp(
                roots, mpo_fwd, 0.5 * step, 0, back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_half,
                back_bundle=back_bundle, arm_transfers=arm_transfers, exact=back_exact,
            )
            if back_exact is not None:
                right_trs = [None] * n_sites
                right_trs[-1] = jnp.ones((1,), dtype=jnp.float64)
                for s in range(n_sites - 1, 0, -1):
                    right_trs[s - 1] = roots[s][:, 0, 0, :] @ right_trs[s]
                left_tr = jnp.ones((1,), dtype=jnp.float64)
            else:
                right_trs = [None] * n_sites
                left_tr = None
            for s in range(n_sites):
                if s:
                    roots[s - 1], roots[s] = comb_pauli.shift_right(roots[s - 1], roots[s], exact=back_exact)
                    if left_tr is not None:
                        left_tr = left_tr @ roots[s - 1][:, 0, 0, :]
                b_t, b_h = bundles[s] if bundles is not None else (None, None)
                roots[s], arms[s], tr = comb_pauli.update_coupled_arm(
                    roots[s], arms[s], built['mpos'], built['t_vecs'], step,
                    cap=arm_rank, tdvp_cap=a_tcap, krylov_dim=arm_krylov_dim,
                    bundle=b_t, heads=b_h,
                    bundle_scales=(built['scales'] if bundles is not None else None),
                    left_tr=left_tr, right_tr=right_trs[s], alpha=alpha_sys,
                )
                if arm_transfers is not None and bundles is not None:
                    arm_transfers[s] = tr / scale_prod
            roots = comb_pauli.apply_tdvp(
                roots, mpo_fwd, 0.5 * step, n_sites - 1, back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_half,
                back_bundle=back_bundle, arm_transfers=arm_transfers, exact=back_exact,
            )
            fk = _coupled_frame(roots, arms)
            _record(step_idx * step, comb_pauli.trace_frame(fk), observe(fk), max(int(t.shape[3]) for t in roots))
    else:
        if has_bath:
            step_arr = jnp.asarray(step, dtype=jnp.float64)
            raw_gates_list = (
                [gate_fn(site_params[0], step_arr, degree, adjoint=False)] * n_sites
                if shared_bath else [gate_fn(p, step_arr, degree, adjoint=False) for p in site_params]
            )
            gates = tuple(tuple(sg[k] for k in range(sg.shape[0])) for sg in raw_gates_list)
            site_dims = tuple(tuple(g.shape[-1] for g in sg) for sg in gates)
            arms = arm_ops.initial_arms(site_dims, n_sites, bond=arm_rank)
        else:
            gates = arms = site_dims = None

        roots = comb_pauli.canonicalize(init_roots, exact=back_exact)
        roots = comb_pauli.pad_roots(roots, arm_rank if has_bath else 1, back_rank, site_dims, exact=back_exact)
        roots = comb_pauli._pre_expand_cbe(roots, mpo_fwd, back_rank, k_exp, exact=back_exact)
        eff_b_rank = (fut['info'].get('bundle_rank') or 0) if (has_bath and bundles is not None) else 0
        arm_transfers = (
            tuple(jnp.zeros((eff_b_rank, roots[s].shape[2]), dtype=jnp.float64) for s in range(n_sites))
            if back_bundle is not None else None
        )
        back_tensors, back_heads = back_bundle if back_bundle is not None else (None, None)
        half_step = jnp.asarray(0.5 * step, dtype=jnp.float64)
        full_step = jnp.asarray(step, dtype=jnp.float64)
        uniform_arms = (
            has_bath and n_sites >= 4
            and all(len(a) == len(arms[0]) and all(x.shape == y.shape for x, y in zip(a, arms[0])) for a in arms)
        )

        def _eval_obs(r_cur, a_cur):
            if back_exact is not None or not has_bath:
                frame = comb_pauli.vacuum_frame(r_cur)
            else:
                frame = tuple(
                    jnp.einsum(
                        'lpib,i->lpb', r_cur[s],
                        arm_ops.contract_arm(a_cur[s], (trace_vec,) * len(a_cur[s]) if trace_vec is not None else ()),
                    )
                    for s in range(n_sites)
                )
            return comb_pauli.trace_frame(frame), observe(frame)

        @jax.jit
        def _step_fn(r_cur, a_cur, at_cur):
            if has_bath:
                r_cur = comb_pauli._tdvp_core(
                    r_cur, mpo_fwd, half_step, 0, back_rank, k_exp, krylov_dim, sub_half, True,
                    back_tensors, back_heads, at_cur, back_exact,
                )
                r_cur, a_cur, at_cur = comb_pauli._arm_sweep_trace(
                    r_cur, a_cur, at_cur, mpo_fwd, gates, bundles, arm_rank, back_rank, k_exp,
                    arm_exact, bundle_scale, back_exact, uniform_arms, alpha=alpha_sys,
                )
                r_cur = comb_pauli._tdvp_core(
                    r_cur, mpo_fwd, half_step, n_sites - 1, back_rank, k_exp, krylov_dim, sub_half, True,
                    back_tensors, back_heads, at_cur, back_exact,
                )
            else:
                r_cur = comb_pauli._tdvp_core(
                    r_cur, mpo_fwd, full_step, 0, back_rank, k_exp, krylov_dim, n_substeps, True,
                    back_tensors, back_heads, at_cur, back_exact,
                )
            tr_k, obs_k = _eval_obs(r_cur, a_cur)
            return r_cur, a_cur, at_cur, tr_k, obs_k

        roots_t = tuple(roots)
        arms_t = tuple(arms) if arms is not None else None
        tr0, obs0 = _eval_obs(roots_t, arms_t)
        _record(0.0, tr0, obs0, max(int(t.shape[3]) for t in roots_t))
        for step_idx in range(1, n_steps + 1):
            roots_t, arms_t, arm_transfers, tr_k, obs_k = _step_fn(roots_t, arms_t, arm_transfers)
            _record(step_idx * step, tr_k, obs_k, max(int(t.shape[3]) for t in roots_t))

    wall_fwd = time.perf_counter() - t_fwd_s
    readouts = jax.tree_util.tree_map(lambda *xs: np.stack(xs), *obs_hist)
    info = {
        'n_sites': n_sites, 'step': step, 'n_substeps': n_substeps,
        'degree': degree if (has_bath and not is_coupled) else None,
        'arm_rank': arm_rank if has_bath else None, 'back_rank': back_rank,
        'basis': ('coupled' if is_coupled else (basis if has_bath else None)),
        'max_bond_reached': max(max_bonds),
        'max_tr_err': float(np.max(np.abs(np.asarray(traces) - 1.0))),
        'wall_bt': wall_bt, 'wall_fwd': wall_fwd, 'wall_total': time.perf_counter() - t_start,
        **fut['info'],
    }
    if is_coupled:
        info['mpo_bonds'] = built['mpo_bonds']
        info['dims'] = built['dims']
    return np.asarray(times, dtype=np.float64), readouts, info
