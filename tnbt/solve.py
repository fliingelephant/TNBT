"""Unified high-level open-quantum-system drivers built on `tnbt.bt`.

Three general drivers — zero problem-specific wrappers:
  - `solve`:          Single-exciton Hermitian sparse comb (`comb_1ex`).
  - `solve_2des` / `linear_absorption`: Multi-sector 1D/2D spectroscopy (`comb_multi`).
  - `solve_manybody`: General `2^N` Pauli comb for any MPO and any bath
                      (`None`, Gaussian `bargmann`/`wh`/`fock`, or coupled bosonic MPOs).

Every solver exposes one observability control routed through `bt.build_observability`:
  - `observability='none'`:       Plain physical-metric SVD (`Q = empty`, unconstrained truncation).
  - `observability='trace_only'`: Zero-lag BT (`Q = {I}`, exact trace preservation).
  - `observability='full'`:       Full BT (`Q = {I} U Q_future`, or `Q_future` for traceless 2DES),
                                  refined with `dual_iters: int = 0` primal-dual iterations.
"""
from functools import partial
from math import floor
import time

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bath as bath_mod, bt
from tnbt.tn import arm as arm_ops, comb_1ex, comb_multi, comb_pauli

jax.config.update('jax_enable_x64', True)


def _observability_exact(observability):
    if observability not in ('none', 'trace_only', 'full'):
        raise ValueError(f"observability must be 'none', 'trace_only', or 'full', got {observability!r}.")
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
        raw_h = np.asarray(case['hamiltonian'])
        hamiltonian = jnp.asarray(raw_h, dtype=jnp.complex128 if np.iscomplexobj(raw_h) else jnp.float64)
        rho0 = jnp.asarray(case['rho0'], dtype=jnp.complex128)
        bath_spec = case['bath']
        times = case.get('times', case)
        dt_out, t_max = float(times['dt_out']), float(times['t_max'])
    else:
        raw_h = np.asarray(case.hamiltonian)
        hamiltonian = jnp.asarray(raw_h, dtype=jnp.complex128 if np.iscomplexobj(raw_h) else jnp.float64)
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
    observables=None,
    max_lags=75,
    stop_tol=1e-2,
    dual_arm_rank=6,
    dual_back_rank=6,
    bundle_rank=16,
    backbone_bt=True,
    backbone_bundle_rank=16,
    seed=0,
    basis='bargmann',
    custom_gates=None,
    custom_metric=None,
    future_metric=None,
):
    """Evolve a single-exciton open quantum system on `comb_1ex`."""
    back_exact = _observability_exact(observability)
    if future_metric is not None and observability != 'full':
        raise ValueError(
            f"future_metric requires observability='full'; got observability={observability!r}."
        )
    if observability == 'full' and future_metric is None:
        if observables is None or isinstance(observables, (int, np.integer)) or len(observables) == 0:
            raise ValueError(
                "observability='full' requires an explicit non-empty sequence of `observables` "
                "(comb TNs or (N, N) matrices, e.g. `comb_1ex.shadow_observables(n, 2, seed=0)`)."
            )
    _, row_fn = bath_mod.gate_fn_for(basis)
    n_sites, hamiltonian, rho0, bath_spec, dt_out, t_max = _unpack_case(case)
    if custom_gates is not None:
        cg_fwd = custom_gates[0]
        shared_bath = isinstance(cg_fwd, (jnp.ndarray, np.ndarray))
        site_params = None
        if bath_spec is not None:
            raw_baths, raw_shared = bath_mod.normalize_bath(bath_spec, n_sites)
            cand_params = [bath_mod.bath_parameters(raw) for raw in raw_baths]
            gate_counts = ([cg_fwd.shape[0]] * n_sites if shared_bath else [g.shape[0] for g in cg_fwd])
            spec_counts = ([cand_params[0].shape[0]] * n_sites if raw_shared else [p.shape[0] for p in cand_params])
            if gate_counts == spec_counts:
                if shared_bath and raw_shared:
                    site_params = cand_params
                else:
                    site_params = [cand_params[0]] * n_sites if raw_shared else cand_params
                    shared_bath = False
    else:
        raw_baths, shared_bath = bath_mod.normalize_bath(bath_spec, n_sites)
        site_params = [bath_mod.bath_parameters(raw) for raw in raw_baths]

    leg_metrics = bath_mod.metric(
        basis, site_params, shared_bath, degree, n_sites=n_sites, custom_metric=custom_metric,
    )
    trace_vecs = [lm.trace_vec for lm in leg_metrics]
    arm_exacts = [None if back_exact is None else ('e0' if tv is None else tv) for tv in trace_vecs]

    if propagator is None:
        propagator = comb_1ex.make_tdvp_propagator(
            hamiltonian, k_exp=k_exp, krylov_dim=krylov_dim, expander=expander,
        )

    if future_metric is not None:
        fut = future_metric
    else:
        pilot_lags = min(max_lags, max(1, int(round(t_max / step_fs))))
        pilot_init = None

        def _run_pass(adjoint, guide):
            nonlocal pilot_init
            if not adjoint and pilot_init is None:
                pilot_init = (comb_1ex.matrix_network(rho0),)
            return comb_1ex.build_future(
                hamiltonian, site_params, shared_bath, step_fs,
                degree=degree, observables=(observables if adjoint else pilot_init),
                max_lags=(max_lags if adjoint else pilot_lags), stop_tol=stop_tol,
                dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=backbone_bundle_rank,
                propagator=propagator, seed=seed, adjoint=adjoint,
                guide=guide, basis=basis,
                custom_gates=custom_gates, custom_metric=custom_metric,
            )

        fut = bt.build_observability(_run_pass, observability=observability, dual_iters=dual_iters)

    bundles, back_bundle = fut['bundles'], fut['back_bundle']
    schedule = output_schedule(t_max, dt_out, step_fs)
    offsets = tuple(sorted({offset for _, _, offset in schedule if offset > 0.0}))

    if custom_gates is not None and offsets:
        raise ValueError('custom_gates requires dt_out to be an integer multiple of step_fs.')
    raw_gates_list = bath_mod.step_gates(
        basis, site_params, shared_bath, step_fs, degree,
        n_sites=n_sites, adjoint=False, metrics=leg_metrics, custom_gates=custom_gates,
    )
    offsets_arr = jnp.asarray(offsets, dtype=jnp.float64) if offsets else jnp.zeros((0,), dtype=jnp.float64)
    if custom_gates is not None or not offsets:
        raw_rows_list = [jnp.zeros((0, g.shape[0], g.shape[-1]), dtype=jnp.complex128) for g in raw_gates_list]
    elif shared_bath:
        raw_rows_list = [row_fn(site_params[0], offsets_arr, degree)] * n_sites
    else:
        raw_rows_list = [row_fn(p, offsets_arr, degree) for p in site_params]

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

    site_dims = tuple(tuple(g.shape[-1] for g in site_gates) for site_gates in gates)
    arms = [
        arm_ops.initial_arms((site_dims[s],), 1, init_vec=leg_metrics[s].init_vec, bond=arm_rank)[0]
        for s in range(n_sites)
    ]
    arm_dims = [a[0].shape[0] if len(a) > 0 else 1 for a in arms]
    roots = comb_1ex.canonicalize(comb_1ex.matrix_network(rho0), cap=back_rank, exact=back_exact, arm_dims=arm_dims)
    arm_transfers = (
        [arm_ops.bundle_overlap(
            bundles[s][0] if (bundles is not None and bundles[s] is not None) else None,
            arms[s], a_dim=next(iter(roots[s].values())).shape[1],
        ) for s in range(n_sites)]
        if back_bundle is not None else None
    )
    log_taus = [jnp.asarray(0.0, dtype=jnp.float64) for _ in range(n_sites)]
    frame = (comb_1ex.output_frame(roots, log_taus=log_taus) if back_exact is not None
             else comb_1ex.output_frame(roots, arms, trace_vecs))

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
                if len(arms[site]) == 0:
                    continue
                b_s, h_s = bundles[site] if (bundles is not None and bundles[site] is not None) else (None, None)
                roots[site], arms[site], tr, log_taus[site] = comb_1ex.update_arm(
                    roots[site], arms[site], gates[site], arm_rank,
                    bundle=b_s, heads=h_s, exact=arm_exacts[site],
                    pad_arm=True, metric=leg_metrics[site],
                )
                if arm_transfers is not None and b_s is not None:
                    arm_transfers[site] = tr
            center, coarse = n_sites - 1, coarse + 1
        if advanced:
            frame = (comb_1ex.output_frame(roots, log_taus=log_taus) if back_exact is not None
                     else comb_1ex.output_frame(roots, arms, trace_vecs))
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
# 2. Multi-exciton 1D linear absorption & 3rd-order 2DES spectroscopy
# ---------------------------------------------------------------------------

def _shift_hamiltonian(h, frame_freq=None):
    raw = np.asarray(h)
    h = raw.astype(np.complex128 if np.iscomplexobj(raw) else np.float64)
    if frame_freq is None:
        frame_freq = float(np.trace(h).real / h.shape[0])
    return h - frame_freq * np.eye(h.shape[0], dtype=h.dtype), float(frame_freq)


def _sample_from(steps, count):
    if len(steps) <= count:
        return list(steps)
    idx = sorted(set(int(i) for i in np.linspace(0, len(steps) - 1, count)))
    return [steps[i] for i in idx]


def linear_absorption(
    hamiltonian, bath, dipole, n_steps, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
    frame_freq=None, observability='full', bundle_rank=16,
    dual_arm_rank=None, dual_back_rank=None, q_samples=24, basis='bargmann',
    custom_metric=None,
):
    """Linear optical response `I(t)` via multi-sector `comb_multi`."""
    exact_flag = None if _observability_exact(observability) is None else 'auto'
    d_arm = arm_rank if dual_arm_rank is None else dual_arm_rank
    d_back = back_rank if dual_back_rank is None else dual_back_rank
    h_rot, w_ref = _shift_hamiltonian(hamiltonian, frame_freq)
    n_sites = h_rot.shape[0]
    prep = comb_multi.prepare_propagator(
        h_rot, bath, step_fs, degree=degree, basis=basis,
        exact=exact_flag, custom_metric=custom_metric,
    )

    mu = np.asarray(dipole, dtype=np.complex128)
    vac_r = comb_multi.vacuum_network(n_sites)
    init_r = comb_multi.kick_ket(vac_r, mu, create=True)
    init_a = [
        arm_ops.initial_arms((dims,), 1, init_vec=lm.init_vec, stacked=True)[0]
        for dims, lm in zip(prep['site_dims'], prep['leg_metrics'])
    ]
    init_a_bwd = [
        arm_ops.initial_arms((dims,), 1, init_vec=lm.dual_init_vec, stacked=True)[0]
        for dims, lm in zip(prep['site_dims'], prep['leg_metrics'])
    ]

    fut = None
    if observability == 'full' and n_steps > 0:
        bwd_steps = _sample_from(list(range(1, n_steps + 1)), q_samples)
        bwd_saved = comb_multi.evolve_state(
            init_r, init_a_bwd, h_rot, bath, max(bwd_steps), step_fs,
            degree=degree, arm_rank=d_arm, back_rank=d_back,
            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True, save_steps=bwd_steps,
            prebuilt=prep, basis=basis, exact='auto',
        )
        fut = comb_multi.build_observability_from_states(
            [bwd_saved[k] for k in bwd_steps], prep['mode_counts'],
            observability='full', bundle_rank=bundle_rank, leg_metrics=prep['leg_metrics'],
        )

    corr = np.empty(n_steps + 1, dtype=np.complex128)

    def _record(step_idx, r_cur, a_cur):
        corr[step_idx] = complex(comb_multi.comb_inner(
            init_r, init_a_bwd, r_cur, a_cur, pair_mats=prep['pair_mats'], log_scales=prep['log_scales'],
        ))

    comb_multi.evolve_state(
        init_r, init_a, h_rot, bath, n_steps, step_fs,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank,
        k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut,
        save_steps=range(n_steps + 1), on_save=_record, prebuilt=prep, basis=basis, exact=exact_flag,
    )
    return np.arange(n_steps + 1, dtype=np.float64) * step_fs, corr, w_ref


def isotropic_linear(hamiltonian, bath, dipole_vectors, n_steps, step_fs, **kwargs):
    """Orientational average of linear absorption over 3 Cartesian axes."""
    raw = np.asarray(dipole_vectors)
    vecs = raw.astype(np.complex128 if np.iscomplexobj(raw) else np.float64)
    assert vecs.ndim == 2 and vecs.shape[1] == 3
    corr_avg = None
    for axis in range(3):
        times, corr, w_ref = linear_absorption(hamiltonian, bath, vecs[:, axis], n_steps, step_fs, **kwargs)
        corr_avg = corr / 3.0 if corr_avg is None else corr_avg + corr / 3.0
    return times, corr_avg, w_ref


def _solve_2des_impl(
    hamiltonian, bath, dipoles, n1, n2, n3, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, bundle_rank=16,
    dual_arm_rank=None, dual_back_rank=None,
    k_exp=2, krylov_dim=6, observability='full', backbone_bt=True,
    dual_iters=0, frame_freq=None, t2_save=None,
    pathways=('R1', 'R2', 'R3', 'R4', 'R5', 'R6'),
    q_samples=24, t2_pilot_samples=4, sample_stride=1, t1_batch_size=16,
    basis='bargmann', custom_metric=None, cache=None,
):
    """Core 3rd-order 2DES solver with optional lossless stage reuse cache for `isotropic_2des`."""
    exact_flag = None if _observability_exact(observability) is None else 'auto'
    h_rot, w_ref = _shift_hamiltonian(hamiltonian, frame_freq)
    n_sites = h_rot.shape[0]
    if isinstance(dipoles, (tuple, list)) and len(dipoles) == 4 and np.ndim(dipoles[0]) == 1:
        mu1, mu2, mu3, mu4 = [np.asarray(m, dtype=np.complex128) for m in dipoles]
    else:
        m = np.asarray(dipoles, dtype=np.complex128)
        mu1 = mu2 = mu3 = mu4 = m

    stride = max(1, int(sample_stride))
    t1_steps = list(range(0, n1 + 1, stride))
    bwd_steps = list(range(0, n3 + 1, stride))
    t2_steps = list(range(n2 + 1)) if t2_save is None else sorted(set(int(i) for i in t2_save))
    t2_max = max(t2_steps)
    p_set = set(pathways)
    need_eg = bool(p_set & {'R1', 'R2', 'R4', 'R5'})
    need_fe = bool(p_set & {'R3', 'R6'}) and n_sites >= 2
    need_gsb = bool(p_set & {'R2', 'R5'})
    need_reph_se = bool(p_set & {'R1'}) or (bool(p_set & {'R3'}) and need_fe)
    need_nr_se = bool(p_set & {'R4'}) or (bool(p_set & {'R6'}) and need_fe)

    if cache is not None and 'prep' in cache:
        prep, vac_r, vac_a, vac_a_bwd, gsb_gates, gsb_gates_adj = cache['prep']
        leg_metrics = prep['leg_metrics']
    else:
        prep = comb_multi.prepare_propagator(
            h_rot, bath, step_fs, degree=degree, basis=basis,
            exact=exact_flag, custom_metric=custom_metric,
        )
        leg_metrics = prep['leg_metrics']
        vac_r = comb_multi.vacuum_network(n_sites)
        vac_a = [
            arm_ops.initial_arms((dims,), 1, init_vec=lm.init_vec, stacked=True)[0]
            for dims, lm in zip(prep['site_dims'], leg_metrics)
        ]
        vac_a_bwd = [
            arm_ops.initial_arms((dims,), 1, init_vec=lm.dual_init_vec, stacked=True)[0]
            for dims, lm in zip(prep['site_dims'], leg_metrics)
        ]
        gsb_gates = gsb_gates_adj = None
        if need_gsb:
            gsb_gates = [
                [g[:, 0] for g in bath_mod.step_gates(
                    basis, prep['site_params'], prep['shared'], s2 * step_fs, degree,
                    n_sites=n_sites, adjoint=False, metrics=leg_metrics,
                )]
                for s2 in t2_steps
            ]
            gsb_gates_adj = [
                [bt.dual_map(g, lm) for g, lm in zip(gates_j, leg_metrics)]
                for gates_j in gsb_gates
            ]
        if cache is not None:
            cache['prep'] = (prep, vac_r, vac_a, vac_a_bwd, gsb_gates, gsb_gates_adj)

    pil_arm = arm_rank if dual_arm_rank is None else dual_arm_rank
    pil_back = back_rank if dual_back_rank is None else dual_back_rank
    pil_t1_idx = _sample_from(t1_steps, q_samples)
    pil_t2_idx = _sample_from(list(range(t2_max + 1)), q_samples)
    can_reuse_bwd = cache is not None and (observability != 'full' or dual_iters == 0)
    k_mu4 = mu4.tobytes()
    k_mu34 = (mu3.tobytes(), k_mu4)
    k_mu12 = (mu1.tobytes(), mu2.tobytes())

    def _transform_arms(arms, mats):
        if mats is None:
            return arms
        return tuple(
            arms[s] if arms[s].shape[0] == 0 else jnp.einsum('mpq,mlqr->mlpr', mats[s], arms[s])
            for s in range(n_sites)
        )

    def _apply_gsb_reortho(roots, arms, mats, *, primal=False):
        a_tr = _transform_arms(arms, mats)
        if mats is None or all(a.shape[0] == 0 for a in a_tr):
            return roots, a_tr
        return comb_multi.reorthogonalize_arms(roots, a_tr, leg_metrics=leg_metrics, primal=primal)

    def _transform_arms_b(arms_b, mats):
        if mats is None:
            return arms_b
        return tuple(
            arms_b[s] if arms_b[s].shape[1] == 0 else jnp.einsum('mpq,bmlqr->bmlpr', mats[s], arms_b[s])
            for s in range(n_sites)
        )

    def _adjoint_batch(roots_b, arms_b):
        return (
            [{((l[1], l[0]), (r[1], r[0])): v.conj() for (l, r), v in rs.items()} for rs in roots_b],
            tuple(a.conj() for a in arms_b),
        )

    def _kick_batch(roots_b, mu_vec, ket=True, create=True):
        b_n = next(iter(roots_b[0].values())).shape[0]
        fn = comb_multi.kick_ket if ket else comb_multi.kick_bra
        kicked = [fn([{k: v[i] for k, v in rs.items()} for rs in roots_b], mu_vec, create=create) for i in range(b_n)]
        return [{k: jnp.stack([r[s][k] for r in kicked], axis=0) for k in kicked[0][s]} for s in range(n_sites)]

    def _unpack_batch_snapshots(saved, steps, n_batch):
        out_list = []
        for step_k in steps:
            rb_s, ab_s = saved[step_k]
            for i in range(n_batch):
                out_list.append((
                    [{k: v[i] for k, v in rs.items()} for rs in rb_s],
                    tuple(a[i] for a in ab_s),
                ))
        return out_list

    def _run_backward(f_bwd_eg, f_bwd_fe, bwd_exact):
        if can_reuse_bwd and f_bwd_eg is None and f_bwd_fe is None and k_mu4 in cache.setdefault('bwd', {}):
            return cache['bwd'][k_mu4][:2]
        b_eg = b_fe = None
        if need_eg:
            o_eg0 = comb_multi.kick_ket(vac_r, mu4, create=True)
            b_eg = comb_multi.evolve_state(
                o_eg0, vac_a_bwd, h_rot, bath, bwd_steps[-1], step_fs,
                degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True,
                fut=f_bwd_eg, save_steps=bwd_steps, prebuilt=prep, basis=basis, exact=bwd_exact,
            )
        if need_fe:
            o_fe0 = comb_multi.kick_ket(comb_multi.identity_network(n_sites, 1), mu4, create=True)
            b_fe = comb_multi.evolve_state(
                o_fe0, vac_a_bwd, h_rot, bath, bwd_steps[-1], step_fs,
                degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True,
                fut=f_bwd_fe, save_steps=bwd_steps, prebuilt=prep, basis=basis, exact=bwd_exact,
            )
        if can_reuse_bwd and f_bwd_eg is None and f_bwd_fe is None:
            batch_eg_c = (comb_multi.prepare_bra_batch(
                [b_eg[k] for k in bwd_steps], pair_mats=prep['pair_mats'], log_scales=prep['log_scales'],
            ) if b_eg is not None else None)
            batch_fe_c = (comb_multi.prepare_bra_batch(
                [b_fe[k] for k in bwd_steps], pair_mats=prep['pair_mats'], log_scales=prep['log_scales'],
            ) if b_fe is not None else None)
            cache['bwd'][k_mu4] = (b_eg, b_fe, batch_eg_c, batch_fe_c)
        return b_eg, b_fe

    def _run_2des_pass(adjoint, guide):
        if adjoint:
            f_bwd_eg = None if guide is None else guide['fut_bwd_eg']
            f_bwd_fe = None if guide is None else guide['fut_bwd_fe']
            b_eg, b_fe = _run_backward(f_bwd_eg, f_bwd_fe, 'auto')
            f_t1 = f_t2 = None
            q_idx2 = _sample_from(bwd_steps, q_samples)

            # Build waiting-period (t2) observability targets including within-t2 backward evolution.
            q_states_2_raw = []
            q2_at_t1 = []
            reuse_t2 = can_reuse_bwd and f_bwd_eg is None and f_bwd_fe is None
            if reuse_t2 and k_mu34 in cache.setdefault('f_t2', {}):
                q_states_2_raw, q2_at_t1, f_t2 = cache['f_t2'][k_mu34]
            elif need_reph_se or need_nr_se:
                for k in q_idx2:
                    if b_eg is not None and (p_set & {'R1', 'R4'}):
                        q_states_2_raw.append((comb_multi.kick_bra(b_eg[k][0], mu3, create=True), b_eg[k][1]))
                    if b_fe is not None and (p_set & {'R3', 'R6'}):
                        q_states_2_raw.append((comb_multi.kick_ket(b_fe[k][0], mu3, create=False), b_fe[k][1]))
                if t2_max == 0:
                    q2_for_t2 = q_states_2_raw
                    q2_at_t1 = q_states_2_raw
                else:
                    seed_idx = _sample_from(list(range(len(q_states_2_raw))), t2_pilot_samples)
                    t2_samp_f2 = _sample_from(list(range(t2_max + 1)), t2_pilot_samples)
                    t2_samp_t1 = _sample_from(t2_steps, t2_pilot_samples)
                    t2_samp_all = sorted(set(t2_samp_f2) | set(t2_samp_t1))
                    q2_b, aq2_b = comb_multi.stack_states([q_states_2_raw[i] for i in seed_idx], arm_rank=pil_arm)
                    q2_bwd = comb_multi.evolve_states_batch(
                        q2_b, aq2_b, h_rot, bath, t2_samp_all[-1], step_fs,
                        degree=degree, arm_rank=pil_arm, back_rank=pil_back,
                        k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True,
                        save_steps=t2_samp_all, prebuilt=prep, basis=basis, exact='auto',
                    )
                    n_seed = len(seed_idx)
                    q2_for_t2 = q_states_2_raw + _unpack_batch_snapshots(q2_bwd, [s2 for s2 in t2_samp_f2 if s2 > 0], n_seed)
                    q2_at_t1 = _unpack_batch_snapshots(q2_bwd, t2_samp_t1, n_seed)
                q_states_2 = (
                    q2_for_t2 + [comb_multi.adjoint_state(*q) for q in q2_for_t2]
                    if (need_reph_se and need_nr_se) else q2_for_t2
                )
                f_t2 = comb_multi.build_observability_from_states(
                    q_states_2, prep['mode_counts'], observability='full',
                    bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                    backbone_bundle_rank=bundle_rank, leg_metrics=leg_metrics,
                )
                if reuse_t2:
                    cache['f_t2'][k_mu34] = (q_states_2_raw, q2_at_t1, f_t2)

            # Build reversed t1 observability targets across GSB (R2/R5) and SE/ESA (R1/R3/R4/R6), including within-t1 backward horizon.
            if n1 > 0:
                q1_seeds = []
                if b_eg is not None and need_gsb:
                    t2_idx_g = _sample_from(list(range(len(t2_steps))), t2_pilot_samples)
                    for k in q_idx2:
                        r_g0, a_g0 = comb_multi.kick_ket(b_eg[k][0], mu3, create=False), b_eg[k][1]
                        for j2 in t2_idx_g:
                            r_gw, a_gw = _apply_gsb_reortho(r_g0, a_g0, gsb_gates_adj[j2], primal=False)
                            if 'R5' in p_set:
                                q1_seeds.append((comb_multi.kick_ket(r_gw, mu2, create=True), a_gw))
                            if 'R2' in p_set:
                                r_gd, a_gd = comb_multi.adjoint_state(r_gw, a_gw)
                                q1_seeds.append((comb_multi.kick_ket(r_gd, mu2, create=True), a_gd))
                if q2_at_t1:
                    for r_q, a_q in q2_at_t1:
                        if need_reph_se:
                            q1_seeds.append(comb_multi.adjoint_state(comb_multi.kick_ket(r_q, mu2, create=False), a_q))
                        if need_nr_se:
                            q1_seeds.append((comb_multi.kick_bra(r_q, mu2, create=False), a_q))
                if q1_seeds:
                    t1_bwd_samp = _sample_from(list(range(t1_steps[-1] + 1)), t2_pilot_samples)
                    t1_bwd_pos = [s1 for s1 in t1_bwd_samp if s1 > 0]
                    if t1_bwd_pos:
                        s1_idx = _sample_from(list(range(len(q1_seeds))), t2_pilot_samples)
                        q1_b, aq1_b = comb_multi.stack_states([q1_seeds[i] for i in s1_idx], arm_rank=pil_arm)
                        q1_bwd = comb_multi.evolve_states_batch(
                            q1_b, aq1_b, h_rot, bath, t1_bwd_pos[-1], step_fs,
                            degree=degree, arm_rank=pil_arm, back_rank=pil_back,
                            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True,
                            save_steps=t1_bwd_pos, prebuilt=prep, basis=basis, exact='auto',
                        )
                        q_states_1 = q1_seeds + _unpack_batch_snapshots(q1_bwd, t1_bwd_pos, len(s1_idx))
                    else:
                        q_states_1 = q1_seeds
                    f_t1 = comb_multi.build_observability_from_states(
                        q_states_1, prep['mode_counts'], observability='full',
                        bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                        backbone_bundle_rank=bundle_rank, leg_metrics=leg_metrics,
                    )
            return dict(bwd_eg=b_eg, bwd_fe=b_fe, fut_t1=f_t1, fut_t2=f_t2, info={})

        f_t1 = None if guide is None else guide['fut_t1']
        f_t2 = None if guide is None else guide['fut_t2']
        p_eg_states, p_fe_states = [], []
        a_pil = None
        if (need_gsb or need_reph_se or need_nr_se) and pil_t1_idx:
            a_pil0 = comb_multi.kick_ket(vac_r, mu1, create=True)
            a_pil = comb_multi.evolve_state(
                a_pil0, vac_a, h_rot, bath, pil_t1_idx[-1], step_fs,
                degree=degree, arm_rank=pil_arm, back_rank=pil_back,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False,
                fut=f_t1, save_steps=pil_t1_idx, prebuilt=prep, basis=basis, exact='auto',
            )
        if need_gsb and a_pil is not None:
            t2_idx_g = _sample_from(list(range(len(t2_steps))), t2_pilot_samples)
            for k in pil_t1_idx:
                r1_nr, a1_nr = a_pil[k]
                if 'R2' in p_set:
                    r1_re, a1_re = comb_multi.adjoint_state(r1_nr, a1_nr)
                    r2_g = comb_multi.kick_ket(comb_multi.kick_bra(r1_re, mu2, create=False), mu3, create=True)
                    for j2 in t2_idx_g:
                        p_eg_states.append(_apply_gsb_reortho(r2_g, a1_re, gsb_gates[j2], primal=True))
                if 'R5' in p_set:
                    r5_g = comb_multi.kick_ket(comb_multi.kick_ket(r1_nr, mu2, create=False), mu3, create=True)
                    for j2 in t2_idx_g:
                        p_eg_states.append(_apply_gsb_reortho(r5_g, a1_nr, gsb_gates[j2], primal=True))
        if (need_fe or (need_eg and (need_reph_se or need_nr_se))) and pil_t2_idx and a_pil is not None:
            t1_seed_idx = _sample_from(pil_t1_idx, t2_pilot_samples)
            y0_seeds = []
            for k in t1_seed_idx:
                r1_nr, a1_nr = a_pil[k]
                if need_reph_se:
                    r1_re, a1_re = comb_multi.adjoint_state(r1_nr, a1_nr)
                    y0_seeds.append((comb_multi.kick_ket(r1_re, mu2, create=True), a1_re))
                else:
                    y0_seeds.append((comb_multi.kick_bra(r1_nr, mu2, create=True), a1_nr))
            if len(y0_seeds) == 1:
                y_pil = comb_multi.evolve_state(
                    y0_seeds[0][0], y0_seeds[0][1], h_rot, bath, pil_t2_idx[-1], step_fs,
                    degree=degree, arm_rank=pil_arm, back_rank=pil_back,
                    k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False,
                    fut=f_t2, save_steps=pil_t2_idx, prebuilt=prep, basis=basis, exact='auto',
                )
                y_snaps = [y_pil[k] for k in pil_t2_idx]
            else:
                y0_b, ay0_b = comb_multi.stack_states(y0_seeds, arm_rank=pil_arm)
                y_pil_b = comb_multi.evolve_states_batch(
                    y0_b, ay0_b, h_rot, bath, pil_t2_idx[-1], step_fs,
                    degree=degree, arm_rank=pil_arm, back_rank=pil_back,
                    k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False,
                    fut=f_t2, save_steps=pil_t2_idx, prebuilt=prep, basis=basis, exact='auto',
                )
                y_snaps = _unpack_batch_snapshots(y_pil_b, pil_t2_idx, len(y0_seeds))
            for r_y, a_y in y_snaps:
                pil_pairs = [(r_y, a_y)]
                if need_reph_se and need_nr_se:
                    pil_pairs.append(comb_multi.adjoint_state(r_y, a_y))
                for r_p, a_p in pil_pairs:
                    if need_eg and (p_set & {'R1', 'R4'}):
                        p_eg_states.append((comb_multi.kick_bra(r_p, mu3, create=False), a_p))
                    if need_fe:
                        p_fe_states.append((comb_multi.kick_ket(r_p, mu3, create=True), a_p))
        fut_bwd_eg = (comb_multi.build_observability_from_states(
            p_eg_states, prep['mode_counts'], observability='full',
            bundle_rank=bundle_rank, backbone_bt=backbone_bt,
            backbone_bundle_rank=bundle_rank, leg_metrics=leg_metrics, adjoint_guide=True,
        ) if (need_eg and p_eg_states) else None)
        fut_bwd_fe = (comb_multi.build_observability_from_states(
            p_fe_states, prep['mode_counts'], observability='full',
            bundle_rank=bundle_rank, backbone_bt=backbone_bt,
            backbone_bundle_rank=bundle_rank, leg_metrics=leg_metrics, adjoint_guide=True,
        ) if (need_fe and p_fe_states) else None)
        return dict(fut_bwd_eg=fut_bwd_eg, fut_bwd_fe=fut_bwd_fe, info={})

    obs_out = bt.build_observability(_run_2des_pass, observability=observability, dual_iters=dual_iters)
    if observability == 'full':
        bwd_eg, bwd_fe = obs_out['bwd_eg'], obs_out['bwd_fe']
        fut_t1, fut_t2 = obs_out['fut_t1'], obs_out['fut_t2']
    else:
        bwd_eg, bwd_fe = _run_backward(None, None, exact_flag)
        fut_t1 = fut_t2 = None

    if can_reuse_bwd and k_mu4 in cache.get('bwd', {}):
        batch_eg, batch_fe = cache['bwd'][k_mu4][2], cache['bwd'][k_mu4][3]
    else:
        batch_eg = (comb_multi.prepare_bra_batch(
            [bwd_eg[k] for k in bwd_steps], pair_mats=prep['pair_mats'], log_scales=prep['log_scales'],
        ) if bwd_eg is not None else None)
        batch_fe = (comb_multi.prepare_bra_batch(
            [bwd_fe[k] for k in bwd_steps], pair_mats=prep['pair_mats'], log_scales=prep['log_scales'],
        ) if bwd_fe is not None else None)

    reuse_fwd = cache is not None and observability != 'full'
    fwd_cache = cache.setdefault('fwd_unweighted', {}) if reuse_fwd else None
    if reuse_fwd and k_mu12 in fwd_cache:
        a_saved, y2_cache = fwd_cache[k_mu12]
    else:
        a0_r = comb_multi.kick_ket(vac_r, mu1, create=True)
        a_saved = comb_multi.evolve_state(
            a0_r, vac_a, h_rot, bath, t1_steps[-1], step_fs,
            degree=degree, arm_rank=arm_rank, back_rank=back_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t1,
            save_steps=t1_steps, prebuilt=prep, basis=basis, exact=exact_flag,
        )
        y2_cache = {}
        if reuse_fwd:
            fwd_cache[k_mu12] = (a_saved, y2_cache)

    out = {k: np.zeros((len(t1_steps), len(t2_steps), len(bwd_steps)), dtype=np.complex128) for k in pathways}

    # Single unified R1-R6 pulse/sign/readout definition shared by scalar (bs==1) and batched (bs>1) paths.
    bs = max(1, int(t1_batch_size))
    batched = bs > 1
    kick_op = _kick_batch if batched else (lambda r, m, ket=True, create=True: (comb_multi.kick_ket if ket else comb_multi.kick_bra)(r, m, create=create))
    adj_op = _adjoint_batch if batched else comb_multi.adjoint_state
    xform_op = _transform_arms_b if batched else _transform_arms
    evolve_op = comb_multi.evolve_states_batch if batched else comb_multi.evolve_state
    inner_op = comb_multi.batch_comb_inner_many if batched else comb_multi.batch_comb_inner

    def _write(key, start_idx, end_idx, j2, val, sign=1.0):
        arr = sign * np.asarray(val)
        if batched:
            out[key][start_idx:end_idx, j2, :] = arr[:end_idx - start_idx]
        else:
            out[key][start_idx, j2, :] = arr

    def _readout_se_esa(r2, a2, start_idx, end_idx, j2, se_key, esa_key):
        if se_key in p_set:
            _write(se_key, start_idx, end_idx, j2, inner_op(batch_eg, kick_op(r2, mu3, ket=False, create=False), a2))
        if esa_key in p_set and batch_fe is not None:
            _write(esa_key, start_idx, end_idx, j2, inner_op(batch_fe, kick_op(r2, mu3, ket=True, create=True), a2), sign=-1.0)

    n_t1 = len(t1_steps)
    for start in range(0, n_t1, bs):
        end = min(n_t1, start + bs)
        chunk_s1 = t1_steps[start:end]
        actual = len(chunk_s1)
        pad_s1 = chunk_s1 + [chunk_s1[-1]] * (bs - actual) if (n_t1 > bs and actual < bs) else chunk_s1
        nr_list = [a_saved[s1] for s1 in pad_s1]
        reph_list = [comb_multi.adjoint_state(r, a) for r, a in nr_list]

        def _prep_state(pairs):
            return comb_multi.stack_states(pairs, arm_rank=arm_rank) if batched else pairs[0]

        for key, src_list, is_ket_p2 in (('R2', reph_list, False), ('R5', nr_list, True)):
            if key in p_set:
                p2_fn = comb_multi.kick_ket if is_ket_p2 else comb_multi.kick_bra
                rg, ag = _prep_state([(comb_multi.kick_ket(p2_fn(r, mu2, create=False), mu3, create=True), a) for r, a in src_list])
                for j2 in range(len(t2_steps)):
                    _write(key, start, end, j2, inner_op(batch_eg, rg, xform_op(ag, gsb_gates[j2])))

        if need_reph_se or need_nr_se:
            if reuse_fwd and start in y2_cache:
                y2_saved = y2_cache[start]
            else:
                if need_reph_se:
                    y0_r, y0_a = _prep_state([(comb_multi.kick_ket(r, mu2, create=True), a) for r, a in reph_list])
                else:
                    y0_r, y0_a = _prep_state([(comb_multi.kick_bra(r, mu2, create=True), a) for r, a in nr_list])
                y2_saved = evolve_op(
                    y0_r, y0_a, h_rot, bath, t2_max, step_fs,
                    degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t2,
                    save_steps=t2_steps, prebuilt=prep, basis=basis, exact=exact_flag,
                )
                if reuse_fwd:
                    y2_cache[start] = y2_saved
            for j2, s2 in enumerate(t2_steps):
                r2, a2 = y2_saved[s2]
                if need_reph_se:
                    _readout_se_esa(r2, a2, start, end, j2, 'R1', 'R3')
                    if need_nr_se:
                        r2_nr, a2_nr = adj_op(r2, a2)
                        _readout_se_esa(r2_nr, a2_nr, start, end, j2, 'R4', 'R6')
                else:
                    _readout_se_esa(r2, a2, start, end, j2, 'R4', 'R6')

    t1 = np.asarray(t1_steps, dtype=np.float64) * step_fs
    t2 = np.asarray(t2_steps, dtype=np.float64) * step_fs
    t3 = np.asarray(bwd_steps, dtype=np.float64) * step_fs
    return t1, t2, t3, out, w_ref


def solve_2des(
    hamiltonian, bath, dipoles, n1, n2, n3, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, bundle_rank=16,
    dual_arm_rank=None, dual_back_rank=None,
    k_exp=2, krylov_dim=6, observability='full', backbone_bt=True,
    dual_iters=0, frame_freq=None, t2_save=None,
    pathways=('R1', 'R2', 'R3', 'R4', 'R5', 'R6'),
    q_samples=24, t2_pilot_samples=4, sample_stride=1, t1_batch_size=16,
    basis='bargmann', custom_metric=None,
):
    """3rd-order 2DES response functions `R1..R6(t1, t2, t3)` driven by `bt.build_observability`."""
    return _solve_2des_impl(
        hamiltonian, bath, dipoles, n1, n2, n3, step_fs,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank, bundle_rank=bundle_rank,
        dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
        k_exp=k_exp, krylov_dim=krylov_dim, observability=observability, backbone_bt=backbone_bt,
        dual_iters=dual_iters, frame_freq=frame_freq, t2_save=t2_save,
        pathways=pathways, q_samples=q_samples, t2_pilot_samples=t2_pilot_samples,
        sample_stride=sample_stride, t1_batch_size=t1_batch_size,
        basis=basis, custom_metric=custom_metric,
    )


def isotropic_2des(hamiltonian, bath, dipole_vectors, n1, n2, n3, step_fs, *, polarization='parallel', **kwargs):
    """Exact $SO(3)$ rotational average of 2DES for `'parallel'` (`<zzzz>`), `'magic_angle'`, or `'cross'` (`<zzyy>`)."""
    raw = np.asarray(dipole_vectors)
    vecs = raw.astype(np.complex128 if np.iscomplexobj(raw) else np.float64)
    if vecs.ndim != 2 or vecs.shape[1] != 3:
        raise ValueError(f'dipole_vectors must have shape (N, 3), got {vecs.shape}.')
    if polarization not in ('parallel', 'magic_angle', 'cross'):
        raise ValueError(f"polarization must be 'parallel', 'magic_angle', or 'cross', got {polarization!r}.")

    axes = comb_multi.ICOSAHEDRON_POLARIZATIONS
    par_terms = [(1.0 / len(axes), vecs @ e_vec) for e_vec in axes]
    ma_terms = [(1.0 / 9.0, (vecs[:, a], vecs[:, a], vecs[:, b], vecs[:, b])) for a in range(3) for b in range(3)]
    if polarization == 'parallel':
        terms = par_terms
    elif polarization == 'magic_angle':
        terms = ma_terms
    else:
        terms = [(1.5 * w, d) for w, d in ma_terms] + [(-0.5 * w, d) for w, d in par_terms]

    def _nonzero(dip):
        return (all(np.any(m != 0.0) for m in dip)
                if isinstance(dip, tuple) else bool(np.any(dip != 0.0)))

    active = [t for t in terms if _nonzero(t[1])] or terms[:1]
    cache = {}
    out_avg = None
    for weight, dip in active:
        t1, t2, t3, res, w_ref = _solve_2des_impl(
            hamiltonian, bath, dip, n1, n2, n3, step_fs, cache=cache, **kwargs,
        )
        if out_avg is None:
            out_avg = {k: weight * v for k, v in res.items()}
        else:
            for k in out_avg:
                out_avg[k] += weight * res[k]
    return t1, t2, t3, out_avg, w_ref


def spectrum_2des(t1, t3, responses, w_ref=0.0, *, pad_factor=4, gamma_fs=0.0):
    """2D Fourier transform of `(R1..R6)` into absorptive `(w1, w3)` spectrum."""
    dt1 = float(t1[1] - t1[0]) if len(t1) > 1 else (float(t3[1] - t3[0]) if len(t3) > 1 else 1.0)
    dt3 = float(t3[1] - t3[0]) if len(t3) > 1 else dt1
    n1, n3 = len(t1), len(t3)
    m1 = int(2 ** np.ceil(np.log2(max(2, n1 * pad_factor))))
    m3 = int(2 ** np.ceil(np.log2(max(2, n3 * pad_factor))))
    w1_win = np.ones(n1, dtype=np.float64); w1_win[0] = 0.5
    w3_win = np.ones(n3, dtype=np.float64); w3_win[0] = 0.5
    if gamma_fs > 0.0:
        w1_win *= np.exp(-t1 / gamma_fs)
        w3_win *= np.exp(-t3 / gamma_fs)
    ref_arr = next(iter(responses.values()))
    zero = np.zeros_like(ref_arr)
    r_reph = sum((responses[k] for k in ('R1', 'R2', 'R3') if k in responses), zero.copy())
    r_nr = sum((responses[k] for k in ('R4', 'R5', 'R6') if k in responses), zero.copy())
    win = w1_win[:, None, None] * w3_win[None, None, :]
    s_reph = np.fft.fftshift(np.fft.ifft(np.fft.fft(r_reph * win, n=m1, axis=0), n=m3, axis=2) * (m3 * dt1 * dt3), axes=(0, 2))
    s_nr = np.fft.fftshift(np.fft.ifft(np.fft.ifft(r_nr * win, n=m1, axis=0), n=m3, axis=2) * (m1 * m3 * dt1 * dt3), axes=(0, 2))
    w1_cm = np.fft.fftshift(np.fft.fftfreq(m1, d=dt1)) * (2.0 * np.pi / bath_mod.CM_TO_RAD_FS) + w_ref
    w3_cm = np.fft.fftshift(np.fft.fftfreq(m3, d=dt3)) * (2.0 * np.pi / bath_mod.CM_TO_RAD_FS) + w_ref
    return w1_cm, w3_cm, (s_reph + s_nr).real, s_reph, s_nr


# ---------------------------------------------------------------------------
# 3. Unified 2^N many-body open comb solver (any MPO, any bath)
# ---------------------------------------------------------------------------

@partial(
    jax.jit,
    static_argnames=(
        'has_bath', 'back_rank', 'arm_rank', 'k_exp', 'krylov_dim',
        'sub_half', 'n_substeps', 'back_exact', 'arm_exact_modes',
        'uniform_arms', 'alpha_sys',
    ),
)
def _manybody_step_jit(
    r_cur, a_cur, at_cur, mpo_fwd, half_step, full_step,
    gates, bundles, back_tensors, back_heads, back_arm_bases, arm_exact_vecs, trace_vecs, leg_metrics,
    *, has_bath, back_rank, arm_rank, k_exp, krylov_dim, sub_half, n_substeps,
    back_exact, arm_exact_modes, uniform_arms, alpha_sys,
):
    arm_exacts = tuple(
        None if m == 'none' else ('e0' if m == 'e0' else v)
        for m, v in zip(arm_exact_modes, arm_exact_vecs)
    )
    n_sites = len(r_cur)
    if has_bath:
        r_cur = comb_pauli._tdvp_core(
            r_cur, mpo_fwd, half_step, 0, back_rank, k_exp, krylov_dim, sub_half, True,
            back_tensors, back_heads, at_cur, back_exact,
        )
        r_cur, a_cur, at_cur, log_taus = comb_pauli._arm_sweep_trace(
            r_cur, a_cur, at_cur, mpo_fwd, gates, bundles, arm_rank, back_rank, k_exp,
            arm_exacts, back_exact, uniform_arms, alpha=alpha_sys,
            leg_metrics=leg_metrics, back_arm_bases=back_arm_bases,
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
        log_taus = None
    if back_exact is not None or not has_bath:
        frame = comb_pauli.vacuum_frame(r_cur, log_taus)
    else:
        frame = tuple(
            jnp.einsum('lpib,i->lpb', r_cur[s], arm_ops.contract_arm(a_cur[s], trace_vecs[s]))
            for s in range(n_sites)
        )
    return r_cur, a_cur, at_cur, frame, comb_pauli.trace_frame(frame)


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
    stop_tol=1e-2,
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
    custom_metric=None,
    future_metric=None,
    emit=None,
):
    """Evolve any `2^N` Pauli-comb Liouvillian MPO with no bath, Gaussian bath, or coupled bosonic bath."""
    t_start = time.perf_counter()
    back_exact = _observability_exact(observability)
    if observability == 'full' and future_metric is None and not observables:
        raise ValueError("solve_manybody(..., observability='full') requires explicit `observables` (or `future_metric`).")
    n_sites = len(mpo_fwd)
    alpha_sys = comb_pauli.pauli_alpha(n_sites)
    is_coupled = isinstance(bath, dict) and 'omega' in bath

    built = None
    site_params, shared_bath = None, True
    if is_coupled:
        if custom_metric is not None:
            raise ValueError('custom_metric is only supported for Gaussian baths, not coupled bosonic MPOs.')
        if 'eig_vals' not in bath:
            raise ValueError("Coupled bath dict must specify explicit 'eig_vals' (e.g. (0.0, 1.0) or (-1.0, +1.0)).")
        built = bath_mod.build_coupled_mpos(
            bath['omega'], bath['gamma'], bath['c'], bath['nfs'],
            eig_vals=bath['eig_vals'],
            gamma_up=bath.get('gamma_up'),
            basis=bath.get('basis', 'fock'),
            n_bars=bath.get('n_bars'),
        )
        has_bath = True
    elif bath is not None:
        raw_baths, shared_bath = bath_mod.normalize_bath(bath, n_sites)
        site_params = [bath_mod.bath_parameters(raw) for raw in raw_baths]
        has_bath = any(p.shape[0] > 0 for p in site_params)
    else:
        has_bath = False

    t_bt_s = time.perf_counter()
    if future_metric is not None and observability != 'full':
        raise ValueError(
            f"future_metric requires observability='full'; got observability={observability!r}."
        )
    if is_coupled:
        if future_metric is not None:
            fut = future_metric
        else:
            def _run_coupled_pass(adjoint, guide):
                return comb_pauli.build_coupled_future(
                    n_sites, mpo_adj if adjoint else mpo_fwd, built, step,
                    observables=(observables if adjoint else [init_roots]),
                    max_lags=max_lags, stop_tol=stop_tol,
                    dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
                    bundle_rank=bundle_rank, arm_bt=arm_bt, backbone_bt=backbone_bt,
                    backbone_bundle_rank=backbone_bundle_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, arm_krylov_dim=arm_krylov_dim,
                    n_substeps=n_substeps, seed=seed, adjoint=adjoint, guide=guide,
                )

            fut = bt.build_observability(_run_coupled_pass, observability=observability, dual_iters=dual_iters)
        leg_metrics = trace_vecs = arm_exacts = None
    else:
        leg_metrics = (bath_mod.metric(basis, site_params, shared_bath, degree, n_sites=n_sites, custom_metric=custom_metric)
                       if has_bath else [bt.LocalMetric()] * n_sites)
        trace_vecs = tuple(lm.trace_vec for lm in leg_metrics)
        arm_exacts = tuple(None if back_exact is None else ('e0' if tv is None else tv) for tv in trace_vecs)
        if future_metric is not None:
            fut = future_metric
        else:
            def _run_gaussian_pass(adjoint, guide):
                return comb_pauli.build_future(
                    n_sites, mpo_adj if adjoint else mpo_fwd, site_params, shared_bath, step,
                    degree=degree, observables=(observables if adjoint else [init_roots]),
                    max_lags=max_lags, stop_tol=stop_tol,
                    dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
                    bundle_rank=bundle_rank, arm_bt=arm_bt, backbone_bt=backbone_bt,
                    backbone_bundle_rank=backbone_bundle_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps, seed=seed,
                    basis=basis, adjoint_bath=adjoint, guide=guide, custom_metric=custom_metric,
                )

            fut = bt.build_observability(_run_gaussian_pass, observability=observability, dual_iters=dual_iters)

    wall_bt = time.perf_counter() - t_bt_s
    bundles, back_bundle = fut['bundles'], fut['back_bundle']
    back_arm_bases = (
        fut.get('back_arm_bases')
        if fut.get('back_arm_bases') is not None
        else (None if bundles is None else [None if b is None else b[0] for b in bundles])
    )
    n_steps = int(round(t_max / step))
    sub_half, sub_full = comb_pauli.strang_substeps(n_substeps, has_bath=has_bath)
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
        roots = comb_pauli.canonicalize(init_roots, cap=back_rank, exact=back_exact)
        roots, arms, log_taus = comb_pauli.init_coupled_arms(roots, built['v_vac'])
        arm_transfers = (
            [arm_ops.bundle_overlap(
                back_arm_bases[s] if (back_arm_bases is not None and back_arm_bases[s] is not None) else None,
                arms[s], a_dim=roots[s].shape[2],
            ) for s in range(n_sites)]
            if back_bundle is not None else None
        )
        a_tcap = arm_rank if arm_tdvp_rank is None else arm_tdvp_rank
        arm_t_vecs = built['t_vecs'] if back_exact is not None else None

        def _coupled_frame(r_cur, a_cur):
            if back_exact is not None:
                return comb_pauli.vacuum_frame(r_cur, tuple(log_taus))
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
                b_t, b_h = bundles[s] if (bundles is not None and bundles[s] is not None) else (None, None)
                roots[s], arms[s], tr, log_taus[s] = comb_pauli.update_coupled_arm(
                    roots[s], arms[s], built['mpos'], arm_t_vecs, step,
                    cap=arm_rank, tdvp_cap=a_tcap, krylov_dim=arm_krylov_dim,
                    bundle=b_t, heads=b_h,
                    left_tr=left_tr, right_tr=right_trs[s], alpha=alpha_sys,
                )
                if arm_transfers is not None:
                    if b_t is not None:
                        arm_transfers[s] = tr
                    else:
                        bab_s = back_arm_bases[s] if (back_arm_bases is not None and back_arm_bases[s] is not None) else None
                        arm_transfers[s] = arm_ops.bundle_overlap(bab_s, arms[s], a_dim=roots[s].shape[2])
            roots = comb_pauli.apply_tdvp(
                roots, mpo_fwd, 0.5 * step, n_sites - 1, back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_half,
                back_bundle=back_bundle, arm_transfers=arm_transfers, exact=back_exact,
            )
            fk = _coupled_frame(roots, arms)
            _record(step_idx * step, comb_pauli.trace_frame(fk), observe(fk), max(int(t.shape[3]) for t in roots))
    else:
        if has_bath:
            raw_gates_list = bath_mod.step_gates(
                basis, site_params, shared_bath, step, degree,
                n_sites=n_sites, adjoint=False, metrics=leg_metrics,
            )
            gates = tuple(tuple(sg[k] for k in range(sg.shape[0])) for sg in raw_gates_list)
            site_dims = tuple(tuple(g.shape[-1] for g in sg) for sg in gates)
            arms = [
                arm_ops.initial_arms((site_dims[s],), 1, init_vec=leg_metrics[s].init_vec, bond=arm_rank)[0]
                for s in range(n_sites)
            ]
        else:
            gates = arms = site_dims = None

        arm_dims = ([a[0].shape[0] if len(a) > 0 else 1 for a in arms] if has_bath else None)
        roots = comb_pauli.canonicalize(init_roots, cap=back_rank, exact=back_exact, arm_dims=arm_dims)
        arm_transfers = (
            tuple(
                arm_ops.bundle_overlap(
                    back_arm_bases[s] if (back_arm_bases is not None and back_arm_bases[s] is not None) else None,
                    arms[s] if arms is not None else None, a_dim=roots[s].shape[2],
                )
                for s in range(n_sites)
            )
            if back_bundle is not None else None
        )
        back_tensors, back_heads = back_bundle if back_bundle is not None else (None, None)
        half_step = jnp.asarray(0.5 * step, dtype=jnp.float64)
        full_step = jnp.asarray(step, dtype=jnp.float64)
        arm_splits = [arm_ops._split_exact_arg(ex) for ex in arm_exacts]
        arm_exact_modes = tuple(m for m, _ in arm_splits)
        arm_exact_vecs = tuple(v for _, v in arm_splits)
        leg_metrics_t = tuple(leg_metrics)
        uniform_arms = (
            has_bath and n_sites >= 4 and len(arms[0]) > 0
            and len(set(arm_exact_modes)) == 1
            and (arm_exact_modes[0] != 'vec' or all(v.shape == arm_exact_vecs[0].shape for v in arm_exact_vecs))
            and all(len(a) == len(arms[0]) and all(x.shape == y.shape for x, y in zip(a, arms[0])) for a in arms)
            and (all(lm.is_ortho for lm in leg_metrics_t)
                 or all(not lm.is_ortho and lm.to_ortho.shape == leg_metrics_t[0].to_ortho.shape
                        and (lm.init_vec is None) == (leg_metrics_t[0].init_vec is None)
                        and (lm.init_vec is None or lm.init_vec.shape == leg_metrics_t[0].init_vec.shape)
                        for lm in leg_metrics_t))
        )

        roots_t = tuple(roots)
        arms_t = tuple(arms) if arms is not None else None
        if back_exact is not None or not has_bath:
            f0 = comb_pauli.vacuum_frame(roots_t)
        else:
            f0 = tuple(
                jnp.einsum('lpib,i->lpb', roots_t[s], arm_ops.contract_arm(arms_t[s], trace_vecs[s]))
                for s in range(n_sites)
            )
        _record(0.0, comb_pauli.trace_frame(f0), observe(f0), max(int(t.shape[3]) for t in roots_t))
        for step_idx in range(1, n_steps + 1):
            roots_t, arms_t, arm_transfers, fk, tr_k = _manybody_step_jit(
                roots_t, arms_t, arm_transfers, mpo_fwd, half_step, full_step,
                gates, bundles, back_tensors, back_heads, back_arm_bases, arm_exact_vecs, trace_vecs, leg_metrics_t,
                has_bath=has_bath, back_rank=back_rank, arm_rank=arm_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, sub_half=sub_half, n_substeps=sub_full,
                back_exact=back_exact, arm_exact_modes=arm_exact_modes,
                uniform_arms=uniform_arms, alpha_sys=alpha_sys,
            )
            _record(step_idx * step, tr_k, observe(fk), max(int(t.shape[3]) for t in roots_t))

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
