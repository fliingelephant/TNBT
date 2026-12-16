"""Public time-domain solvers for the single-exciton and Pauli combs."""
from functools import partial
from math import floor
import time

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bath as bath_mod
from tnbt.observability import build_observability, exact_constraint, lag_measure, provenance
from tnbt.tn import arm as arm_ops, comb, comb_1ex, comb_pauli


def _state_precision(*tensors):
    """Common real precision of the occupied model, state and observable coordinates."""
    dtypes = (x.dtype for x in jax.tree.leaves(tensors) if hasattr(x, 'dtype') and x.size)
    return np.empty((), dtype=jnp.result_type(0., *dtypes)).real.dtype


def _promote(tree, precision):
    """Promote numerical leaves while preserving real Hermitian sectors."""
    return jax.tree.map(lambda a: jnp.asarray(a, dtype=jnp.result_type(a, precision)), tree)


def _guide(run_pass, mode, iterations, cached, targets, arms, backbone, frame, model, prep):
    """Resolve one source of cut weights before allocating pilot trajectories."""
    if cached is not None:
        if isinstance(cached, (list, tuple)):
            if not cached:
                raise ValueError('Per-step future_metric sequence must be non-empty.')
            validated = [
                _guide(run_pass, mode, iterations, item, targets, arms, backbone, frame, model, prep)
                for item in cached
            ]
            first = validated[0]
            return dict(
                first,
                step_guides=validated,
                info=dict(first['info'], guide_schedule='per_step', n_step_guides=len(validated)),
            )
        if mode != 'full':
            raise ValueError("future_metric requires observability='full'.")
        if targets is not None:
            raise ValueError("Specify either observables or future_metric.")
        cached_frame = cached.get('frame')
        if cached_frame is None or cached_frame[:3] != frame[:3]:
            raise ValueError('Cached guide has a different topology, bath basis, or cut dimensions.')
        a, tree_a = jax.tree.flatten(cached_frame[3:])
        b, tree_b = jax.tree.flatten(frame[3:])
        if tree_a != tree_b or any(not np.array_equal(x, y) for x, y in zip(a, b)):
            raise ValueError('Cached guide has different local coordinates.')
        if (cached['info']['arm_bt'], cached['info']['backbone_bt']) != (arms, backbone):
            raise ValueError('Cached guide targets different cuts.')
        n_sites = len(frame[2])
        bundles, back = cached['bundles'], cached['back_bundle']
        if bundles is not None and (not arms or len(bundles) != n_sites):
            raise ValueError('Cached arm guide does not match the selected cuts.')
        if back is not None and (not backbone or len(back[0]) != n_sites):
            raise ValueError('Cached backbone guide does not match the selected cuts.')
        comb.validate_guide(cached)
        application = provenance(*model)
        training = cached['info'].get('model')
        reuse = 'external_model_unspecified' if training is None else 'same_model' if training == application else 'transferred'
        info = dict(cached['info'], guide_source='supplied', application_model=application,
                    application_preparation=provenance(prep), training_step_fs=cached['info'].get('step_fs'),
                    model_reuse=reuse)
        return dict(cached, info=info)
    if mode == 'full' and not (arms or backbone):
        return dict(bundles=None, back_bundle=None, info=dict(observability=mode, dual_iters=0, arm_bt=False, backbone_bt=False, bundle_rank=None))
    if mode == 'full' and (targets is None or isinstance(targets, (int, np.integer)) or len(targets) == 0):
        raise ValueError("observability='full' requires an explicit non-empty sequence of observables.")
    guide = build_observability(run_pass, observability=mode, dual_iters=iterations)
    if mode == 'full':
        guide['info'].update(guide_source='trained', model=provenance(*model),
                             preparation=provenance(prep))
    return guide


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
        hamiltonian, rho0 = case['hamiltonian'], case['rho0']
        bath_spec = case['bath']
        times = case.get('times', case)
        dt_out, t_max = float(times['dt_out']), float(times['t_max'])
    else:
        hamiltonian, rho0 = case.hamiltonian, case.rho0
        bath_spec = case.bath
        dt_out, t_max = float(case.dt_out), float(case.t_max)
    hamiltonian, rho0 = jnp.asarray(hamiltonian), jnp.asarray(rho0)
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
    max_lags=None,
    guide_times_fs=None,
    guide_weights=None,
    stop_tol=0.,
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
    """Evolve a single-exciton open quantum system on `comb_1ex`.

    `custom_metric` supplies the Gaussian bath norm and boundary coordinates
    under the LocalMetric contract. guide_times_fs selects lags on the integration grid.
    Their trapezoid weights can be replaced with guide_weights. The default uses the
    entire finite horizon, including the immediate output.
    """
    back_exact = exact_constraint(observability)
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

    precision = _state_precision(hamiltonian, rho0, site_params, custom_gates,
                                 custom_metric, observables, future_metric)
    hamiltonian = _promote(hamiltonian, precision)
    rho0 = rho0.astype(jnp.result_type(precision, 0j))
    leg_metrics = bath_mod.metric(
        basis, site_params, shared_bath, degree, n_sites=n_sites, custom_metric=custom_metric,
        dtype=hamiltonian.real.dtype,
    )
    custom_gates, leg_metrics = bath_mod.prepare_hermitian_gates(custom_gates, leg_metrics, n_sites)
    trace_vecs = [lm.trace_vec for lm in leg_metrics]
    arm_exacts = [None if back_exact is None else ('e0' if tv is None else tv) for tv in trace_vecs]

    if propagator is None:
        propagator = comb_1ex.make_tdvp_propagator(
            hamiltonian, k_exp=k_exp, krylov_dim=krylov_dim, expander=expander,
        )

    step_backbone = comb_1ex.bind_backbone(propagator)

    gates_for = partial(bath_mod.step_gates, basis, site_params, shared_bath, step_fs, degree,
                        n_sites=n_sites, metrics=leg_metrics, custom_gates=custom_gates)
    raw_gates_list = gates_for(adjoint=False)

    def run_pass(adjoint, guide):
        measure = lag_measure(t_max, step_fs, max_lags, guide_times_fs, guide_weights)
        return comb_1ex.build_future(
            gates_for(adjoint=True) if adjoint else raw_gates_list, leg_metrics, step_backbone, step_fs,
            observables=_promote(observables, precision) if adjoint else (rho0,), lag_weights=measure, stop_tol=stop_tol,
            dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank, bundle_rank=bundle_rank,
            backbone_bt=backbone_bt, backbone_bundle_rank=backbone_bundle_rank,
            seed=seed, adjoint=adjoint, guide=guide, basis=basis,
        )

    site_dims = tuple((g.shape[-1],) * g.shape[0] for g in raw_gates_list)
    arm_cuts = any(site_dims)
    fut = _guide(run_pass, observability, dual_iters, future_metric, observables,
                 arm_cuts, backbone_bt and n_sites > 1, ('single-exciton', basis, site_dims, tuple(leg_metrics)),
                 (hamiltonian, bath_spec, custom_gates), rho0)

    bundles, back_bundle = fut['bundles'], fut['back_bundle']
    step_guides = fut.get('step_guides')
    schedule = output_schedule(t_max, dt_out, step_fs)
    offsets = tuple(sorted({offset for _, _, offset in schedule if offset > 0.0}))

    if custom_gates is not None and offsets:
        raise ValueError('custom_gates requires dt_out to be an integer multiple of step_fs.')
    if offsets:
        offsets_arr = jnp.asarray(offsets, dtype=hamiltonian.real.dtype)
        if shared_bath and custom_metric is None:
            raw_rows_list = [bath_mod.readout_rows(basis, site_params[0], offsets_arr, degree)] * n_sites
        else:
            raw_rows_list = [bath_mod.readout_rows(
                basis, site_params[0 if shared_bath else i], offsets_arr, degree,
                leg_metrics[i] if custom_metric is not None else None,
            ) for i in range(n_sites)]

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
    rotations = dict(zip(durations, spectral_maps(hamiltonian, jnp.asarray(durations, dtype=hamiltonian.real.dtype))))

    arms = [
        arm_ops.product_arm(site_dims[s], leg_metrics[s].init_vec, arm_rank, dtype=raw_gates_list[s].real.dtype)
        for s in range(n_sites)
    ]
    arm_dims = [a[0].shape[0] if len(a) > 0 else 1 for a in arms]
    roots = comb_1ex.canonicalize(comb_1ex.matrix_network(rho0), cap=back_rank, exact=back_exact, arm_dims=arm_dims)
    arm_transfers = comb.initial_overlaps(fut, arms)
    log_taus = (0.,) * n_sites
    frame = (comb_1ex.output_frame(roots, log_taus=log_taus) if back_exact is not None
             else comb_1ex.output_frame(roots, arms, trace_vecs))

    times, rhos = [], []
    coarse, center = 0, 0
    for time_fs, target, offset in schedule:
        advanced = coarse < target
        while coarse < target:
            if step_guides is not None:
                g = step_guides[min(coarse, len(step_guides) - 1)]
                bundles, back_bundle = g['bundles'], g['back_bundle']
                arm_transfers = comb.initial_overlaps(g, arms)
            duration = step_fs / 2 if coarse == 0 else step_fs
            roots = step_backbone(
                roots, arms, duration, center, back_rank,
                exact=back_exact, back_bundle=back_bundle, arm_transfers=arm_transfers,
            )
            log_taus = comb_1ex.sweep_arms(roots, arms, gates, arm_transfers, bundles, arm_rank,
                                           back_exact, arm_exacts, leg_metrics)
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
        if not np.isfinite(np.asarray(rho)).all():
            raise FloatingPointError(f"Nonfinite single-exciton density at {time_fs:g} fs.")
        if emit is not None:
            emit(time_fs, rho)
        else:
            times.append(time_fs)
            rhos.append(np.asarray(rho))

    info = {
        **fut['info'], 'step_fs': step_fs, 'degree': degree, 'arm_rank': arm_rank,
        'back_rank': back_rank, 'shared_bath': shared_bath, 'basis': basis,
    }
    return info if emit is not None else (np.asarray(times), np.stack(rhos), info)


def solve_adjoint(
    case,
    observable,
    *,
    step_fs=8.0,
    degree=6,
    dual_arm_rank=6,
    dual_back_rank=6,
    bundle_rank=16,
    backbone_bt=True,
    backbone_bundle_rank=16,
    propagator=None,
    k_exp=2,
    krylov_dim=6,
    expander=comb_1ex.expand_bond_cbe,
    seed=0,
    basis='bargmann',
    custom_gates=None,
    custom_metric=None,
    build_step_guides=False,
):
    """Run direct backward evolution (and optional per-step guides) on `comb_1ex`."""
    n_sites, hamiltonian, rho0, bath_spec, _, t_max = _unpack_case(case)
    raw_baths, shared_bath = bath_mod.normalize_bath(bath_spec, n_sites)
    site_params = [bath_mod.bath_parameters(raw) for raw in raw_baths]
    precision = _state_precision(hamiltonian, rho0, site_params, custom_gates, custom_metric, observable)
    hamiltonian = _promote(hamiltonian, precision)
    rho0 = rho0.astype(jnp.result_type(precision, 0j))
    obs = jnp.asarray(observable, dtype=jnp.result_type(precision, 0j))
    leg_metrics = bath_mod.metric(
        basis, site_params, shared_bath, degree, n_sites=n_sites, custom_metric=custom_metric,
        dtype=hamiltonian.real.dtype,
    )
    custom_gates, leg_metrics = bath_mod.prepare_hermitian_gates(custom_gates, leg_metrics, n_sites)
    if propagator is None:
        propagator = comb_1ex.make_tdvp_propagator(
            hamiltonian, k_exp=k_exp, krylov_dim=krylov_dim, expander=expander,
        )
    step_backbone = comb_1ex.bind_backbone(propagator)
    raw_gates_adj = bath_mod.step_gates(
        basis, site_params, shared_bath, step_fs, degree,
        n_sites=n_sites, adjoint=True, metrics=leg_metrics, custom_gates=custom_gates,
    )
    rot_half_adj = spectral_maps(hamiltonian, jnp.asarray([-0.5 * step_fs], dtype=hamiltonian.real.dtype))[0]
    n_steps = int(round(t_max / step_fs))
    return comb_1ex.evolve_adjoint(
        raw_gates_adj, leg_metrics, step_backbone, step_fs, n_steps, obs, rot_half_adj,
        rho0=rho0, dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
        bundle_rank=bundle_rank, backbone_bt=backbone_bt,
        backbone_bundle_rank=backbone_bundle_rank, seed=seed, basis=basis,
        build_step_guides=build_step_guides,
    )


# ---------------------------------------------------------------------------
# 3. Unified 2^N many-body open comb solver (any MPO, any bath)
# ---------------------------------------------------------------------------

@partial(
    jax.jit,
    static_argnames=(
        'has_bath', 'back_rank', 'arm_rank', 'k_exp', 'krylov_dim',
        'sub_half', 'n_substeps', 'back_exact', 'arm_exact_modes',
        'right_trial',
    ),
)
def _manybody_step_jit(
    r_cur, a_cur, at_cur, mpo_fwd, half_step, full_step,
    gates, bundles, back_tensors, back_heads, back_arm_bases, arm_exact_vecs, trace_vecs, leg_metrics,
    *, has_bath, back_rank, arm_rank, k_exp, krylov_dim, sub_half, n_substeps,
    back_exact, arm_exact_modes, gamma, to_storage, right_trial,
):
    arm_exacts = tuple(
        None if m == 'none' else ('e0' if m == 'e0' else v)
        for m, v in zip(arm_exact_modes, arm_exact_vecs)
    )
    n_sites = len(r_cur)
    if has_bath:
        r_cur = comb_pauli._tdvp_core(
            r_cur, mpo_fwd, half_step, 0, back_rank, k_exp, krylov_dim, sub_half, True,
            back_tensors, back_heads, at_cur, back_exact, comb.arm_support(a_cur), right_trial, conserve_trace=back_exact is not None,
        )
        r_cur, a_cur, at_cur, log_taus = comb_pauli._arm_sweep_trace(
            r_cur, a_cur, at_cur, gates, bundles, arm_rank,
            arm_exacts, back_exact, alpha=gamma,
            leg_metrics=leg_metrics, back_arm_bases=back_arm_bases,
        )
        r_cur = comb_pauli._tdvp_core(
            r_cur, mpo_fwd, half_step, n_sites - 1, back_rank, k_exp, krylov_dim, sub_half, True,
            back_tensors, back_heads, at_cur, back_exact, comb.arm_support(a_cur), conserve_trace=back_exact is not None,
        )
    else:
        r_cur = comb_pauli._tdvp_core(
            r_cur, mpo_fwd, full_step, 0, back_rank, k_exp, krylov_dim, n_substeps, True,
            back_tensors, back_heads, at_cur, back_exact, right_trial=right_trial, conserve_trace=back_exact is not None,
        )
        log_taus = None
    frame = comb_pauli.reduced_frame(r_cur, a_cur, trace_vecs, log_taus if back_exact is not None else None,
                                     to_storage=to_storage)
    return r_cur, a_cur, at_cur, frame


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
    gamma=None,
    observability='full',
    dual_iters=0,
    arm_bt=True,
    backbone_bt=True,
    max_lags=None,
    guide_times_fs=None,
    guide_weights=None,
    stop_tol=0.,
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
    """Evolve a Pauli MPS with no bath, Gaussian arms or coupled-boson arms.

    The squared electronic evolution norm weights each physical Pauli moment
    of weight w by gamma**(2*w). The default is gamma = 1/sqrt(max(2, N)).
    With gamma = 1 this is the Hilbert–Schmidt norm up to a common factor.
    All three observability modes use the same base norm at fixed gamma.
    Both pilots use guide_times_fs and guide_weights on the same finite grid.
    With no explicit selection the grid covers the full experiment including zero.
    Conditional arm cuts use the local bath geometry. For Gaussian arms,
    custom_metric specifies that geometry independently of the electronic
    gamma. Guide fitting uses physical Hilbert–Schmidt system marginals.

    Supply init_roots and mpo_fwd in the public Pauli storage coordinates,
    and observables and mpo_adj in physical dual coordinates. The observe
    callback receives reduced cores in the same storage convention as init_roots.
    """
    t_start = time.perf_counter()
    back_exact = exact_constraint(observability)
    n_sites = len(mpo_fwd)
    gamma = comb_pauli.evolution_gamma(n_sites, gamma)
    storage_scale = comb_pauli.pauli_alpha(n_sites)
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
        coupled_forward, coupled_adjoint = arm_ops.coupled_steps(built, step)
        has_bath = True
    elif bath is not None:
        raw_baths, shared_bath = bath_mod.normalize_bath(bath, n_sites)
        site_params = [bath_mod.bath_parameters(raw) for raw in raw_baths]
        has_bath = any(p.shape[0] > 0 for p in site_params)
    else:
        has_bath = False

    precision = _state_precision(init_roots, mpo_fwd, mpo_adj, observables, future_metric,
                                 built['mpos'] if is_coupled else site_params, custom_metric)
    init_roots = _promote(init_roots, precision)
    to_storage = None
    if gamma != storage_scale:
        ratio = gamma / storage_scale
        to_evolution = jnp.asarray([1., ratio, ratio, ratio], dtype=precision)
        to_storage = jnp.reciprocal(to_evolution)[:, None]
        init_roots = tuple(r * to_evolution[None, :, None, None] for r in init_roots)
        similarity = to_evolution[:, None] / to_evolution[None, :]
        mpo_fwd = tuple(w * similarity for w in mpo_fwd)
    t_bt_s = time.perf_counter()
    leg_metrics = (tuple(bath_mod.metric(basis, site_params, shared_bath, degree, n_sites=n_sites,
                                         custom_metric=custom_metric)) if has_bath and not is_coupled else ())
    trace_vecs = tuple(lm.trace_vec for lm in leg_metrics)
    arm_exacts = tuple(None if back_exact is None else ('e0' if tv is None else tv) for tv in trace_vecs)

    arm_cuts = arm_bt and has_bath
    backbone_cuts = backbone_bt and n_sites > 1
    options = dict(stop_tol=stop_tol, dual_arm_rank=dual_arm_rank,
                   dual_back_rank=dual_back_rank, bundle_rank=bundle_rank, arm_bt=arm_cuts,
                   backbone_bt=backbone_cuts, backbone_bundle_rank=backbone_bundle_rank,
                   k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps, seed=seed, gamma=gamma)
    def run_pass(adjoint, guide):
        measure = lag_measure(t_max, step, max_lags, guide_times_fs, guide_weights)
        mpo = mpo_adj if adjoint else mpo_fwd
        targets = _promote(observables, precision) if adjoint else (init_roots,)
        if is_coupled:
            return comb_pauli.build_coupled_future(n_sites, mpo, built, step, observables=targets,
                adjoint=adjoint, guide=guide, arm_krylov_dim=arm_krylov_dim, lag_weights=measure,
                branch_step=coupled_adjoint if adjoint else coupled_forward, **options)
        return comb_pauli.build_future(n_sites, mpo, site_params, shared_bath, step, degree=degree,
            observables=targets, basis=basis, adjoint_bath=adjoint, guide=guide, custom_metric=custom_metric,
            lag_weights=measure, **options)

    if is_coupled:
        frame = ('pauli', 'coupled', (built['dims'],) * n_sites, built['t_vecs'], gamma)
    else:
        counts = ([len(site_params[0])] * n_sites if shared_bath else [len(p) for p in site_params]) if has_bath else [0] * n_sites
        dims = tuple((bath_mod.local_dim(basis, degree),) * m for m in counts)
        frame = ('pauli', basis, dims, leg_metrics, gamma)
    fut = _guide(run_pass, observability, dual_iters, future_metric, observables,
                 arm_cuts, backbone_cuts, frame, (mpo_fwd, mpo_adj, bath), init_roots)

    wall_bt = time.perf_counter() - t_bt_s
    bundles, back_bundle = fut['bundles'], fut['back_bundle']
    back_arm_bases = fut.get('back_arm_bases')
    step_guides = fut.get('step_guides')
    n_steps = int(round(t_max / step))
    sub_half, sub_full = comb_pauli.strang_substeps(n_substeps, has_bath=has_bath)
    times, traces, obs_hist, max_bonds = [], [], [], []
    t_fwd_s = time.perf_counter()

    if is_coupled:
        roots = comb_pauli.canonicalize(init_roots, cap=back_rank, exact=back_exact)
        roots, arms, log_taus = comb_pauli.init_coupled_arms(roots, built['v_vac'])
        arm_transfers = comb.initial_overlaps(fut, arms)
        a_tcap = arm_rank if arm_tdvp_rank is None else arm_tdvp_rank
        arm_t_vecs = built['t_vecs'] if back_exact is not None else None

        trace_vecs = (built['t_vecs'],) * n_sites
        def advance(roots, arms, arm_transfers, *, right_trial):
            roots = comb_pauli.apply_tdvp(
                roots, mpo_fwd, 0.5 * step, 0, back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_half,
                back_bundle=back_bundle, arm_transfers=arm_transfers, exact=back_exact,
                arm_support=comb.arm_support(arms), right_trial=right_trial, conserve_trace=back_exact is not None,
            )
            log_taus = comb_pauli.sweep_coupled_arms(
                roots, arms, arm_transfers, coupled_forward, arm_t_vecs,
                arm_rank=arm_rank, branch_rank=a_tcap, krylov_dim=arm_krylov_dim, alpha=gamma,
                guide=fut, exact=back_exact, global_trace=back_exact is not None)
            roots = comb_pauli.apply_tdvp(
                roots, mpo_fwd, 0.5 * step, n_sites - 1, back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_half,
                back_bundle=back_bundle, arm_transfers=arm_transfers, exact=back_exact,
                arm_support=comb.arm_support(arms), conserve_trace=back_exact is not None,
            )
            frame = comb_pauli.reduced_frame(roots, arms, trace_vecs, log_taus if back_exact is not None else None,
                                             to_storage=to_storage)
            return roots, arms, arm_transfers, frame
    else:
        if has_bath:
            raw_gates_list = bath_mod.step_gates(
                basis, site_params, shared_bath, step, degree,
                n_sites=n_sites, adjoint=False, metrics=leg_metrics,
            )
            gates = tuple(tuple(sg[k] for k in range(sg.shape[0])) for sg in raw_gates_list)
            site_dims = tuple(tuple(g.shape[-1] for g in sg) for sg in gates)
            arms = [
                arm_ops.product_arm(site_dims[s], leg_metrics[s].init_vec, arm_rank, dtype=raw_gates_list[s].real.dtype)
                for s in range(n_sites)
            ]
        else:
            gates = arms = site_dims = None

        arm_dims = ([a[0].shape[0] if len(a) > 0 else 1 for a in arms] if has_bath else None)
        roots = comb_pauli.canonicalize(init_roots, cap=back_rank, exact=back_exact, arm_dims=arm_dims)
        overlaps = comb.initial_overlaps(fut, arms)
        arm_transfers = tuple(overlaps) if overlaps is not None else None
        back_tensors, back_heads = back_bundle if back_bundle is not None else (None, None)
        half_step = jnp.asarray(0.5 * step, dtype=roots[0].real.dtype)
        full_step = jnp.asarray(step, dtype=roots[0].real.dtype)
        arm_splits = [arm_ops._split_exact_arg(ex) for ex in arm_exacts]
        arm_exact_modes = tuple(m for m, _ in arm_splits)
        arm_exact_vecs = tuple(v for _, v in arm_splits)
        roots = tuple(roots)
        arms = tuple(arms) if arms is not None else None
        log_taus = (0.,) * n_sites
        advance = partial(
            _manybody_step_jit, mpo_fwd=mpo_fwd, half_step=half_step, full_step=full_step,
            gates=gates, arm_exact_vecs=arm_exact_vecs, trace_vecs=trace_vecs,
            leg_metrics=leg_metrics, has_bath=has_bath, back_rank=back_rank, arm_rank=arm_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, sub_half=sub_half, n_substeps=sub_full,
            back_exact=back_exact, arm_exact_modes=arm_exact_modes, gamma=gamma, to_storage=to_storage,
        )

    frame = comb_pauli.reduced_frame(roots, arms, trace_vecs, log_taus if back_exact is not None else None,
                                     to_storage=to_storage)
    for index in range(n_steps + 1):
        if index:
            if is_coupled:
                roots, arms, arm_transfers, frame = advance(roots, arms, arm_transfers, right_trial=index > 1)
            else:
                if step_guides is not None:
                    g = step_guides[min(index - 1, len(step_guides) - 1)]
                    bundles = g['bundles']
                    back_tensors, back_heads = g['back_bundle'] if g['back_bundle'] is not None else (None, None)
                    back_arm_bases = g.get('back_arm_bases')
                    if has_bath:
                        ov = comb.initial_overlaps(g, arms)
                        arm_transfers = tuple(ov) if ov is not None else None
                roots, arms, arm_transfers, frame = advance(
                    roots, arms, arm_transfers,
                    bundles=bundles, back_tensors=back_tensors, back_heads=back_heads,
                    back_arm_bases=back_arm_bases, right_trial=index > 1,
                )
        t = index * step
        tr, values = jax.device_get((comb_pauli.trace_frame(frame), observe(frame)))
        tr = float(tr)
        if not np.isfinite(tr) or any(not np.isfinite(v).all() for v in jax.tree.leaves(values)):
            raise FloatingPointError(f"Nonfinite many-body readout at {t:g} fs.")
        width = max(r.shape[-1] for r in roots)
        times.append(t)
        traces.append(tr)
        obs_hist.append(values)
        max_bonds.append(width)
        if emit is not None:
            emit(t, values, tr, width)

    wall_fwd = time.perf_counter() - t_fwd_s
    readouts = jax.tree_util.tree_map(lambda *xs: np.stack(xs), *obs_hist)
    info = {
        'n_sites': n_sites, 'step': step, 'n_substeps': n_substeps, 'gamma': gamma,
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
    return np.asarray(times, dtype=float), readouts, info
