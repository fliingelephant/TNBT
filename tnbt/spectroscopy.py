"""Linear absorption and full 3rd-order 2DES spectroscopy via TNBT & backward t3 comb.

Computes all 6 impulsive 2DES pathways (Rephasing R1/SE, R2/GSB, R3/ESA and
Non-rephasing R4/SE, R5/GSB, R6/ESA) using:
  1. A single backward detection comb O(t3) = G^dagger(t3)(mu_4) in (1, 0) and (2, 1),
     cutting the O(N1 * N2) t3 grid to one backward run + vectorized comb inner
     products while supplying the exact observability metric Q for balanced truncation.
  2. Exact non-entangling ground-state propagation on (0, 0) for GSB (R2, R5).
  3. Exact Hermiticity conjugation Y_nr(t2) = Y_reph(t2)^H on (1, 1) to evaluate
     both rephasing (R1, R3) and non-rephasing (R4, R6) from one t2 propagation.
"""
import jax
import jax.numpy as jnp
import numpy as np

from tnbt import future, gaussian, multi

_PHI = 0.5 * (1.0 + np.sqrt(5.0))

# Exact 10-direction dodecahedron quadrature for isotropic 4-dipole (zzzz) averaging
# (Hein, Kreisbeck, Kramer & Rodriguez, New J. Phys. 14, 023018, 2012).
DODECAHEDRON_POLARIZATIONS = np.array([
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
    [1.0, -1.0, 1.0],
    [-1.0, -1.0, 1.0],
    [0.0, 1.0 / _PHI, _PHI],
    [0.0, -1.0 / _PHI, _PHI],
    [1.0 / _PHI, _PHI, 0.0],
    [-1.0 / _PHI, _PHI, 0.0],
    [_PHI, 0.0, 1.0 / _PHI],
    [-_PHI, 0.0, 1.0 / _PHI],
], dtype=np.float64) / np.sqrt(3.0)


def _shift_hamiltonian(h, frame_freq=None):
    h = np.asarray(h, dtype=np.float64)
    if frame_freq is None:
        frame_freq = float(np.trace(h) / h.shape[0])
    return h - frame_freq * np.eye(h.shape[0]), float(frame_freq)


def _sample_from(steps, count):
    if len(steps) <= count:
        return list(steps)
    idx = sorted(set(int(i) for i in np.linspace(0, len(steps) - 1, count)))
    return [steps[i] for i in idx]


def linear_absorption(
    hamiltonian, bath, dipole, n_steps, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, k_exp=2, krylov_dim=6,
    frame_freq=None, metric='full', bundle_rank=16, q_samples=24,
):
    """Exact linear dipole correlation C(t) = Tr[mu^H G(t)(mu |g><g| rho_B)]."""
    h_rot, w_ref = _shift_hamiltonian(hamiltonian, frame_freq)
    n_sites = h_rot.shape[0]
    prep = multi.prepare_propagator(h_rot, bath, step_fs, degree=degree)

    mu = np.asarray(dipole, dtype=np.complex128)
    vac_r = multi.vacuum_network(n_sites)
    init_r = multi.kick_ket(vac_r, mu, create=True)
    init_a = multi.initial_arms(prep['site_dims'])

    fut = None
    if metric != 'plain' and n_steps > 0:
        bwd_steps = _sample_from(list(range(1, n_steps + 1)), q_samples)
        bwd_saved, _ = multi.evolve_state(
            init_r, init_a, h_rot, bath, max(bwd_steps), step_fs,
            degree=degree, arm_rank=min(arm_rank, 8), back_rank=min(back_rank, 8),
            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True, save_steps=bwd_steps,
            prebuilt=prep,
        )
        fut = multi.build_metric_from_states(
            [bwd_saved[k] for k in bwd_steps], prep['mode_counts'],
            metric=metric, bundle_rank=bundle_rank,
        )

    fwd_steps = list(range(n_steps + 1))
    saved, inv = multi.evolve_state(
        init_r, init_a, h_rot, bath, n_steps, step_fs,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank,
        k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut,
        save_steps=fwd_steps, prebuilt=prep,
    )
    corr = np.array([
        complex(multi.comb_inner(init_r, init_a, *saved[k], ket_inv=inv))
        for k in fwd_steps
    ], dtype=np.complex128)
    return np.arange(n_steps + 1, dtype=np.float64) * step_fs, corr, w_ref


def isotropic_linear(hamiltonian, bath, dipole_vectors, n_steps, step_fs, **kwargs):
    """Exact 3-axis isotropic average <C(t)>_iso = (C_x + C_y + C_z) / 3."""
    vecs = np.asarray(dipole_vectors, dtype=np.float64)
    assert vecs.ndim == 2 and vecs.shape[1] == 3
    corr_avg = None
    for axis in range(3):
        times, corr, w_ref = linear_absorption(hamiltonian, bath, vecs[:, axis], n_steps, step_fs, **kwargs)
        corr_avg = corr / 3.0 if corr_avg is None else corr_avg + corr / 3.0
    return times, corr_avg, w_ref


def response_2des(
    hamiltonian, bath, dipoles, n1, n2, n3, step_fs, *,
    degree=6, arm_rank=16, back_rank=16, bundle_rank=16,
    k_exp=2, krylov_dim=6, metric='full', backbone_bt=True, dual_bt=True,
    frame_freq=None, t2_save=None, pathways=('R1', 'R2', 'R3', 'R4', 'R5', 'R6'),
    q_samples=24, sample_stride=1, t1_batch_size=16,
):
    """Compute impulsive 2DES response functions R_a(t1, t2, t3) via primal-dual BT combs.

    `dual_bt`: when `metric != 'plain'`, build exact controllability metrics P from a
    single pilot forward (1,0)+(1,1) trajectory to weight backward t3 truncation
    (`bwd_eg`, `bwd_fe`), completing symmetric Primal-Dual Balanced Truncation (P <-> Q).
    `sample_stride`: propagate internally at `step_fs`, saving `(t1, t3)` every
    `sample_stride` steps (in the rotating frame `h_rot`, `dt_grid = 8-10 fs` has
    Nyquist >= 1668 cm^-1 with zero aliasing while cutting readout work by stride^2).
    """
    h_rot, w_ref = _shift_hamiltonian(hamiltonian, frame_freq)
    n_sites = h_rot.shape[0]
    if isinstance(dipoles, (tuple, list)) and len(dipoles) == 4 and np.ndim(dipoles[0]) == 1:
        mu1, mu2, mu3, mu4 = [np.asarray(m, dtype=np.complex128) for m in dipoles]
    else:
        m = np.asarray(dipoles, dtype=np.complex128)
        mu1 = mu2 = mu3 = mu4 = m

    stride = max(1, int(sample_stride))
    prep = multi.prepare_propagator(h_rot, bath, step_fs, degree=degree)
    t1_steps = list(range(0, n1 + 1, stride))
    bwd_steps = list(range(0, n3 + 1, stride))
    t2_steps = list(range(n2 + 1)) if t2_save is None else sorted(set(int(i) for i in t2_save))
    t2_max = max(t2_steps)
    p_set = set(pathways)
    need_eg = bool(p_set & {'R1', 'R2', 'R4', 'R5'})
    need_fe = bool(p_set & {'R3', 'R6'})
    need_gsb = bool(p_set & {'R2', 'R5'})
    need_reph_se = bool(p_set & {'R1', 'R3'})
    need_nr_se = bool(p_set & {'R4', 'R6'})

    vac_r = multi.vacuum_network(n_sites)
    vac_a = multi.initial_arms(prep['site_dims'])

    def _transform_arms(arms, mats):
        if mats is None:
            return arms
        return tuple(jnp.einsum('mpq,mlqr->mlpr', mats[s], arms[s]) for s in range(n_sites))

    # 0. Symmetric Primal-Dual Controllability P for backward t3 combs (1 fast pilot trajectory!)
    fut_bwd_eg = None
    fut_bwd_fe = None
    if metric != 'plain' and dual_bt:
        pil_arm = min(arm_rank, 6)
        pil_back = min(back_rank, 6)
        pil_t1_idx = _sample_from(t1_steps, min(12, len(t1_steps)))
        pil_t2_idx = _sample_from(list(range(t2_max + 1)), min(12, t2_max + 1))
        p_eg_states, p_fe_states = [], []
        if need_eg and pil_t1_idx:
            a_pil0 = multi.kick_ket(vac_r, mu1, create=True)
            a_pil, _ = multi.evolve_state(
                a_pil0, vac_a, h_rot, bath, pil_t1_idx[-1], step_fs,
                degree=degree, arm_rank=pil_arm, back_rank=pil_back,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False,
                save_steps=pil_t1_idx, prebuilt=prep,
            )
            p_eg_states.extend(a_pil[k] for k in pil_t1_idx)
        if (need_fe or (need_eg and (need_reph_se or need_nr_se))) and pil_t2_idx:
            y_pil0 = multi.kick_ket(multi.kick_bra(vac_r, mu1, create=True), mu2, create=True)
            y_pil, _ = multi.evolve_state(
                y_pil0, vac_a, h_rot, bath, pil_t2_idx[-1], step_fs,
                degree=degree, arm_rank=pil_arm, back_rank=pil_back,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False,
                save_steps=pil_t2_idx, prebuilt=prep,
            )
            for k in pil_t2_idx:
                r_p, a_p = y_pil[k]
                if need_eg and (p_set & {'R1', 'R4'}):
                    p_eg_states.append((multi.kick_bra(r_p, mu3, create=False), a_p))
                if need_fe:
                    p_fe_states.append((multi.kick_ket(r_p, mu3, create=True), a_p))
        # Share one strictly-real single-mode controllability whitening W_P across bwd_eg, bwd_fe,
        # and their Hermitian adjoints so fut_t2 keeps every backward comb right-canonical via guide_inv!
        preset_p = None
        if need_eg and need_fe and p_eg_states and p_fe_states:
            p_loc = multi.build_metric_from_states(
                p_eg_states + p_fe_states, prep['mode_counts'], metric='local',
                real_whitening=True,
            )
            preset_p = (p_loc['whitening'], p_loc['inverse'])
        if need_eg and p_eg_states:
            fut_bwd_eg = multi.build_metric_from_states(
                p_eg_states, prep['mode_counts'], metric=metric,
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=bundle_rank, real_whitening=True,
                preset_whitening=preset_p,
            )
        if need_fe and p_fe_states:
            fut_bwd_fe = multi.build_metric_from_states(
                p_fe_states, prep['mode_counts'], metric=metric,
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=bundle_rank, real_whitening=True,
                preset_whitening=preset_p,
            )

    # 1. Backward t3 detection combs (computed ONCE for all (t1, t2) with exact controllability P!)
    bwd_eg, inv_eg = None, None
    bwd_fe, inv_fe = None, None
    if need_eg:
        o_eg0 = multi.kick_ket(vac_r, mu4, create=True)
        bwd_eg, inv_eg = multi.evolve_state(
            o_eg0, vac_a, h_rot, bath, bwd_steps[-1], step_fs,
            degree=degree, arm_rank=arm_rank, back_rank=back_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True,
            fut=fut_bwd_eg, save_steps=bwd_steps, prebuilt=prep,
        )
    if need_fe:
        o_fe0 = multi.kick_ket(multi.identity_network(n_sites, 1), mu4, create=True)
        bwd_fe, inv_fe = multi.evolve_state(
            o_fe0, vac_a, h_rot, bath, bwd_steps[-1], step_fs,
            degree=degree, arm_rank=arm_rank, back_rank=back_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, adjoint=True,
            fut=fut_bwd_fe, save_steps=bwd_steps, prebuilt=prep,
        )
        if __import__('os').path.exists('/proc/self/maps') and sum(1 for _ in open('/proc/self/maps')) > 25000:
            jax.clear_caches()
            __import__('gc').collect()

    # 2. Build exact observability metrics Q from unwhitened backward t3 combs!
    fut_t1 = None
    fut_t2 = None
    if metric != 'plain':
        nz_bwd = [k for k in bwd_steps if k > 0]
        if bwd_eg is not None and nz_bwd:
            q_idx1 = _sample_from(nz_bwd, q_samples)
            fut_t1 = multi.build_metric_from_states(
                [bwd_eg[k] for k in q_idx1],
                prep['mode_counts'], metric=metric,
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=bundle_rank, guide_inv=inv_eg,
            )
        if need_reph_se or need_nr_se:
            q_idx2 = _sample_from(bwd_steps, q_samples)
            q_states_2 = []
            for k in q_idx2:
                if bwd_eg is not None and (p_set & {'R1', 'R4'}):
                    q_states_2.append((multi.kick_bra(bwd_eg[k][0], mu3, create=True), bwd_eg[k][1]))
                if bwd_fe is not None and (p_set & {'R3', 'R6'}):
                    q_states_2.append((multi.kick_ket(bwd_fe[k][0], mu3, create=False), bwd_fe[k][1]))
            if need_reph_se and need_nr_se:
                q_states_2 = q_states_2 + [multi.adjoint_state(*q) for q in q_states_2]
            inv_bwd = inv_eg if inv_eg is not None else inv_fe
            fut_t2 = multi.build_metric_from_states(
                q_states_2, prep['mode_counts'], metric=metric,
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=bundle_rank, guide_inv=inv_bwd,
            )

    # Pre-pack ONLY 2 batched backward t3 combs (unwhitened coords, halved memory!)
    inv_t2 = None if fut_t2 is None else fut_t2['inverse']
    batch_eg = (multi.prepare_bra_batch([bwd_eg[k] for k in bwd_steps], inv_eg, None)
                if bwd_eg is not None else None)
    batch_fe = (multi.prepare_bra_batch([bwd_fe[k] for k in bwd_steps], inv_fe, None)
                if bwd_fe is not None else None)

    # Exact local ground-state propagators exp(t2 * L_m(0,0)) for GSB (R2, R5)
    gsb_gates = None
    if need_gsb:
        gsb_gates = []
        for s2 in t2_steps:
            t2_arr = jnp.asarray(s2 * step_fs, dtype=jnp.float64)
            if prep['shared']:
                g0 = gaussian.mode_gates(prep['site_params'][0], t2_arr, degree, adjoint=False)[:, 0]
                gsb_gates.append([g0] * n_sites)
            else:
                gsb_gates.append([
                    gaussian.mode_gates(p, t2_arr, degree, adjoint=False)[:, 0]
                    for p in prep['site_params']
                ])

    # 3. Single forward t1 coherence run in (1, 0): A(t1) = G(t1)(mu1 |g><g|)
    a0_r = multi.kick_ket(vac_r, mu1, create=True)
    a_saved, inv_t1 = multi.evolve_state(
        a0_r, vac_a, h_rot, bath, t1_steps[-1], step_fs,
        degree=degree, arm_rank=arm_rank, back_rank=back_rank,
        k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t1,
        save_steps=t1_steps, prebuilt=prep,
    )

    out = {k: np.zeros((len(t1_steps), len(t2_steps), len(bwd_steps)), dtype=np.complex128) for k in pathways}

    def _transform_arms_b(arms_b, mats):
        if mats is None:
            return arms_b
        return tuple(jnp.einsum('mpq,bmlqr->bmlpr', mats[s], arms_b[s]) for s in range(n_sites))

    def _adjoint_batch(roots_b, arms_b):
        return (
            [{((l[1], l[0]), (r[1], r[0])): v.conj() for (l, r), v in rs.items()} for rs in roots_b],
            tuple(a.conj() for a in arms_b),
        )

    def _kick_batch(roots_b, mu_vec, ket=True, create=True):
        b_n = next(iter(roots_b[0].values())).shape[0]
        fn = multi.kick_ket if ket else multi.kick_bra
        kicked = [fn([{k: v[i] for k, v in rs.items()} for rs in roots_b], mu_vec, create=create) for i in range(b_n)]
        return [{k: jnp.stack([r[s][k] for r in kicked], axis=0) for k in kicked[0][s]} for s in range(n_sites)]

    # 4. Vectorized (`jax.vmap`) chunked pass over t1 snapshots: GSB + Hermitian-paired (1,1) SE/ESA!
    bs = max(1, int(t1_batch_size))
    n_t1 = len(t1_steps)
    for start in range(0, n_t1, bs):
        end = min(n_t1, start + bs)
        chunk_s1 = t1_steps[start:end]
        actual = len(chunk_s1)
        # Pad final partial chunk to `bs` when chunking so XLA compiles batched kernels ONCE!
        pad_s1 = chunk_s1 + [chunk_s1[-1]] * (bs - actual) if (n_t1 > bs and actual < bs) else chunk_s1

        if bs == 1:
            r1_nr, a1_nr_w = a_saved[chunk_s1[0]]
            a1_nr = _transform_arms(a1_nr_w, inv_t1)
            r1_reph, a1_reph = multi.adjoint_state(r1_nr, a1_nr)
            if 'R2' in p_set:
                r2_gsb = multi.kick_ket(multi.kick_bra(r1_reph, mu2, create=False), mu3, create=True)
                for j2 in range(len(t2_steps)):
                    out['R2'][start, j2, :] = np.asarray(
                        multi.batch_comb_inner(batch_eg, r2_gsb, _transform_arms(a1_reph, gsb_gates[j2]))
                    )
            if 'R5' in p_set:
                r5_gsb = multi.kick_ket(multi.kick_ket(r1_nr, mu2, create=False), mu3, create=True)
                for j2 in range(len(t2_steps)):
                    out['R5'][start, j2, :] = np.asarray(
                        multi.batch_comb_inner(batch_eg, r5_gsb, _transform_arms(a1_nr, gsb_gates[j2]))
                    )
            if need_reph_se:
                y0_r = multi.kick_ket(r1_reph, mu2, create=True)
                y2_saved, _ = multi.evolve_state(
                    y0_r, a1_reph, h_rot, bath, t2_max, step_fs,
                    degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t2,
                    save_steps=t2_steps, prebuilt=prep,
                )
                for j2, s2 in enumerate(t2_steps):
                    r2, a2_w = y2_saved[s2]
                    a2 = _transform_arms(a2_w, inv_t2)
                    if 'R1' in p_set:
                        out['R1'][start, j2, :] = np.asarray(
                            multi.batch_comb_inner(batch_eg, multi.kick_bra(r2, mu3, create=False), a2)
                        )
                    if 'R3' in p_set:
                        out['R3'][start, j2, :] = -np.asarray(
                            multi.batch_comb_inner(batch_fe, multi.kick_ket(r2, mu3, create=True), a2)
                        )
                    if need_nr_se:
                        r2_nr, a2_nr = multi.adjoint_state(r2, a2)
                        if 'R4' in p_set:
                            out['R4'][start, j2, :] = np.asarray(
                                multi.batch_comb_inner(batch_eg, multi.kick_bra(r2_nr, mu3, create=False), a2_nr)
                            )
                        if 'R6' in p_set:
                            out['R6'][start, j2, :] = -np.asarray(
                                multi.batch_comb_inner(batch_fe, multi.kick_ket(r2_nr, mu3, create=True), a2_nr)
                            )
            elif need_nr_se:
                y0_r = multi.kick_bra(r1_nr, mu2, create=True)
                y2_saved, _ = multi.evolve_state(
                    y0_r, a1_nr, h_rot, bath, t2_max, step_fs,
                    degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t2,
                    save_steps=t2_steps, prebuilt=prep,
                )
                for j2, s2 in enumerate(t2_steps):
                    r2, a2_w = y2_saved[s2]
                    a2 = _transform_arms(a2_w, inv_t2)
                    if 'R4' in p_set:
                        out['R4'][start, j2, :] = np.asarray(
                            multi.batch_comb_inner(batch_eg, multi.kick_bra(r2, mu3, create=False), a2)
                        )
                    if 'R6' in p_set:
                        out['R6'][start, j2, :] = -np.asarray(
                            multi.batch_comb_inner(batch_fe, multi.kick_ket(r2, mu3, create=True), a2)
                        )
            continue

        # Batched `jax.vmap` path (GPU-native & multi-slice CPU-vectorized)
        nr_list = [(a_saved[s1][0], _transform_arms(a_saved[s1][1], inv_t1)) for s1 in pad_s1]
        reph_list = [multi.adjoint_state(r, a) for r, a in nr_list]

        if 'R2' in p_set:
            r2_b, a2_b = multi.stack_states(
                [(multi.kick_ket(multi.kick_bra(r, mu2, create=False), mu3, create=True), a) for r, a in reph_list],
                arm_rank=arm_rank,
            )
            for j2 in range(len(t2_steps)):
                vals = np.asarray(multi.batch_comb_inner_many(batch_eg, r2_b, _transform_arms_b(a2_b, gsb_gates[j2])))
                out['R2'][start:end, j2, :] = vals[:actual]

        if 'R5' in p_set:
            r5_b, a5_b = multi.stack_states(
                [(multi.kick_ket(multi.kick_ket(r, mu2, create=False), mu3, create=True), a) for r, a in nr_list],
                arm_rank=arm_rank,
            )
            for j2 in range(len(t2_steps)):
                vals = np.asarray(multi.batch_comb_inner_many(batch_eg, r5_b, _transform_arms_b(a5_b, gsb_gates[j2])))
                out['R5'][start:end, j2, :] = vals[:actual]

        if need_reph_se:
            y0_b, ay0_b = multi.stack_states(
                [(multi.kick_ket(r, mu2, create=True), a) for r, a in reph_list], arm_rank=arm_rank,
            )
            y2_saved, _ = multi.evolve_states_batch(
                y0_b, ay0_b, h_rot, bath, t2_max, step_fs,
                degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t2,
                save_steps=t2_steps, prebuilt=prep,
            )
            for j2, s2 in enumerate(t2_steps):
                r2_b, a2_wb = y2_saved[s2]
                a2_b = _transform_arms_b(a2_wb, inv_t2)
                if 'R1' in p_set:
                    out['R1'][start:end, j2, :] = np.asarray(
                        multi.batch_comb_inner_many(batch_eg, _kick_batch(r2_b, mu3, ket=False, create=False), a2_b)
                    )[:actual]
                if 'R3' in p_set:
                    out['R3'][start:end, j2, :] = -np.asarray(
                        multi.batch_comb_inner_many(batch_fe, _kick_batch(r2_b, mu3, ket=True, create=True), a2_b)
                    )[:actual]
                if need_nr_se:
                    r2_nrb, a2_nrb = _adjoint_batch(r2_b, a2_b)
                    if 'R4' in p_set:
                        out['R4'][start:end, j2, :] = np.asarray(
                            multi.batch_comb_inner_many(batch_eg, _kick_batch(r2_nrb, mu3, ket=False, create=False), a2_nrb)
                        )[:actual]
                    if 'R6' in p_set:
                        out['R6'][start:end, j2, :] = -np.asarray(
                            multi.batch_comb_inner_many(batch_fe, _kick_batch(r2_nrb, mu3, ket=True, create=True), a2_nrb)
                        )[:actual]
        elif need_nr_se:
            y0_b, ay0_b = multi.stack_states(
                [(multi.kick_bra(r, mu2, create=True), a) for r, a in nr_list], arm_rank=arm_rank,
            )
            y2_saved, _ = multi.evolve_states_batch(
                y0_b, ay0_b, h_rot, bath, t2_max, step_fs,
                degree=degree, arm_rank=arm_rank, back_rank=back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, adjoint=False, fut=fut_t2,
                save_steps=t2_steps, prebuilt=prep,
            )
            for j2, s2 in enumerate(t2_steps):
                r2_b, a2_wb = y2_saved[s2]
                a2_b = _transform_arms_b(a2_wb, inv_t2)
                if 'R4' in p_set:
                    out['R4'][start:end, j2, :] = np.asarray(
                        multi.batch_comb_inner_many(batch_eg, _kick_batch(r2_b, mu3, ket=False, create=False), a2_b)
                    )[:actual]
                if 'R6' in p_set:
                    out['R6'][start:end, j2, :] = -np.asarray(
                        multi.batch_comb_inner_many(batch_fe, _kick_batch(r2_b, mu3, ket=True, create=True), a2_b)
                    )[:actual]

    t1 = np.asarray(t1_steps, dtype=np.float64) * step_fs
    t2 = np.asarray(t2_steps, dtype=np.float64) * step_fs
    t3 = np.asarray(bwd_steps, dtype=np.float64) * step_fs
    return t1, t2, t3, out, w_ref


def isotropic_2des(hamiltonian, bath, dipole_vectors, n1, n2, n3, step_fs, **kwargs):
    """Exact 10-polarization dodecahedron isotropic average for collinear (zzzz) 2DES."""
    vecs = np.asarray(dipole_vectors, dtype=np.float64)
    assert vecs.ndim == 2 and vecs.shape[1] == 3
    out_avg = None
    for e_vec in DODECAHEDRON_POLARIZATIONS:
        mu = vecs @ e_vec
        t1, t2, t3, res, w_ref = response_2des(hamiltonian, bath, mu, n1, n2, n3, step_fs, **kwargs)
        if out_avg is None:
            out_avg = {k: v / len(DODECAHEDRON_POLARIZATIONS) for k, v in res.items()}
        else:
            for k in out_avg:
                out_avg[k] += res[k] / len(DODECAHEDRON_POLARIZATIONS)
    return t1, t2, t3, out_avg, w_ref


def spectrum_2des(t1, t3, responses, w_ref=0.0, *, pad_factor=4, gamma_fs=0.0):
    """Compute absorptive 2DES spectrum Re[S_R(w1, t2, w3) + S_NR(w1, t2, w3)]."""
    dt = float(t1[1] - t1[0])
    n1, n3 = len(t1), len(t3)
    m1 = int(2 ** np.ceil(np.log2(max(2, n1 * pad_factor))))
    m3 = int(2 ** np.ceil(np.log2(max(2, n3 * pad_factor))))

    w1_win = np.ones(n1, dtype=np.float64)
    w3_win = np.ones(n3, dtype=np.float64)
    w1_win[0] = 0.5
    w3_win[0] = 0.5
    if gamma_fs > 0.0:
        w1_win *= np.exp(-t1 / gamma_fs)
        w3_win *= np.exp(-t3 / gamma_fs)

    r_reph = sum(responses[k] for k in ('R1', 'R2', 'R3') if k in responses)
    r_nr = sum(responses[k] for k in ('R4', 'R5', 'R6') if k in responses)
    win = w1_win[:, None, None] * w3_win[None, None, :]

    s_reph = np.fft.fftshift(
        np.fft.ifft(np.fft.fft(r_reph * win, n=m1, axis=0), n=m3, axis=2) * (m3 * dt * dt),
        axes=(0, 2),
    )
    s_nr = np.fft.fftshift(
        np.fft.ifft(np.fft.ifft(r_nr * win, n=m1, axis=0), n=m3, axis=2) * (m1 * m3 * dt * dt),
        axes=(0, 2),
    )
    w1_cm = np.fft.fftshift(np.fft.fftfreq(m1, d=dt)) * (2.0 * np.pi / gaussian.CM_TO_RAD_FS) + w_ref
    w3_cm = np.fft.fftshift(np.fft.fftfreq(m3, d=dt)) * (2.0 * np.pi / gaussian.CM_TO_RAD_FS) + w_ref
    return w1_cm, w3_cm, (s_reph + s_nr).real, s_reph, s_nr
