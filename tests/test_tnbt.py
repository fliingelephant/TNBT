"""First-principles tests for tnbt.bt, tnbt.bath, tnbt.evolve, tnbt.tn.comb_1ex, and tnbt.solve."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from tnbt import LocalMetric, bath, bt, build_observability, dual_map, evolve, solve, spectral_maps
from tnbt.tn import arm as arm_ops, comb_1ex, comb_pauli

jax.config.update('jax_enable_x64', True)


def _dense_lindblad_dimer(hamiltonian, site_baths, rho0, times_fs, n_fock=8):
    h_e = np.asarray(hamiltonian, dtype=np.complex128)
    n_sites = h_e.shape[0]
    a = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.float64)), 1)
    ad = a.T
    num = ad @ a
    eye_f, eye_e = np.eye(n_fock), np.eye(n_sites)

    def kron_all(ops):
        out = ops[0]
        for op in ops[1:]:
            out = np.kron(out, op)
        return out

    h_tot = kron_all([h_e] + [eye_f] * n_sites)
    jump_ops, rho_modes = [], []
    for s, b_spec in enumerate(site_baths):
        w, g, hr, temp = float(b_spec['freq'][0]), float(b_spec['rate'][0]), float(b_spec['hr'][0]), float(b_spec['temp'][0])
        n_th = 0.0 if temp <= 0.0 else 1.0 / np.expm1(w / (bath.KB_CM_PER_K * temp))
        proj = np.zeros((n_sites, n_sites), dtype=np.complex128)
        proj[s, s] = 1.0
        ops_num = [eye_e] + [num if k == s else eye_f for k in range(n_sites)]
        ops_x = [proj] + [(a + ad) if k == s else eye_f for k in range(n_sites)]
        h_tot = h_tot + w * kron_all(ops_num) + w * np.sqrt(hr) * kron_all(ops_x)
        if g > 0.0:
            jump_ops.append((g * (n_th + 1.0), kron_all([eye_e] + [a if k == s else eye_f for k in range(n_sites)])))
            if n_th > 0.0:
                jump_ops.append((g * n_th, kron_all([eye_e] + [ad if k == s else eye_f for k in range(n_sites)])))
        if n_th == 0.0:
            r_m = np.zeros((n_fock, n_fock), dtype=np.complex128)
            r_m[0, 0] = 1.0
        else:
            p = (n_th / (n_th + 1.0)) ** np.arange(n_fock)
            r_m = np.diag(p / p.sum()).astype(np.complex128)
        rho_modes.append(r_m)

    h_tot = h_tot * bath.CM_TO_RAD_FS
    jumps = [(rate * bath.CM_TO_RAD_FS, lop, lop.conj().T, 0.5 * (lop.conj().T @ lop)) for rate, lop in jump_ops]

    def rhs(rho):
        drho = -1j * (h_tot @ rho - rho @ h_tot)
        for rate, lop, lop_d, half_n in jumps:
            drho = drho + rate * (lop @ rho @ lop_d - half_n @ rho - rho @ half_n)
        return drho

    rho = kron_all([np.asarray(rho0, dtype=np.complex128)] + rho_modes)
    dt = float(times_fs[1] - times_fs[0])
    h_step = dt / 20
    out = []
    for k in range(len(times_fs)):
        if k > 0:
            for _ in range(20):
                k1 = rhs(rho)
                k2 = rhs(rho + 0.5 * h_step * k1)
                k3 = rhs(rho + 0.5 * h_step * k2)
                k4 = rhs(rho + h_step * k3)
                rho = rho + (h_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        mat = rho.reshape((n_sites,) + (n_fock,) * n_sites + (n_sites,) + (n_fock,) * n_sites)
        for _ in range(n_sites):
            mat = np.trace(mat, axis1=1, axis2=mat.ndim // 2 + 1)
        out.append(mat)
    return np.stack(out)


def test_bt_unified_cut_local_metric_and_qr_hop():
    """Verify unified `bt.cut`, square-root SVD/QR, PyTree `LocalMetric`, and `build_observability`."""
    rng = np.random.default_rng(7)
    for dtype in (np.float64, np.complex128):
        if dtype is np.float64:
            mat = jnp.asarray(rng.standard_normal((12, 20)))
            weight = jnp.asarray(rng.standard_normal((10, 20)))
            t1 = jnp.asarray(rng.standard_normal((20,)))
            t2 = jnp.asarray(rng.standard_normal((2, 20)))
        else:
            mat = jnp.asarray(rng.standard_normal((12, 20)) + 1j * rng.standard_normal((12, 20)))
            weight = jnp.asarray(rng.standard_normal((10, 20)) + 1j * rng.standard_normal((10, 20)))
            t1 = jnp.asarray(rng.standard_normal((20,)) + 1j * rng.standard_normal((20,)))
            t2 = jnp.asarray(rng.standard_normal((2, 20)) + 1j * rng.standard_normal((2, 20)))

        # 1. Trace-anchored `exact='e0'` (Q = {I} vs Q = {I} U Q_future)
        for w in (None, weight):
            left, basis = bt.cut(mat, cap=6, exact='e0', weight=w)
            assert left.shape == (12, 6) and basis.shape == (6, 20)
            e0 = jnp.zeros(20, dtype=dtype).at[0].set(1.0)
            assert float(jnp.max(jnp.abs(basis[0] - e0))) == 0.0
            assert float(jnp.max(jnp.abs(basis @ basis.conj().T - jnp.eye(6)))) < 1e-13
            approx = left @ basis
            assert float(jnp.max(jnp.abs(approx[:, 0] - mat[:, 0]))) < 1e-13
            assert float(jnp.linalg.norm(approx)) <= float(jnp.linalg.norm(mat)) + 1e-12
        l_tr, b_tr = bt.cut(mat, cap=6, exact='e0')
        l_bt, b_bt = bt.cut(mat, cap=6, exact='e0', weight=weight)
        assert float(jnp.linalg.norm((mat - l_bt @ b_bt) @ weight.conj().T)) <= (
            float(jnp.linalg.norm((mat - l_tr @ b_tr) @ weight.conj().T)) + 1e-12
        )

        # 2. General 1D covector & 2D multi-functional `exact` preservation
        for w in (None, weight):
            l1, q1 = bt.cut(mat, cap=6, exact=t1, weight=w)
            assert float(jnp.max(jnp.abs(q1 @ q1.conj().T - jnp.eye(6)))) < 1e-13
            assert float(jnp.linalg.norm((l1 @ q1) @ t1 - mat @ t1)) < 1e-13
            l2, q2 = bt.cut(mat, cap=6, exact=t2, weight=w)
            assert float(jnp.max(jnp.abs(q2 @ q2.conj().T - jnp.eye(6)))) < 1e-13
            assert float(jnp.linalg.norm((l2 @ q2) @ t2.conj().T - mat @ t2.conj().T)) < 1e-13

    # 3. Static padding (`pad=True`) & zero-padding invariance
    m_small = jnp.asarray(rng.standard_normal((3, 8)))
    w_small = jnp.asarray(rng.standard_normal((5, 8)))
    t_cov = jnp.asarray(rng.standard_normal((8,)))
    l_pad, b_pad = bt.cut(m_small, cap=6, exact='e0', weight=w_small, pad=True)
    assert l_pad.shape == (3, 6) and b_pad.shape == (6, 8)
    assert float(jnp.max(jnp.abs(l_pad @ b_pad - m_small))) < 1e-13
    lc_pad, bc_pad = bt.cut(m_small, cap=6, exact=t_cov, weight=w_small, pad=True)
    assert lc_pad.shape == (3, 6) and bc_pad.shape == (6, 8)
    assert float(jnp.linalg.norm((lc_pad @ bc_pad) @ t_cov - m_small @ t_cov)) < 1e-13

    m_zpad = jnp.pad(m_small, ((0, 4), (0, 3)))
    w_zpad = jnp.pad(w_small, ((0, 2), (0, 3)))
    l_ref, b_ref = bt.cut(m_small, cap=2, exact='e0', weight=w_small)
    l_zp, b_zp = bt.cut(m_zpad, cap=2, exact='e0', weight=w_zpad)
    assert float(jnp.max(jnp.abs((l_zp @ b_zp)[:3, :8] - (l_ref @ b_ref)))) < 1e-12
    assert float(jnp.max(jnp.abs((l_zp @ b_zp)[3:, :]))) < 1e-13

    # 4. Square-root SVD in `bt.cut` AND pure-QR `right_hop_factor` resolve sigma=1e-11 (no sqrt(eps) floor)
    u_q, _ = np.linalg.qr(rng.standard_normal((6, 6)))
    v_q, _ = np.linalg.qr(rng.standard_normal((12, 6)))
    s_vals = np.array([1.0, 1e-11, 1e-14, 0.0, 0.0, 0.0])
    m_ill = jnp.asarray((u_q * s_vals[None, :]) @ v_q.T)
    l_ill, b_ill = bt.cut(m_ill, cap=2, exact=None, weight=jnp.eye(12))
    assert float(jnp.linalg.norm(m_ill - l_ill @ b_ill)) < 1e-13

    f_r = evolve.tdvp.right_hop_factor(m_ill)
    s_got = np.linalg.svd(np.asarray(f_r), compute_uv=False)
    assert abs(s_got[1] - 1e-11) < 1e-15

    # Factored CBE `cand @ cand_r` matches dense `cand` to machine precision (zero A@B matmul)
    q_test, _ = bt.qr(jnp.asarray(rng.standard_normal((32, 6))))
    cand_a = jnp.asarray(rng.standard_normal((32, 16)))
    cand_b = jnp.asarray(rng.standard_normal((16, 16)))
    for dtype in (jnp.complex64, jnp.complex128, q_test.dtype):
        bank = evolve.tdvp.gaussian_probes(jnp.asarray([7, 31]), 22, 5, dtype)
        for stream, seed in zip(bank, (7, 31)):
            np.testing.assert_array_equal(evolve.tdvp.sketch_from(stream, (16, 7), dtype),
                                          jax.random.normal(jax.random.key(seed), (16, 7), dtype))
    sample = lambda shape, dtype: evolve.tdvp.sketch_from(bank[0], shape, dtype)
    u_dense = evolve.tdvp.orthogonal_expand(q_test, cand_a @ cand_b, 3, sample)
    u_fact = evolve.tdvp.orthogonal_expand(q_test, cand_a, 3, sample, cand_r=cand_b)
    assert float(jnp.linalg.norm(u_dense @ u_dense.T - u_fact @ u_fact.T)) < 1e-12

    # Multi-constraint 2D `bt.cut`: rank-deficient, duplicate rows, and complex constraint on real M
    m_rk1 = jnp.diag(jnp.asarray([1.0, 0.0, 0.0]))
    l_rk1, q_rk1 = bt.cut(m_rk1, cap=3, exact=jnp.asarray([[1.0, 0.0, 0.0]]))
    assert float(jnp.linalg.norm(q_rk1 @ q_rk1.conj().T - jnp.eye(q_rk1.shape[0]))) < 1e-13
    assert float(jnp.linalg.norm(l_rk1 @ q_rk1 - m_rk1)) < 1e-13

    m_dup = jnp.diag(jnp.asarray([4.0, 0.0, 3.0]))
    l_dup, q_dup = bt.cut(m_dup, cap=2, exact=jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert float(jnp.linalg.norm(q_dup @ q_dup.conj().T - jnp.eye(q_dup.shape[0]))) < 1e-13
    assert float(jnp.linalg.norm(l_dup @ q_dup - m_dup)) < 1e-13

    t_cplx = jnp.asarray([[0.0, 1j, 0.0]])
    l_cx, q_cx = bt.cut(m_dup, cap=2, exact=t_cplx)
    assert jnp.iscomplexobj(q_cx)
    assert float(jnp.linalg.norm((l_cx @ q_cx) @ t_cplx.conj().T - m_dup @ t_cplx.conj().T)) < 1e-13

    # `bt.compress_chain` truncation subspace is invariant to storage-coordinate scaling (exact=True)
    # 2 physical samples: 2*e_1 and e_2 in d=3, cap=1 must keep e_1 even under S = diag(1, 1, 10)
    chain_5d = jnp.zeros((1, 2, 2, 3, 2), dtype=jnp.float64)
    chain_5d = chain_5d.at[0, 0, 1, 1, 0].set(2.0).at[0, 1, 1, 2, 0].set(1.0)
    grams_2 = jnp.broadcast_to(jnp.diag(jnp.asarray([0.0, 1.0])), (2, 2, 2))
    s_scale = jnp.diag(jnp.asarray([1.0, 1.0, 10.0]))
    lm_sc = LocalMetric(to_ortho=s_scale[None], from_ortho=jnp.linalg.inv(s_scale)[None])
    t_id, f_id, _ = bt.compress_chain(chain_5d, grams_2, 1, exact=True)
    t_sc, f_sc, _ = bt.compress_chain(chain_5d, grams_2, 1, metric=lm_sc, exact=True)
    g_id = (f_id[0] @ t_id[0, :, :, 0]).T @ (f_id[0] @ t_id[0, :, :, 0])
    b_sc_phys = (f_sc[0] @ t_sc[0, :, :, 0]) @ jnp.linalg.inv(s_scale)
    g_sc = b_sc_phys.T @ b_sc_phys
    assert float(jnp.max(jnp.abs(g_id - g_sc))) < 1e-13
    assert abs(float(g_sc[1, 1]) - 4.0) < 1e-13 and abs(float(g_sc[2, 2])) < 1e-13

    # Variable-dim list `compress_chain` matches uniform 5D invariance
    chain_list = [chain_5d[0, :, :, :, :1]]
    tl_sc, fl_sc, _ = bt.compress_chain(chain_list, grams_2, 1, metric=lm_sc, exact=True)
    bl_phys = (fl_sc[0] @ tl_sc[0][:, :, 0]) @ jnp.linalg.inv(s_scale)
    assert float(jnp.max(jnp.abs(bl_phys.T @ bl_phys - g_id))) < 1e-13

    # Scale-invariant Krylov breakdown across all 3 kernels: (L, dt) == (1e-15 L, 1e15 dt)
    j_rot = jnp.asarray([[0.0, -1.0], [1.0, 0.0]], dtype=jnp.float64)
    x0_2 = jnp.asarray([1.0, 0.0], dtype=jnp.float64)
    for fn, mat, x_in in (
        (evolve.tdvp.lanczos_skew_expm, j_rot, x0_2),
        (evolve.tdvp.arnoldi_expm, j_rot, x0_2),
        (evolve.tdvp.lanczos_hermitian_expm, 1j * j_rot, x0_2.astype(jnp.complex128)),
    ):
        y1 = fn(lambda v, m=mat: m @ v, x_in, 1.0, 4)
        y2 = fn(lambda v, m=mat: (1e-15 * m) @ v, x_in, 1e15, 4)
        assert float(jnp.linalg.norm(y1 - y2)) < 1e-13

    # O(N^2) `comb_1ex.contract_matrix` exact on 8-site random Hermitian network
    a8 = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    h8 = 0.5 * (a8 + a8.conj().T)
    r8 = comb_1ex.canonicalize(comb_1ex.matrix_network(jnp.asarray(h8)))
    assert float(jnp.max(jnp.abs(np.asarray(comb_1ex.contract_matrix(comb_1ex.output_frame(r8))) - h8))) < 1e-13

    # 5. PyTree `LocalMetric` (jit/vmap) + Pauli B^(alpha) metric + `build_observability`
    for n in (2, 8, 64, 256):
        a = comb_pauli.pauli_alpha(n)
        assert abs(a - 1.0 / np.sqrt(n)) < 1e-15
        assert (1.0 + a * a) ** (0.5 * n) <= np.sqrt(np.e) + 1e-12
        pm = comb_pauli.pauli_metric(n)
        assert float(jnp.max(jnp.abs(pm.to_ortho @ pm.from_ortho - jnp.eye(4)))) < 1e-14
        assert abs(float(np.linalg.cond(np.asarray(pm.to_ortho))) - np.sqrt(n)) < 1e-12

    pm = comb_pauli.pauli_metric(16)
    op = jnp.asarray(rng.standard_normal((4, 4)))
    adj_jit = jax.jit(dual_map)(op, pm)
    assert float(jnp.max(jnp.abs(adj_jit - (pm.to_ortho @ op @ pm.from_ortho).T))) < 1e-14
    lm_batch = LocalMetric(to_ortho=jnp.stack([pm.to_ortho, jnp.eye(4)]),
                              from_ortho=jnp.stack([pm.from_ortho, jnp.eye(4)]))
    adj_vmap = jax.vmap(dual_map)(jnp.stack([op, op]), lm_batch)
    assert float(jnp.max(jnp.abs(adj_vmap[0] - adj_jit))) < 1e-14
    assert float(jnp.max(jnp.abs(adj_vmap[1] - op.T))) < 1e-14

    calls = []
    def mock_pass(adjoint, guide):
        calls.append((adjoint, guide is not None))
        return dict(bundles=('b',), back_bundle=None, info=dict())

    assert build_observability(mock_pass, observability='none')['info']['observability'] == 'none'
    assert build_observability(mock_pass, observability='trace_only')['info']['observability'] == 'trace_only'
    with pytest.raises(ValueError, match='trace_only'):
        build_observability(mock_pass, observability='trace')
    assert calls == []
    out0 = build_observability(mock_pass, observability='full', dual_iters=0)
    assert out0['info']['dual_iters'] == 0 and calls == [(True, False)]
    calls.clear()
    out2 = build_observability(mock_pass, observability='full', dual_iters=2)
    assert out2['info']['dual_iters'] == 2 and calls == [(False, False), (True, True), (False, True), (True, True)]


def test_gaussian_and_wh_identities():
    raw = jnp.asarray([
        [120.0, -85.0, 240.0, 0.0],
        [45.0, 30.0, 0.0, 0.0],
        [0.12, 0.08, 0.05, 0.0],
        [77.0, 0.0, 300.0, 0.0],
    ], dtype=jnp.float64)
    params = bath.bath_parameters(raw)
    fwd = bath.mode_gates(params, jnp.asarray(8.0), degree=5, adjoint=False)
    adj = bath.mode_gates(params, jnp.asarray(8.0), degree=5, adjoint=True)
    assert float(jnp.max(jnp.abs(adj - fwd.swapaxes(-1, -2).conj()))) < 1e-13
    rows = bath.coherence_rows(params, jnp.asarray([8.0]), degree=5)[0]
    assert float(jnp.max(jnp.abs(rows - fwd[:, 1, 0, :]))) < 1e-14

    raw_wh = raw.at[0, 3].set(1143.0).at[1, 3].set(10.09).at[2, 3].set(0.1638).at[3, 3].set(300.0)
    params_wh = bath.bath_parameters(raw_wh)
    fwd_wh = bath.wh_mode_gates(params_wh, jnp.asarray(8.0), degree=6, adjoint=False)
    adj_wh = bath.wh_mode_gates(params_wh, jnp.asarray(8.0), degree=6, adjoint=True)
    t_vec = bath.wh_trace_vector(6)
    assert float(jnp.max(jnp.abs(adj_wh - fwd_wh.swapaxes(-1, -2).conj()))) < 1e-14
    assert float(jnp.max(jnp.abs(jnp.einsum('a,mab->mb', t_vec, fwd_wh[:, 0].real) - t_vec))) < 1e-14
    assert float(jnp.max(jnp.abs(jnp.einsum('a,mab->mb', t_vec, fwd_wh[:, 3].real) - t_vec))) < 1e-14
    rows_wh = bath.wh_coherence_rows(params_wh, jnp.asarray([8.0]), degree=6)[0]
    assert float(jnp.max(jnp.abs(rows_wh - jnp.einsum('a,mab->mb', t_vec.astype(jnp.complex128), fwd_wh[:, 1])))) < 1e-14
    assert float(jnp.max(jnp.linalg.norm(fwd_wh[:, 3], ord=2, axis=(-2, -1)))) < 1.15


@pytest.mark.parametrize('shape', [(20, 7), (8, 8), (6, 15)])
@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
def test_householder_qr_shapes_and_vmap(shape, dtype):
    rng = np.random.default_rng(42)
    def rand(sh):
        if dtype is np.float64:
            return jnp.asarray(rng.standard_normal(sh))
        return jnp.asarray(rng.standard_normal(sh) + 1j * rng.standard_normal(sh))

    a = rand(shape)
    q, r = bt._householder_qr(a)
    k = min(shape)
    assert q.shape == (shape[0], k) and r.shape == (k, shape[1])
    assert float(jnp.max(jnp.abs(q @ r - a))) < 1e-13
    assert float(jnp.max(jnp.abs(q.conj().T @ q - jnp.eye(k)))) < 1e-13
    assert float(jnp.max(jnp.abs(jnp.tril(r, -1)))) == 0.0

    qz, rz = bt._householder_qr(jnp.zeros(shape, dtype=dtype))
    assert float(jnp.max(jnp.abs(qz.conj().T @ qz - jnp.eye(k)))) < 1e-13
    assert float(jnp.max(jnp.abs(rz))) == 0.0

    batch = rand((5, *shape))
    qb, rb = jax.jit(jax.vmap(bt._householder_qr))(batch)
    assert float(jnp.max(jnp.abs(jnp.einsum('bij,bjk->bik', qb, rb) - batch))) < 1e-13
    eye_b = jnp.broadcast_to(jnp.eye(k), (5, k, k))
    assert float(jnp.max(jnp.abs(jnp.einsum('bji,bjk->bik', qb.conj(), qb) - eye_b))) < 1e-13


def test_householder_qr_matches_lapack_end_to_end(monkeypatch):
    h = [[0.0, 50.0], [50.0, 80.0]]
    rho0 = [[0.6, 0.3 + 0.1j], [0.3 - 0.1j, 0.4]]
    b = dict(freq=[140.0, 280.0], rate=[40.0, 60.0], hr=[0.07, 0.04], temp=[77.0, 77.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=b, dt_out=4.0, t_max=16.0)
    kw = dict(step_fs=8.0, degree=4, arm_rank=8, back_rank=8, observability='full',
              observables=comb_1ex.shadow_observables(2, 2, seed=0), max_lags=6,
              dual_arm_rank=8, dual_back_rank=8, bundle_rank=8)
    _, r_cpu, _ = solve(case, **kw)
    monkeypatch.setattr(bt, 'qr', bt._householder_qr)
    jax.clear_caches()
    try:
        _, r_hh, _ = solve(case, **kw)
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    assert float(np.max(np.abs(r_cpu - r_hh))) < 1e-12


@pytest.mark.parametrize('bath_spec', [
    dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
    dict(freq=[180.0], rate=[0.0], hr=[0.06], temp=[77.0]),
    dict(freq=[-160.0], rate=[50.0], hr=[0.07], temp=[0.0]),
    [dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
     dict(freq=[220.0], rate=[0.0], hr=[0.05], temp=[0.0])],
])
def test_exact_lindblad_dimer_oracle(bath_spec):
    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    case = dict(hamiltonian=h, rho0=rho0, bath=bath_spec, dt_out=2.0, t_max=20.0)
    site_baths = [bath_spec, bath_spec] if isinstance(bath_spec, dict) else bath_spec
    times, rhos, _ = solve(
        case, step_fs=4.0, degree=6, arm_rank=12, back_rank=12,
        observability='full', observables=comb_1ex.shadow_observables(2, 2, seed=0), max_lags=6,
        dual_arm_rank=12, dual_back_rank=12, bundle_rank=12,
    )
    ref = _dense_lindblad_dimer(h, site_baths, rho0, times, n_fock=8)
    assert float(np.max(np.abs(rhos - ref))) < 2e-3
    assert float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0))) < 1e-13
    assert float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2)))) < 1e-14


@pytest.mark.parametrize('observability', ['none', 'trace_only', 'full'])
@pytest.mark.parametrize('basis', ['bargmann', 'wh', 'fock'])
def test_all_observability_modes_and_bases_match_oracle(observability, basis):
    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    baths = [
        dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
        dict(freq=[220.0], rate=[0.0], hr=[0.05], temp=[0.0]),
    ]
    case = dict(hamiltonian=h, rho0=rho0, bath=baths, dt_out=4.0, t_max=20.0)
    deg = 5 if basis == 'fock' else 6
    times, rhos, info = solve(
        case, step_fs=4.0, degree=deg, arm_rank=16, back_rank=14,
        observability=observability, basis=basis,
        observables=(comb_1ex.shadow_observables(2, 2, seed=0) if observability == 'full' else None),
        max_lags=6, dual_arm_rank=10, dual_back_rank=10, bundle_rank=10,
    )
    ref = _dense_lindblad_dimer(h, baths, rho0, times, n_fock=8)
    assert info['observability'] == observability and info['basis'] == basis
    assert float(np.max(np.abs(rhos - ref))) < 2.5e-3
    tr_err = float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0)))
    assert tr_err < (1e-13 if observability != 'none' else 1e-5)


def test_observability_none_vs_trace_small_rank():
    """Verify `observability='none'` (plain SVD) drifts in trace at small rank while `'trace_only'` (Q={I}) is exact."""
    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    baths = [
        dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
        dict(freq=[220.0], rate=[0.0], hr=[0.05], temp=[0.0]),
    ]
    case = dict(hamiltonian=h, rho0=rho0, bath=baths, dt_out=4.0, t_max=20.0)
    _, r_none, _ = solve(case, step_fs=4.0, degree=6, arm_rank=2, back_rank=2, observability='none', basis='wh')
    _, r_trace, _ = solve(case, step_fs=4.0, degree=6, arm_rank=2, back_rank=2, observability='trace_only', basis='wh')
    assert float(np.max(np.abs(np.trace(r_none, axis1=1, axis2=2) - 1.0))) > 1e-4
    assert float(np.max(np.abs(np.trace(r_trace, axis1=1, axis2=2) - 1.0))) < 1e-13


@pytest.mark.parametrize('dual_iters', [1, 2])
def test_dual_iters_matches_exact_oracle(dual_iters):
    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    b = dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=b, dt_out=2.0, t_max=20.0)
    times, rhos, info = solve(
        case, step_fs=4.0, degree=6, arm_rank=12, back_rank=12,
        observability='full', dual_iters=dual_iters,
        observables=comb_1ex.shadow_observables(2, 2, seed=0), max_lags=6,
        dual_arm_rank=12, dual_back_rank=12, bundle_rank=12,
    )
    ref = _dense_lindblad_dimer(h, [b, b], rho0, times, n_fock=8)
    assert info['observability'] == 'full' and info['dual_iters'] == dual_iters
    assert float(np.max(np.abs(rhos - ref))) < 2e-3
    assert float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2) - 1.0))) < 1e-13


def test_fast_root_grams_and_vacuum_pinning():
    h = jnp.asarray([[0.0, 40.0, 10.0], [40.0, 60.0, 35.0], [10.0, 35.0, 20.0]], dtype=jnp.float64)
    raw = jnp.asarray([[150.0, 300.0], [50.0, 80.0], [0.08, 0.04], [77.0, 77.0]], dtype=jnp.float64)
    params = bath.bath_parameters(raw)
    gates = tuple(bath.mode_gates(params, jnp.asarray(8.0), degree=4, adjoint=True))
    prop = comb_1ex.make_tdvp_propagator(h)
    roots = comb_1ex.canonicalize(comb_1ex.shadow_observable_network(jax.random.key(3), 3))
    arms = arm_ops.initial_arms((15, 15), 3)
    log_taus = [jnp.asarray(0.0, dtype=jnp.float64)] * 3
    for _ in range(3):
        for s in range(3):
            if s:
                roots[s - 1], roots[s] = comb_1ex.shift_right(roots[s - 1], roots[s], prefix_sites=s)
            roots[s], arms[s], _, log_taus[s] = comb_1ex.update_arm(roots[s], arms[s], gates, 8)
        roots = prop(roots, -8.0, 2, 8)

    for s in range(3):
        v = arm_ops.contract_arm(arms[s])
        expected = jnp.zeros_like(v).at[0].set(jnp.exp(log_taus[s]))
        assert float(jnp.max(jnp.abs(v - expected))) < 1e-13
        assert float(jnp.max(jnp.abs(v[1:]))) < 1e-14

    fast = comb_1ex.root_grams(roots, 8)
    b_dims = [arms[s][0].shape[0] for s in range(3)]
    full = jnp.stack([
        jnp.stack([
            jnp.stack([
                comb_1ex.contract_matrix([
                    {k: roots[0][k][:, i0, :] for k in roots[0]},
                    {k: roots[1][k][:, i1, :] for k in roots[1]},
                    {k: roots[2][k][:, i2, :] for k in roots[2]},
                ]).reshape(-1)
                for i2 in range(b_dims[2])
            ])
            for i1 in range(b_dims[1])
        ])
        for i0 in range(b_dims[0])
    ])  # shape (b0, b1, b2, n*n)
    exact_grams = [
        jnp.einsum('iabx,jabx->ij', full.conj(), full).real,
        jnp.einsum('aibx,ajbx->ij', full.conj(), full).real,
        jnp.einsum('abix,abjx->ij', full.conj(), full).real,
    ]
    for s in range(3):
        b = b_dims[s]
        assert float(jnp.max(jnp.abs(fast[s][:b, :b] - exact_grams[s]))) < 1e-13


def test_site_specific_variable_mode_counts_and_adaptive_lags():
    h = [[0.0, 50.0, 15.0], [50.0, 80.0, 45.0], [15.0, 45.0, 40.0]]
    rho0 = np.diag([1.0, 0.0, 0.0])
    baths = [
        dict(freq=[140.0], rate=[200.0], hr=[0.25], temp=[300.0]),
        dict(freq=[90.0, 220.0, 410.0], rate=[180.0, 220.0, 250.0], hr=[0.20, 0.12, 0.08], temp=[300.0, 300.0, 300.0]),
        dict(freq=[110.0, 300.0], rate=[200.0, 240.0], hr=[0.22, 0.10], temp=[300.0, 300.0]),
    ]
    case = dict(hamiltonian=h, rho0=rho0, bath=baths, dt_out=4.0, t_max=32.0)
    obs3 = comb_1ex.shadow_observables(3, 2, seed=0)
    t_fixed, r_fixed, info_fixed = solve(
        case, step_fs=8.0, degree=4, arm_rank=8, back_rank=8,
        observability='full', observables=obs3, max_lags=40, stop_tol=0.0,
        dual_arm_rank=8, dual_back_rank=8, bundle_rank=8,
    )
    t_adapt, r_adapt, info_adapt = solve(
        case, step_fs=8.0, degree=4, arm_rank=8, back_rank=8,
        observability='full', observables=obs3, max_lags=40, stop_tol=1e-2,
        dual_arm_rank=8, dual_back_rank=8, bundle_rank=8,
    )
    assert np.allclose(t_fixed, t_adapt) and not info_fixed['shared_bath']
    assert max(info_adapt['lags_used']) < 40
    assert float(np.max(np.abs(r_fixed - r_adapt))) < 1e-3
    assert float(np.max(np.abs(np.trace(r_adapt, axis1=1, axis2=2) - 1.0))) < 1e-13


def test_tdvp_unitary_trace_cbe_and_quench_locality():
    rng = np.random.default_rng(11)
    a = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    h = 35.0 * (a + a.conj().T)
    mpo = comb_1ex.build_mpo(h)
    v = rng.standard_normal(6) + 1j * rng.standard_normal(6)
    v /= np.linalg.norm(v)
    rho0 = np.outer(v, v.conj())

    roots0 = comb_1ex.canonicalize(comb_1ex.matrix_network(jnp.asarray(rho0)))
    r_envs = [None] * 7
    r_envs[6] = {}
    for s in range(5, 0, -1):
        r_envs[s] = comb_1ex.update_right_env(r_envs[s + 1], roots0[s], mpo[s])
    q_exp, c_exp = comb_1ex.expand_bond_cbe(roots0[0], roots0[1], mpo[0], mpo[1], {}, r_envs[2], 8, 3, 1)
    rebuilt = [q_exp, comb_1ex.absorb_left(c_exp, roots0[1])] + roots0[2:]
    assert float(np.max(np.abs(np.asarray(comb_1ex.contract_matrix(comb_1ex.output_frame(rebuilt))) - rho0))) < 1e-14

    u = np.asarray(spectral_maps(jnp.asarray(h), jnp.asarray([6.0]))[0])
    ref = u @ rho0 @ u.conj().T
    r_acc = comb_1ex.apply_tdvp(list(roots0), mpo, 6.0, center=0, cap=12, k_exp=3, krylov_dim=6)
    got = np.asarray(comb_1ex.contract_matrix(comb_1ex.output_frame(r_acc)))
    assert float(np.max(np.abs(got - ref))) < 3e-4
    assert abs(np.trace(got) - 1.0) < 1e-13
    assert float(np.max(np.abs(got - got.conj().T))) < 1e-14

    r_tiny = comb_1ex.apply_tdvp(list(roots0), mpo, 6.0, center=0, cap=3, k_exp=2, krylov_dim=6)
    got_tiny = np.asarray(comb_1ex.contract_matrix(comb_1ex.output_frame(r_tiny)))
    assert abs(np.trace(got_tiny) - 1.0) < 1e-13

    # Localized quench light-cone locality (zero teleportation + O(dt^2) MSD accuracy)
    n_sites = 25
    i0 = n_sites // 2
    v_cm = 83.0 * 8.0655442938
    h25 = np.diag(np.full(n_sites - 1, v_cm), 1); h25 = h25 + h25.T
    rho25 = np.zeros((n_sites, n_sites), dtype=np.complex128); rho25[i0, i0] = 1.0
    mpo25 = comb_1ex.build_mpo(h25)
    roots25 = comb_1ex.canonicalize(comb_1ex.matrix_network(rho25))
    for _ in range(5):
        roots25 = comb_1ex.apply_tdvp(roots25, mpo25, 2.0, center=0, cap=12, k_exp=2, krylov_dim=6, n_substeps=1)
    p = np.real(np.diag(np.asarray(comb_1ex.contract_matrix(comb_1ex.output_frame(roots25)))))
    disp = np.arange(n_sites, dtype=np.float64) - float(i0)
    msd = float(p @ (disp ** 2) - (p @ disp) ** 2)
    u25 = expm(-1j * (h25 * bath.CM_TO_RAD_FS) * 10.0)
    msd_ref = float((np.abs(u25[:, i0]) ** 2) @ (disp ** 2))
    assert float(abs(p[0]) + abs(p[-1])) < 1e-5
    assert abs(msd - msd_ref) < 2e-2
    assert abs(float(np.sum(p)) - 1.0) < 1e-13


def test_pluggable_propagator_tebd_and_backbone_bundle(monkeypatch):
    h = [[0.0, 55.0, 15.0], [55.0, 90.0, 40.0], [15.0, 40.0, 35.0]]
    rho0 = np.diag([1.0, 0.0, 0.0])
    b = dict(freq=[130.0, 290.0], rate=[50.0, 70.0], hr=[0.08, 0.04], temp=[77.0, 77.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=b, dt_out=4.0, t_max=32.0)

    custom_prop = comb_1ex.make_tdvp_propagator(jnp.asarray(h), k_exp=3, krylov_dim=8, n_substeps=2)
    diag_obs = [
        jnp.diag((d - jnp.mean(d)).astype(jnp.complex128))
        for d in (jax.random.normal(jax.random.key(i), (3,), dtype=jnp.float64) for i in range(2))
    ]

    _, r_def, info_def = solve(
        case, step_fs=8.0, degree=4, arm_rank=8, back_rank=12, observability='full',
        observables=comb_1ex.shadow_observables(3, 2, seed=0),
        max_lags=8, dual_arm_rank=8, dual_back_rank=12, bundle_rank=8,
    )
    _, r_cus, info_cus = solve(
        case, step_fs=8.0, degree=4, arm_rank=8, back_rank=12, observability='full',
        propagator=custom_prop, observables=diag_obs,
        max_lags=8, dual_arm_rank=8, dual_back_rank=12, bundle_rank=8,
    )
    assert info_def['backbone_bt'] and info_cus['backbone_bt']
    assert float(np.max(np.abs(r_def - r_cus))) < 5e-4

    # 5-site dense closed TEBD O(dt^2) convergence + open dimer TEBD + full BT
    rng = np.random.default_rng(7)
    a5 = rng.normal(size=(5, 5)) * 60.0
    h5 = 0.5 * (a5 + a5.T)
    psi = rng.normal(size=5) + 1j * rng.normal(size=5)
    psi /= np.linalg.norm(psi)
    rho5 = np.outer(psi, psi.conj())
    u5 = expm(-1j * h5 * bath.CM_TO_RAD_FS * 8.0)
    ref5 = u5 @ rho5 @ u5.conj().T
    errs = []
    for nsub in (1, 2):
        prop = comb_1ex.make_tebd_propagator(h5, n_substeps=nsub)
        roots = prop(comb_1ex.canonicalize(comb_1ex.matrix_network(rho5)), 8.0, 0, cap=16)
        got = np.asarray(comb_1ex.observe(comb_1ex.output_frame(roots), jnp.eye(5, dtype=jnp.complex128)))
        assert abs(float(np.trace(got).real) - 1.0) < 1e-13
        errs.append(float(np.max(np.abs(got - ref5))))
    assert errs[0] < 5e-3 and errs[1] < errs[0] / 3.5

    h2 = [[0.0, 60.0], [60.0, 90.0]]
    r2 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    b2 = [dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
          dict(freq=[220.0], rate=[0.0], hr=[0.05], temp=[0.0])]
    transfers = []
    original = comb_1ex.backbone_step_prep

    def track_transfer(*operands):
        reading, weights = original(*operands)
        transfers.append(tuple(weights))
        return reading, weights

    monkeypatch.setattr(comb_1ex, 'backbone_step_prep', track_transfer)
    t2, r_tebd, _ = solve(
        dict(hamiltonian=h2, rho0=r2, bath=b2, dt_out=4.0, t_max=20.0),
        step_fs=4.0, degree=6, arm_rank=10, back_rank=10, observability='full',
        observables=comb_1ex.shadow_observables(2, 2, seed=0),
        max_lags=6, dual_arm_rank=10, dual_back_rank=10, bundle_rank=10,
        propagator=comb_1ex.make_tebd_propagator(h2, n_substeps=1),
    )
    assert any(transfers)
    assert float(np.max(np.abs(r_tebd - _dense_lindblad_dimer(h2, b2, r2, t2, n_fock=8)))) < 2e-3
    assert float(np.max(np.abs(np.trace(r_tebd, axis1=1, axis2=2) - 1.0))) < 1e-13

    # Shared propagator honors call-time `exact=None` under `observability='none'`
    shared_tebd = comb_1ex.make_tebd_propagator(h2, n_substeps=1)
    _, r_none, _ = solve(
        dict(hamiltonian=h2, rho0=r2, bath=b2, dt_out=4.0, t_max=20.0),
        step_fs=4.0, degree=6, arm_rank=2, back_rank=2, observability='none',
        basis='wh', propagator=shared_tebd,
    )
    _, r_tr, _ = solve(
        dict(hamiltonian=h2, rho0=r2, bath=b2, dt_out=4.0, t_max=20.0),
        step_fs=4.0, degree=6, arm_rank=2, back_rank=2, observability='trace_only',
        basis='wh', propagator=shared_tebd,
    )
    assert float(np.max(np.abs(np.trace(r_none, axis1=1, axis2=2) - 1.0))) > 1e-4
    assert float(np.max(np.abs(np.trace(r_tr, axis1=1, axis2=2) - 1.0))) < 1e-13


def test_backbone_bundle_metric_matches_exact_sum_of_squares():
    n, terms, p_dim = 3, 4, 3
    rng = np.random.default_rng(19)
    proj_roots = []
    bond_dims = [{0: 1}, {0: 2, 1: 2, 2: 2, 3: 2}, {0: 2, 1: 2, 2: 2, 3: 2}, {3: 1}]
    for s in range(n):
        site_dict = {}
        for l, r in comb_1ex.PAIRS:
            partner = (comb_1ex.SWAP[l], comb_1ex.SWAP[r])
            if (l, r) > partner or (s == 0 and l != 0) or (s == n - 1 and r != 3):
                continue
            sh = (terms, bond_dims[s][l], p_dim, bond_dims[s + 1][r])
            val = jnp.asarray(rng.standard_normal(sh) if (l, r) == partner else (rng.standard_normal(sh) + 1j * rng.standard_normal(sh)))
            site_dict[l, r] = val
            if (l, r) != partner:
                site_dict[partner] = val.conj()
        proj_roots.append(site_dict)

    back_tensors, back_heads = comb_1ex.compress_backbone(proj_roots, cap=64, seed=0)
    psi = []
    for s in range(n):
        root = {}
        for l, r in comb_1ex.PAIRS:
            partner = (comb_1ex.SWAP[l], comb_1ex.SWAP[r])
            if (l, r) > partner or (s == 0 and l != 0) or (s == n - 1 and r != 3):
                continue
            sh = (1 if s == 0 else 2, p_dim, 1 if s == n - 1 else 2)
            val = jnp.asarray(rng.standard_normal(sh) if (l, r) == partner else (rng.standard_normal(sh) + 1j * rng.standard_normal(sh)))
            root[l, r] = val
            if (l, r) != partner:
                root[partner] = val.conj()
        psi.append(root)
    psi = comb_1ex.canonicalize(psi)

    arm_transfers = [jnp.eye(p_dim, dtype=jnp.float64) for _ in range(n)]
    transfer_back = {3: jnp.ones((1, 1), dtype=jnp.float64)}
    reading, weights = comb_1ex.backbone_step_prep(back_tensors[2], back_heads[2], arm_transfers[2], transfer_back)
    left_grams = [{0: jnp.ones((terms, 1, 1), dtype=jnp.float64)}]
    for s in range(n - 1):
        nxt = {}
        for (l, r), core in proj_roots[s].items():
            if l not in left_grams[-1]:
                continue
            val = bt.contract('tapd,tapc->tdc', core.conj(), bt.contract('tab,tbpc->tapc', left_grams[-1][l], core))
            nxt[r] = nxt[r] + val if r in nxt else val
        for r in (0, 3):
            if r in nxt:
                nxt[r] = nxt[r].real
        left_grams.append(nxt)
    got_grams, exact_grams = {}, {}
    for q in (0, 1, 3):
        blocks = {k: v.reshape(v.shape[0], -1) for k, v in psi[2].items() if k[0] == q}
        mat, _, _ = comb_1ex._pack(blocks, 1, real=q in (0, 3))
        seen = mat @ weights[q].conj().T
        got_grams[q] = seen @ seen.conj().T
        exact_gram = jnp.zeros_like(got_grams[q])
        for t in range(terms):
            ov_t = bt.contract('apb,lpb->al', psi[2][q, 3], proj_roots[2][q, 3][t].conj())
            exact_gram = exact_gram + ov_t @ left_grams[2][q][t] @ ov_t.conj().T
        exact_grams[q] = exact_gram
    tr_got = sum(float(jnp.trace(g).real) for g in got_grams.values())
    tr_ex = sum(float(jnp.trace(g).real) for g in exact_grams.values())
    for q in (0, 1, 3):
        assert float(jnp.max(jnp.abs(got_grams[q] / tr_got - exact_grams[q] / tr_ex))) < 1e-12


def test_custom_gates_full_bt_identity():
    """Check the equivalent Gaussian intervals and exact custom-gate dispatch under TDVP and TEBD."""
    n_sites = 5
    h = np.diag(np.full(n_sites - 1, 120.0), 1); h = h + h.T
    rho0 = np.zeros((n_sites, n_sites), dtype=np.complex128); rho0[2, 2] = 1.0
    om = np.array([250.0, 1200.0]); rate = np.array([30.0, 40.0])
    hr = np.array([0.4, 0.15]); temp = np.array([300.0, 300.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=dict(freq=om, rate=rate, hr=hr, temp=temp), dt_out=2.0, t_max=10.0)

    coth = 1.0 / np.tanh(om / (2.0 * bath.KB_CM_PER_K * temp))
    amp = hr * (om * bath.CM_TO_RAD_FS) ** 2
    params = bath.bath_parameters(bath.normalize_bath(case['bath'], n_sites)[0][0])
    native = tuple(bath.mode_gates(params, 2., degree=6, adjoint=adjoint) for adjoint in (False, True))
    for adjoint, expected in zip((False, True), native):
        brownian = jnp.stack([
            bath.brownian_pair_gate(om[k] * bath.CM_TO_RAD_FS, rate[k] * bath.CM_TO_RAD_FS,
                                    amp[k] * coth[k], 0.0, amp[k], 0.0, 2., degree=6, adjoint=adjoint)
            for k in range(len(om))
        ])
        np.testing.assert_allclose(brownian, expected, rtol=0., atol=1e-14)

    obs5 = comb_1ex.shadow_observables(n_sites, 2, seed=0)
    for obs in ('trace_only', 'full'):
        for name, prop in (('tdvp', comb_1ex.make_tdvp_propagator(h)), ('tebd', comb_1ex.make_tebd_propagator(h))):
            kw = dict(step_fs=2.0, degree=6, arm_rank=10, back_rank=10, observability=obs,
                      observables=(obs5 if obs == 'full' else None),
                      max_lags=6, dual_arm_rank=6, dual_back_rank=6, bundle_rank=10,
                      backbone_bt=True, dual_iters=1, propagator=prop)
            _, r_ref, _ = solve(case, **kw)
            # A dispatch identity requires identical intervals during both guide fitting and evolution.
            _, r_got, _ = solve(case, **kw, custom_gates=native)
            np.testing.assert_array_equal(r_got, r_ref, err_msg=f'{name} {obs}')


def test_biorthogonal_dual_basis_invariants():
    """Verify intrinsic adjoint `(S G S^-1)^H` + `LocalMetric` pullback across Fock and custom non-orthogonal metric."""
    raw = jnp.asarray([[150.0, 220.0], [0.0, 40.0], [0.08, 0.05], [0.0, 77.0]], dtype=jnp.float64)
    params = bath.bath_parameters(raw)
    nb, d = 5, 25
    lm_fk = bath.metric('fock', [params], True, nb, n_sites=1)[0]
    g_fwd = bath.fock_mode_gates(params, jnp.asarray(4.0), degree=nb, adjoint=False)
    for q in range(4):
        assert abs(float(jnp.linalg.norm(g_fwd[0, q], ord=2)) - 1.0) < 1e-12

    # Construct an explicit non-orthogonal basis transform S mapping arbitrary coords -> orthonormal IdTr Fock
    v0 = lm_fk.init_vec[0]
    t0 = lm_fk.trace_vec[0]
    s_mat = jnp.eye(d, dtype=jnp.float64).at[:, 0].set(v0)
    s_inv = jnp.linalg.inv(s_mat)
    assert float(jnp.max(jnp.abs(s_mat @ s_inv - jnp.eye(d)))) < 1e-13
    g_non = jnp.einsum('ab,mqbc,cd->mqad', s_inv, g_fwd[:1], s_mat)
    lm_non = LocalMetric(to_ortho=s_mat[None], from_ortho=s_inv[None])
    g_dual = dual_map(g_non, lm_non)
    for q in range(4):
        assert abs(float(jnp.linalg.norm(g_dual[0, q], ord=2)) - 1.0) < 1e-12

    h = [[0.0, 60.0], [60.0, 90.0]]
    rho0 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    b = dict(freq=[150.0], rate=[0.0], hr=[0.08], temp=[0.0])
    case = dict(hamiltonian=h, rho0=rho0, bath=b, dt_out=4.0, t_max=20.0)
    obs2 = comb_1ex.shadow_observables(2, 2, seed=0)
    _, r_auto, _ = solve(
        case, step_fs=4.0, degree=nb, arm_rank=10, back_rank=10, observability='full',
        observables=obs2, basis='fock', max_lags=6, dual_arm_rank=8, dual_back_rank=8, bundle_rank=8,
    )
    _, r_custom, _ = solve(
        case, step_fs=4.0, degree=nb, arm_rank=10, back_rank=10, observability='full',
        observables=obs2, max_lags=6, dual_arm_rank=8, dual_back_rank=8, bundle_rank=8,
        custom_gates=(g_non, None), custom_metric=LocalMetric(to_ortho=s_mat[None], from_ortho=s_inv[None], trace_vec=(s_mat.T @ t0)[None]),
    )
    assert float(np.max(np.abs(r_auto - r_custom))) < 1e-12


def test_bt_cut_2d_weighted_compress_chain_and_per_site_metrics():
    """Verify canonical 2D weighted `bt.cut`, `compress_chain` primal/dual symmetry, per-site metrics, empty arms, and complex TEBD."""
    # 1. 2D weighted `bt.cut` matches 1D exact weighted error (< 1e-14, never 0.5), real M + complex W, tiny row, k_ind > cap, and JIT
    m = jnp.asarray([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    w = jnp.asarray([[0.0, 1.0, 0.0]])
    l1, q1 = bt.cut(m, cap=2, exact=jnp.asarray([1.0, 0.0, 0.0]), weight=w)
    l2, q2 = bt.cut(m, cap=2, exact=jnp.asarray([[1.0, 0.0, 0.0]]), weight=w)
    assert float(jnp.linalg.norm((m - l1 @ q1) @ w.conj().T)) < 1e-14
    assert float(jnp.linalg.norm((m - l2 @ q2) @ w.conj().T)) < 1e-14

    w_cx = jnp.asarray([[0.0, 1.0j, 0.0]])
    lcx, qcx = bt.cut(m, cap=2, exact=jnp.asarray([[1.0, 0.0, 0.0]]), weight=w_cx)
    assert jnp.iscomplexobj(qcx) and float(jnp.linalg.norm((m - lcx @ qcx) @ w_cx.conj().T)) < 1e-14

    tiny_ex = jnp.asarray([[1e-15, 0.0, 0.0]])
    lt, qt = bt.cut(m, cap=2, exact=tiny_ex, weight=w)
    assert float(jnp.linalg.norm(((lt @ qt) - m) @ jnp.asarray([1.0, 0.0, 0.0]))) < 1e-13

    with pytest.raises(ValueError):
        bt.cut(jnp.eye(3), cap=1, exact=jnp.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))

    cut_jit = jax.jit(bt.cut, static_argnames=('cap', 'pad'))
    lj, qj = cut_jit(m, 2, exact=jnp.asarray([[1.0, 0.0, 0.0]]), weight=w, pad=True)
    assert lj.shape == (2, 2) and qj.shape == (2, 3)
    assert float(jnp.linalg.norm((m - lj @ qj) @ w.conj().T)) < 1e-14

    # 2. `bt.compress_chain` `adjoint_guide=True` invariance (5D & list) + L1 partial-trace heads with non-unitary metric
    s_scale = jnp.diag(jnp.asarray([1.0, 10.0, 1.0]))
    s_inv = jnp.linalg.inv(s_scale)
    lm_sc = LocalMetric(to_ortho=s_scale[None], from_ortho=s_inv[None])
    grams_2 = jnp.broadcast_to(jnp.diag(jnp.asarray([0.0, 1.0])), (2, 2, 2))
    c_g = jnp.zeros((1, 2, 2, 3, 2), dtype=jnp.float64)
    c_g = c_g.at[0, 0, 1, 1, 0].set(2.0).at[0, 1, 1, 2, 0].set(1.0)
    c_c = jnp.einsum('ab,ltibj->ltiaj', s_inv, c_g)
    tg_id, fg_id, _ = bt.compress_chain(c_g, grams_2, 1, adjoint_guide=True, exact=True)
    tg_sc, fg_sc, _ = bt.compress_chain(c_c, grams_2, 1, metric=lm_sc, adjoint_guide=True, exact=True)
    gg_id = (fg_id[0] @ tg_id[0, :, :, 0]).T @ (fg_id[0] @ tg_id[0, :, :, 0])
    gg_sc = (fg_sc[0] @ tg_sc[0, :, :, 0]).T @ (fg_sc[0] @ tg_sc[0, :, :, 0])
    assert float(jnp.max(jnp.abs(gg_id - gg_sc))) < 1e-13

    tgl_sc, fgl_sc, _ = bt.compress_chain([c_c[0, :, :, :, :1]], grams_2, 1, metric=lm_sc, adjoint_guide=True, exact=True)
    ggl_sc = (fgl_sc[0] @ tgl_sc[0][:, :, 0]).T @ (fgl_sc[0] @ tgl_sc[0][:, :, 0])
    assert float(jnp.max(jnp.abs(gg_id - ggl_sc))) < 1e-13

    rng = np.random.default_rng(13)
    c_hs = jnp.asarray(rng.standard_normal((2, 2, 1, 3, 1)))
    s_hs = jnp.asarray([[1.0, 0.3, -0.2], [0.0, 2.0, 0.4], [0.0, 0.0, 0.5]])
    lm_hs = LocalMetric(to_ortho=s_hs, from_ortho=jnp.linalg.inv(s_hs))
    t_hs, f_hs, _ = bt.compress_chain(c_hs, jnp.ones((2, 1, 1)), 3, metric=lm_hs, exact=True)
    w0_hs = jnp.sum(c_hs[0, :, 0, :, 0] ** 2, axis=1)
    c1_pulled = c_hs[1, :, 0, :, 0] @ s_hs
    g1_exact = jnp.einsum('t,tp,tq->pq', w0_hs, c1_pulled, c1_pulled)
    b1_got = f_hs[1] @ t_hs[1, :, :, 0]
    g1_got = b1_got.T @ b1_got
    assert float(jnp.max(jnp.abs(g1_got / jnp.trace(g1_got) - g1_exact / jnp.trace(g1_exact)))) < 1e-13

    # 3. Per-site LocalMetric (Bargmann site 0 + WH site 1, Bargmann + Fock, shared_bath + per-site metrics)
    h2 = [[0.0, 60.0], [60.0, 90.0]]
    rho2 = [[0.7, 0.25 + 0.1j], [0.25 - 0.1j, 0.3]]
    b_site = dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0])
    p_site = bath.bath_parameters(jnp.asarray([[150.0], [40.0], [0.08], [77.0]], dtype=jnp.float64))
    case2 = dict(hamiltonian=h2, rho0=rho2, bath=b_site, dt_out=4.0, t_max=16.0)
    obs2 = comb_1ex.shadow_observables(2, 2, seed=0)
    _, r_ref2, _ = solve(
        case2, step_fs=4.0, degree=6, arm_rank=12, back_rank=12, k_exp=0,
        observability='full', observables=obs2, dual_iters=1, max_lags=6, dual_arm_rank=8, dual_back_rank=8, bundle_rank=8,
    )
    gf_bg = bath.mode_gates(p_site, jnp.asarray(4.0), degree=6, adjoint=False)
    gb_bg = bath.mode_gates(p_site, jnp.asarray(4.0), degree=6, adjoint=True)
    gf_wh = bath.wh_mode_gates(p_site, jnp.asarray(4.0), degree=6, adjoint=False)
    gb_wh = bath.wh_mode_gates(p_site, jnp.asarray(4.0), degree=6, adjoint=True)
    lm_wh = LocalMetric(trace_vec=bath.wh_trace_vector(6))
    _, r_mix_wh, _ = solve(
        case2, step_fs=4.0, degree=6, arm_rank=12, back_rank=12, k_exp=0,
        observability='full', observables=obs2, dual_iters=1, max_lags=6, dual_arm_rank=8, dual_back_rank=8, bundle_rank=8,
        custom_gates=([gf_bg, gf_wh], [gb_bg, gb_wh]), custom_metric=[LocalMetric(), lm_wh],
    )
    assert float(np.max(np.abs(np.trace(r_mix_wh, axis1=1, axis2=2) - 1.0))) < 1e-13
    assert float(np.max(np.abs(r_mix_wh - r_ref2))) < 2e-3

    # Shared custom_gates array + per-site metrics in `bath.step_gates` (adjoint=True computes per-site dual)
    d_loc = gf_bg.shape[-1]
    s_non = jnp.eye(d_loc).at[1, 1].set(2.0).at[1, 2].set(0.3)
    lm_non = LocalMetric(to_ortho=s_non[None], from_ortho=jnp.linalg.inv(s_non)[None])
    g_dual_mix = bath.step_gates('bargmann', None, True, 4.0, 6, n_sites=2, adjoint=True,
                                 metrics=[LocalMetric(), lm_non], custom_gates=(np.asarray(gf_bg), None))
    assert float(jnp.max(jnp.abs(g_dual_mix[0] - dual_map(gf_bg)))) < 1e-13
    assert float(jnp.max(jnp.abs(g_dual_mix[1] - dual_map(gf_bg, lm_non)))) < 1e-13

    # 4. Empty arm [empty, bath], heterogeneous custom-gate dims (2, 3) with NumPy arrays, stacked `contract_arm`
    b_empty = dict(freq=[], rate=[], hr=[], temp=[])
    _, r_eb, _ = solve(
        dict(hamiltonian=h2, rho0=rho2, bath=[b_empty, b_site], dt_out=4.0, t_max=12.0),
        step_fs=4.0, degree=4, arm_rank=8, back_rank=8, observability='full', observables=obs2, max_lags=4,
    )
    assert np.all(np.isfinite(r_eb)) and float(np.max(np.abs(np.trace(r_eb, axis1=1, axis2=2) - 1.0))) < 1e-13

    g_d2 = np.broadcast_to(np.eye(2, dtype=np.complex128), (1, 4, 2, 2)).copy()
    g_d3 = np.broadcast_to(np.eye(3, dtype=np.complex128), (1, 4, 3, 3)).copy()
    _, r_het, _ = solve(
        dict(hamiltonian=h2, rho0=rho2, bath=b_site, dt_out=4.0, t_max=8.0),
        step_fs=4.0, arm_rank=6, back_rank=6, observability='full', observables=obs2, max_lags=3,
        custom_gates=([g_d2, g_d3], [g_d2, g_d3]),
    )
    assert np.all(np.isfinite(r_het)) and float(np.max(np.abs(np.trace(r_het, axis1=1, axis2=2) - 1.0))) < 1e-13

    stacked_arm = jnp.zeros((2, 1, 3, 1), dtype=jnp.complex128).at[:, 0, 0, 0].set(1.0)
    assert abs(float(arm_ops.contract_arm(stacked_arm)[0].real) - 1.0) < 1e-14

    # 5. Complex Hermitian H in `comb_1ex.make_tebd_propagator` & `krylov_dim=1` Lanczos
    h_cx = np.array([[0.0, 100.0j], [-100.0j, 0.0]], dtype=np.complex128)
    r0_cx = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    u_cx = expm(-1j * h_cx * bath.CM_TO_RAD_FS * 8.0)
    ref_cx = u_cx @ r0_cx @ u_cx.conj().T
    prop_cx = comb_1ex.make_tebd_propagator(h_cx, n_substeps=1)
    got_cx = np.asarray(comb_1ex.observe(
        comb_1ex.output_frame(prop_cx(comb_1ex.canonicalize(comb_1ex.matrix_network(r0_cx)), 8.0, 0, cap=8)),
        jnp.eye(2, dtype=jnp.complex128),
    ))
    assert float(np.max(np.abs(got_cx - ref_cx))) < 1e-12

    v1 = jnp.asarray([1.0, 0.0], dtype=jnp.float64)
    y_sk = evolve.tdvp.lanczos_skew_expm(lambda x: jnp.asarray([[0.0, -1.0], [1.0, 0.0]]) @ x, v1, 0.5, 1)
    y_hm = evolve.tdvp.lanczos_hermitian_expm(lambda x: jnp.diag(jnp.asarray([2.0, 3.0])) @ x, v1.astype(jnp.complex128), 0.5, 1)
    assert float(jnp.linalg.norm(y_sk - v1)) < 1e-14
    assert float(jnp.abs(y_hm[0] - jnp.exp(-1.0j))) < 1e-14

    # 6. Literal orthonormal `basis='wh'` matches exact Lindblad dimer (including interior offset) & scales to M=48 D=8
    b_dimer = [
        dict(freq=[150.0], rate=[40.0], hr=[0.08], temp=[77.0]),
        dict(freq=[220.0], rate=[0.0], hr=[0.05], temp=[0.0]),
    ]
    t_wh, r_wh, info_wh = solve(
        dict(hamiltonian=h2, rho0=rho2, bath=b_dimer, dt_out=2.0, t_max=16.0),
        step_fs=4.0, degree=6, arm_rank=12, back_rank=12, observability='full',
        observables=obs2, basis='wh', max_lags=6,
    )
    assert info_wh['basis'] == 'wh'
    assert float(np.max(np.abs(r_wh - _dense_lindblad_dimer(h2, b_dimer, rho2, t_wh, n_fock=8)))) < 2e-3
    assert float(np.max(np.abs(np.trace(r_wh, axis1=1, axis2=2) - 1.0))) < 1e-13

    b48 = dict(freq=np.linspace(50.0, 1500.0, 48), rate=np.full(48, 80.0), hr=np.full(48, 0.005), temp=np.full(48, 300.0))
    c48 = dict(hamiltonian=h2, rho0=rho2, bath=b48, dt_out=4.0, t_max=12.0)
    with pytest.raises(ValueError, match='bargmann'):
        solve(c48, step_fs=4.0, degree=8, arm_rank=8, back_rank=8, observability='trace_only', basis='wh_anchored')
    _, r48_wh, _ = solve(c48, step_fs=4.0, degree=8, arm_rank=8, back_rank=8, observability='full', observables=obs2, basis='wh', max_lags=4)
    assert np.all(np.isfinite(r48_wh)) and float(np.max(np.abs(np.trace(r48_wh, axis1=1, axis2=2) - 1.0))) < 1e-13
