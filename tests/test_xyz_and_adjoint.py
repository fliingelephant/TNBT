"""Exact-reference unit tests for XYZ/XXZ MPOs, direct adjoint evolution, and dynamic per-step guides."""
import jax
import numpy as np
from scipy.linalg import expm

from tnbt import solve, solve_adjoint, solve_manybody
from tnbt.tn import comb_pauli


def _kron_all(mats):
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _exact_xyz_lindblad(
    n_sites, times, *, j_x=0.0, j_y=0.0, j_z=0.0,
    h_x=0.0, h_y=0.0, h_z=0.0,
    gamma_down=0.0, gamma_up=0.0, gamma_deph=0.0, rho0=None,
):
    dim = 2 ** n_sites
    eye2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    sp = sm.T

    def op_at(op, s):
        return _kron_all([op if i == s else eye2 for i in range(n_sites)])

    sx_l = [op_at(sx, s) for s in range(n_sites)]
    sy_l = [op_at(sy, s) for s in range(n_sites)]
    sz_l = [op_at(sz, s) for s in range(n_sites)]
    sm_l = [op_at(sm, s) for s in range(n_sites)]
    sp_l = [op_at(sp, s) for s in range(n_sites)]

    nb = max(0, n_sites - 1)
    jx, jy, jz = (np.broadcast_to(np.asarray(v, float), (nb,)) for v in (j_x, j_y, j_z))
    hx, hy, hz, gd, gu, gp = (
        np.broadcast_to(np.asarray(v, float), (n_sites,))
        for v in (h_x, h_y, h_z, gamma_down, gamma_up, gamma_deph)
    )
    H = np.zeros((dim, dim), dtype=np.complex128)
    for s in range(nb):
        H += jx[s] * (sx_l[s] @ sx_l[s + 1]) + jy[s] * (sy_l[s] @ sy_l[s + 1]) + jz[s] * (sz_l[s] @ sz_l[s + 1])
    for s in range(n_sites):
        H += hx[s] * sx_l[s] + hy[s] * sy_l[s] + hz[s] * sz_l[s]

    id_d = np.eye(dim, dtype=np.complex128)
    L = -1j * (np.kron(H, id_d) - np.kron(id_d, H.T))

    def add_jump(c, rate):
        nonlocal L
        if rate == 0.0:
            return
        cdc = c.conj().T @ c
        L += rate * (np.kron(c, c.conj()) - 0.5 * np.kron(cdc, id_d) - 0.5 * np.kron(id_d, cdc.T))

    for s in range(n_sites):
        add_jump(sm_l[s], gd[s])
        add_jump(sp_l[s], gu[s])
        add_jump(sz_l[s] / np.sqrt(2.0), gp[s])

    vec0 = rho0.reshape(-1)
    sx_out, sy_out, sz_out, xx_out, cur_out = [], [], [], [], []
    xx_ops = [sx_l[s] @ sx_l[s + 1] for s in range(nb)]
    cur_ops = [2.0 * (sx_l[s] @ sy_l[s + 1] - sy_l[s] @ sx_l[s + 1]) for s in range(nb)]
    for t in times:
        rho_t = (expm(L * t) @ vec0).reshape(dim, dim)
        sx_out.append([np.trace(o @ rho_t).real for o in sx_l])
        sy_out.append([np.trace(o @ rho_t).real for o in sy_l])
        sz_out.append([np.trace(o @ rho_t).real for o in sz_l])
        xx_out.append([np.trace(o @ rho_t).real for o in xx_ops])
        cur_out.append([np.trace(o @ rho_t).real for o in cur_ops])
    return dict(
        L=L, sx=np.asarray(sx_out), sy=np.asarray(sy_out), sz=np.asarray(sz_out),
        xx_nn=np.asarray(xx_out), spin_current=np.asarray(cur_out),
        sz_ops=sz_l, cur_ops=cur_ops,
    )


def test_jin_xyz_mpo_and_adjoint_exact_n3():
    n = 3
    params = dict(j_x=0.9, j_y=1.3, j_z=1.0, gamma_down=1.0)
    mpo_fwd = comb_pauli.build_xyz_mpo(n, **params, adjoint=False)
    mpo_adj = comb_pauli.build_xyz_mpo(n, **params, adjoint=True)
    init = comb_pauli.all_polarized_roots(n, axis='z', sign=+1)
    times, (tr, sx, sy, sz, xx_nn, cur), info = solve_manybody(
        mpo_fwd, mpo_adj, init, t_max=2.0, step=0.2,
        observe=comb_pauli.observe_xyz, back_rank=64, gamma=1.0,
        observability='trace_only', backbone_bt=False, n_substeps=2,
    )
    up = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    ref = _exact_xyz_lindblad(n, times, **params, rho0=_kron_all([up] * n))
    assert info['max_tr_err'] < 1e-13
    np.testing.assert_allclose(sx, ref['sx'], atol=1e-10)
    np.testing.assert_allclose(sy, ref['sy'], atol=1e-10)
    np.testing.assert_allclose(sz, ref['sz'], atol=1e-10)
    np.testing.assert_allclose(xx_nn, ref['xx_nn'], atol=1e-10)
    np.testing.assert_allclose(cur, ref['spin_current'], atol=1e-10)

    # Direct adjoint on Z_1 matches exact expectation and exact identity-collapse fraction.
    obs = comb_pauli.local_pauli_roots(n, 1, 'z')
    adj = comb_pauli.evolve_adjoint(
        mpo_adj, obs, step=0.2, n_steps=10, init_roots=init,
        back_rank=64, n_substeps=2, gamma=1.0, build_step_guides=True,
    )
    np.testing.assert_allclose(adj['values'], ref['sz'][:, 1], atol=1e-10)
    # Verify exact identity collapse fraction against expm(L^H t) @ vec(Z_1)
    z1_vec = ref['sz_ops'][1].reshape(-1)
    z1_end = (expm(ref['L'].conj().T * 2.0) @ z1_vec).reshape(8, 8)
    c_id = np.trace(z1_end) / 8.0
    n2 = np.vdot(z1_end, z1_end).real / 8.0
    np.testing.assert_allclose(adj['id_fraction'][-1], abs(c_id) ** 2 / n2, atol=1e-10)
    assert adj['id_fraction'][-1] > 0.5  # strong relaxation toward identity

    # Dynamic single-endpoint matches exact at full rank.
    _, (_, _, _, sz_dyn, _, _), info_dyn = solve_manybody(
        mpo_fwd, mpo_adj, init, t_max=2.0, step=0.2,
        observe=comb_pauli.observe_xyz, back_rank=64, gamma=1.0,
        observability='full', future_metric=list(reversed(adj['step_guides'])), n_substeps=2,
    )
    assert info_dyn['max_tr_err'] < 1e-13
    np.testing.assert_allclose(sz_dyn[:, 1], ref['sz'][:, 1], atol=1e-10)


def test_prosen_xxz_mpo_and_spin_current_adjoint_exact_n3():
    n = 3
    eps = 1.0
    g_up = np.array([2.0 * eps, 0.0, 0.0])
    g_dn = np.array([0.0, 0.0, 2.0 * eps])
    params = dict(j_x=1.0, j_y=1.0, j_z=0.5, gamma_up=g_up, gamma_down=g_dn)
    mpo_fwd = comb_pauli.build_xyz_mpo(n, **params, adjoint=False)
    mpo_adj = comb_pauli.build_xyz_mpo(n, **params, adjoint=True)
    init = comb_pauli.all_infinite_temp_roots(n)
    times, (_, sx, sy, sz, xx_nn, cur), info = solve_manybody(
        mpo_fwd, mpo_adj, init, t_max=3.0, step=0.2,
        observe=comb_pauli.observe_xyz, back_rank=64, gamma=1.0,
        observability='trace_only', backbone_bt=False, n_substeps=2,
    )
    rho0 = np.eye(2 ** n, dtype=np.complex128) / (2 ** n)
    ref = _exact_xyz_lindblad(n, times, **params, rho0=rho0)
    assert info['max_tr_err'] < 1e-13
    np.testing.assert_allclose(sz, ref['sz'], atol=1e-10)
    np.testing.assert_allclose(cur, ref['spin_current'], atol=1e-10)
    assert abs(ref['spin_current'][-1, 0]) > 0.1  # genuine nonzero NESS spin current

    # Adjoint spin current observable J_{0,1} and boundary Z_0 match exact dense reference.
    adj_cur = comb_pauli.evolve_adjoint(
        mpo_adj, comb_pauli.spin_current_roots(n, 0), step=0.2, n_steps=15,
        init_roots=init, back_rank=64, n_substeps=2, gamma=1.0,
    )
    np.testing.assert_allclose(adj_cur['values'], ref['spin_current'][:, 0], atol=1e-10)
    adj_z0 = comb_pauli.evolve_adjoint(
        mpo_adj, comb_pauli.local_pauli_roots(n, 0, 'z'), step=0.2, n_steps=15,
        init_roots=init, back_rank=64, n_substeps=2, gamma=1.0,
    )
    np.testing.assert_allclose(adj_z0['values'], ref['sz'][:, 0], atol=1e-10)
    assert adj_z0['id_fraction'][-1] > 0.3


def test_unitary_ising_statevector_and_dynamic_guide_no_recompile_n5():
    n = 5
    mpo_fwd = comb_pauli.build_ising_mpo(n, j_zz=1.0, delta_x=-1.05, h_z=0.5, adjoint=False)
    mpo_adj = comb_pauli.build_ising_mpo(n, j_zz=1.0, delta_x=-1.05, h_z=0.5, adjoint=True)
    init = comb_pauli.all_polarized_roots(n, axis='y', sign=+1)

    # Exact 2^N statevector evolution for |Y+>^{\otimes N}
    eye2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    H = np.zeros((2 ** n, 2 ** n), dtype=np.complex128)
    for s in range(n - 1):
        H -= _kron_all([sz if i in (s, s + 1) else eye2 for i in range(n)])
    for s in range(n):
        H -= (-1.05) * _kron_all([sx if i == s else eye2 for i in range(n)])
        H -= 0.5 * _kron_all([sz if i == s else eye2 for i in range(n)])
    y_plus = np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0)
    psi0 = y_plus
    for _ in range(n - 1):
        psi0 = np.kron(psi0, y_plus)
    z_mid = _kron_all([sz if i == 2 else eye2 for i in range(n)])

    n_steps, step = 10, 0.1
    ts = np.arange(n_steps + 1) * step
    ref_z = np.array([np.vdot(expm(-1j * H * t) @ psi0, z_mid @ (expm(-1j * H * t) @ psi0)).real for t in ts])

    obs = comb_pauli.local_pauli_roots(n, 2, 'z')
    adj = comb_pauli.evolve_adjoint(
        mpo_adj, obs, step=step, n_steps=n_steps, init_roots=init,
        back_rank=64, n_substeps=2, gamma=1.0, build_step_guides=True, backbone_bundle_rank=16,
    )
    np.testing.assert_allclose(adj['values'], ref_z, atol=1e-9)
    # Globally unitary evolution preserves tracelessness identically!
    np.testing.assert_allclose(adj['id_fraction'], 0.0, atol=1e-14)
    np.testing.assert_allclose(adj['norm_dyn'], 1.0, atol=1e-9)

    guides = list(reversed(adj['step_guides']))
    # Warm-up run + verify zero recompilation across steps in a second run.
    _, (_, _, _, sz_dyn, _, _), info_dyn = solve_manybody(
        mpo_fwd, mpo_adj, init, t_max=n_steps * step, step=step,
        observe=comb_pauli.observe_xyz, back_rank=64, gamma=1.0,
        observability='full', future_metric=guides, n_substeps=2,
    )
    assert info_dyn['max_tr_err'] < 1e-13
    np.testing.assert_allclose(sz_dyn[:, 2], ref_z, atol=1e-9)

    compiled = []
    def record(event, seconds, **details):
        if event.endswith('backend_compile_duration'):
            compiled.append(details['fun_name'])
    jax.monitoring.register_event_duration_secs_listener(record)
    try:
        solve_manybody(
            mpo_fwd, mpo_adj, init, t_max=n_steps * step, step=step,
            observe=comb_pauli.observe_xyz, back_rank=12, gamma=1.0,
            observability='full', future_metric=guides, n_substeps=2,
        )
    finally:
        jax.monitoring.unregister_event_duration_listener(record)
    # Only the first step (right_trial=False) and second step (right_trial=True) compile; never O(n_steps).
    step_compiles = [c for c in compiled if '_manybody_step_jit' in c]
    assert len(step_compiles) <= 2, f'Unexpected recompilations: {step_compiles}'


def test_single_exciton_solve_adjoint_and_dynamic_guide_parity():
    H = np.array([[200.0, -80.0, 20.0], [-80.0, 120.0, -60.0], [20.0, -60.0, 0.0]], dtype=np.float64)
    rho0 = np.diag([1.0, 0.0, 0.0]).astype(np.complex128)
    obs = np.diag([0.0, 0.0, 1.0]).astype(np.complex128)
    case = dict(
        hamiltonian=H, rho0=rho0,
        bath=dict(freq=[150.0, 320.0], rate=[30.0, 50.0], hr=[0.12, 0.08], temp=[77.0, 77.0]),
        dt_out=10.0, t_max=60.0,
    )
    times_f, rhos_f, _ = solve(
        case, step_fs=10.0, degree=2, arm_rank=36, back_rank=64, krylov_dim=14, observability='trace_only',
    )
    ref_p2 = np.real(rhos_f[:, 2, 2])
    adj = solve_adjoint(
        case, obs, step_fs=10.0, degree=2, dual_arm_rank=36, dual_back_rank=64,
        krylov_dim=14, bundle_rank=16, backbone_bundle_rank=16, build_step_guides=True,
    )
    np.testing.assert_allclose(adj['times'], times_f, atol=1e-12)
    np.testing.assert_allclose(adj['values'], ref_p2, atol=1e-12)

    _, rhos_dyn, _ = solve(
        case, step_fs=10.0, degree=2, arm_rank=36, back_rank=64, krylov_dim=14,
        observability='full', future_metric=list(reversed(adj['step_guides'])),
    )
    tr_err = np.max(np.abs(np.trace(rhos_dyn, axis1=1, axis2=2).real - 1.0))
    assert tr_err < 1e-12
    np.testing.assert_allclose(np.real(rhos_dyn[:, 2, 2]), ref_p2, atol=1e-12)
