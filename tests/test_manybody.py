"""Rigorous first-principles tests for tnbt.manybody against exact dense 4^N, Dicke, and Fock solvers."""
import math

import numpy as np
import pytest
from scipy.linalg import expm

from tnbt import gaussian, manybody


def _kron_list(mats):
    out = np.array([[1.0 + 0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _exact_dense_lindblad(n_sites, gamma_coll, times, detunings=None, gamma_loc=0.0, gamma_deph=0.0, j_coll=0.0):
    """Exact 4^N dense Liouvillian propagation from |e><e|^{otimes N}."""
    dim = 2 ** n_sites
    eye2 = np.eye(2, dtype=np.complex128)
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    sp = sm.T
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def site_op(op, s):
        return _kron_list([op if i == s else eye2 for i in range(n_sites)])

    sm_list = [site_op(sm, s) for s in range(n_sites)]
    sp_list = [site_op(sp, s) for s in range(n_sites)]
    sz_list = [site_op(sz, s) for s in range(n_sites)]

    H = np.zeros((dim, dim), dtype=np.complex128)
    if detunings is not None:
        for s, w in enumerate(detunings):
            H += 0.5 * w * sz_list[s]
    if j_coll != 0.0:
        for i in range(n_sites):
            for j in range(n_sites):
                if i != j:
                    H += j_coll * (sp_list[i] @ sm_list[j])

    id_d = np.eye(dim, dtype=np.complex128)
    L = -1j * (np.kron(H, id_d) - np.kron(id_d, H.T))

    def add_jump(c, rate):
        nonlocal L
        if rate == 0.0:
            return
        cd_c = c.conj().T @ c
        L += rate * (np.kron(c, c.conj()) - 0.5 * np.kron(cd_c, id_d) - 0.5 * np.kron(id_d, cd_c.T))

    L_coll = sum(sm_list)
    add_jump(L_coll, gamma_coll)
    for s in range(n_sites):
        add_jump(sm_list[s], gamma_loc)
        add_jump(sz_list[s] / math.sqrt(2.0), gamma_deph)

    rho0 = np.zeros((dim, dim), dtype=np.complex128)
    rho0[0, 0] = 1.0  # |e...e><e...e|
    vec0 = rho0.reshape(-1)
    ldag_l = L_coll.conj().T @ L_coll
    n_ops = [sp_list[s] @ sm_list[s] for s in range(n_sites)]

    pops_out, nex_out, inten_out = [], [], []
    for t in times:
        rho_t = (expm(L * t) @ vec0).reshape(dim, dim)
        pops_out.append([np.trace(n_op @ rho_t).real for n_op in n_ops])
        nex_out.append(sum(pops_out[-1]))
        inten_out.append(gamma_coll * np.trace(ldag_l @ rho_t).real)
    return np.asarray(pops_out), np.asarray(nex_out), np.asarray(inten_out)


def _exact_dicke_superradiance(n_sites, gamma_coll, times):
    """Exact Dicke master equation for identical N QDs without phonons (N+1 states!)."""
    # States |k> with k = 0..N excitations; transition rate k -> k-1 is gamma * k * (N - k + 1)
    rates = np.array([gamma_coll * k * (n_sites - k + 1) for k in range(n_sites + 1)], dtype=np.float64)
    G = np.zeros((n_sites + 1, n_sites + 1), dtype=np.float64)
    for k in range(n_sites + 1):
        G[k, k] = -rates[k]
        if k > 0:
            G[k - 1, k] = rates[k]
    p0 = np.zeros(n_sites + 1, dtype=np.float64)
    p0[n_sites] = 1.0
    ks = np.arange(n_sites + 1, dtype=np.float64)
    nex, inten = [], []
    for t in times:
        pt = expm(G * t) @ p0
        nex.append(float(np.dot(ks, pt)))
        inten.append(float(np.dot(rates, pt)))
    return np.asarray(nex), np.asarray(inten)


def test_mpo_exact_against_dense_n3():
    """Verify exact N=3 collective superradiance + detuning + dipole-dipole + local decay/dephasing."""
    n_sites = 3
    gamma = 0.02
    det = np.array([-0.03, 0.015, 0.04])
    j_coll = 0.012
    g_loc = 0.005
    g_deph = 0.008
    res = manybody.solve_superradiance(
        n_sites, gamma, t_max_fs=40.0, step_fs=4.0,
        detunings_rad_fs=det, gamma_loc_inv_fs=g_loc, gamma_deph_inv_fs=g_deph,
        j_coll_inv_fs=j_coll, back_rank=64, metric='plain', backbone_bt=False,
    )
    pops_ref, nex_ref, int_ref = _exact_dense_lindblad(
        n_sites, gamma, res['times_fs'], detunings=det, gamma_loc=g_loc, gamma_deph=g_deph, j_coll=j_coll,
    )
    assert res['info']['max_tr_err'] < 1e-13
    assert np.max(np.abs(res['pops'] - pops_ref)) < 1e-9
    assert np.max(np.abs(res['n_ex'] - nex_ref)) < 1e-9
    assert np.max(np.abs(res['intensity_inv_fs'] - int_ref)) < 1e-9


def test_adjoint_exact_inner_product():
    """Verify <O | L(rho)> == <L^dag(O) | rho> to machine precision."""
    n_sites = 3
    gamma = 0.025
    det = np.array([-0.02, 0.0, 0.03])
    mpo_fwd = manybody.build_superradiance_mpo(n_sites, gamma, detunings=det, j_coll=0.01, adjoint=False)
    mpo_adj = manybody.build_superradiance_mpo(n_sites, gamma, detunings=det, j_coll=0.01, adjoint=True)

    # Random product state rho and collective observable O = L^dag L
    rng = np.random.default_rng(42)
    local_rhos = []
    for _ in range(n_sites):
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        r = a @ a.conj().T
        local_rhos.append(r / np.trace(r))
    rho = manybody.canonicalize(manybody.product_state_roots(local_rhos))
    obs = manybody.canonicalize(manybody.collective_intensity_roots(n_sites))

    dt = 2.0
    rho_t = manybody.apply_tdvp(rho, mpo_fwd, dt, 0, cap=64, n_substeps=2)
    obs_t = manybody.apply_tdvp(obs, mpo_adj, dt, 0, cap=64, n_substeps=2)

    lhs = float(manybody.inner_product_frames(manybody.vacuum_frame(obs), manybody.vacuum_frame(rho_t)))
    rhs = float(manybody.inner_product_frames(manybody.vacuum_frame(obs_t), manybody.vacuum_frame(rho)))
    assert abs(lhs - rhs) / max(abs(lhs), 1.0) < 1e-10


def test_dicke_exact_n12_with_backbone_bt():
    """Verify N=12 superradiant burst peak against exact Dicke master equation and BT > plain at B=8."""
    n_sites = 12
    gamma = 1.0 / 50000.0  # gamma^-1 = 50 ps = 50000 fs
    t_max = 18000.0        # 18 ps (covers full burst peak around ~4-5 ps)
    step = 1000.0          # 1 ps steps
    nex_ref, int_ref = _exact_dicke_superradiance(n_sites, gamma, np.arange(19) * step)
    errs = {}
    for metric, bbt in (('plain', False), ('full', True)):
        res = manybody.solve_superradiance(
            n_sites, gamma, t_max_fs=t_max, step_fs=step,
            back_rank=8, metric=metric, backbone_bt=bbt,
            dual_back_rank=16, backbone_bundle_rank=16, max_lags=20, n_substeps=2,
        )
        assert res['info']['max_tr_err'] < 1e-12
        rel_nex = float(np.max(np.abs(res['n_ex'] - nex_ref)) / n_sites)
        rel_int = float(np.max(np.abs(res['intensity_inv_fs'] - int_ref)) / np.max(int_ref))
        errs[metric] = (rel_nex, rel_int)
    assert errs['full'][0] < errs['plain'][0] and errs['full'][1] < errs['plain'][1], f'BT did not beat plain: {errs}'
    assert errs['full'][0] < 1.5e-2 and errs['full'][1] < 2.5e-2, f'BT accuracy too loose: {errs}'


def test_nonmarkovian_phonon_exact_fock_n2():
    """Verify N=2 collective superradiance + non-Markovian undamped thermal phonon mode vs exact Fock."""
    n_sites = 2
    gamma_coll = 0.01  # fs^-1 (tau = 100 fs)
    w_cm = 120.0
    hr = 0.08
    temp_k = 50.0
    bath = dict(freq=np.array([w_cm]), rate=np.array([0.0]), hr=np.array([hr]), temp=np.array([temp_k]))
    t_max = 80.0
    step = 4.0

    # Exact full-Fock reference using sparse expm_multiply (2 sites x 5 Fock levels = 100 Hilbert, 10^4 Liouville)
    import scipy.sparse as sp
    from scipy.sparse.linalg import expm_multiply
    n_f = 5
    a = sp.diags(np.sqrt(np.arange(1, n_f)), 1, format='csc', dtype=np.complex128)
    ad = a.T.tocsc()
    w_rad = w_cm * gaussian.CM_TO_RAD_FS
    g_rad = w_rad * math.sqrt(hr)
    eye2 = sp.eye(2, format='csc', dtype=np.complex128)
    eyef = sp.eye(n_f, format='csc', dtype=np.complex128)
    ne2 = sp.csc_matrix([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    sm2 = sp.csc_matrix([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    h1 = sp.kron(eye2, w_rad * (ad @ a), format='csc') + sp.kron(ne2, g_rad * (a + ad), format='csc')
    d1 = 2 * n_f
    id1 = sp.eye(d1, format='csc', dtype=np.complex128)
    H = sp.kron(h1, id1, format='csc') + sp.kron(id1, h1, format='csc')
    L_coll = sp.kron(sp.kron(sm2, eyef), id1, format='csc') + sp.kron(id1, sp.kron(sm2, eyef), format='csc')
    id_all = sp.eye(d1 * d1, format='csc', dtype=np.complex128)
    cd_c = L_coll.conj().T @ L_coll
    L_tot = (
        -1j * (sp.kron(H, id_all, format='csc') - sp.kron(id_all, H.T, format='csc'))
        + gamma_coll * (
            sp.kron(L_coll, L_coll.conj(), format='csc')
            - 0.5 * sp.kron(cd_c, id_all, format='csc')
            - 0.5 * sp.kron(id_all, cd_c.T, format='csc')
        )
    )
    beta_w = w_cm / (gaussian.KB_CM_PER_K * temp_k)
    p_f = np.exp(-beta_w * np.arange(n_f))
    p_f /= p_f.sum()
    rho1 = np.kron(ne2.toarray(), np.diag(p_f))
    vec0 = np.kron(rho1, rho1).reshape(-1)
    N_op = (sp.kron(sp.kron(ne2, eyef), id1) + sp.kron(id1, sp.kron(ne2, eyef))).toarray()
    cdc_dense = cd_c.toarray()

    res_plain = manybody.solve_superradiance(
        n_sites, gamma_coll, t_max_fs=t_max, step_fs=step, bath=bath,
        degree=6, arm_rank=12, back_rank=16, metric='plain', backbone_bt=False,
    )
    res_bt = manybody.solve_superradiance(
        n_sites, gamma_coll, t_max_fs=t_max, step_fs=step, bath=bath,
        degree=6, arm_rank=8, back_rank=12, metric='full', backbone_bt=True,
        dual_arm_rank=6, dual_back_rank=8, bundle_rank=8, backbone_bundle_rank=10, max_lags=20,
    )
    vecs = expm_multiply(L_tot, vec0, start=0.0, stop=t_max, num=len(res_plain['times_fs']), endpoint=True)
    nex_ref, int_ref = [], []
    for v in vecs:
        rho_t = v.reshape(d1 * d1, d1 * d1)
        nex_ref.append(np.trace(N_op @ rho_t).real)
        int_ref.append(gamma_coll * np.trace(cdc_dense @ rho_t).real)
    nex_ref, int_ref = np.asarray(nex_ref), np.asarray(int_ref)

    for tag, res in (('plain', res_plain), ('full_bt', res_bt)):
        assert res['info']['max_tr_err'] < 1e-12, f'{tag} tr_err={res["info"]["max_tr_err"]}'
        err_n = np.max(np.abs(res['n_ex'] - nex_ref))
        err_i = np.max(np.abs(res['intensity_inv_fs'] - int_ref)) / np.max(int_ref)
        assert err_n < 1e-3, f'{tag}: err_n={err_n}'
        assert err_i < 2e-3, f'{tag}: err_i={err_i}'

    # Orthonormal WH basis: full BT + unprotected plain SVD convergence + trace drift at small rank
    res_wh_bt = manybody.solve_superradiance(
        n_sites, gamma_coll, t_max_fs=t_max, step_fs=step, bath=bath,
        degree=6, arm_rank=8, back_rank=12, metric='full', backbone_bt=True,
        dual_arm_rank=6, dual_back_rank=8, bundle_rank=8, backbone_bundle_rank=10,
        max_lags=20, basis='wh',
    )
    res_wh_plain_big = manybody.solve_superradiance(
        n_sites, gamma_coll, t_max_fs=t_max, step_fs=step, bath=bath,
        degree=6, arm_rank=20, back_rank=16, metric='plain', backbone_bt=False,
        basis='wh', protect_trace=False,
    )
    assert res_wh_bt['info']['basis'] == 'wh'
    assert res_wh_bt['info']['max_tr_err'] < 1e-12
    assert np.max(np.abs(res_wh_bt['n_ex'] - nex_ref)) < 1e-3
    assert np.max(np.abs(res_wh_bt['intensity_inv_fs'] - int_ref)) / np.max(int_ref) < 2e-3
    assert not res_wh_plain_big['info']['protect_trace']
    assert np.max(np.abs(res_wh_plain_big['n_ex'] - nex_ref)) < 1e-3
    assert np.max(np.abs(res_wh_plain_big['intensity_inv_fs'] - int_ref)) / np.max(int_ref) < 2e-3

    res_wh_plain_small = manybody.solve_superradiance(
        n_sites, gamma_coll, t_max_fs=t_max, step_fs=step, bath=bath,
        degree=6, arm_rank=2, back_rank=2, metric='plain', backbone_bt=False,
        basis='wh', protect_trace=False,
    )
    assert res_wh_plain_small['info']['max_tr_err'] > 1e-4

    with pytest.raises(ValueError, match='protect_trace'):
        manybody.solve_superradiance(
            n_sites, gamma_coll, t_max_fs=t_max, step_fs=step, bath=bath,
            degree=6, arm_rank=6, back_rank=8, metric='full', basis='wh', protect_trace=False,
        )


def test_ising_closed_exact_n4():
    """Verify N=4 closed transverse-field Ising MPO against exact Schrodinger expm(-i H t)."""
    n_sites = 4
    j_zz, delta_x, h_z = 0.8, 1.0, 0.2
    dt, t_max = 0.1, 2.0
    res = manybody.solve_dissipative_ising(
        n_sites, j_zz, delta_x, t_max=t_max, dt=dt, h_z=h_z,
        back_rank=64, metric='plain', backbone_bt=False, n_substeps=4, k_exp=8,
    )
    eye2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def sop(op, s):
        return _kron_list([op if i == s else eye2 for i in range(n_sites)])

    szs = [sop(sz, s) for s in range(n_sites)]
    sxs = [sop(sx, s) for s in range(n_sites)]
    H = np.zeros((2 ** n_sites, 2 ** n_sites), dtype=np.complex128)
    for s in range(n_sites - 1):
        H -= j_zz * (szs[s] @ szs[s + 1])
    for s in range(n_sites):
        H -= delta_x * sxs[s] + h_z * szs[s]
    psi0 = np.zeros(2 ** n_sites, dtype=np.complex128)
    psi0[0] = 1.0  # |up...up>
    mz_ref, czz_ref, sx_ref = [], [], []
    for t in res['times']:
        psi = expm(-1j * H * t) @ psi0
        mz_ref.append(np.mean([np.vdot(psi, op @ psi).real for op in szs]))
        czz_ref.append(np.mean([np.vdot(psi, (szs[s] @ szs[s + 1]) @ psi).real for s in range(n_sites - 1)]))
        sx_ref.append([np.vdot(psi, op @ psi).real for op in sxs])
    assert res['info']['max_tr_err'] < 1e-13
    assert np.max(np.abs(res['mz'] - np.asarray(mz_ref))) < 1e-9
    assert np.max(np.abs(res['czz_nn'] - np.asarray(czz_ref))) < 1e-9
    assert np.max(np.abs(res['sx_sites'] - np.asarray(sx_ref))) < 1e-9


def test_dissipative_ising_coupled_bath_exact_n2():
    """Verify N=2 dissipative Ising chain + 2-mode coupled CPTP bath vs exact sparse Fock Liouvillian."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import expm_multiply

    n_sites = 2
    j_zz, delta_x, h_z = 0.7, 0.5, 0.15
    omega = np.array([[0.6, 0.18], [0.18, 1.1]], dtype=np.complex128)
    ell = np.array([[0.2, 0.35 - 0.1j]], dtype=np.complex128)
    gamma = ell.conj().T @ ell
    c_vec = np.array([0.22, -0.09 + 0.05j], dtype=np.complex128)
    nfs = (3, 2)
    dt, t_max = 0.1, 1.5

    # Exact sparse Fock Liouvillian: per site dim = 2 * 3 * 2 = 12; 2 sites -> 144 Hilbert, 20736 Liouville
    sx2 = sp.csc_matrix([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sz2 = sp.csc_matrix([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    id2 = sp.eye(2, format='csc', dtype=np.complex128)
    b0 = sp.diags(np.sqrt(np.arange(1, nfs[0])), 1, format='csc', dtype=np.complex128)
    b1 = sp.diags(np.sqrt(np.arange(1, nfs[1])), 1, format='csc', dtype=np.complex128)
    id_b0 = sp.eye(nfs[0], format='csc', dtype=np.complex128)
    id_b1 = sp.eye(nfs[1], format='csc', dtype=np.complex128)
    id_b = sp.kron(id_b0, id_b1, format='csc')
    b_ops = [sp.kron(b0, id_b1, format='csc'), sp.kron(id_b0, b1, format='csc')]
    bd_ops = [op.conj().T.tocsc() for op in b_ops]

    h_b = sum(omega[j, k] * (bd_ops[j] @ b_ops[k]) for j in range(2) for k in range(2))
    x_b = sum(c_vec[j] * bd_ops[j] + np.conj(c_vec[j]) * b_ops[j] for j in range(2))
    h1 = (
        sp.kron(-delta_x * sx2 - h_z * sz2, id_b, format='csc')
        + sp.kron(id2, h_b, format='csc')
        + sp.kron(sz2, x_b, format='csc')
    )
    sz1 = sp.kron(sz2, id_b, format='csc')
    sx1 = sp.kron(sx2, id_b, format='csc')
    l_jump1 = sp.kron(id2, ell[0, 0] * b_ops[0] + ell[0, 1] * b_ops[1], format='csc')
    d1 = 2 * nfs[0] * nfs[1]
    id1 = sp.eye(d1, format='csc', dtype=np.complex128)
    H = sp.kron(h1, id1, format='csc') + sp.kron(id1, h1, format='csc') - j_zz * sp.kron(sz1, sz1, format='csc')
    id_all = sp.eye(d1 * d1, format='csc', dtype=np.complex128)
    L_tot = -1j * (sp.kron(H, id_all, format='csc') - sp.kron(id_all, H.T, format='csc'))
    for j_op in (sp.kron(l_jump1, id1, format='csc'), sp.kron(id1, l_jump1, format='csc')):
        cdc = j_op.conj().T @ j_op
        L_tot = L_tot + (
            sp.kron(j_op, j_op.conj(), format='csc')
            - 0.5 * sp.kron(cdc, id_all, format='csc')
            - 0.5 * sp.kron(id_all, cdc.T, format='csc')
        )

    rho_s0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    rho_b0 = np.zeros((nfs[0] * nfs[1], nfs[0] * nfs[1]), dtype=np.complex128)
    rho_b0[0, 0] = 1.0
    rho1 = np.kron(rho_s0, rho_b0)
    vec0 = np.kron(rho1, rho1).reshape(-1)
    mz_op = 0.5 * (sp.kron(sz1, id1) + sp.kron(id1, sz1)).toarray()
    czz_op = sp.kron(sz1, sz1).toarray()
    n_steps = int(round(t_max / dt))
    vecs = expm_multiply(L_tot, vec0, start=0.0, stop=t_max, num=n_steps + 1, endpoint=True)
    mz_ref = np.array([np.trace(mz_op @ v.reshape(d1 * d1, d1 * d1)).real for v in vecs])
    czz_ref = np.array([np.trace(czz_op @ v.reshape(d1 * d1, d1 * d1)).real for v in vecs])

    bath = dict(omega=omega, gamma=gamma, c=c_vec, nfs=nfs)
    for tag, metric in (('plain', 'plain'), ('full', 'full')):
        res = manybody.solve_dissipative_ising(
            n_sites, j_zz, delta_x, t_max=t_max, dt=dt, h_z=h_z, coupled_bath=bath,
            arm_rank=16, back_rank=16, metric=metric, max_lags=10,
            dual_arm_rank=8, dual_back_rank=8, bundle_rank=8, backbone_bundle_rank=8,
        )
        assert res['info']['max_tr_err'] < 1e-12, f'{tag}: tr_err={res["info"]["max_tr_err"]}'
        err_mz = float(np.max(np.abs(res['mz'] - mz_ref)))
        err_czz = float(np.max(np.abs(res['czz_nn'] - czz_ref)))
        assert err_mz < 1e-3, f'{tag}: err_mz={err_mz}'
        assert err_czz < 1e-3, f'{tag}: err_czz={err_czz}'


def test_manybody_exciton_mpo_and_dual_guide():
    """Verify 2^N single-exciton MPO encoding, readout, closed/open evolution, and dual_guide."""
    from scipy.linalg import expm
    from tnbt import solver

    h = np.array([
        [0.0, -80.0, 12.0, -5.0],
        [-80.0, 120.0, 35.0, 8.0],
        [12.0, 35.0, -40.0, -55.0],
        [-5.0, 8.0, -55.0, 70.0],
    ], dtype=np.float64)
    psi = np.array([0.6, 0.3 + 0.4j, -0.5, 0.2 - 0.3j], dtype=np.complex128)
    psi /= np.linalg.norm(psi)
    rho0 = np.outer(psi, psi.conj())

    roots = manybody.single_exciton_roots(rho0)
    tr, rho_rt = manybody.observe_single_exciton(manybody.vacuum_frame(roots))
    assert abs(float(tr) - 1.0) < 1e-14
    assert float(np.max(np.abs(np.asarray(rho_rt) - rho0))) < 1e-14

    _, rhos_closed, info_c = manybody.solve_exciton_mb(
        h, rho0, None, t_max_fs=16.0, step_fs=8.0, back_rank=16, metric='plain', n_substeps=2,
    )
    u = expm(-1j * h * gaussian.CM_TO_RAD_FS * 16.0)
    assert float(np.max(np.abs(rhos_closed[-1] - u @ rho0 @ u.conj().T))) < 1e-5
    assert info_c['max_tr_err'] < 1e-13

    bath = dict(freq=np.array([150.0, 240.0]), rate=np.array([30.0, 20.0]),
                hr=np.array([0.05, 0.03]), temp=np.array([77.0, 0.0]))
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=8.0, t_max=32.0)
    _, r_se, _ = solver.solve(
        case, step_fs=8.0, degree=6, arm_rank=10, back_rank=12, metric='full', skip_whitening=True,
    )
    _, r_mb, info_mb = manybody.solve_exciton_mb(
        h, rho0, bath, t_max_fs=32.0, step_fs=8.0, degree=6, arm_rank=10, back_rank=16,
        metric='full', skip_whitening=True, dual_guide=True, max_lags=10,
    )
    assert float(np.max(np.abs(r_mb - r_se))) < 2e-3
    assert info_mb['max_tr_err'] < 1e-12


def test_superradiance_noph_large_back_rank_shl_scan():
    """Regression test: phonons=False with back_rank > 4*b_r must peel right boundary cleanly."""
    res = manybody.solve_superradiance(
        10, 1.0 / 50_000.0, t_max_fs=1000.0, step_fs=500.0, bath=None,
        back_rank=24, metric='plain', backbone_bt=False, protect_trace=True,
        skip_whitening=True, k_exp=2,
    )
    assert res['info']['max_tr_err'] < 1e-12
    assert res['n_ex'][-1] < res['n_ex'][0]
