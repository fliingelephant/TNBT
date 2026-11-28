"""First-principles tests for unified `solve_manybody` on `comb_pauli` vs exact 4^N, Dicke, and Fock oracles."""
import math

import jax
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply

from tnbt import bath, solve, solve_manybody
from tnbt.tn import comb_1ex, comb_pauli


def test_repeated_full_pauli_solve_reuses_pilot_executables():
    n = 2
    generator = comb_pauli.build_ising_mpo(n, .02, .01)
    adjoint = comb_pauli.build_ising_mpo(n, .02, .01, adjoint=True)
    state = comb_pauli.all_polarized_roots(n)
    settings = dict(bath=dict(freq=[180.], rate=[12.], hr=[.08], temp=[77.]),
                    observables=[comb_pauli.sum_sz_roots(n)], degree=2,
                    arm_rank=2, back_rank=2, dual_arm_rank=2, dual_back_rank=2,
                    bundle_rank=2, backbone_bundle_rank=2, max_lags=1, stop_tol=0.)
    solve_manybody(generator, adjoint, state, 2., 2., **settings)
    compiled = []

    def record(event, seconds, **details):
        if event.endswith('backend_compile_duration'):
            compiled.append(details['fun_name'])

    jax.monitoring.register_event_duration_secs_listener(record)
    try:
        solve_manybody(generator, adjoint, state, 2., 2., **settings)
    finally:
        jax.monitoring.unregister_event_duration_listener(record)
    assert not compiled


def test_pauli_tdvp_promotes_the_state_and_preserves_readout_precision():
    h = np.array([[40., 60.j], [-60.j, -25.]], dtype=np.complex64)
    rho = np.diag(np.array([1., 0.], dtype=np.float32))
    roots = comb_pauli.single_exciton_roots(rho)
    assert all(r.dtype == np.float32 for r in roots)
    dt = 3.
    u = expm(-1j * h.astype(np.complex128) * bath.CM_TO_RAD_FS * dt)
    for real, complex_ in ((np.float32, np.complex64), (np.float64, np.complex128)):
        mpo = comb_pauli.build_exciton_mpo(h.astype(complex_))
        assert all(w.dtype == real for w in mpo)
        evolved = comb_pauli.apply_tdvp(roots, mpo, dt, 0, cap=16)
        assert all(r.dtype == real for r in evolved)
        trace, density = comb_pauli.observe_single_exciton(comb_pauli.vacuum_frame(evolved))
        assert trace.dtype == real and density.dtype == complex_
        # Both runs start from Pauli coefficients stored in single precision.
        np.testing.assert_allclose(density, u @ rho @ u.conj().T, atol=10 * np.finfo(rho.dtype).eps)


def test_hopping_channel_rank_is_independent_of_diagonal_site_energies():
    from tnbt.tn import comb

    h = np.array([[0., 1., .5], [1., 0., .25], [.5, .25, 0.]])
    reference = comb.hopping_mpo_factors(h, tol=.02)
    shifted = comb.hopping_mpo_factors(h + np.diag([400., -150., 230.]), tol=.02)
    assert reference[0][1] == 1
    for site, changed in zip(reference, shifted):
        for a, b in zip(site, changed):
            np.testing.assert_array_equal(a, b)


def _kron_list(mats):
    out = np.array([[1.0 + 0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _exact_dense_lindblad(n_sites, gamma_coll, times, detunings=None, gamma_loc=0.0, gamma_deph=0.0, j_coll=0.0):
    dim = 2 ** n_sites
    eye2 = np.eye(2, dtype=np.complex128)
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    sp_m, sz = sm.T, np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    def site_op(op, s):
        return _kron_list([op if i == s else eye2 for i in range(n_sites)])

    sm_list = [site_op(sm, s) for s in range(n_sites)]
    sp_list = [site_op(sp_m, s) for s in range(n_sites)]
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

    rho0 = np.zeros((dim, dim), dtype=np.complex128); rho0[0, 0] = 1.0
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
    rates = np.array([gamma_coll * k * (n_sites - k + 1) for k in range(n_sites + 1)], dtype=np.float64)
    G = np.zeros((n_sites + 1, n_sites + 1), dtype=np.float64)
    for k in range(n_sites + 1):
        G[k, k] = -rates[k]
        if k > 0:
            G[k - 1, k] = rates[k]
    p0 = np.zeros(n_sites + 1, dtype=np.float64); p0[n_sites] = 1.0
    ks = np.arange(n_sites + 1, dtype=np.float64)
    nex, inten = [], []
    for t in times:
        pt = expm(G * t) @ p0
        nex.append(float(np.dot(ks, pt)))
        inten.append(float(np.dot(rates, pt)))
    return np.asarray(nex), np.asarray(inten)


def test_mpo_exact_against_dense_n3():
    n_sites, gamma, det, j_coll, g_loc, g_deph = 3, 0.02, np.array([-0.03, 0.015, 0.04]), 0.012, 0.005, 0.008
    mpo_fwd = comb_pauli.build_superradiance_mpo(
        n_sites, gamma, detunings=det, gamma_loc=g_loc, gamma_deph=g_deph, j_coll=j_coll, adjoint=False,
    )
    mpo_adj = comb_pauli.build_superradiance_mpo(
        n_sites, gamma, detunings=det, gamma_loc=g_loc, gamma_deph=g_deph, j_coll=j_coll, adjoint=True,
    )
    times, (_, pops, n_ex, ldl), info = solve_manybody(
        mpo_fwd, mpo_adj, comb_pauli.all_excited_roots(n_sites),
        t_max=40.0, step=4.0, observe=comb_pauli.observe_superradiance,
        back_rank=64, observability='trace_only', backbone_bt=False, n_substeps=2,
    )
    pops_ref, nex_ref, int_ref = _exact_dense_lindblad(
        n_sites, gamma, times, detunings=det, gamma_loc=g_loc, gamma_deph=g_deph, j_coll=j_coll,
    )
    assert info['max_tr_err'] < 1e-13
    assert np.max(np.abs(pops - pops_ref)) < 1e-9
    assert np.max(np.abs(n_ex - nex_ref)) < 1e-9
    assert np.max(np.abs(gamma * ldl - int_ref)) < 1e-9


def test_adjoint_exact_inner_product():
    n_sites, gamma, det = 3, 0.025, np.array([-0.02, 0.0, 0.03])
    mpo_fwd = comb_pauli.build_superradiance_mpo(n_sites, gamma, detunings=det, j_coll=0.01, adjoint=False)
    mpo_adj = comb_pauli.build_superradiance_mpo(n_sites, gamma, detunings=det, j_coll=0.01, adjoint=True)
    rng = np.random.default_rng(42)
    local_rhos = []
    for _ in range(n_sites):
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        r = a @ a.conj().T
        local_rhos.append(r / np.trace(r))
    rho = comb_pauli.canonicalize(comb_pauli.product_state_roots(local_rhos))
    obs = comb_pauli.canonicalize(comb_pauli.collective_intensity_roots(n_sites))
    rho_t = comb_pauli.apply_tdvp(rho, mpo_fwd, 2.0, 0, cap=64, n_substeps=2)
    obs_t = comb_pauli.apply_tdvp(obs, mpo_adj, 2.0, 0, cap=64, n_substeps=2)
    lhs = float(comb_pauli.inner_product_frames(comb_pauli.vacuum_frame(obs), comb_pauli.vacuum_frame(rho_t)))
    rhs = float(comb_pauli.inner_product_frames(comb_pauli.vacuum_frame(obs_t), comb_pauli.vacuum_frame(rho)))
    assert abs(lhs - rhs) / max(abs(lhs), 1.0) < 1e-10


def test_dicke_exact_n12_with_backbone_bt():
    n_sites, gamma, t_max, step = 12, 1.0 / 50000.0, 18000.0, 1000.0
    mpo_fwd = comb_pauli.build_superradiance_mpo(n_sites, gamma, adjoint=False)
    mpo_adj = comb_pauli.build_superradiance_mpo(n_sites, gamma, adjoint=True)
    init = comb_pauli.all_excited_roots(n_sites)
    obs_list = [comb_pauli.excitation_number_roots(n_sites), comb_pauli.collective_intensity_roots(n_sites)]
    nex_ref, int_ref = _exact_dicke_superradiance(n_sites, gamma, np.arange(19) * step)
    errs = {}
    for obs, bbt in (('trace_only', False), ('full', True)):
        _, (_, _, n_ex, ldl), info = solve_manybody(
            mpo_fwd, mpo_adj, init, t_max, step,
            observables=obs_list, observe=comb_pauli.observe_superradiance,
            back_rank=8, observability=obs, backbone_bt=bbt, dual_back_rank=16,
            backbone_bundle_rank=16, max_lags=20, n_substeps=2,
        )
        assert info['max_tr_err'] < 1e-12
        errs[obs] = (
            float(np.max(np.abs(n_ex - nex_ref)) / n_sites),
            float(np.max(np.abs(gamma * ldl - int_ref)) / np.max(int_ref)),
        )
    assert errs['full'][0] < errs['trace_only'][0] and errs['full'][1] < errs['trace_only'][1], f'BT did not beat trace-only: {errs}'
    assert errs['full'][0] < 1.5e-2 and errs['full'][1] < 2.5e-2


def test_nonmarkovian_phonon_exact_fock_n2():
    n_sites, gamma_coll, w_cm, hr, temp_k, t_max, step = 2, 0.01, 120.0, 0.08, 50.0, 80.0, 4.0
    b = dict(freq=np.array([w_cm]), rate=np.array([0.0]), hr=np.array([hr]), temp=np.array([temp_k]))

    n_f = 5
    a = sp.diags(np.sqrt(np.arange(1, n_f)), 1, format='csc', dtype=np.complex128)
    ad = a.T.tocsc()
    w_rad, g_rad = w_cm * bath.CM_TO_RAD_FS, w_cm * bath.CM_TO_RAD_FS * math.sqrt(hr)
    eye2, eyef = sp.eye(2, format='csc', dtype=np.complex128), sp.eye(n_f, format='csc', dtype=np.complex128)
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
        + gamma_coll * (sp.kron(L_coll, L_coll.conj(), format='csc') - 0.5 * sp.kron(cd_c, id_all, format='csc') - 0.5 * sp.kron(id_all, cd_c.T, format='csc'))
    )
    p_f = np.exp(-w_cm / (bath.KB_CM_PER_K * temp_k) * np.arange(n_f)); p_f /= p_f.sum()
    rho1 = np.kron(ne2.toarray(), np.diag(p_f))
    vec0 = np.kron(rho1, rho1).reshape(-1)
    N_op = (sp.kron(sp.kron(ne2, eyef), id1) + sp.kron(id1, sp.kron(ne2, eyef))).toarray()
    cdc_dense = cd_c.toarray()
    vecs = expm_multiply(L_tot, vec0, start=0.0, stop=t_max, num=int(round(t_max / step)) + 1, endpoint=True)
    nex_ref = np.array([np.trace(N_op @ v.reshape(d1 * d1, d1 * d1)).real for v in vecs])
    int_ref = np.array([gamma_coll * np.trace(cdc_dense @ v.reshape(d1 * d1, d1 * d1)).real for v in vecs])

    mpo_fwd = comb_pauli.build_superradiance_mpo(n_sites, gamma_coll, adjoint=False)
    mpo_adj = comb_pauli.build_superradiance_mpo(n_sites, gamma_coll, adjoint=True)
    init = comb_pauli.all_excited_roots(n_sites)
    obs_list = [comb_pauli.excitation_number_roots(n_sites), comb_pauli.collective_intensity_roots(n_sites)]

    for basis, deg, obs, ar, br in (
        ('bargmann', 6, 'trace_only', 12, 16),
        ('bargmann', 6, 'full', 8, 12),
        ('fock', 5, 'trace_only', 12, 16),
        ('fock', 5, 'full', 10, 12),
        ('wh', 6, 'trace_only', 12, 16),
        ('wh', 6, 'full', 8, 12),
        ('wh', 6, 'none', 20, 16),
    ):
        _, (_, _, n_ex, ldl), info = solve_manybody(
            mpo_fwd, mpo_adj, init, t_max, step, bath=b,
            observables=obs_list, observe=comb_pauli.observe_superradiance,
            degree=deg, arm_rank=ar, back_rank=br, observability=obs,
            dual_arm_rank=6, dual_back_rank=8, bundle_rank=8, backbone_bundle_rank=10,
            max_lags=20, basis=basis,
        )
        assert info['basis'] == basis and info['observability'] == obs
        if obs != 'none':
            assert info['max_tr_err'] < 1e-12
        assert np.max(np.abs(n_ex - nex_ref)) < 1e-3
        assert np.max(np.abs(gamma_coll * ldl - int_ref)) / np.max(int_ref) < 2e-3

    # Plain SVD (`observability='none'`) drifts in trace at small rank
    _, _, info_drift = solve_manybody(
        mpo_fwd, mpo_adj, init, t_max, step, bath=b,
        observe=comb_pauli.observe_superradiance,
        degree=6, arm_rank=2, back_rank=2, observability='none', basis='wh',
    )
    assert info_drift['max_tr_err'] > 1e-4


def test_ising_closed_and_coupled_bath_exact():
    # Closed N=4 Ising vs exact Schrodinger expm
    n_sites, j_zz, delta_x, h_z, dt, t_max = 4, 0.8, 1.0, 0.2, 0.1, 2.0
    mpo_fwd = comb_pauli.build_ising_mpo(n_sites, j_zz, delta_x, h_z=h_z, adjoint=False)
    mpo_adj = comb_pauli.build_ising_mpo(n_sites, j_zz, delta_x, h_z=h_z, adjoint=True)
    times, (_, _, sx_sites, mz, czz_nn, _), info = solve_manybody(
        mpo_fwd, mpo_adj, comb_pauli.all_polarized_roots(n_sites),
        t_max=t_max, step=dt, observe=comb_pauli.observe_ising,
        back_rank=64, observability='trace_only', backbone_bt=False, n_substeps=4, k_exp=8,
    )
    eye2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    szs = [_kron_list([sz if i == s else eye2 for i in range(n_sites)]) for s in range(n_sites)]
    sxs = [_kron_list([sx if i == s else eye2 for i in range(n_sites)]) for s in range(n_sites)]
    H = -j_zz * sum(szs[s] @ szs[s + 1] for s in range(n_sites - 1)) - sum(delta_x * sxs[s] + h_z * szs[s] for s in range(n_sites))
    psi0 = np.zeros(2 ** n_sites, dtype=np.complex128); psi0[0] = 1.0
    mz_ref, czz_ref, sx_ref = [], [], []
    for t in times:
        psi = expm(-1j * H * t) @ psi0
        mz_ref.append(np.mean([np.vdot(psi, op @ psi).real for op in szs]))
        czz_ref.append(np.mean([np.vdot(psi, (szs[s] @ szs[s + 1]) @ psi).real for s in range(n_sites - 1)]))
        sx_ref.append([np.vdot(psi, op @ psi).real for op in sxs])
    assert info['max_tr_err'] < 1e-13
    assert np.max(np.abs(mz - np.asarray(mz_ref))) < 1e-9
    assert np.max(np.abs(czz_nn - np.asarray(czz_ref))) < 1e-9
    assert np.max(np.abs(sx_sites - np.asarray(sx_ref))) < 1e-9

    # Open N=2 Ising + 2-mode coupled CPTP bath vs exact sparse Fock Liouvillian
    j_zz, delta_x, h_z = 0.7, 0.5, 0.15
    omega = np.array([[0.6, 0.18], [0.18, 1.1]], dtype=np.complex128)
    ell = np.array([[0.2, 0.35 - 0.1j]], dtype=np.complex128)
    gamma = ell.conj().T @ ell
    c_vec = np.array([0.22, -0.09 + 0.05j], dtype=np.complex128)
    nfs, dt, t_max = (3, 2), 0.1, 1.5
    sx2, sz2, id2 = sp.csc_matrix(sx), sp.csc_matrix(sz), sp.eye(2, format='csc', dtype=np.complex128)
    b0 = sp.diags(np.sqrt(np.arange(1, nfs[0])), 1, format='csc', dtype=np.complex128)
    b1 = sp.diags(np.sqrt(np.arange(1, nfs[1])), 1, format='csc', dtype=np.complex128)
    id_b0, id_b1 = sp.eye(nfs[0], format='csc', dtype=np.complex128), sp.eye(nfs[1], format='csc', dtype=np.complex128)
    id_b = sp.kron(id_b0, id_b1, format='csc')
    b_ops = [sp.kron(b0, id_b1, format='csc'), sp.kron(id_b0, b1, format='csc')]
    bd_ops = [op.conj().T.tocsc() for op in b_ops]
    h_b = sum(omega[j, k] * (bd_ops[j] @ b_ops[k]) for j in range(2) for k in range(2))
    x_b = sum(c_vec[j] * bd_ops[j] + np.conj(c_vec[j]) * b_ops[j] for j in range(2))
    h1 = sp.kron(-delta_x * sx2 - h_z * sz2, id_b, format='csc') + sp.kron(id2, h_b, format='csc') + sp.kron(sz2, x_b, format='csc')
    sz1 = sp.kron(sz2, id_b, format='csc')
    l_jump1 = sp.kron(id2, ell[0, 0] * b_ops[0] + ell[0, 1] * b_ops[1], format='csc')
    d1 = 2 * nfs[0] * nfs[1]
    id1 = sp.eye(d1, format='csc', dtype=np.complex128)
    H2 = sp.kron(h1, id1, format='csc') + sp.kron(id1, h1, format='csc') - j_zz * sp.kron(sz1, sz1, format='csc')
    id_all = sp.eye(d1 * d1, format='csc', dtype=np.complex128)
    L_tot = -1j * (sp.kron(H2, id_all, format='csc') - sp.kron(id_all, H2.T, format='csc'))
    for j_op in (sp.kron(l_jump1, id1, format='csc'), sp.kron(id1, l_jump1, format='csc')):
        cdc = j_op.conj().T @ j_op
        L_tot = L_tot + (sp.kron(j_op, j_op.conj(), format='csc') - 0.5 * sp.kron(cdc, id_all, format='csc') - 0.5 * sp.kron(id_all, cdc.T, format='csc'))
    rho_b0 = np.zeros((nfs[0] * nfs[1], nfs[0] * nfs[1]), dtype=np.complex128); rho_b0[0, 0] = 1.0
    rho1 = np.kron(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128), rho_b0)
    vec0 = np.kron(rho1, rho1).reshape(-1)
    mz_op, czz_op = 0.5 * (sp.kron(sz1, id1) + sp.kron(id1, sz1)).toarray(), sp.kron(sz1, sz1).toarray()
    vecs = expm_multiply(L_tot, vec0, start=0.0, stop=t_max, num=int(round(t_max / dt)) + 1, endpoint=True)
    mz_ref = np.array([np.trace(mz_op @ v.reshape(d1 * d1, d1 * d1)).real for v in vecs])
    czz_ref = np.array([np.trace(czz_op @ v.reshape(d1 * d1, d1 * d1)).real for v in vecs])

    mpo2_fwd = comb_pauli.build_ising_mpo(2, j_zz, delta_x, h_z=h_z, adjoint=False)
    mpo2_adj = comb_pauli.build_ising_mpo(2, j_zz, delta_x, h_z=h_z, adjoint=True)
    init2 = comb_pauli.all_polarized_roots(2)
    obs2 = [comb_pauli.sum_sz_roots(2), comb_pauli.nn_sz_sz_roots(2)]
    cbath = dict(omega=omega, gamma=gamma, c=c_vec, nfs=nfs, eig_vals=(-1.0, +1.0))
    for obs, d_iters in (('none', 0), ('trace_only', 0), ('full', 0), ('full', 1)):
        _, (_, _, _, mz2, czz2, _), info2 = solve_manybody(
            mpo2_fwd, mpo2_adj, init2, t_max=t_max, step=dt, bath=cbath,
            observables=(obs2 if obs == 'full' else None),
            observe=comb_pauli.observe_ising, arm_rank=16, back_rank=16,
            observability=obs, dual_iters=d_iters, max_lags=10, n_substeps=2,
            dual_arm_rank=8, dual_back_rank=8, bundle_rank=8, backbone_bundle_rank=8,
        )
        if obs != 'none':
            assert info2['max_tr_err'] < 1e-12
        assert info2['dual_iters'] == d_iters
        assert float(np.max(np.abs(mz2 - mz_ref))) < 1e-3
        assert float(np.max(np.abs(czz2 - czz_ref))) < 1e-3


def test_manybody_exciton_and_n64_stability():
    h = np.array([[0.0, -80.0, 12.0, -5.0], [-80.0, 120.0, 35.0, 8.0],
                  [12.0, 35.0, -40.0, -55.0], [-5.0, 8.0, -55.0, 70.0]], dtype=np.float64)
    psi = np.array([0.6, 0.3 + 0.4j, -0.5, 0.2 - 0.3j], dtype=np.complex128)
    psi /= np.linalg.norm(psi)
    rho0 = np.outer(psi, psi.conj())
    init_ex = comb_pauli.single_exciton_roots(rho0)
    tr, rho_rt = comb_pauli.observe_single_exciton(comb_pauli.vacuum_frame(init_ex))
    assert abs(float(tr) - 1.0) < 1e-14 and float(np.max(np.abs(np.asarray(rho_rt) - rho0))) < 1e-14

    mpo_ex_fwd = comb_pauli.build_exciton_mpo(h, adjoint=False)
    mpo_ex_adj = comb_pauli.build_exciton_mpo(h, adjoint=True)
    obs_ex = [comb_pauli.single_exciton_observable_roots(4, seed=i) for i in range(2)]

    _, (_, rhos_c), info_c = solve_manybody(
        mpo_ex_fwd, mpo_ex_adj, init_ex, t_max=16.0, step=8.0,
        observe=comb_pauli.observe_single_exciton, back_rank=16, observability='trace_only',
        k_exp=2, krylov_dim=8, n_substeps=4,
    )
    u = expm(-1j * h * bath.CM_TO_RAD_FS * 16.0)
    assert float(np.max(np.abs(rhos_c[-1] - u @ rho0 @ u.conj().T))) < 1e-5 and info_c['max_tr_err'] < 1e-13

    b = dict(freq=np.array([150.0, 240.0]), rate=np.array([30.0, 20.0]), hr=np.array([0.05, 0.03]), temp=np.array([77.0, 0.0]))
    _, r_se, _ = solve(
        dict(hamiltonian=h, rho0=rho0, bath=b, dt_out=8.0, t_max=32.0),
        step_fs=8.0, degree=6, arm_rank=10, back_rank=12, observability='full',
        observables=comb_1ex.shadow_observables(4, 2, seed=0),
    )
    _, (_, r_mb), info_mb = solve_manybody(
        mpo_ex_fwd, mpo_ex_adj, init_ex, t_max=32.0, step=8.0, bath=b,
        observables=obs_ex, observe=comb_pauli.observe_single_exciton,
        degree=6, arm_rank=10, back_rank=16, observability='full', dual_iters=1,
        max_lags=10, k_exp=2, krylov_dim=8, bundle_rank=16,
    )
    assert float(np.max(np.abs(r_mb - r_se))) < 2e-3 and info_mb['max_tr_err'] < 1e-12 and info_mb['dual_iters'] == 1

    # No-phonon large back_rank right-boundary peeling
    mpo10_f = comb_pauli.build_superradiance_mpo(10, 1.0 / 50_000.0, adjoint=False)
    mpo10_a = comb_pauli.build_superradiance_mpo(10, 1.0 / 50_000.0, adjoint=True)
    _, (_, _, nex10, _), info10 = solve_manybody(
        mpo10_f, mpo10_a, comb_pauli.all_excited_roots(10), t_max=1000.0, step=500.0,
        observe=comb_pauli.observe_superradiance, back_rank=24, observability='trace_only', backbone_bt=False, k_exp=2,
    )
    assert info10['max_tr_err'] < 1e-12 and nex10[-1] < nex10[0]

    # N=64 superradiance with phonons + full BT: zero 2^{N/2} blowup
    b64 = dict(freq=np.array([25.0, 55.0]), rate=np.array([20.0, 30.0]), hr=np.array([0.02, 0.015]), temp=np.array([4.0, 4.0]))
    mpo64_f = comb_pauli.build_superradiance_mpo(64, 1.0 / 50_000.0, adjoint=False)
    mpo64_a = comb_pauli.build_superradiance_mpo(64, 1.0 / 50_000.0, adjoint=True)
    obs64 = [comb_pauli.excitation_number_roots(64), comb_pauli.collective_intensity_roots(64)]
    _, (_, pops64, nex64, ldl64), info64 = solve_manybody(
        mpo64_f, mpo64_a, comb_pauli.all_excited_roots(64), t_max=4000.0, step=1000.0, bath=b64,
        observables=obs64, observe=comb_pauli.observe_superradiance,
        degree=4, arm_rank=4, back_rank=6, observability='full', backbone_bt=True,
        dual_arm_rank=4, dual_back_rank=6, bundle_rank=6, backbone_bundle_rank=8,
        max_lags=6, k_exp=2, krylov_dim=10, n_substeps=3,
    )
    assert np.all(np.isfinite(pops64)) and np.all(np.isfinite(ldl64))
    assert info64['max_tr_err'] < 1e-12
    assert float(np.min(pops64)) > -1e-2 and float(np.max(pops64)) < 1.0 + 1e-2
    assert nex64[-1] < nex64[0]


def test_heterogeneous_empty_site0_arm_bt_false_and_small_coupled_rank():
    # 1. Heterogeneous Gaussian bath with empty site 0 mirrors (bath_on_0, empty_1)
    mpo_z = comb_pauli.build_ising_mpo(2, 0.0, 0.0, adjoint=False)
    init_x = comb_pauli.all_polarized_roots(2, axis='x')
    obs_i = [comb_pauli.sum_sz_roots(2), comb_pauli.nn_sz_sz_roots(2)]
    b_empty = dict(freq=[], rate=[], hr=[], temp=[])
    b_one = dict(freq=[150.0], rate=[30.0], hr=[0.12], temp=[300.0])
    _, (_, _, sx_01, _, _, _), info_01 = solve_manybody(
        mpo_z, mpo_z, init_x, t_max=10.0, step=5.0, bath=[b_empty, b_one],
        observables=obs_i, observe=comb_pauli.observe_ising, degree=4, arm_rank=8, back_rank=8,
        observability='full', arm_bt=True, backbone_bt=True, max_lags=4,
    )
    _, (_, _, sx_10, _, _, _), _ = solve_manybody(
        mpo_z, mpo_z, init_x, t_max=10.0, step=5.0, bath=[b_one, b_empty],
        observables=obs_i, observe=comb_pauli.observe_ising, degree=4, arm_rank=8, back_rank=8,
        observability='full', arm_bt=True, backbone_bt=True, max_lags=4,
    )
    assert abs(float(sx_01[-1, 0]) - 1.0) < 1e-12
    assert float(sx_01[-1, 1]) < 0.99
    assert float(np.max(np.abs(sx_01[:, ::-1] - sx_10))) < 1e-10

    # 2. Gaussian `arm_bt=False` skips arm bundles
    _, _, info_no_arm = solve_manybody(
        mpo_z, mpo_z, init_x, t_max=10.0, step=5.0, bath=b_one,
        observables=obs_i, observe=comb_pauli.observe_ising, degree=4, arm_rank=8, back_rank=8,
        observability='full', arm_bt=False, backbone_bt=False, max_lags=4,
    )
    assert info_no_arm['arm_bt'] is False and info_no_arm['bundle_rank'] is None

    # 3. Coupled bath with single nf=2 mode (dim=4 < default bundle_rank=12) works cleanly
    mpo_i = comb_pauli.build_ising_mpo(2, 0.5, 0.4, adjoint=False)
    mpo_ia = comb_pauli.build_ising_mpo(2, 0.5, 0.4, adjoint=True)
    b_small = dict(omega=[[1.0]], gamma=[[0.4]], c=[0.25], nfs=[2], eig_vals=(-1.0, +1.0))
    _, (_, _, _, mz, _, _), info_sm = solve_manybody(
        mpo_i, mpo_ia, comb_pauli.all_polarized_roots(2), t_max=0.4, step=0.2,
        bath=b_small, observables=obs_i, observe=comb_pauli.observe_ising,
        arm_rank=4, back_rank=6, observability='full', bundle_rank=12, max_lags=3,
    )
    assert np.all(np.isfinite(mz)) and info_sm['max_tr_err'] < 1e-12 and info_sm['bundle_rank'] <= 4

    # 4. Coupled `arm_bt=False, backbone_bt=True` works for both `dual_iters=0` and `dual_iters=1`
    for d_it in (0, 1):
        _, (_, _, _, mz_nb, _, _), info_nb = solve_manybody(
            mpo_i, mpo_ia, comb_pauli.all_polarized_roots(2), t_max=0.4, step=0.2,
            bath=b_small, observables=obs_i, observe=comb_pauli.observe_ising,
            arm_rank=4, back_rank=6, observability='full', dual_iters=d_it,
            arm_bt=False, backbone_bt=True, max_lags=3,
        )
        assert np.all(np.isfinite(mz_nb)) and info_nb['max_tr_err'] < 1e-12 and info_nb['arm_bt'] is False


def test_manybody_complex_exciton_observer_and_backbone_metric_invariance():
    from dataclasses import dataclass
    import jax.numpy as jnp

    # 1. Complex Hermitian H in `comb_pauli.build_exciton_mpo` matches exact unitary exp(-i H t)
    h_cx = np.array([[0.0, 100.0j], [-100.0j, 0.0]], dtype=np.complex128)
    r0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    u = expm(-1j * h_cx * bath.CM_TO_RAD_FS * 20.0)
    ref = u @ r0 @ u.conj().T
    mpo_f = comb_pauli.build_exciton_mpo(h_cx, adjoint=False)
    mpo_a = comb_pauli.build_exciton_mpo(h_cx, adjoint=True)
    _, (_, rhos), info = solve_manybody(
        mpo_f, mpo_a, comb_pauli.single_exciton_roots(r0), t_max=20.0, step=10.0,
        observe=comb_pauli.observe_single_exciton, back_rank=8, observability='trace_only', n_substeps=4,
    )
    assert info['max_tr_err'] < 1e-13 and float(np.max(np.abs(rhos[-1] - ref))) < 1e-5

    # 2. Mutable stateful observer and unhashable `@dataclass` observer are never stale or rejected
    mpo_z = comb_pauli.build_ising_mpo(2, 0.0, 0.0, adjoint=False)
    init_z = comb_pauli.all_polarized_roots(2)
    scale = [1.0]
    def stateful_obs(frame):
        return scale[0] * comb_pauli.trace_frame(frame)
    _, out1, _ = solve_manybody(mpo_z, mpo_z, init_z, t_max=0.2, step=0.2, observe=stateful_obs, observability='trace_only')
    scale[0] = 2.0
    _, out2, _ = solve_manybody(mpo_z, mpo_z, init_z, t_max=0.2, step=0.2, observe=stateful_obs, observability='trace_only')
    assert np.allclose(out1, [1.0, 1.0]) and np.allclose(out2, [2.0, 2.0])

    @dataclass
    class MutableObs:
        factor: float
        def __call__(self, frame):
            return self.factor * comb_pauli.trace_frame(frame)
    _, out_dc, _ = solve_manybody(mpo_z, mpo_z, init_z, t_max=0.2, step=0.2, observe=MutableObs(3.0), observability='trace_only')
    assert np.allclose(out_dc, [3.0, 3.0])

    # 3. `solve_manybody(..., observability='full')` fails loud without explicit `observables`
    import pytest
    with pytest.raises(ValueError):
        solve_manybody(mpo_z, mpo_z, init_z, t_max=0.2, step=0.2, observability='full')

    # 4. `comb_pauli.compress_backbone` physical HS offline compression under `pauli_metric(16)` (primal & dual)
    rng = np.random.default_rng(29)
    pm = comb_pauli.pauli_metric(16)
    s_rel = pm.to_ortho
    proj = [jnp.asarray(rng.standard_normal((2, 1 if s == 0 else 2, 4, 1, 1 if s == 2 else 2))) for s in range(3)]
    bt_d, bh_d = comb_pauli.compress_backbone(proj, cap=16, seed=0, metric=pm, adjoint_guide=False)
    lg0 = jnp.ones((2, 1, 1), dtype=jnp.float64)
    _lg_step = lambda g, c: jnp.einsum('tapur,tapus->trs', c, jnp.einsum('tab,tbpur->tapur', g, c))
    lg1 = _lg_step(lg0, proj[0])
    lg2 = _lg_step(lg1, proj[1])
    s2_pulled = jnp.einsum('qp,tlqab->tlpab', s_rel, proj[2]).reshape(2, 2, -1)
    g_exact = jnp.einsum('tac,tad->cd', s2_pulled, jnp.einsum('tab,tbd->tad', lg2, s2_pulled))
    w_got = (bh_d[2] @ bt_d[2].reshape(bt_d[2].shape[0], -1))
    g_got = w_got.T @ w_got
    assert float(jnp.max(jnp.abs(g_got / jnp.linalg.norm(g_got) - g_exact / jnp.linalg.norm(g_exact)))) < 1e-12
    bt_p, bh_p = comb_pauli.compress_backbone(proj, cap=16, seed=0, metric=pm, adjoint_guide=True)
    p_ortho = [jnp.einsum('pq,tlqab->tlpab', s_rel, x) for x in proj]
    lg1_p = _lg_step(lg0, p_ortho[0])
    lg2_p = _lg_step(lg1_p, p_ortho[1])
    s2_p = p_ortho[2].reshape(2, 2, -1)
    g_exact_p = jnp.einsum('tac,tad->cd', s2_p, jnp.einsum('tab,tbd->tad', lg2_p, s2_p))
    w_got_p = (bh_p[2] @ bt_p[2].reshape(bt_p[2].shape[0], -1))
    g_got_p = w_got_p.T @ w_got_p
    assert float(jnp.max(jnp.abs(g_got_p / jnp.linalg.norm(g_got_p) - g_exact_p / jnp.linalg.norm(g_exact_p)))) < 1e-12
