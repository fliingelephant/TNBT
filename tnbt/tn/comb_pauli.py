"""General 2^N many-body spin-boson comb in trace-anchored Pauli basis B^(alpha).

Uses B^(alpha) = (I/2, sx/(2a), sy/(2a), sz/(2a)) with alpha = 1 / sqrt(max(2, N))
for primal states (||t_sys|| == 1, ||rho|| <= sqrt(e), cond(S_rel) = sqrt(N), zero 2^{N/2}
blowup at large N) paired with dual Sigma = (I, sx, sy, sz) via `pauli_metric(N)`.
Delegates all cuts to `bt.cut`, Krylov/CBE to `evolve.tdvp`, and bath arms to `tn.arm`.
"""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tnbt import bath, bt
from tnbt.evolve import tdvp
from tnbt.tn import arm as arm_ops

jax.config.update('jax_enable_x64', True)

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# 1. Trace-anchored Pauli B^(alpha) basis, LocalMetric, and MPO builders
# ---------------------------------------------------------------------------

def _pauli_matrices():
    i2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    return (i2, sx, sy, sz)


def pauli_alpha(n_sites):
    """Trace-anchored traceless scale `alpha = 1 / sqrt(max(2, N))`."""
    return 1.0 / math.sqrt(max(2, int(n_sites)))


def pauli_metric(n_sites):
    """Universal `bt.LocalMetric` `S_rel = diag(1, 1/a, 1/a, 1/a)` pairing `B^(a)` and `Sigma`."""
    alpha = pauli_alpha(n_sites)
    s_diag = jnp.asarray([1.0, 1.0 / alpha, 1.0 / alpha, 1.0 / alpha], dtype=jnp.float64)
    si_diag = jnp.asarray([1.0, alpha, alpha, alpha], dtype=jnp.float64)
    return bt.LocalMetric(to_ortho=jnp.diag(s_diag), from_ortho=jnp.diag(si_diag), trace_vec=None)


def _apply_pauli_scale(w, alpha):
    s = np.array([1.0, 1.0 / alpha, 1.0 / alpha, 1.0 / alpha], dtype=np.float64)
    si = np.array([1.0, alpha, alpha, alpha], dtype=np.float64)
    return w * si[None, None, :, None] * s[None, None, None, :]


def superop_matrix(fn):
    basis = tuple(m * _INV_SQRT2 for m in _pauli_matrices())
    mat = np.zeros((4, 4), dtype=np.float64)
    for b, eb in enumerate(basis):
        out = fn(eb)
        for a, ea in enumerate(basis):
            val = np.trace(ea @ out)
            if abs(val.imag) > 1e-12:
                raise ValueError(f'Superoperator is not Hermiticity-preserving: imag={val.imag}')
            mat[a, b] = val.real
    return mat


def _single_site_building_blocks():
    _, sx, sy, sz = _pauli_matrices()
    sm = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    sp = sm.T
    ne = sp @ sm
    px = superop_matrix(lambda r: -0.5j * (sx @ r - r @ sx))
    py = superop_matrix(lambda r: -0.5j * (sy @ r - r @ sy))
    pz = superop_matrix(lambda r: -0.5j * (sz @ r - r @ sz))
    qx = superop_matrix(lambda r: 0.5 * (sx @ r + r @ sx))
    qy = superop_matrix(lambda r: 0.5 * (sy @ r + r @ sy))
    qz = superop_matrix(lambda r: 0.5 * (sz @ r + r @ sz))
    diss = superop_matrix(lambda r: sm @ r @ sp - 0.5 * (ne @ r + r @ ne))
    deph = superop_matrix(lambda r: 0.5 * (sz @ r @ sz - r))
    return dict(eye=np.eye(4, dtype=np.float64), px=px, py=py, pz=pz, qx=qx, qy=qy, qz=qz, diss=diss, deph=deph)


_OPS = _single_site_building_blocks()


def build_superradiance_mpo(n_sites, gamma_coll, *, detunings=None, gamma_loc=0.0,
                            gamma_deph=0.0, drive_x=None, j_coll=0.0, adjoint=False):
    eye, px, py, pz, qx, qy = _OPS['eye'], _OPS['px'], _OPS['py'], _OPS['pz'], _OPS['qx'], _OPS['qy']
    diss, deph = _OPS['diss'], _OPS['deph']
    det = np.zeros(n_sites, dtype=np.float64) if detunings is None else np.asarray(detunings, dtype=np.float64)
    g_loc = np.full(n_sites, float(gamma_loc), dtype=np.float64) if np.ndim(gamma_loc) == 0 else np.asarray(gamma_loc, dtype=np.float64)
    g_dep = np.full(n_sites, float(gamma_deph), dtype=np.float64) if np.ndim(gamma_deph) == 0 else np.asarray(gamma_deph, dtype=np.float64)
    drv = np.zeros(n_sites, dtype=np.float64) if drive_x is None else np.asarray(drive_x, dtype=np.float64)
    g2, j2 = 0.5 * float(gamma_coll), float(j_coll)
    r1, r2 = g2 * (qx + 2.0 * py) + j2 * qy, g2 * (-qy + 2.0 * px) + j2 * qx
    r3, r4 = g2 * py + j2 * px, -g2 * px + j2 * py
    alpha = pauli_alpha(n_sites)
    sites = []
    for s in range(n_sites):
        m_loc = det[s] * pz + drv[s] * px + (float(gamma_coll) + g_loc[s]) * diss + g_dep[s] * deph
        if n_sites == 1:
            w = m_loc[None, None, :, :]
        elif s == 0:
            w = np.zeros((1, 6, 4, 4), dtype=np.float64)
            w[0, 0], w[0, 1], w[0, 2], w[0, 3], w[0, 4], w[0, 5] = eye, py, px, qx, qy, m_loc
        elif s == n_sites - 1:
            w = np.zeros((6, 1, 4, 4), dtype=np.float64)
            w[0, 0], w[1, 0], w[2, 0], w[3, 0], w[4, 0], w[5, 0] = m_loc, r1, r2, r3, r4, eye
        else:
            w = np.zeros((6, 6, 4, 4), dtype=np.float64)
            w[0, 0], w[0, 1], w[0, 2], w[0, 3], w[0, 4], w[0, 5] = eye, py, px, qx, qy, m_loc
            w[1, 1] = w[2, 2] = w[3, 3] = w[4, 4] = w[5, 5] = eye
            w[1, 5], w[2, 5], w[3, 5], w[4, 5] = r1, r2, r3, r4
        w = np.swapaxes(w, 2, 3) if adjoint else _apply_pauli_scale(w, alpha)
        sites.append(jnp.asarray(w, dtype=jnp.float64))
    return tuple(sites)


def build_ising_mpo(n_sites, j_zz, delta_x, *, h_z=0.0, gamma_deph=0.0, adjoint=False):
    eye, px, pz, qz, deph = _OPS['eye'], _OPS['px'], _OPS['pz'], _OPS['qz'], _OPS['deph']
    js = np.full(max(n_sites - 1, 0), float(j_zz), dtype=np.float64) if np.ndim(j_zz) == 0 else np.asarray(j_zz, dtype=np.float64)
    dx = np.full(n_sites, float(delta_x), dtype=np.float64) if np.ndim(delta_x) == 0 else np.asarray(delta_x, dtype=np.float64)
    hz = np.full(n_sites, float(h_z), dtype=np.float64) if np.ndim(h_z) == 0 else np.asarray(h_z, dtype=np.float64)
    gd = np.full(n_sites, float(gamma_deph), dtype=np.float64) if np.ndim(gamma_deph) == 0 else np.asarray(gamma_deph, dtype=np.float64)
    alpha = pauli_alpha(n_sites)
    sites = []
    for s in range(n_sites):
        m_loc = -2.0 * dx[s] * px - 2.0 * hz[s] * pz + gd[s] * deph
        if n_sites == 1:
            w = m_loc[None, None, :, :]
        elif s == 0:
            w = np.zeros((1, 4, 4, 4), dtype=np.float64)
            w[0, 0], w[0, 1], w[0, 2], w[0, 3] = eye, qz, pz, m_loc
        elif s == n_sites - 1:
            w = np.zeros((4, 1, 4, 4), dtype=np.float64)
            w[0, 0], w[1, 0], w[2, 0], w[3, 0] = m_loc, -2.0 * js[s - 1] * pz, -2.0 * js[s - 1] * qz, eye
        else:
            w = np.zeros((4, 4, 4, 4), dtype=np.float64)
            w[0, 0], w[0, 1], w[0, 2], w[0, 3] = eye, qz, pz, m_loc
            w[1, 3], w[2, 3], w[3, 3] = -2.0 * js[s - 1] * pz, -2.0 * js[s - 1] * qz, eye
        w = np.swapaxes(w, 2, 3) if adjoint else _apply_pauli_scale(w, alpha)
        sites.append(jnp.asarray(w, dtype=jnp.float64))
    return tuple(sites)


def build_exciton_mpo(hamiltonian, *, adjoint=False, tol=1e-13):
    raw_h = np.asarray(hamiltonian)
    is_cplx = np.iscomplexobj(raw_h)
    h = raw_h.astype(np.complex128 if is_cplx else np.float64) * bath.CM_TO_RAD_FS
    n = h.shape[0]
    eye, px, py, pz, qx, qy = _OPS['eye'], _OPS['px'], _OPS['py'], _OPS['pz'], _OPS['qx'], _OPS['qy']
    ch_ops = (px, py, qx, qy)
    comp_re = (qx, qy, px, py)
    comp_im = (qy, -qx, py, -px)

    parts = [(tdvp.hopping_mpo_factors(h.real, tol=tol), comp_re)]
    if is_cplx and np.max(np.abs(h.imag)) > 0.0:
        parts.append((tdvp.hopping_mpo_factors(h.imag, tol=tol), comp_im))

    alpha = pauli_alpha(n)
    sites = []
    for s in range(n):
        m_loc = h[s, s].real * pz
        rl_tot = sum(4 * p[0][s][0] for p in parts)
        rr_tot = sum(4 * p[0][s][1] for p in parts)
        if n == 1:
            w = m_loc[None, None, :, :]
        elif s == 0:
            w = np.zeros((1, 2 + rr_tot, 4, 4), dtype=np.float64)
            w[0, 0], w[0, 1 + rr_tot] = eye, m_loc
            off_r = 1
            for factors, _ in parts:
                _, rr, start, _, _ = factors[s]
                for op in ch_ops:
                    for k in range(rr):
                        w[0, off_r + k] = start[0, k] * op
                    off_r += rr
        elif s == n - 1:
            w = np.zeros((2 + rl_tot, 1, 4, 4), dtype=np.float64)
            w[0, 0], w[1 + rl_tot, 0] = m_loc, eye
            off_l = 1
            for factors, comp_ops in parts:
                rl, _, _, _, finish = factors[s]
                for op in comp_ops:
                    for k in range(rl):
                        w[off_l + k, 0] = finish[k, 0] * op
                    off_l += rl
        else:
            w = np.zeros((2 + rl_tot, 2 + rr_tot, 4, 4), dtype=np.float64)
            w[0, 0], w[0, 1 + rr_tot], w[1 + rl_tot, 1 + rr_tot] = eye, m_loc, eye
            off_l, off_r = 1, 1
            for factors, comp_ops in parts:
                rl, rr, start, passed, finish = factors[s]
                for c_idx in range(4):
                    for k in range(rr):
                        w[0, off_r + k] = start[0, k] * ch_ops[c_idx]
                    for k in range(rl):
                        w[off_l + k, 1 + rr_tot] = finish[k, 0] * comp_ops[c_idx]
                    for a in range(rl):
                        for b in range(rr):
                            w[off_l + a, off_r + b] = passed[a, b] * eye
                    off_l += rl
                    off_r += rr
        w = np.swapaxes(w, 2, 3) if adjoint else _apply_pauli_scale(w, alpha)
        sites.append(jnp.asarray(w, dtype=jnp.float64))
    return tuple(sites)


# ---------------------------------------------------------------------------
# 2. Initial states, observables, and O(N B^2) readouts
# ---------------------------------------------------------------------------

def _single_exciton_automaton(mat, v_bg, v_e, v_x, v_y):
    n = mat.shape[0]
    if n == 1:
        return [jnp.asarray((mat[0, 0].real * v_e).reshape(1, 4, 1, 1), dtype=jnp.float64)]
    roots = []
    for s in range(n):
        b_l = 1 if s == 0 else (2 + 2 * s)
        b_r = 1 if s == n - 1 else (2 + 2 * (s + 1))
        done_l, done_r = b_l - 1, b_r - 1
        t = np.zeros((b_l, 4, 1, b_r), dtype=np.float64)
        if s < n - 1:
            t[0, :, 0, 0] = v_bg
            t[0, :, 0, 1 + s] = v_x
            t[0, :, 0, 1 + (s + 1) + s] = v_y
        t[0, :, 0, done_r] = mat[s, s].real * v_e
        if s > 0:
            t[done_l, :, 0, done_r] = v_bg
            for i in range(s):
                re_ij, im_ij = 0.5 * mat[i, s].real, 0.5 * mat[i, s].imag
                t[1 + i, :, 0, done_r] = re_ij * v_x + im_ij * v_y
                t[1 + s + i, :, 0, done_r] = re_ij * v_y - im_ij * v_x
                if s < n - 1:
                    t[1 + i, :, 0, 1 + i] = v_bg
                    t[1 + s + i, :, 0, 1 + (s + 1) + i] = v_bg
        roots.append(jnp.asarray(t, dtype=jnp.float64))
    return canonicalize(roots, exact='e0')


def single_exciton_roots(rho0):
    rho = np.asarray(rho0, dtype=np.complex128)
    alpha = pauli_alpha(rho.shape[0])
    return _single_exciton_automaton(
        rho,
        np.array([1.0, 0.0, 0.0, -alpha]), np.array([1.0, 0.0, 0.0, alpha]),
        np.array([0.0, 2.0 * alpha, 0.0, 0.0]), np.array([0.0, 0.0, 2.0 * alpha, 0.0]),
    )


def single_exciton_observable_roots(n_sites, seed=0):
    rng = np.random.default_rng(int(seed))
    a = rng.normal(size=(n_sites, n_sites)) + 1j * rng.normal(size=(n_sites, n_sites))
    o_mat = 0.5 * (a + a.conj().T)
    o_mat /= max(float(np.linalg.norm(o_mat)), 1e-12)
    return _single_exciton_automaton(
        o_mat,
        np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.5, 0.0, 0.0, 0.5]),
        np.array([0.0, 1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0, 0.0]),
    )


def product_state_roots(local_rhos):
    n = len(local_rhos)
    alpha = pauli_alpha(n)
    paulis = _pauli_matrices()
    scales = np.array([1.0, alpha, alpha, alpha], dtype=np.float64)
    roots = []
    for rho in local_rhos:
        rho = np.asarray(rho, dtype=np.complex128)
        vec = np.array([scales[a] * np.trace(paulis[a] @ rho).real for a in range(4)], dtype=np.float64)
        roots.append(jnp.asarray(vec.reshape(1, 4, 1, 1), dtype=jnp.float64))
    return roots


def all_excited_roots(n_sites):
    return product_state_roots([np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)] * n_sites)


def all_polarized_roots(n_sites, axis='z', sign=+1):
    s = 1.0 if sign >= 0 else -1.0
    if axis == 'z':
        rho = np.array([[0.5 * (1.0 + s), 0.0], [0.0, 0.5 * (1.0 - s)]], dtype=np.complex128)
    elif axis == 'x':
        rho = 0.5 * np.array([[1.0, s], [s, 1.0]], dtype=np.complex128)
    elif axis == 'y':
        rho = 0.5 * np.array([[1.0, -1j * s], [1j * s, 1.0]], dtype=np.complex128)
    else:
        raise ValueError(f'Unknown polarization axis: {axis!r}')
    return product_state_roots([rho] * n_sites)


def sum_local_observable_roots(n_sites, local_op, weights=None):
    paulis = _pauli_matrices()
    op = np.asarray(local_op, dtype=np.complex128)
    v_op = np.array([0.5 * np.trace(sa @ op).real for sa in paulis], dtype=np.float64)
    v_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ws = np.ones(n_sites, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if n_sites == 1:
        return [jnp.asarray((ws[0] * v_op).reshape(1, 4, 1, 1), dtype=jnp.float64)]
    roots = []
    for s in range(n_sites):
        if s == 0:
            t = np.zeros((1, 4, 1, 2), dtype=np.float64)
            t[0, :, 0, 0], t[0, :, 0, 1] = v_id, ws[s] * v_op
        elif s == n_sites - 1:
            t = np.zeros((2, 4, 1, 1), dtype=np.float64)
            t[0, :, 0, 0], t[1, :, 0, 0] = ws[s] * v_op, v_id
        else:
            t = np.zeros((2, 4, 1, 2), dtype=np.float64)
            t[0, :, 0, 0], t[0, :, 0, 1], t[1, :, 0, 1] = v_id, ws[s] * v_op, v_id
        roots.append(jnp.asarray(t, dtype=jnp.float64))
    return roots


def excitation_number_roots(n_sites, weights=None):
    return sum_local_observable_roots(n_sites, np.array([[1.0, 0.0], [0.0, 0.0]]), weights=weights)


def sum_sz_roots(n_sites, weights=None):
    return sum_local_observable_roots(n_sites, np.array([[1.0, 0.0], [0.0, -1.0]]), weights=weights)


def collective_intensity_roots(n_sites):
    v_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    v_ne = np.array([0.5, 0.0, 0.0, 0.5], dtype=np.float64)
    v_sx = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    v_sy = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    if n_sites == 1:
        return [jnp.asarray(v_ne.reshape(1, 4, 1, 1), dtype=jnp.float64)]
    roots = []
    for s in range(n_sites):
        if s == 0:
            t = np.zeros((1, 4, 1, 4), dtype=np.float64)
            t[0, :, 0, 0], t[0, :, 0, 1], t[0, :, 0, 2], t[0, :, 0, 3] = v_id, v_sx, v_sy, v_ne
        elif s == n_sites - 1:
            t = np.zeros((4, 4, 1, 1), dtype=np.float64)
            t[0, :, 0, 0], t[1, :, 0, 0], t[2, :, 0, 0], t[3, :, 0, 0] = v_ne, 0.5 * v_sx, 0.5 * v_sy, v_id
        else:
            t = np.zeros((4, 4, 1, 4), dtype=np.float64)
            t[0, :, 0, 0], t[0, :, 0, 1], t[0, :, 0, 2], t[0, :, 0, 3] = v_id, v_sx, v_sy, v_ne
            t[1, :, 0, 1], t[2, :, 0, 2], t[3, :, 0, 3] = v_id, v_id, v_id
            t[1, :, 0, 3], t[2, :, 0, 3] = 0.5 * v_sx, 0.5 * v_sy
        roots.append(jnp.asarray(t, dtype=jnp.float64))
    return roots


def nn_sz_sz_roots(n_sites):
    v_id, v_sz = np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0, 1.0])
    if n_sites <= 1:
        return [jnp.zeros((1, 4, 1, 1), dtype=jnp.float64)]
    roots = []
    for s in range(n_sites):
        if s == 0:
            t = np.zeros((1, 4, 1, 3), dtype=np.float64)
            t[0, :, 0, 0], t[0, :, 0, 1] = v_id, v_sz
        elif s == n_sites - 1:
            t = np.zeros((3, 4, 1, 1), dtype=np.float64)
            t[1, :, 0, 0], t[2, :, 0, 0] = v_sz, v_id
        else:
            t = np.zeros((3, 4, 1, 3), dtype=np.float64)
            t[0, :, 0, 0], t[0, :, 0, 1], t[1, :, 0, 2], t[2, :, 0, 2] = v_id, v_sz, v_sz, v_id
        roots.append(jnp.asarray(t, dtype=jnp.float64))
    return roots


@jax.jit
def vacuum_frame(roots, log_taus=None):
    if log_taus is None:
        return tuple(r[:, :, 0, :] for r in roots)
    return tuple(r[:, :, 0, :] * jnp.exp(lt) for r, lt in zip(roots, log_taus))


@jax.jit
def trace_frame(frame):
    v = jnp.ones((1,), dtype=jnp.float64)
    for c in frame:
        v = v @ c[:, 0, :]
    return v[0]


@jax.jit
def _inner_product_weighted(frame_a, frame_b, weight):
    env = jnp.ones((1, 1), dtype=jnp.float64)
    for ca, cb in zip(frame_a, frame_b):
        tmp = jnp.einsum('ab,bpq->apq', env, cb)
        env = jnp.einsum('apx,apq->xq', ca * weight[None, :, None], tmp)
    return env[0, 0]


def inner_product_frames(frame_a, frame_b, alpha=None):
    a = pauli_alpha(len(frame_a)) if alpha is None else float(alpha)
    return _inner_product_weighted(frame_a, frame_b, jnp.asarray([1.0, 1.0 / a, 1.0 / a, 1.0 / a]))


@jax.jit
def observe_single_exciton(frame):
    n = len(frame)
    inv_a = 1.0 / pauli_alpha(n)
    m_id = [c[:, 0, :] for c in frame]
    m_ne = [0.5 * (c[:, 0, :] + inv_a * c[:, 3, :]) for c in frame]
    m_sm = [(0.5 * inv_a) * (c[:, 1, :] - 1j * c[:, 2, :]) for c in frame]
    m_sp = [(0.5 * inv_a) * (c[:, 1, :] + 1j * c[:, 2, :]) for c in frame]
    left = [jnp.ones((1,), dtype=jnp.float64)]
    for s in range(n - 1):
        left.append(left[-1] @ m_id[s])
    right = [None] * n
    right[-1] = jnp.ones((1,), dtype=jnp.float64)
    for s in range(n - 1, 0, -1):
        right[s - 1] = m_id[s] @ right[s]
    tr = (left[-1] @ m_id[-1])[0]
    rho = jnp.zeros((n, n), dtype=jnp.complex128)
    for i in range(n):
        rho = rho.at[i, i].set(left[i] @ m_ne[i] @ right[i])
        v_sm = left[i].astype(jnp.complex128) @ m_sm[i]
        for j in range(i + 1, n):
            val = v_sm @ m_sp[j] @ right[j].astype(jnp.complex128)
            rho = rho.at[i, j].set(val).at[j, i].set(val.conj())
            if j < n - 1:
                v_sm = v_sm @ m_id[j].astype(jnp.complex128)
    return tr, rho


@jax.jit
def observe_superradiance(frame):
    n = len(frame)
    inv_a = 1.0 / pauli_alpha(n)
    left_id = [jnp.ones((1,), dtype=jnp.float64)]
    for s in range(n - 1):
        left_id.append(left_id[-1] @ frame[s][:, 0, :])
    right_id = [None] * n
    right_id[-1] = jnp.ones((1,), dtype=jnp.float64)
    for s in range(n - 1, 0, -1):
        right_id[s - 1] = frame[s][:, 0, :] @ right_id[s]
    tr_rho = (left_id[-1] @ frame[-1][:, 0, :])[0]
    pops = jnp.stack([left_id[s] @ (0.5 * (frame[s][:, 0, :] + inv_a * frame[s][:, 3, :])) @ right_id[s] for s in range(n)])
    n_ex = jnp.sum(pops)
    acc_x = jnp.zeros((frame[0].shape[0],), dtype=jnp.float64)
    acc_y = jnp.zeros((frame[0].shape[0],), dtype=jnp.float64)
    pair_sum = jnp.asarray(0.0, dtype=jnp.float64)
    for s in range(n):
        c = frame[s]
        if s > 0:
            pair_sum = pair_sum + 0.5 * ((acc_x @ (inv_a * c[:, 1, :]) @ right_id[s]) + (acc_y @ (inv_a * c[:, 2, :]) @ right_id[s]))
        if s < n - 1:
            acc_x = (acc_x @ c[:, 0, :]) + (left_id[s] @ (inv_a * c[:, 1, :]))
            acc_y = (acc_y @ c[:, 0, :]) + (left_id[s] @ (inv_a * c[:, 2, :]))
    return tr_rho, pops, n_ex, n_ex + pair_sum


@jax.jit
def observe_ising(frame):
    n = len(frame)
    inv_a = 1.0 / pauli_alpha(n)
    left_id = [jnp.ones((1,), dtype=jnp.float64)]
    for s in range(n - 1):
        left_id.append(left_id[-1] @ frame[s][:, 0, :])
    right_id = [None] * n
    right_id[-1] = jnp.ones((1,), dtype=jnp.float64)
    for s in range(n - 1, 0, -1):
        right_id[s - 1] = frame[s][:, 0, :] @ right_id[s]
    tr_rho = (left_id[-1] @ frame[-1][:, 0, :])[0]
    sz_sites = jnp.stack([left_id[s] @ (inv_a * frame[s][:, 3, :]) @ right_id[s] for s in range(n)])
    sx_sites = jnp.stack([left_id[s] @ (inv_a * frame[s][:, 1, :]) @ right_id[s] for s in range(n)])
    mz = jnp.mean(sz_sites)
    if n > 1:
        czz_nn = jnp.mean(jnp.stack([
            left_id[s] @ (inv_a * frame[s][:, 3, :]) @ (inv_a * frame[s + 1][:, 3, :]) @ right_id[s + 1]
            for s in range(n - 1)
        ]))
    else:
        czz_nn = jnp.asarray(0.0, dtype=jnp.float64)
    c = n // 2
    corr = [None] * n
    corr[c] = tr_rho
    vec_r = left_id[c] @ (inv_a * frame[c][:, 3, :])
    for j in range(c + 1, n):
        corr[j] = vec_r @ (inv_a * frame[j][:, 3, :]) @ right_id[j]
        vec_r = vec_r @ frame[j][:, 0, :]
    vec_l = (inv_a * frame[c][:, 3, :]) @ right_id[c]
    for j in range(c - 1, -1, -1):
        corr[j] = left_id[j] @ (inv_a * frame[j][:, 3, :]) @ vec_l
        vec_l = frame[j][:, 0, :] @ vec_l
    return tr_rho, sz_sites, sx_sites, mz, czz_nn, jnp.stack(corr)


# ---------------------------------------------------------------------------
# 3. Backbone canonicalization, padding, and arm coupling
# ---------------------------------------------------------------------------

def _split_right_impl(a, cap=math.inf, *, exact='e0', trim_tol=0.0):
    b_l, _, a_s, b_r = a.shape
    mat = a.reshape(b_l * 4 * a_s, b_r)
    if exact is not None or trim_tol > 0.0:
        left_t, right_t = bt.cut(mat.T, cap, exact=exact, trim_tol=trim_tol)
        q, r = right_t.T, left_t.T
    elif cap == math.inf:
        q, r = bt.qr(mat)
    else:
        left_t, right_t = bt.svd_right(mat.T, cap)
        q, r = right_t.T, left_t.T
    return q.reshape(b_l, 4, a_s, q.shape[1]), r


@partial(jax.jit, static_argnames=('cap', 'exact'))
def split_right(a, cap=math.inf, *, exact='e0'):
    return _split_right_impl(a, cap=cap, exact=exact)


@jax.jit
def absorb_left(c, b):
    return jnp.einsum('ab,bpcr->apcr', c, b)


@partial(jax.jit, static_argnames=('cap', 'exact'))
def shift_right(a, b, cap=math.inf, *, exact='e0'):
    q, c = split_right(a, cap=cap, exact=exact)
    return q, absorb_left(c, b)


def _split_left_impl(b, cap=math.inf, *, exact='e0', weight=None, trim_tol=0.0):
    b_l, _, a_s, b_r = b.shape
    mat = b.reshape(b_l, 4 * a_s * b_r)
    left, right = bt.cut(mat, cap, exact=exact, weight=weight, trim_tol=trim_tol)
    return left, right.reshape(right.shape[0], 4, a_s, b_r)


@partial(jax.jit, static_argnames=('cap', 'exact'))
def split_left(b, cap=math.inf, *, exact='e0', weight=None):
    return _split_left_impl(b, cap=cap, exact=exact, weight=weight)


@jax.jit
def absorb_right(a, c):
    return jnp.einsum('apcb,bd->apcd', a, c)


@partial(jax.jit, static_argnames=('cap', 'exact'))
def shift_left(a, b, cap=math.inf, *, exact='e0', weight=None):
    c, q = split_left(b, cap=cap, exact=exact, weight=weight)
    return absorb_right(a, c), q


def canonicalize(roots, cap=math.inf, *, exact='e0', arm_dims=None, trim_tol=1e-13):
    """Minimal-support L->R then R->L canonicalization onto `span(S, exact)` with center at site 0."""
    n = len(roots)
    roots = list(roots)
    for s in range(n - 1):
        q, c = _split_right_impl(roots[s], exact=exact, trim_tol=trim_tol)
        roots[s], roots[s + 1] = q, absorb_left(c, roots[s + 1])
    for s in range(n - 1, 0, -1):
        c, q = _split_left_impl(roots[s], cap=cap, exact=exact, trim_tol=trim_tol)
        roots[s - 1], roots[s] = absorb_right(roots[s - 1], c), q
    if arm_dims is not None:
        roots = [
            jnp.pad(r, ((0, 0), (0, 0), (0, max(int(a_s) - r.shape[2], 0)), (0, 0)))
            for r, a_s in zip(roots, arm_dims)
        ]
    return roots


def init_coupled_arms(roots, init_vecs):
    """Build unit right-orthonormal initial coupled arms, absorbing thermal norms into `roots[0]`."""
    n = len(roots)
    unit_cores = []
    site_log_norm = 0.0
    for v in init_vecs:
        v_arr = jnp.asarray(v, dtype=jnp.float64)
        nrm = float(jnp.linalg.norm(v_arr))
        if nrm > 0.0:
            unit_cores.append((v_arr / nrm)[None, :, None])
            site_log_norm += math.log(nrm)
        else:
            unit_cores.append(v_arr[None, :, None])
    site_arm = tuple(unit_cores)
    arms = [site_arm for _ in range(n)]
    out_roots = list(roots)
    if site_log_norm != 0.0:
        out_roots[0] = out_roots[0] * math.exp(n * site_log_norm)
    log_taus = [jnp.asarray(-site_log_norm, dtype=jnp.float64) for _ in range(n)]
    return out_roots, arms, log_taus


@jax.jit
def enter_arm(root, alpha=1.0):
    b_l, _, a_s, b_r = root.shape
    inv_a = 1.0 / alpha
    r0 = (0.5 * (root[:, 0] - inv_a * root[:, 3])).transpose(0, 2, 1).reshape(b_l * b_r, a_s)
    r3 = (0.5 * (root[:, 0] + inv_a * root[:, 3])).transpose(0, 2, 1).reshape(b_l * b_r, a_s)
    r1 = (0.5 * inv_a * lax.complex(root[:, 1], root[:, 2])).transpose(0, 2, 1).reshape(b_l * b_r, a_s)
    q0, c0 = bt.qr(r0)
    q3, c3 = bt.qr(r3)
    q1, c1 = bt.qr(r1)
    if c0.shape[0] < a_s:
        extra = a_s - c0.shape[0]
        q0, q3, q1 = (jnp.pad(q, ((0, 0), (0, extra))) for q in (q0, q3, q1))
        c0, c3, c1 = (jnp.pad(c, ((0, extra), (0, 0))) for c in (c0, c3, c1))
    return (q0, q3, q1), (c0, c3, c1)


@partial(jax.jit, static_argnames=('root_shape_lr',))
def leave_arm(root_shape_lr, factors, centers, alpha=1.0):
    b_l, b_r = root_shape_lr
    q0, q3, q1 = factors
    c0, c3, c1 = centers
    a_new = c0.shape[1]
    r0 = (q0 @ c0).reshape(b_l, b_r, a_new).transpose(0, 2, 1)
    r3 = (q3 @ c3).reshape(b_l, b_r, a_new).transpose(0, 2, 1)
    r1 = (q1 @ c1).reshape(b_l, b_r, a_new).transpose(0, 2, 1)
    return jnp.stack((r3 + r0, (2.0 * alpha) * r1.real, (2.0 * alpha) * r1.imag, alpha * (r3 - r0)), axis=1)


def update_arm(root, arm, gates, cap=16, *, bundle=None, heads=None,
               exact='e0', alpha=1.0, metric=None):
    factors, centers = enter_arm(root, alpha)
    centers, updated, transfer, log_tau = arm_ops.advance_gaussian_arm(
        centers, arm, gates, (0, 3, 1), cap,
        bundle=bundle, heads=heads, exact=exact, metric=metric,
    )
    return leave_arm((root.shape[0], root.shape[3]), factors, centers, alpha), updated, transfer, log_tau


def update_coupled_arm(root, arm, mpos, trace_vecs, dt, cap=16, *, tdvp_cap=None,
                       krylov_dim=10, bundle=None, heads=None,
                       left_tr=None, right_tr=None, alpha=1.0):
    factors, centers = enter_arm(root, alpha)
    root_t_lefts = None
    if trace_vecs is not None and left_tr is not None and right_tr is not None:
        lr_tr = jnp.outer(left_tr, right_tr).reshape(-1)
        root_t_lefts = (factors[0].T @ lr_tr, factors[1].T @ lr_tr, None)
    t_cap = cap if tdvp_cap is None else tdvp_cap
    centers, updated, transfer, log_tau = arm_ops.advance_coupled_arm(
        centers, arm, mpos, trace_vecs, (0, 3, 1), dt, cap=cap,
        tdvp_cap=t_cap, krylov_dim=krylov_dim, bundle=bundle, heads=heads,
        root_t_lefts=root_t_lefts,
    )
    return leave_arm((root.shape[0], root.shape[3]), factors, centers, alpha), updated, transfer, log_tau


# ---------------------------------------------------------------------------
# 4. Real Arnoldi 1-site TDVP + square-root CBE + uniform-interior `lax.scan`
# ---------------------------------------------------------------------------

@jax.jit
def update_left_env(left_env, root, w_site):
    t1 = jnp.einsum('xwy,ypab->xwpab', left_env, root)
    t2 = jnp.einsum('xwpab,wvqp->xvqab', t1, w_site)
    return jnp.einsum('xqac,xvqab->cvb', root, t2)


@jax.jit
def update_right_env(right_env, root, w_site):
    t1 = jnp.einsum('ypab,zvb->ypazv', root, right_env)
    t2 = jnp.einsum('ypazv,wvqp->ywqaz', t1, w_site)
    return jnp.einsum('xqaz,ywqaz->xwy', root, t2)


def _apply_site_L(x, left_env, w_site, right_env):
    t1 = jnp.einsum('xwy,ypab->xwpab', left_env, x)
    t2 = jnp.einsum('xwpab,wvqp->xvqab', t1, w_site)
    return jnp.einsum('xvqab,zvb->xqaz', t2, right_env)


def _apply_bond_L(c, left_env, right_env):
    return jnp.einsum('xwb,zwb->xz', jnp.einsum('xwy,yb->xwb', left_env, c), right_env)


@partial(jax.jit, static_argnames=('krylov_dim',))
def evolve_site(root, left_env, w_site, right_env, dt, krylov_dim=10):
    return tdvp.arnoldi_expm(lambda x: _apply_site_L(x, left_env, w_site, right_env), root, dt, krylov_dim)


@partial(jax.jit, static_argnames=('krylov_dim',))
def evolve_bond(bond, left_env, right_env, dt, krylov_dim=10):
    return tdvp.arnoldi_expm(lambda c: _apply_bond_L(c, left_env, right_env), bond, dt, krylov_dim)


@partial(jax.jit, static_argnames=('cap', 'k_exp', 'exact'))
def expand_bond_cbe(root_l, root_r, w_l, w_r, env_l, env_r_next, cap, k_exp, site=0, exact='e0'):
    b_l, _, a_l, b_m = root_l.shape
    q_root, r_mat = split_right(root_l, cap=math.inf, exact=exact)
    q_l = q_root.reshape(b_l * 4 * a_l, q_root.shape[3])
    rows_q, b_cur = q_l.shape
    max_add = max(0, min(rows_q, cap + k_exp) - b_cur)
    if max_add == 0:
        return q_root, r_mat

    tr1 = jnp.einsum('bpaz,uvz->bpauv', root_r, env_r_next)
    tr2 = jnp.einsum('wvqp,bpauv->wbqau', w_r, tr1)
    f_r = tdvp.right_hop_factor(tr2.reshape(w_r.shape[0] * b_m, -1))
    k_add = min(max_add, f_r.shape[1])
    if k_add == 0:
        return q_root, r_mat

    tl1 = jnp.einsum('xwy,ypab->xwpab', env_l, root_l)
    tl2 = jnp.einsum('xwpab,wvqp->xqavb', tl1, w_l)
    u_exp = tdvp.orthogonal_expand(
        q_l, tl2.reshape(rows_q, w_l.shape[1] * b_m), k_add,
        jax.random.key(131 * site + 7), cand_r=f_r,
    )
    q_exp = jnp.concatenate((q_l, u_exp), axis=1).reshape(b_l, 4, a_l, b_cur + k_add)
    r_exp = jnp.pad(r_mat, ((0, k_add), (0, 0)))
    return q_exp, r_exp


@jax.jit
def _backbone_step_prep(bundle_site, head_site, arm_transfer, transfer_back):
    reading = jnp.einsum('lpak,kb->lpab', jnp.einsum('lpuk,ua->lpak', bundle_site, arm_transfer), transfer_back)
    return reading, head_site @ reading.reshape(reading.shape[0], -1)


@jax.jit
def _backbone_carry(reading, root_site):
    return jnp.einsum('lpab,qpab->lq', reading, root_site)


def _uniform_interior(roots, mpo, cap, k_exp, back_tensors=None, back_heads=None, arm_transfers=None):
    n = len(roots)
    if n < 4:
        return 0, 0
    mid = n // 2
    ref_sh = roots[mid].shape
    if ref_sh[0] != ref_sh[3] or ref_sh[0] < 2:
        return 0, 0
    ref_mpo = mpo[mid].shape
    ref_bt = None if back_tensors is None else back_tensors[mid].shape
    ref_bh = None if back_heads is None else back_heads[mid].shape
    ref_at = None if arm_transfers is None else arm_transfers[mid].shape

    def matches(s):
        if roots[s].shape != ref_sh or mpo[s].shape != ref_mpo:
            return False
        if back_tensors is not None and (
            back_tensors[s] is None or back_tensors[s].shape != ref_bt
            or back_heads[s].shape != ref_bh or arm_transfers[s].shape != ref_at
        ):
            return False
        return True

    i0, i1 = mid, mid + 1
    while i0 > 1 and matches(i0 - 1):
        i0 -= 1
    while i1 < n - 1 and matches(i1):
        i1 += 1
    min_rows = cap + max(k_exp, 2)
    while i0 < i1 and (
        roots[i0 - 1].shape[0] * 4 * roots[i0 - 1].shape[2] < min_rows
        or (i0 >= 2 and roots[i0 - 2].shape[0] * 4 * roots[i0 - 2].shape[2] < roots[i0 - 1].shape[0]
            and roots[i0 - 2].shape[0] * 4 * roots[i0 - 2].shape[2] * 4 * roots[i0 - 1].shape[2] < min_rows)
    ):
        i0 += 1
    return (0, 0) if i1 - i0 < 2 else (i0, i1)


def _sd(tree):
    return jax.tree_util.tree_map(
        lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype) if hasattr(a, 'shape') else a,
        tree,
    )


def _tdvp_substep_trace(roots, mpo, right_envs, half_dt, cap, k_exp, krylov_dim, use_cbe,
                        back_tensors, back_heads, arm_transfers, exact):
    n = len(roots)
    use_bt = back_tensors is not None and arm_transfers is not None
    i0, i1 = _uniform_interior(roots, mpo, cap, k_exp, back_tensors, back_heads, arm_transfers)
    scan_end = i1 - 1

    left_envs = [None] * (n + 1)
    left_envs[0] = jnp.ones((1, 1, 1), dtype=jnp.float64)
    q_roots = list(roots)

    def _lr_step(s, cur, next_r, w_l, w_r, env_l, env_r_next, env_r_next2, hdt):
        cur = evolve_site(cur, env_l, w_l, env_r_next, hdt, krylov_dim)
        if use_cbe and k_exp > 0:
            q_s, bond = expand_bond_cbe(
                cur, next_r, w_l, w_r, env_l, env_r_next2, cap, k_exp, s, exact=exact,
            )
        else:
            q_s, bond = split_right(cur, exact=exact)
        env_l_next = update_left_env(env_l, q_s, w_l)
        bond = evolve_bond(bond, env_l_next, env_r_next, -hdt, krylov_dim)
        return q_s, bond, env_l_next

    used_lr_scan = False
    if scan_end - i0 >= 2:
        for s in range(i0):
            q_roots[s], bond, left_envs[s + 1] = _lr_step(
                jnp.asarray(s, dtype=jnp.int64), q_roots[s], q_roots[s + 1],
                mpo[s], mpo[s + 1], left_envs[s], right_envs[s + 1], right_envs[s + 2], half_dt,
            )
            if s < i0 - 1:
                q_roots[s + 1] = absorb_left(bond, q_roots[s + 1])

        while scan_end - i0 >= 2:
            nxt_b, nxt_el = jax.eval_shape(
                lambda b_in, el_in, r_c, r_n, wl, wr, er1, er2, hdt: _lr_step(
                    jnp.asarray(i0, dtype=jnp.int64),
                    absorb_left(b_in, r_c), r_n, wl, wr, el_in, er1, er2, hdt,
                )[1:],
                *_sd((bond, left_envs[i0], q_roots[i0], q_roots[i0 + 1],
                      mpo[i0], mpo[i0 + 1], right_envs[i0 + 1], right_envs[i0 + 2], half_dt)),
            )
            if nxt_b.shape == bond.shape and nxt_el.shape == left_envs[i0].shape:
                break
            q_roots[i0], bond, left_envs[i0 + 1] = _lr_step(
                jnp.asarray(i0, dtype=jnp.int64),
                absorb_left(bond, q_roots[i0]), q_roots[i0 + 1],
                mpo[i0], mpo[i0 + 1], left_envs[i0], right_envs[i0 + 1], right_envs[i0 + 2], half_dt,
            )
            i0 += 1

        if scan_end - i0 >= 2:
            used_lr_scan = True
            r_mid = jnp.stack(q_roots[i0:scan_end])
            r_nxt = jnp.stack(q_roots[i0 + 1:scan_end + 1])
            w_mid = jnp.stack(mpo[i0:scan_end])
            w_nxt = jnp.stack(mpo[i0 + 1:scan_end + 1])
            re_1 = jnp.stack(right_envs[i0 + 1:scan_end + 1])
            re_2 = jnp.stack(right_envs[i0 + 2:scan_end + 2])
            s_ids = jnp.arange(i0, scan_end, dtype=jnp.int64)

            def lr_scan_fn(carry, data):
                b_in, el_in = carry
                r_cur, r_next, wl, wr, er1, er2, sid = data
                q_s, b_out, el_out = _lr_step(sid, absorb_left(b_in, r_cur), r_next, wl, wr, el_in, er1, er2, half_dt)
                return (b_out, el_out), (q_s, el_out)

            (bond, left_envs[scan_end]), (q_scan, el_scan) = lax.scan(
                lr_scan_fn, (bond, left_envs[i0]), (r_mid, r_nxt, w_mid, w_nxt, re_1, re_2, s_ids),
            )
            q_roots[scan_end] = absorb_left(bond, q_roots[scan_end])
            for s in range(scan_end, n - 1):
                q_roots[s], bond, left_envs[s + 1] = _lr_step(
                    jnp.asarray(s, dtype=jnp.int64), q_roots[s], q_roots[s + 1],
                    mpo[s], mpo[s + 1], left_envs[s], right_envs[s + 1], right_envs[s + 2], half_dt,
                )
                q_roots[s + 1] = absorb_left(bond, q_roots[s + 1])
            q_roots[n - 1] = evolve_site(q_roots[n - 1], left_envs[n - 1], mpo[n - 1], right_envs[n], half_dt, krylov_dim)
        else:
            q_roots[i0] = absorb_left(bond, q_roots[i0])
            for s in range(i0, n - 1):
                q_roots[s], bond, left_envs[s + 1] = _lr_step(
                    jnp.asarray(s, dtype=jnp.int64), q_roots[s], q_roots[s + 1],
                    mpo[s], mpo[s + 1], left_envs[s], right_envs[s + 1], right_envs[s + 2], half_dt,
                )
                q_roots[s + 1] = absorb_left(bond, q_roots[s + 1])
            q_roots[n - 1] = evolve_site(q_roots[n - 1], left_envs[n - 1], mpo[n - 1], right_envs[n], half_dt, krylov_dim)
    else:
        for s in range(n - 1):
            q_roots[s], bond, left_envs[s + 1] = _lr_step(
                jnp.asarray(s, dtype=jnp.int64), q_roots[s], q_roots[s + 1],
                mpo[s], mpo[s + 1], left_envs[s], right_envs[s + 1], right_envs[s + 2], half_dt,
            )
            q_roots[s + 1] = absorb_left(bond, q_roots[s + 1])
        q_roots[n - 1] = evolve_site(q_roots[n - 1], left_envs[n - 1], mpo[n - 1], right_envs[n], half_dt, krylov_dim)

    out_roots = [None] * n
    new_renvs = list(right_envs)
    transfer_back = jnp.ones((1, 1), dtype=jnp.float64) if use_bt else None

    def _rl_step(cur, el, w_s, er_next, bt_s, bh_s, at_s, tb_in, hdt):
        cur = evolve_site(cur, el, w_s, er_next, hdt, krylov_dim)
        reading, weight = _backbone_step_prep(bt_s, bh_s, at_s, tb_in) if use_bt else (None, None)
        bond, r_out = split_left(cur, cap=cap, exact=exact, weight=weight)
        tb_out = _backbone_carry(reading, r_out) if use_bt else tb_in
        er_out = update_right_env(er_next, r_out, w_s)
        bond = evolve_bond(bond, el, er_out, -hdt, krylov_dim)
        return bond, r_out, er_out, tb_out

    if not used_lr_scan:
        cur = q_roots[n - 1]
        for s in range(n - 1, 0, -1):
            bond, out_roots[s], new_renvs[s], transfer_back = _rl_step(
                cur, left_envs[s], mpo[s], new_renvs[s + 1],
                back_tensors[s] if use_bt else None,
                back_heads[s] if use_bt else None,
                arm_transfers[s] if use_bt else None,
                transfer_back, half_dt,
            )
            cur = absorb_right(q_roots[s - 1], bond)
        out_roots[0] = evolve_site(cur, left_envs[0], mpo[0], new_renvs[1], half_dt, krylov_dim)
    else:
        cur = q_roots[n - 1]
        for s in range(n - 1, scan_end - 1, -1):
            bond, out_roots[s], new_renvs[s], transfer_back = _rl_step(
                cur, left_envs[s], mpo[s], new_renvs[s + 1],
                back_tensors[s] if use_bt else None,
                back_heads[s] if use_bt else None,
                arm_transfers[s] if use_bt else None,
                transfer_back, half_dt,
            )
            if s > scan_end:
                cur = absorb_right(q_roots[s - 1], bond)

        el_mid = jnp.concatenate((left_envs[i0][None], el_scan[:-1]), axis=0)
        rl_end = scan_end
        while rl_end - i0 >= 2:
            idx_last = rl_end - 1 - i0
            s_last = rl_end - 1
            nxt_b, _, nxt_er, nxt_tb = jax.eval_shape(
                lambda b_in, q_s, el_s, w_s, er_in, bt_s, bh_s, at_s, tb_in, hdt: _rl_step(
                    absorb_right(q_s, b_in), el_s, w_s, er_in, bt_s, bh_s, at_s, tb_in, hdt,
                ),
                *_sd((
                    bond, q_scan[idx_last], el_mid[idx_last], mpo[s_last], new_renvs[rl_end],
                    back_tensors[s_last] if use_bt else None,
                    back_heads[s_last] if use_bt else None,
                    arm_transfers[s_last] if use_bt else None,
                    transfer_back, half_dt,
                )),
            )
            tb_ok = (not use_bt) or (nxt_tb.shape == transfer_back.shape)
            if nxt_b.shape == bond.shape and nxt_er.shape == new_renvs[rl_end].shape and tb_ok:
                break
            rl_end -= 1
            bond, out_roots[rl_end], new_renvs[rl_end], transfer_back = _rl_step(
                absorb_right(q_scan[idx_last], bond), el_mid[idx_last], mpo[rl_end], new_renvs[rl_end + 1],
                back_tensors[rl_end] if use_bt else None,
                back_heads[rl_end] if use_bt else None,
                arm_transfers[rl_end] if use_bt else None,
                transfer_back, half_dt,
            )

        if rl_end - i0 >= 2:
            cnt = rl_end - i0
            if use_bt:
                bt_mid = jnp.stack(back_tensors[i0:rl_end])
                bh_mid = jnp.stack(back_heads[i0:rl_end])
                at_mid = jnp.stack(arm_transfers[i0:rl_end])
            else:
                bt_mid = bh_mid = at_mid = jnp.zeros((cnt,), dtype=jnp.float64)

            def rl_scan_fn(carry, data):
                b_in, er_in, tb_in = carry
                q_s, el_s, w_s, bt_s, bh_s, at_s = data
                b_out, r_out, er_out, tb_out = _rl_step(
                    absorb_right(q_s, b_in), el_s, w_s, er_in, bt_s, bh_s, at_s, tb_in, half_dt,
                )
                return (b_out, er_out, tb_out), (r_out, er_out)

            tb_init = jnp.zeros((1,), dtype=jnp.float64) if not use_bt else transfer_back
            (bond, new_renvs[i0], tb_end), (r_scan, er_scan) = lax.scan(
                rl_scan_fn, (bond, new_renvs[rl_end], tb_init),
                (q_scan[:cnt], el_mid[:cnt], w_mid[:cnt], bt_mid, bh_mid, at_mid), reverse=True,
            )
            if use_bt:
                transfer_back = tb_end
            for k in range(cnt):
                out_roots[i0 + k], new_renvs[i0 + k] = r_scan[k], er_scan[k]
        else:
            for s in range(rl_end - 1, i0 - 1, -1):
                idx = s - i0
                bond, out_roots[s], new_renvs[s], transfer_back = _rl_step(
                    absorb_right(q_scan[idx], bond), el_mid[idx], mpo[s], new_renvs[s + 1],
                    back_tensors[s] if use_bt else None,
                    back_heads[s] if use_bt else None,
                    arm_transfers[s] if use_bt else None,
                    transfer_back, half_dt,
                )

        cur = absorb_right(q_roots[i0 - 1], bond)
        for s in range(i0 - 1, 0, -1):
            bond, out_roots[s], new_renvs[s], transfer_back = _rl_step(
                cur, left_envs[s], mpo[s], new_renvs[s + 1],
                back_tensors[s] if use_bt else None,
                back_heads[s] if use_bt else None,
                arm_transfers[s] if use_bt else None,
                transfer_back, half_dt,
            )
            cur = absorb_right(q_roots[s - 1], bond)
        out_roots[0] = evolve_site(cur, left_envs[0], mpo[0], new_renvs[1], half_dt, krylov_dim)

    return tuple(out_roots), tuple(new_renvs)


def _tdvp_core(roots, mpo, duration, center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
               back_tensors, back_heads, arm_transfers, exact):
    n = len(roots)
    roots = list(roots)
    if n == 1:
        e1 = jnp.ones((1, 1, 1), dtype=jnp.float64)
        dt_sub = jnp.asarray(duration / n_substeps, dtype=jnp.float64)
        r0, _ = lax.scan(lambda r, _: (evolve_site(r, e1, mpo[0], e1, dt_sub, krylov_dim), None), roots[0], None, length=n_substeps)
        return (r0,)

    if center > 0:
        if center == n - 1:
            i0_sh, i1_sh = _uniform_interior(roots, mpo, cap, 0)
            if i1_sh - i0_sh >= 2:
                for s in range(n - 1, i1_sh - 1, -1):
                    c_b, roots[s] = split_left(roots[s], cap=math.inf, exact=exact)
                    if s > i1_sh:
                        roots[s - 1] = absorb_right(roots[s - 1], c_b)
                while i1_sh - i0_sh >= 2:
                    nxt_c, _ = jax.eval_shape(
                        lambda c_in, r_s: split_left(absorb_right(r_s, c_in), cap=math.inf, exact=exact),
                        *_sd((c_b, roots[i1_sh - 1])),
                    )
                    if nxt_c.shape == c_b.shape:
                        break
                    i1_sh -= 1
                    roots[i1_sh] = absorb_right(roots[i1_sh], c_b)
                    c_b, roots[i1_sh] = split_left(roots[i1_sh], cap=math.inf, exact=exact)
                if i1_sh - i0_sh >= 2:
                    def _shl_scan(c_in, r_s):
                        return split_left(absorb_right(r_s, c_in), cap=math.inf, exact=exact)
                    c_b, r_sh_out = lax.scan(_shl_scan, c_b, jnp.stack(roots[i0_sh:i1_sh]), reverse=True)
                    for k in range(i1_sh - i0_sh):
                        roots[i0_sh + k] = r_sh_out[k]
                    roots[i0_sh - 1] = absorb_right(roots[i0_sh - 1], c_b)
                    for s in range(i0_sh - 1, 0, -1):
                        roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], exact=exact)
                else:
                    roots[i1_sh - 1] = absorb_right(roots[i1_sh - 1], c_b)
                    for s in range(i1_sh - 1, 0, -1):
                        roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], exact=exact)
            else:
                for s in range(n - 1, 0, -1):
                    roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], exact=exact)
        else:
            for s in range(center, 0, -1):
                roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], exact=exact)

    right_envs = [None] * (n + 1)
    right_envs[n] = jnp.ones((1, 1, 1), dtype=jnp.float64)
    i0_re, i1_re = _uniform_interior(roots, mpo, cap, 0)
    if i1_re - i0_re >= 2:
        for s in range(n - 1, i1_re - 1, -1):
            right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])
        def _re_scan(er_next, data):
            er_cur = update_right_env(er_next, data[0], data[1])
            return er_cur, er_cur
        _, re_mid = lax.scan(_re_scan, right_envs[i1_re], (jnp.stack(roots[i0_re:i1_re]), jnp.stack(mpo[i0_re:i1_re])), reverse=True)
        for k in range(i1_re - i0_re):
            right_envs[i0_re + k] = re_mid[k]
        for s in range(i0_re - 1, 0, -1):
            right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])
    else:
        for s in range(n - 1, 0, -1):
            right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])

    needs_pre = use_cbe and k_exp > 0 and any(
        roots[s].shape[3] < min(cap, roots[s].shape[0] * 4 * roots[s].shape[2], roots[s + 1].shape[3] * 4 * roots[s + 1].shape[2])
        for s in range(n - 1)
    )
    if needs_pre:
        left_env = jnp.ones((1, 1, 1), dtype=jnp.float64)
        for s in range(n - 1):
            roots[s], bond = expand_bond_cbe(
                roots[s], roots[s + 1], mpo[s], mpo[s + 1],
                left_env, right_envs[s + 2], cap, 0, jnp.asarray(s, dtype=jnp.int64), exact=exact,
            )
            left_env = update_left_env(left_env, roots[s], mpo[s])
            roots[s + 1] = absorb_left(bond, roots[s + 1])
        for s in range(n - 1, 0, -1):
            bond, roots[s] = split_left(roots[s], cap=math.inf, exact=exact)
            right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])
            roots[s - 1] = absorb_right(roots[s - 1], bond)

    half_dt = jnp.asarray(duration / (2.0 * n_substeps), dtype=jnp.float64)
    roots_t, renvs_t = tuple(roots), tuple(right_envs)
    prev_shapes = tuple(r.shape for r in roots_t)
    roots_t, renvs_t = _tdvp_substep_trace(
        roots_t, mpo, renvs_t, half_dt, cap, k_exp, krylov_dim, use_cbe,
        back_tensors, back_heads, arm_transfers, exact,
    )
    rem = n_substeps - 1
    if rem > 0 and tuple(r.shape for r in roots_t) != prev_shapes:
        prev_shapes = tuple(r.shape for r in roots_t)
        roots_t, renvs_t = _tdvp_substep_trace(
            roots_t, mpo, renvs_t, half_dt, cap, k_exp, krylov_dim, use_cbe,
            back_tensors, back_heads, arm_transfers, exact,
        )
        rem -= 1
    if rem > 0:
        if tuple(r.shape for r in roots_t) == prev_shapes:
            (roots_t, _), _ = lax.scan(
                lambda c, _: (_tdvp_substep_trace(
                    c[0], mpo, c[1], half_dt, cap, k_exp, krylov_dim, use_cbe,
                    back_tensors, back_heads, arm_transfers, exact,
                ), None),
                (roots_t, renvs_t), None, length=rem,
            )
        else:
            for _ in range(rem):
                roots_t, renvs_t = _tdvp_substep_trace(
                    roots_t, mpo, renvs_t, half_dt, cap, k_exp, krylov_dim, use_cbe,
                    back_tensors, back_heads, arm_transfers, exact,
                )
    return roots_t


@partial(jax.jit, static_argnames=('center', 'cap', 'k_exp', 'krylov_dim', 'n_substeps', 'use_cbe', 'exact'))
def _apply_tdvp_jit(roots, mpo, duration, center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
                    back_tensors, back_heads, arm_transfers, exact):
    return _tdvp_core(
        roots, mpo, duration, center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
        back_tensors, back_heads, arm_transfers, exact,
    )


def apply_tdvp(roots, mpo, duration, center, cap=16, *, k_exp=4, krylov_dim=10,
               n_substeps=1, use_cbe=True, back_bundle=None, arm_transfers=None, exact='e0'):
    use_bt = back_bundle is not None and arm_transfers is not None
    back_tensors, back_heads = back_bundle if use_bt else (None, None)
    arm_t = tuple(arm_transfers) if use_bt else None
    out = _apply_tdvp_jit(
        tuple(roots), tuple(mpo), jnp.asarray(duration, dtype=jnp.float64),
        center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
        back_tensors, back_heads, arm_t, exact,
    )
    return list(out)


def _arm_sweep_trace(r_cur, a_cur, at_cur, mpo, gates, bundles, arm_rank, back_rank, k_exp,
                     arm_exacts, back_exact, uniform_arms, alpha=1.0,
                     leg_metrics=None, back_arm_bases=None):
    n_sites = len(r_cur)
    r_list, a_list = list(r_cur), list(a_cur)
    at_list = list(at_cur) if at_cur is not None else None
    lt_list = [jnp.asarray(0.0, dtype=jnp.float64)] * n_sites
    i0_a, i1_a = (_uniform_interior(r_list, mpo, back_rank, k_exp) if uniform_arms else (0, 0))
    per_site_ex = isinstance(arm_exacts, (tuple, list))

    def _site_ex(s):
        return arm_exacts[s] if per_site_ex else arm_exacts

    def _site_lm(s):
        return None if leg_metrics is None else leg_metrics[s]

    def _site_bab(s):
        return None if back_arm_bases is None else back_arm_bases[s]

    def _site_arm(r_s, a_s, g_s, b_s, h_s, ex_s, lm_s, bab_s=None):
        if len(a_s) == 0:
            return r_s, a_s, None, jnp.asarray(0.0, dtype=jnp.float64)
        r_new, a_new, tr, lt = update_arm(
            r_s, a_s, g_s, arm_rank, bundle=b_s, heads=h_s,
            exact=ex_s, alpha=alpha, metric=lm_s,
        )
        if tr is None and bab_s is not None:
            tr = arm_ops.bundle_overlap(bab_s, a_new, a_dim=r_new.shape[2])
        return r_new, a_new, tr, lt

    can_scan = i1_a - i0_a >= 2
    if can_scan and bundles is not None:
        ref_b = tuple(x.shape for x in bundles[i0_a][0])
        ref_h = tuple(x.shape for x in bundles[i0_a][1])
        can_scan = all(
            bundles[s] is not None
            and tuple(x.shape for x in bundles[s][0]) == ref_b
            and tuple(x.shape for x in bundles[s][1]) == ref_h
            for s in range(i0_a, i1_a)
        )
    if can_scan and bundles is None and back_arm_bases is not None:
        if back_arm_bases[i0_a] is None:
            can_scan = False
        else:
            ref_bab = tuple(x.shape for x in back_arm_bases[i0_a])
            can_scan = all(
                back_arm_bases[s] is not None
                and tuple(x.shape for x in back_arm_bases[s]) == ref_bab
                for s in range(i0_a, i1_a)
            )

    if can_scan:
        for s in range(i0_a):
            if s:
                r_list[s - 1], r_list[s] = shift_right(r_list[s - 1], r_list[s], exact=back_exact)
            b_s, h_s = bundles[s] if (bundles is not None and bundles[s] is not None) else (None, None)
            r_list[s], a_list[s], tr, lt_list[s] = _site_arm(
                r_list[s], a_list[s], gates[s], b_s, h_s, _site_ex(s), _site_lm(s), _site_bab(s),
            )
            if at_list is not None and tr is not None:
                at_list[s] = tr
        r_list[i0_a - 1], c_b = split_right(r_list[i0_a - 1], exact=back_exact)
        while i1_a - i0_a >= 2:
            b_s, h_s = bundles[i0_a] if (bundles is not None and bundles[i0_a] is not None) else (None, None)
            ex_cur = _site_ex(i0_a)
            ex_dyn = ex_cur if not (ex_cur is None or isinstance(ex_cur, str)) else None
            _, nxt_c = jax.eval_shape(
                lambda c_in, r_s, a_s, g_s, b_i, h_i, ex_i, lm_i, bab_i: split_right(
                    _site_arm(
                        absorb_left(c_in, r_s), a_s, g_s, b_i, h_i,
                        ex_i if ex_dyn is not None else ex_cur, lm_i, bab_i,
                    )[0],
                    exact=back_exact,
                ),
                *_sd((c_b, r_list[i0_a], a_list[i0_a], gates[i0_a], b_s, h_s,
                      ex_dyn, _site_lm(i0_a), _site_bab(i0_a))),
            )
            if nxt_c.shape == c_b.shape:
                break
            r_cur_s, a_list[i0_a], tr, lt_list[i0_a] = _site_arm(
                absorb_left(c_b, r_list[i0_a]), a_list[i0_a], gates[i0_a],
                b_s, h_s, _site_ex(i0_a), _site_lm(i0_a), _site_bab(i0_a),
            )
            if at_list is not None and tr is not None:
                at_list[i0_a] = tr
            r_list[i0_a], c_b = split_right(r_cur_s, exact=back_exact)
            i0_a += 1

        if i1_a - i0_a >= 2:
            r_mid = jnp.stack(r_list[i0_a:i1_a])
            a_mid = tuple(jnp.stack([a_list[s][m] for s in range(i0_a, i1_a)]) for m in range(len(a_list[0])))
            g_mid = tuple(jnp.stack([gates[s][m] for s in range(i0_a, i1_a)]) for m in range(len(gates[0])))
            ex0 = _site_ex(i0_a)
            ex_is_arr = not (ex0 is None or isinstance(ex0, str))
            ex_mid = jnp.stack([_site_ex(s) for s in range(i0_a, i1_a)]) if ex_is_arr else None
            lm0 = _site_lm(i0_a)
            has_lm = lm0 is not None and not lm0.is_ortho
            s_mid = jnp.stack([_site_lm(s).to_ortho for s in range(i0_a, i1_a)]) if has_lm else None
            si_mid = jnp.stack([_site_lm(s).from_ortho for s in range(i0_a, i1_a)]) if has_lm else None
            has_iv = has_lm and lm0.init_vec is not None
            iv_mid = jnp.stack([_site_lm(s).init_vec for s in range(i0_a, i1_a)]) if has_iv else None
            if bundles is not None:
                b_mid = tuple(jnp.stack([bundles[s][0][m] for s in range(i0_a, i1_a)]) for m in range(len(bundles[i0_a][0])))
                h_mid = tuple(jnp.stack([bundles[s][1][m] for s in range(i0_a, i1_a)]) for m in range(len(bundles[i0_a][1])))
                bab_mid = None
            elif back_arm_bases is not None and at_list is not None:
                b_mid = h_mid = None
                bab_mid = tuple(jnp.stack([back_arm_bases[s][m] for s in range(i0_a, i1_a)]) for m in range(len(back_arm_bases[i0_a])))
            else:
                b_mid = h_mid = bab_mid = None

            def _arm_scan(c_in, data):
                r_s, a_s, g_s, b_s, h_s, bab_s, ex_s, s_s, si_s, iv_s = data
                lm_s = bt.LocalMetric(to_ortho=s_s, from_ortho=si_s, init_vec=(iv_s if has_iv else None)) if has_lm else None
                cur, a_new, tr, lt = _site_arm(
                    absorb_left(c_in, r_s), a_s, g_s, b_s, h_s,
                    ex_s if ex_is_arr else ex0, lm_s, bab_s,
                )
                q_s, c_out = split_right(cur, exact=back_exact)
                return c_out, (q_s, a_new, tr, lt)

            c_b, (q_mid, a_mid_new, tr_mid, lt_mid) = lax.scan(
                _arm_scan, c_b, (r_mid, a_mid, g_mid, b_mid, h_mid, bab_mid, ex_mid, s_mid, si_mid, iv_mid),
            )
            for k in range(i1_a - i0_a):
                s = i0_a + k
                r_list[s] = q_mid[k]
                a_list[s] = tuple(a_mid_new[m][k] for m in range(len(a_mid_new)))
                lt_list[s] = lt_mid[k]
                if at_list is not None and (bundles is not None or bab_mid is not None):
                    at_list[s] = tr_mid[k]
            r_list[i1_a] = absorb_left(c_b, r_list[i1_a])
            start_tail = i1_a
        else:
            r_list[i0_a] = absorb_left(c_b, r_list[i0_a])
            start_tail = i0_a
        for s in range(start_tail, n_sites):
            if s > start_tail:
                r_list[s - 1], r_list[s] = shift_right(r_list[s - 1], r_list[s], exact=back_exact)
            b_s, h_s = bundles[s] if (bundles is not None and bundles[s] is not None) else (None, None)
            r_list[s], a_list[s], tr, lt_list[s] = _site_arm(
                r_list[s], a_list[s], gates[s], b_s, h_s, _site_ex(s), _site_lm(s), _site_bab(s),
            )
            if at_list is not None and tr is not None:
                at_list[s] = tr
    else:
        for s in range(n_sites):
            if s:
                r_list[s - 1], r_list[s] = shift_right(r_list[s - 1], r_list[s], exact=back_exact)
            b_s, h_s = bundles[s] if (bundles is not None and bundles[s] is not None) else (None, None)
            r_list[s], a_list[s], tr, lt_list[s] = _site_arm(
                r_list[s], a_list[s], gates[s], b_s, h_s, _site_ex(s), _site_lm(s), _site_bab(s),
            )
            if at_list is not None and tr is not None:
                at_list[s] = tr
    return tuple(r_list), tuple(a_list), (tuple(at_list) if at_list is not None else None), tuple(lt_list)


# ---------------------------------------------------------------------------
# 5. Observability Gramians, backbone bundle, and dual/primal pass
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=('pad_bond',))
def root_grams(roots, pad_bond, phys_scale=None):
    n = len(roots)
    if phys_scale is not None:
        sc = jnp.asarray(phys_scale, dtype=roots[0].dtype)[None, :, None, None]
        cores = tuple(r * sc for r in roots)
    else:
        cores = roots
    left_env = [jnp.ones((1, 1), dtype=jnp.float64)]
    for s in range(n - 1):
        core = cores[s]
        left_env.append(jnp.einsum('apib,apid->bd', core, jnp.einsum('ac,cpid->apid', left_env[-1], core)))
    right_env = [None] * n
    right_env[-1] = jnp.ones((1, 1), dtype=jnp.float64)
    for s in range(n - 1, 0, -1):
        core = cores[s]
        right_env[s - 1] = jnp.einsum('apid,cpid->ac', jnp.einsum('apib,bd->apid', core, right_env[s]), core)
    grams, vacs = [], []
    for s in range(n):
        core = cores[s]
        b_arm = core.shape[2]
        tmp = jnp.einsum('apjb,bd->apjd', jnp.einsum('ac,cpjb->apjb', left_env[s], core), right_env[s])
        g = jnp.einsum('apid,apjd->ij', core, tmp)
        vacs.append(g[0, 0])
        grams.append(jnp.pad(g, ((0, pad_bond - b_arm), (0, pad_bond - b_arm))))
    return tuple(grams), tuple(vacs)


@jax.jit
def _backbone_left_factor_step(left_factor, site_core):
    terms, r_l, _ = left_factor.shape
    _, _, d_p, p_arm, b_r = site_core.shape
    moved = jnp.einsum('tab,tbpur->tapur', left_factor, site_core).reshape(terms, r_l * d_p * p_arm, b_r)
    _, c_next = jax.vmap(bt.qr)(moved)
    sc = jnp.linalg.norm(c_next)
    return jnp.where(sc > 0.0, c_next / jnp.where(sc > 0.0, sc, 1.0), c_next)


@partial(jax.jit, static_argnames=('cap', 'exact'))
def _compress_backbone_site(site_core, left_factor, right_overlap, site, cap, seed, exact=None):
    contracted = jnp.einsum('tlpuk,tkr->tlpur', site_core, right_overlap)
    terms, b_l, d_p, p_arm, cap_r = contracted.shape
    basis, head, ov = bt.sketch_basis(
        contracted.reshape(terms, b_l, d_p * p_arm * cap_r), None, cap,
        key=jax.random.key(seed + 31 * site), exact=exact, left_factor=left_factor,
    )
    return basis.reshape(basis.shape[0], d_p, p_arm, cap_r), head, ov


def strang_substeps(n_substeps, has_bath=True):
    """Unified `(sub_half, sub_full)` substep split shared by forward and backward Strang evolution."""
    n_sub = max(1, int(n_substeps))
    if not has_bath:
        return n_sub, n_sub
    sub_half = max(1, (n_sub + 1) // 2)
    return sub_half, 2 * sub_half


def strip_global_identity(roots, arms=None, id_vecs=None):
    """Quotient out physical global identity `I_S^{\\otimes N} \\otimes I_B^{\\otimes N}` when representable in the arm span."""
    n = len(roots)
    coords = arm_ops.arm_identity_coords(
        arms, [r.shape[2] for r in roots], id_vecs, dtype=roots[0].dtype,
    )
    if coords is None:
        return list(roots)
    v_ids, alphas = coords
    c_val = trace_frame(tuple(jnp.einsum('lpib,i->lpb', r, v) for r, v in zip(roots, v_ids)))
    if float(jnp.abs(c_val)) == 0.0:
        return list(roots)
    if n == 1:
        return [roots[0].at[0, 0, :, 0].add(-c_val * alphas[0])]
    out = []
    for s, (r, alpha) in enumerate(zip(roots, alphas)):
        bl, d_p, b_arm, br = r.shape
        if s == 0:
            ext = jnp.zeros((bl, d_p, b_arm, br + 1), dtype=r.dtype)
            ext = ext.at[:, :, :, :br].set(r).at[0, 0, :, br].set(-c_val * alpha)
        elif s == n - 1:
            ext = jnp.zeros((bl + 1, d_p, b_arm, br), dtype=r.dtype)
            ext = ext.at[:bl, :, :, :].set(r).at[bl, 0, :, 0].set(alpha)
        else:
            ext = jnp.zeros((bl + 1, d_p, b_arm, br + 1), dtype=r.dtype)
            ext = ext.at[:bl, :, :, :br].set(r).at[bl, 0, :, br].set(alpha)
        out.append(ext)
    return out


def compress_backbone(proj_roots, cap, seed=0, *, metric=None, adjoint_guide=False, exact=None):
    if metric is not None and adjoint_guide:
        proj_roots = [bt.pullback_leg(p, metric, axis=2, adjoint_guide=True) for p in proj_roots]
    n = len(proj_roots)
    terms = proj_roots[0].shape[0]
    left_factors = [jnp.ones((terms, 1, 1), dtype=proj_roots[0].dtype)]
    for s in range(n - 1):
        left_factors.append(_backbone_left_factor_step(left_factors[-1], proj_roots[s]))
    back_tensors, back_heads = [None] * n, [None] * n
    overlap = jnp.ones((terms, 1, 1), dtype=proj_roots[0].dtype)
    for s in range(n - 1, 0, -1):
        t_s, back_heads[s], overlap = _compress_backbone_site(
            proj_roots[s], left_factors[s], overlap, s, cap, seed, exact,
        )
        back_tensors[s] = (bt.pullback_leg(t_s, metric, axis=1, adjoint_guide=False)
                           if (metric is not None and not adjoint_guide) else t_s)
    return tuple(back_tensors), tuple(back_heads)


def _project_and_compress_backbone(
    root_terms, arm_overlaps, backbone_bundle_rank, n_sites, seed, adjoint_guide,
):
    bond_dims = [1] + [0] * (n_sites - 1) + [1]
    for s in range(n_sites - 1):
        bond_dims[s + 1] = max(r_t.shape[3] for r_t in root_terms[s])
    proj_roots = []
    for s in range(n_sites):
        ov_s = arm_overlaps[s]
        projected = []
        for t_idx, r_t in enumerate(root_terms[s]):
            proj = (r_t[:, :, :1, :] if ov_s is None
                    else jnp.einsum('lpib,ik->lpkb', r_t, ov_s[t_idx, :r_t.shape[2], :]))
            projected.append(jnp.pad(
                proj, ((0, bond_dims[s] - proj.shape[0]), (0, 0), (0, 0), (0, bond_dims[s + 1] - proj.shape[3])),
            ))
        root_terms[s] = None
        proj_roots.append(jnp.stack(projected, axis=0))
    return compress_backbone(
        proj_roots, backbone_bundle_rank, seed=seed,
        metric=pauli_metric(n_sites), adjoint_guide=adjoint_guide,
    )


def build_future(
    n_sites, mpo_adj, site_params, shared_bath, step_fs, *,
    degree=4, observables=None, max_lags=60, stop_tol=1e-2,
    dual_arm_rank=6, dual_back_rank=12, bundle_rank=12,
    arm_bt=True, backbone_bt=True, backbone_bundle_rank=16,
    k_exp=4, krylov_dim=10, n_substeps=1, seed=0,
    basis='bargmann', adjoint_bath=True, guide=None, custom_metric=None,
):
    dim = bath.local_dim(basis, degree)
    has_bath = site_params is not None and any(p.shape[0] > 0 for p in site_params)
    mode_counts = (
        ([site_params[0].shape[0]] * n_sites if shared_bath else [p.shape[0] for p in site_params])
        if has_bath else [0] * n_sites
    )
    if not observables:
        raise ValueError("observability='full' requires explicit non-empty `observables` for comb_pauli.")

    leg_metrics = (
        bath.metric(basis, site_params, shared_bath, degree, n_sites=n_sites, custom_metric=custom_metric)
        if has_bath else [bt.LocalMetric()] * n_sites
    )
    init_vecs = [(lm.dual_init_vec if adjoint_bath else lm.init_vec) if has_bath else None for lm in leg_metrics]
    adj_trace_vecs = [(lm.dual_trace_vec if adjoint_bath else lm.trace_vec) if has_bath else None for lm in leg_metrics]
    arm_exacts = tuple('e0' if tv is None else tv for tv in adj_trace_vecs)
    alpha_pass = 1.0 if adjoint_bath else pauli_alpha(n_sites)
    pass_metrics = None if adjoint_bath else tuple(leg_metrics)
    vac_rows = []
    for s in range(n_sites):
        m_s, lm, iv = mode_counts[s], leg_metrics[s], init_vecs[s]
        if m_s == 0 or adjoint_bath or lm.is_ortho:
            vac_rows.append(None if iv is None else iv.conj())
        else:
            s_arr, _ = arm_ops._prep_arm_metric(lm, m_s)
            g0 = (s_arr[:, :, 0] if iv is None
                  else jnp.einsum('mqp,mp->mq', s_arr, jnp.broadcast_to(jnp.asarray(iv, dtype=s_arr.dtype), (m_s, s_arr.shape[-1]))))
            vac_rows.append(jnp.einsum('mqp,mq->mp', s_arr, g0.conj()))

    if has_bath:
        raw_gates = bath.step_gates(
            basis, site_params, shared_bath, step_fs, degree,
            n_sites=n_sites, adjoint=adjoint_bath, metrics=leg_metrics,
        )
        step_gates = [tuple(g[k] for k in range(g.shape[0])) for g in raw_gates]
        site_dims = tuple(tuple(dim for _ in range(m)) for m in mode_counts)
    else:
        step_gates = site_dims = None

    with_bundles = has_bath and arm_bt
    with_backbone = backbone_bt and n_sites > 1
    need_arm_bases = has_bath and (arm_bt or with_backbone)
    terms = [([], []) if m > 0 else None for m in mode_counts] if need_arm_bases else None
    root_terms = [[] for _ in range(n_sites)] if with_backbone else None
    gram_phys_scale = (
        None if adjoint_bath
        else jnp.asarray([1.0, 1.0 / alpha_pass, 1.0 / alpha_pass, 1.0 / alpha_pass], dtype=jnp.float64) / math.sqrt(2.0)
    )

    ex_splits = [arm_ops._split_exact_arg(ex) for ex in arm_exacts]
    uniform_dual_arms = (
        has_bath and n_sites >= 4 and len(set(mode_counts)) == 1 and mode_counts[0] > 0
        and len({m for m, _ in ex_splits}) == 1
        and (ex_splits[0][0] != 'vec' or all(v.shape == ex_splits[0][1].shape for _, v in ex_splits))
        and (pass_metrics is None or all(lm.is_ortho for lm in pass_metrics)
             or all(not lm.is_ortho and lm.to_ortho.shape == pass_metrics[0].to_ortho.shape
                    and (lm.init_vec is None) == (pass_metrics[0].init_vec is None)
                    and (lm.init_vec is None or lm.init_vec.shape == pass_metrics[0].init_vec.shape)
                    for lm in pass_metrics))
    )
    sub_half, sub_full = strang_substeps(n_substeps, has_bath=has_bath)
    half_arr = jnp.asarray(0.5 * step_fs, dtype=jnp.float64)
    step_arr = jnp.asarray(step_fs, dtype=jnp.float64)
    g_bundles = guide['bundles'] if guide is not None else None
    g_back = guide['back_bundle'] if guide is not None else None
    g_back_arm_bases = (
        guide.get('back_arm_bases')
        if (guide is not None and guide.get('back_arm_bases') is not None)
        else (None if g_bundles is None else [None if b is None else b[0] for b in g_bundles])
    )
    g_back_tensors, g_back_heads = g_back if g_back is not None else (None, None)

    @jax.jit
    def _open_half_fn(r_cur, at_cur):
        return _tdvp_core(
            r_cur, mpo_adj, half_arr, 0, dual_back_rank,
            k_exp, krylov_dim, sub_half, True, g_back_tensors, g_back_heads, at_cur, 'e0',
        )

    @jax.jit
    def _lag_step_fn(r_cur, a_cur, at_cur):
        if has_bath:
            r_cur, a_cur, at_cur, _ = _arm_sweep_trace(
                r_cur, a_cur, at_cur, mpo_adj, step_gates, g_bundles,
                dual_arm_rank, dual_back_rank, k_exp,
                arm_exacts, 'e0', uniform_dual_arms, alpha=alpha_pass,
                leg_metrics=pass_metrics, back_arm_bases=g_back_arm_bases,
            )
            center = n_sites - 1
        else:
            center = 0
        r_cur = _tdvp_core(
            r_cur, mpo_adj, step_arr, center, dual_back_rank,
            k_exp, krylov_dim, sub_full, True, g_back_tensors, g_back_heads, at_cur, 'e0',
        )
        grams, vacs = root_grams(r_cur, dual_arm_rank if has_bath else 1, phys_scale=gram_phys_scale)
        if has_bath:
            lag_w = jnp.asarray(0.0, dtype=jnp.float64)
            for s in range(n_sites):
                if mode_counts[s] > 0:
                    v_u = arm_ops.contract_arm(a_cur[s], vac_rows[s])
                    g_s = grams[s]
                    tot_n2 = jnp.sum(jnp.diagonal(g_s))
                    u_n2 = jnp.vdot(v_u, g_s[:v_u.shape[0], :v_u.shape[0]] @ v_u).real
                    lag_w = lag_w + jnp.maximum(tot_n2 - u_n2, 0.0)
        else:
            lag_w = jnp.sum(jnp.stack(vacs))
        return r_cur, a_cur, at_cur, grams, lag_w

    prepped = []
    for obs0 in observables:
        obs_eff = strip_global_identity(obs0) if adjoint_bath else list(obs0)
        f0 = vacuum_frame(obs_eff)
        nrm0 = float(jnp.sqrt(jnp.maximum(inner_product_frames(f0, f0, alpha=1.0), 0.0)))
        prepped.append((obs_eff, nrm0))
    max_n = max((n for _, n in prepped), default=0.0)
    common_scale = (max_n * float(np.sqrt(sum((n / max_n) ** 2 for _, n in prepped)))) if max_n > 0.0 else 0.0

    states = []
    active_idx = []
    for idx, (obs_eff, nrm0) in enumerate(prepped):
        if common_scale == 0.0 or nrm0 <= 1e-14 * common_scale:
            continue
        arms = (
            [arm_ops.initial_arms((site_dims[s],), 1, init_vec=init_vecs[s], bond=dual_arm_rank)[0]
             for s in range(n_sites)]
            if has_bath else None
        )
        arm_dims = ([a[0].shape[0] if len(a) > 0 else 1 for a in arms] if has_bath else None)
        roots = canonicalize(
            [obs_eff[0] / common_scale] + list(obs_eff[1:]),
            cap=dual_back_rank, exact='e0', arm_dims=arm_dims,
        )
        roots_t = tuple(roots)
        arms_t = tuple(arms) if arms is not None else None
        at_t = (
            tuple(
                arm_ops.bundle_overlap(
                    g_back_arm_bases[s] if (g_back_arm_bases is not None and g_back_arm_bases[s] is not None) else None,
                    arms_t[s] if arms_t is not None else None, a_dim=roots_t[s].shape[2],
                )
                for s in range(n_sites)
            )
            if g_back is not None else None
        )
        if has_bath:
            roots_t = _open_half_fn(roots_t, at_t)
        states.append([roots_t, arms_t, at_t])
        active_idx.append(idx)

    lags_used = [0] * len(prepped)
    if states:
        lag_mems, used = [], 0
        for lag in range(max_lags):
            lag_weight = 0.0
            for st in states:
                roots_t, arms_t, at_t, grams, lag_w_j = _lag_step_fn(st[0], st[1], st[2])
                st[0], st[1], st[2] = roots_t, arms_t, at_t
                snap_roots = (
                    strip_global_identity(roots_t, arms_t, init_vecs)
                    if (with_backbone and adjoint_bath) else roots_t
                )
                for s in range(n_sites):
                    if need_arm_bases and mode_counts[s] > 0:
                        terms[s][0].append(bt.pad_chain(arms_t[s], dual_arm_rank))
                        terms[s][1].append(grams[s])
                    if with_backbone:
                        root_terms[s].append(snap_roots[s])
                if stop_tol > 0.0:
                    lag_weight += float(lag_w_j)
            used = lag + 1
            if stop_tol > 0.0:
                lag_mems.append(lag_weight)
                if bt.should_stop_lags(lag_mems, stop_tol):
                    break
        for idx in active_idx:
            lags_used[idx] = used

    has_samples = any(u > 0 for u in lags_used)
    bundles = None
    back_arm_bases = None
    arm_overlaps = [None] * n_sites
    if need_arm_bases and has_samples:
        built_bundles = []
        built_bases = []
        for s in range(n_sites):
            m = mode_counts[s]
            if m == 0:
                built_bundles.append(None)
                built_bases.append(None)
                continue
            padded_list, gram_list = terms[s]
            tensors, factors, arm_ov = bt.compress_chain(
                jnp.stack(padded_list, axis=1), jnp.stack(gram_list), bundle_rank,
                seed=seed + s, metric=leg_metrics[s], adjoint_guide=not adjoint_bath,
            )
            terms[s] = None
            t_tuple = tuple(tensors[k] for k in range(m - 1)) + (tensors[-1][:, :, :1],)
            built_bases.append(t_tuple)
            built_bundles.append((t_tuple, tuple(factors[k] for k in range(m))))
            arm_overlaps[s] = arm_ov
        if with_bundles:
            bundles = built_bundles
        if with_backbone:
            back_arm_bases = built_bases

    back_bundle = (
        _project_and_compress_backbone(
            root_terms, arm_overlaps, backbone_bundle_rank, n_sites, seed,
            adjoint_guide=not adjoint_bath,
        )
        if (with_backbone and has_samples) else None
    )

    eff_rank = max((b[0][0].shape[0] for b in bundles if b is not None), default=None) if bundles is not None else None
    info = dict(
        basis=basis, observables=len(observables), lags_used=lags_used,
        bundle_rank=eff_rank,
        arm_bt=with_bundles,
        backbone_bt=with_backbone,
        backbone_bundle_rank=backbone_bundle_rank if with_backbone else None,
    )
    return dict(bundles=bundles, back_bundle=back_bundle, back_arm_bases=back_arm_bases, info=info)


def build_coupled_future(
    n_sites, mpo, built, dt, *,
    observables=None, max_lags=30, stop_tol=1e-2,
    dual_arm_rank=8, dual_back_rank=12,
    bundle_rank=12, arm_bt=True, backbone_bt=True, backbone_bundle_rank=16,
    k_exp=4, krylov_dim=10, arm_krylov_dim=10, n_substeps=1,
    seed=0, adjoint=True, guide=None,
):
    """Run one primal or dual observability pass for coupled-bosonic-MPO arms on `comb_pauli`."""
    if not observables:
        raise ValueError("observability='full' requires explicit non-empty `observables` for comb_pauli.")
    mpos = built['adj_mpos'] if adjoint else built['mpos']
    t_vecs = built['adj_t_vecs'] if adjoint else built['t_vecs']
    init_vecs = built['e_ids'] if adjoint else built['v_vac']
    vac_rows = tuple(v / jnp.linalg.norm(v) for v in init_vecs)
    alpha_pass = 1.0 if adjoint else pauli_alpha(n_sites)

    sub_half, sub_full = strang_substeps(n_substeps, has_bath=True)
    with_back_bt = backbone_bt and n_sites > 1
    need_arm_bases = arm_bt or with_back_bt
    arm_terms = [([], []) for _ in range(n_sites)] if need_arm_bases else None
    root_terms = [[] for _ in range(n_sites)] if with_back_bt else None
    gram_phys_scale = (
        None if adjoint
        else jnp.asarray([1.0, 1.0 / alpha_pass, 1.0 / alpha_pass, 1.0 / alpha_pass], dtype=jnp.float64) / math.sqrt(2.0)
    )
    g_bundles = guide['bundles'] if guide is not None else None
    g_back = guide['back_bundle'] if guide is not None else None
    g_back_arm_bases = (
        guide.get('back_arm_bases')
        if (guide is not None and guide.get('back_arm_bases') is not None)
        else (None if g_bundles is None else [None if b is None else b[0] for b in g_bundles])
    )

    prepped = []
    for obs0 in observables:
        obs_eff = strip_global_identity(obs0) if adjoint else list(obs0)
        f0 = vacuum_frame(obs_eff)
        nrm0 = float(jnp.sqrt(jnp.maximum(inner_product_frames(f0, f0, alpha=1.0), 0.0)))
        prepped.append((obs_eff, nrm0))
    max_n = max((n for _, n in prepped), default=0.0)
    common_scale = (max_n * float(np.sqrt(sum((n / max_n) ** 2 for _, n in prepped)))) if max_n > 0.0 else 0.0

    states, active_idx = [], []
    for idx, (obs_eff, nrm0) in enumerate(prepped):
        if common_scale == 0.0 or nrm0 <= 1e-14 * common_scale:
            continue
        r_b = canonicalize(
            [obs_eff[0] / common_scale] + list(obs_eff[1:]),
            cap=dual_back_rank, exact='e0',
        )
        r_b, a_b, _ = init_coupled_arms(r_b, init_vecs)
        at_b = (
            [arm_ops.bundle_overlap(
                g_back_arm_bases[s] if (g_back_arm_bases is not None and g_back_arm_bases[s] is not None) else None,
                a_b[s], a_dim=r_b[s].shape[2],
            ) for s in range(n_sites)]
            if g_back is not None else None
        )
        r_b = apply_tdvp(
            r_b, mpo, 0.5 * dt, 0, dual_back_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_half,
            back_bundle=g_back, arm_transfers=at_b, exact='e0',
        )
        states.append([r_b, a_b, at_b])
        active_idx.append(idx)

    lags_used = [0] * len(prepped)
    if states:
        lag_mems, used = [], 0
        for lag in range(max_lags):
            lag_mem = 0.0
            for st in states:
                r_b, a_b, at_b = st
                for s in range(n_sites):
                    if s:
                        r_b[s - 1], r_b[s] = shift_right(r_b[s - 1], r_b[s], exact='e0')
                    b_t, b_h = g_bundles[s] if (g_bundles is not None and g_bundles[s] is not None) else (None, None)
                    r_b[s], a_b[s], tr, _ = update_coupled_arm(
                        r_b[s], a_b[s], mpos, t_vecs, dt,
                        cap=dual_arm_rank, tdvp_cap=dual_arm_rank, krylov_dim=arm_krylov_dim,
                        bundle=b_t, heads=b_h, alpha=alpha_pass,
                    )
                    if at_b is not None:
                        if b_t is not None:
                            at_b[s] = tr
                        else:
                            bab_s = g_back_arm_bases[s] if (g_back_arm_bases is not None and g_back_arm_bases[s] is not None) else None
                            at_b[s] = arm_ops.bundle_overlap(bab_s, a_b[s], a_dim=r_b[s].shape[2])
                r_b = apply_tdvp(
                    r_b, mpo, dt, n_sites - 1, dual_back_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_full,
                    back_bundle=g_back, arm_transfers=at_b, exact='e0',
                )
                st[0] = r_b
                if need_arm_bases or stop_tol > 0.0:
                    grams, _ = root_grams(tuple(r_b), dual_arm_rank, phys_scale=gram_phys_scale)
                    for s in range(n_sites):
                        if need_arm_bases:
                            arm_terms[s][0].append(a_b[s])
                            arm_terms[s][1].append(grams[s])
                        if stop_tol > 0.0:
                            v_u = arm_ops.contract_arm(a_b[s], vac_rows)
                            g_s = grams[s]
                            tot_n2 = float(jnp.sum(jnp.diagonal(g_s)))
                            u_n2 = float(jnp.vdot(v_u, g_s[:v_u.shape[0], :v_u.shape[0]] @ v_u).real)
                            lag_mem += max(tot_n2 - u_n2, 0.0)
                if with_back_bt:
                    snap_b = strip_global_identity(r_b, a_b, [built['e_ids']] * n_sites) if adjoint else r_b
                    for s in range(n_sites):
                        root_terms[s].append(snap_b[s])
            used = lag + 1
            if stop_tol > 0.0:
                lag_mems.append(lag_mem)
                if bt.should_stop_lags(lag_mems, stop_tol):
                    break
        for idx in active_idx:
            lags_used[idx] = used

    has_samples = any(u > 0 for u in lags_used)
    arm_bundles = None
    back_arm_bases = None
    arm_overlaps = [None] * n_sites
    if need_arm_bases and has_samples:
        built_bundles = []
        built_bases = []
        for s in range(n_sites):
            chains_s, grams_s = arm_terms[s]
            m = len(chains_s[0])
            max_b = [1] * (m + 1)
            for chain in chains_s:
                for j in range(m):
                    max_b[j] = max(max_b[j], chain[j].shape[0])
                    max_b[j + 1] = max(max_b[j + 1], chain[j].shape[2])
            padded = [
                jnp.stack([
                    jnp.pad(c[j], ((0, max_b[j] - c[j].shape[0]), (0, 0), (0, max_b[j + 1] - c[j].shape[2])))
                    for c in chains_s
                ], axis=0)
                for j in range(m)
            ]
            b0 = max_b[0]
            g_arr = jnp.stack([
                g[:b0, :b0] if g.shape[0] >= b0 else jnp.pad(g, ((0, b0 - g.shape[0]), (0, b0 - g.shape[1])))
                for g in grams_s
            ], axis=0)
            tensors, heads, ov = bt.compress_chain(
                padded, g_arr, bundle_rank, seed=seed + s, exact=True,
            )
            built_bundles.append((tensors, heads))
            built_bases.append(tensors)
            arm_overlaps[s] = ov
            arm_terms[s] = None
        if arm_bt:
            arm_bundles = built_bundles
        if with_back_bt:
            back_arm_bases = built_bases

    back_bundle = (
        _project_and_compress_backbone(
            root_terms, arm_overlaps, backbone_bundle_rank, n_sites, seed,
            adjoint_guide=not adjoint,
        )
        if (with_back_bt and has_samples) else None
    )

    eff_rank = max((b[0][0].shape[0] for b in arm_bundles if b is not None), default=None) if arm_bundles is not None else None
    info = dict(
        basis='coupled', observables=len(observables), lags_used=lags_used,
        bundle_rank=eff_rank,
        arm_bt=arm_bt, backbone_bt=with_back_bt,
        backbone_bundle_rank=backbone_bundle_rank if with_back_bt else None,
    )
    return dict(bundles=arm_bundles, back_bundle=back_bundle, back_arm_bases=back_arm_bases, info=info)
