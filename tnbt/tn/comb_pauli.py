"""General 2^N many-body spin-boson comb in trace-anchored Pauli basis B^(alpha).

Uses B^(alpha) = (I/2, sx/(2a), sy/(2a), sz/(2a)) with alpha = 1 / sqrt(max(2, N))
for primal states (||t_sys|| == 1, ||rho|| <= sqrt(e), cond(S_rel) = sqrt(N), zero 2^{N/2}
blowup at large N) paired with dual Sigma = (I, sx, sy, sz) via `pauli_metric(N)`.
Delegates all cuts to `bt.cut`, Krylov/CBE to `evolve.tdvp`, and bath arms to `tn.arm`.
"""
from functools import partial
from itertools import groupby
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from tnbt import bath, bt
from tnbt.basis import LocalMetric, evaluation_rows, pullback_leg
from tnbt.evolve import tdvp
from tnbt.observability import trajectories
from tnbt.tn import arm as arm_ops, comb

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
    """Universal `LocalMetric` `S_rel = diag(1, 1/a, 1/a, 1/a)` pairing `B^(a)` and `Sigma`."""
    alpha = pauli_alpha(n_sites)
    s_diag = jnp.asarray([1.0, 1.0 / alpha, 1.0 / alpha, 1.0 / alpha], dtype=jnp.float64)
    si_diag = jnp.asarray([1.0, alpha, alpha, alpha], dtype=jnp.float64)
    return LocalMetric(to_ortho=jnp.diag(s_diag), from_ortho=jnp.diag(si_diag), trace_vec=None)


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
            if abs(val.imag) > ea.size * np.finfo(val.dtype).eps * np.linalg.norm(out):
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


def build_exciton_mpo(hamiltonian, *, adjoint=False, tol=None):
    raw_h = np.asarray(hamiltonian)
    is_cplx = np.iscomplexobj(raw_h)
    h = raw_h.astype(np.complex128 if is_cplx else np.float64) * bath.CM_TO_RAD_FS
    n = h.shape[0]
    eye, px, py, pz, qx, qy = _OPS['eye'], _OPS['px'], _OPS['py'], _OPS['pz'], _OPS['qx'], _OPS['qy']
    ch_ops = (px, py, qx, qy)
    comp_re = (qx, qy, px, py)
    comp_im = (qy, -qx, py, -px)

    parts = [(comb.hopping_mpo_factors(h.real, tol=tol), comp_re)]
    if is_cplx and np.max(np.abs(h.imag)) > 0.0:
        parts.append((comb.hopping_mpo_factors(h.imag, tol=tol), comp_im))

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
    norm = np.linalg.norm(o_mat)
    if norm:
        o_mat /= norm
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


def reduced_frame(roots, arms, trace_vecs, log_taus=None):
    """Contract the physical trace, or its aligned first arm coordinate at a protected cut."""
    if arms is None or log_taus is not None:
        return vacuum_frame(roots, log_taus)
    return tuple(jnp.einsum('lpib,i->lpb', r, arm_ops.contract_arm(a, row))
                 for r, a, row in zip(roots, arms, evaluation_rows(trace_vecs)))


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

def _split_right_impl(a, cap=math.inf, *, exact='e0', trim_tol=0.0, full=None, budget=0):
    b_l, _, a_s, b_r = a.shape
    mat = a.reshape(b_l * 4 * a_s, b_r)
    mask = None
    if full is not None:
        arm = True if full.arm is None else full.arm
        viable = (jnp.arange(b_l) < full.parents[()])[:, None, None] & arm
        mask = jnp.broadcast_to(viable, a.shape[:-1]).ravel()
    left, right = comb.physical_frame(mat.T, mask, full, budget, lambda:
        bt.cut(mat.T, cap, exact=exact, trim_tol=trim_tol, active=True))
    q, r = right.T, left.T
    return q.reshape(b_l, 4, a_s, q.shape[1]), r


@partial(jax.jit, static_argnames=('cap', 'exact', 'budget'))
def split_right(a, cap=math.inf, *, exact='e0', full=None, budget=0):
    return _split_right_impl(a, cap, exact=exact, full=full, budget=budget)


@jax.jit
def absorb_left(c, b):
    return jnp.einsum('ab,bpcr->apcr', c, b)


@partial(jax.jit, static_argnames=('cap', 'exact'))
def shift_right(a, b, cap=math.inf, *, exact='e0'):
    q, c = split_right(a, cap=cap, exact=exact)
    return q, absorb_left(c, b)


def _split_left_impl(b, cap=math.inf, *, exact='e0', weight=None, trim_tol=0.0, full=None, budget=0):
    b_l, _, a_s, b_r = b.shape
    mat = b.reshape(b_l, 4 * a_s * b_r)
    mask = None
    if full is not None:
        arm = True if full.arm is None else full.arm[:, None]
        viable = arm & (jnp.arange(b_r) < full.parents[()])
        mask = jnp.broadcast_to(viable, b.shape[1:]).ravel()
    left, right = comb.physical_frame(mat, mask, full, budget, lambda:
        bt.cut(mat, cap, exact=exact, weight=weight, trim_tol=trim_tol, active=True))
    return left, right.reshape(right.shape[0], 4, a_s, b_r)


@partial(jax.jit, static_argnames=('cap', 'exact', 'budget'))
def split_left(b, cap=math.inf, *, exact='e0', weight=None, full=None, budget=0):
    return _split_left_impl(b, cap, exact=exact, weight=weight, full=full, budget=budget)


@jax.jit
def absorb_right(a, c):
    return jnp.einsum('apcb,bd->apcd', a, c)


@partial(jax.jit, static_argnames=('cap', 'exact'))
def shift_left(a, b, cap=math.inf, *, exact='e0', weight=None):
    c, q = split_left(b, cap=cap, exact=exact, weight=weight)
    return absorb_right(a, c), q


def canonicalize(roots, cap=math.inf, *, exact='e0', arm_dims=None, trim_tol=None):
    """Minimal-support L->R then R->L canonicalization onto `span(S, exact)` with center at site 0."""
    if trim_tol is None:
        trim_tol = max(max(r.shape) * jnp.finfo(r.dtype).eps for r in roots)
    return comb.canonicalize(
        roots,
        lambda _, a: _split_right_impl(a, exact=exact, trim_tol=trim_tol),
        lambda _, a: _split_left_impl(a, cap, exact=exact, trim_tol=trim_tol),
        absorb_left, absorb_right, arm_dims=arm_dims,
    )


def init_coupled_arms(roots, init_vecs):
    """Build unit right-orthonormal initial coupled arms, absorbing thermal norms into `roots[0]`."""
    units, norms = zip(*(bt.unit_norm(v) for v in init_vecs))
    site_log_norm = jnp.log(jnp.stack(norms)).sum()
    arm = tuple(u[None, :, None] for u in units)
    roots = list(roots)
    roots[0] = roots[0] * jnp.exp(len(roots) * site_log_norm)
    return roots, [arm] * len(roots), [-site_log_norm] * len(roots)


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


@partial(jax.jit, static_argnames=('krylov_dim',))
def evolve_site(root, left_env, w_site, right_env, dt, krylov_dim=10):
    """Apply the local exponential. Reuse a partial MPO contraction when it saves work."""
    left, physical, _, right = root.shape
    wl, wr = w_site.shape[:2]
    visits = min(krylov_dim, root.size)
    vectors = visits * root.size
    # Multiply-add counts for keeping all factors or contracting W with one environment.
    direct = vectors * (left * wl + wl * wr * physical + right * wr)
    fold_left = left**2 * w_site.size + vectors * wr * (left * physical + right)
    fold_right = right**2 * w_site.size + vectors * wl * (left + right * physical)
    if direct <= min(fold_left, fold_right):
        def action(x):
            y = jnp.einsum('xwy,ypab->xwpab', left_env, x)
            y = jnp.einsum('xwpab,wvqp->xvqab', y, w_site)
            return jnp.einsum('xvqab,zvb->xqaz', y, right_env)
    elif fold_left <= fold_right:
        operator = jnp.einsum('xwy,wvqp->xyvqp', left_env, w_site)
        def action(x):
            y = jnp.einsum('xyvqp,ypab->xvqab', operator, x)
            return jnp.einsum('xvqab,zvb->xqaz', y, right_env)
    else:
        operator = jnp.einsum('wvqp,zvb->wqpzb', w_site, right_env)
        def action(x):
            y = jnp.einsum('ypab,wqpzb->ywqaz', x, operator)
            return jnp.einsum('xwy,ywqaz->xqaz', left_env, y)
    return tdvp.arnoldi_expm(action, root, dt, krylov_dim)


@partial(jax.jit, static_argnames=('krylov_dim',))
def evolve_bond(bond, left_env, right_env, dt, krylov_dim=10):
    """Reuse the effective bond generator when forming it amortizes over Krylov vectors."""
    l, r = bond.shape
    w = left_env.shape[1]
    visits = min(krylov_dim, bond.size)
    if bond.size * (w + visits) < visits * w * (l + r):
        generator = jnp.einsum('xwy,zwb->xzyb', left_env, right_env).reshape(bond.size, bond.size)
        def action(x):
            return (generator @ x.ravel()).reshape(x.shape)
    else:
        def action(x):
            y = jnp.einsum('xwy,yb->xwb', left_env, x)
            return jnp.einsum('xwb,zwb->xz', y, right_env)
    return tdvp.arnoldi_expm(action, bond, dt, krylov_dim)


@partial(jax.jit, static_argnames=('cap', 'k_exp', 'exact'))
def expand_bond_cbe(root_l, root_r, w_l, w_r, env_l, env_r_next, cap, k_exp, site=0,
                    exact='e0', selected=None):
    b_l, _, a_l, b_m = root_l.shape
    q_root, center = selected if selected is not None else split_right(root_l, exact=exact)
    q = q_root.reshape(b_l * 4 * a_l, q_root.shape[-1])

    def generator():
        local = root_l if selected is None else (q @ center).reshape(root_l.shape)
        right = jnp.einsum('bpaz,uvz->bpauv', root_r, env_r_next)
        right = jnp.einsum('wvqp,bpauv->wbqau', w_r, right)
        right = tdvp.right_hop_factor(right.reshape(w_r.shape[0] * b_m, -1))
        left = jnp.einsum('xwy,ypab->xwpab', env_l, local)
        left = jnp.einsum('xwpab,wvqp->xqavb', left, w_l)
        return left.reshape(q.shape[0], -1), right

    q, center = tdvp.expand_frame(q, center, generator, cap + k_exp, jax.random.key(131 * site + 7))
    return q.reshape(b_l, 4, a_l, q.shape[-1]), center


@jax.jit
def _backbone_step_prep(bundle_site, head_site, arm_transfer, transfer_back):
    reading = jnp.einsum('lpak,kb->lpab', jnp.einsum('lpuk,ua->lpak', bundle_site, arm_transfer), transfer_back)
    return reading, head_site @ reading.reshape(reading.shape[0], -1)


@jax.jit
def _backbone_carry(reading, root_site):
    return jnp.einsum('lpab,qpab->lq', reading, root_site)


def _tdvp_core(roots, mpo, duration, center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
               back_tensors, back_heads, arm_transfers, exact, arm_support=None, right_trial=False):
    """Bind dense MPO contractions to the shared one-site sweep.

    Online isometries use the Euclidean norm of the scaled Pauli coefficients.
    For a product of weight w this weights its physical coefficient by alpha**w.
    Training marginals instead use the physical Hilbert–Schmidt inner product.
    right_trial certifies a previous return to site zero with the same MPO,
    arm coordinates and rank budget. Such a suffix is ready for the next step.
    """
    n = len(roots)
    weighted = back_tensors is not None
    expand = use_cbe and k_exp > 0
    widths = tuple(r.shape[2] for r in roots)
    sides = (comb.physical_sides(widths, arm_support, (), cap, local_dim=4)
             if expand else (({}, {}),) * n)
    sites = tuple(
        (jnp.asarray(i), w, mpo[i + 1] if i + 1 < n else None,
         mpo[i - 1] if i else None,
         (back_tensors[i], back_heads[i], arm_transfers[i]) if weighted else None,
         sides[i][0].get(()), sides[i][1].get(()))
        for i, w in enumerate(mpo)
    )
    edge = jnp.ones((1, 1, 1), dtype=roots[0].dtype)

    def split(site, left, right, env_left, env_right, extra, selected=None):
        i, w, w_next, _, _, complete, _ = site
        if complete is None:
            return expand_bond_cbe(left, right, w, w_next, env_left, env_right, cap, extra, i, exact=exact, selected=selected)
        if complete.certain:
            return split_right(left, exact=exact, full=complete, budget=cap)
        shape = left.shape
        def partial_cut():
            q, c = expand_bond_cbe(left, right, w, w_next, env_left, env_right, cap, extra, i, exact=exact, selected=selected)
            return c.T, q.reshape(-1,q.shape[-1]).T
        mask = jnp.broadcast_to(
            (jnp.arange(shape[0]) < complete.parents[()])[:,None,None] & complete.arm,
            shape[:-1],
        ).ravel()
        c, q = comb.physical_frame(left.reshape(-1,shape[-1]).T, mask, complete, cap, partial_cut)
        return q.T.reshape(*shape[:-1], q.shape[0]), c.T

    def expand_left(site, left, right, env_left, env_right, selected=None):
        i, w, _, w_prev, _, _, full = site
        reflected = (n - i, w.swapaxes(0, 1), w_prev.swapaxes(0, 1), None, None, full, None)
        iso, bond = split(reflected, right.swapaxes(0, 3), left.swapaxes(0, 3),
                          env_right, env_left, 0, selected)
        return bond.T, iso.swapaxes(0, 3)

    def enrich_left(site, left, right, bond, iso, env_left, env_right):
        return expand_left(site, left, right, env_left, env_right, (iso.swapaxes(0, 3), bond.T))

    def transport_left(site, left, right):
        bond, iso = split_left(right, exact=exact, full=site[6], budget=cap)
        return absorb_right(left, bond), iso

    def transport_right(site, left, right):
        iso, bond = split_right(left, exact=exact, full=site[5], budget=cap)
        return iso, absorb_left(bond, right)

    return tuple(tdvp.sweep_1site(
        roots, duration, center, n_substeps=n_substeps, sites=sites, empty_env=lambda: edge,
        shift_left_fn=transport_left,
        update_left_env_fn=lambda s, e, r: update_left_env(e, r, s[1]),
        update_right_env_fn=lambda s, e, r: update_right_env(e, r, s[1]),
        evolve_site_fn=lambda s, r, el, er, dt: evolve_site(r, el, s[1], er, dt, krylov_dim),
        evolve_bond_fn=lambda _, b, el, er, dt: evolve_bond(b, el, er, dt, krylov_dim),
        split_or_expand_right_fn=(partial(split, extra=k_exp) if expand
                                  else lambda _, l, r, el, er: split_right(l, exact=exact)),
        split_left_fn=lambda s, r, w: split_left(r, cap=cap, exact=exact, weight=w, full=s[6], budget=cap),
        absorb_left_fn=absorb_left, absorb_right_fn=absorb_right,
        init_back_carry_fn=(lambda: edge[:, 0, :]) if weighted else None,
        prep_weight_fn=(lambda s, carry: _backbone_step_prep(*s[4], carry)) if weighted else None,
        carry_back_fn=_backbone_carry,
        shift_right_fn=transport_right,
        pre_expand_left_fn=expand_left if expand and not right_trial else None,
        enrich_left_fn=enrich_left if expand else None,
    ))


_apply_tdvp_jit = jax.jit(
    _tdvp_core,
    static_argnames=('center', 'cap', 'k_exp', 'krylov_dim', 'n_substeps', 'use_cbe', 'exact', 'right_trial'),
)


def apply_tdvp(roots, mpo, duration, center, cap=16, *, k_exp=4, krylov_dim=10,
               n_substeps=1, use_cbe=True, back_bundle=None, arm_transfers=None, exact='e0', arm_support=None, right_trial=False):
    tensors, heads = back_bundle if back_bundle is not None else (None, None)
    return list(_apply_tdvp_jit(
        tuple(roots), tuple(mpo), jnp.asarray(duration, dtype=roots[0].dtype),
        center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
        tensors, heads, arm_transfers, exact, arm_support, right_trial,
    ))


def _arm_sweep_trace(roots, arms, transfers, gates, bundles, arm_rank, arm_exacts, back_exact, *, alpha=1.0,
                     leg_metrics=None, back_arm_bases=None):
    """Advance each Gaussian arm at the moving center. Exit at the last root."""
    n = len(roots)
    exacts = arm_exacts if isinstance(arm_exacts, (list, tuple)) else (arm_exacts,) * n
    modes, vectors = zip(*(arm_ops._split_exact_arg(exact) for exact in exacts))
    data = tuple(
        (arms[i], gates[i], bundles[i] if bundles is not None else None, vectors[i],
         leg_metrics[i] if leg_metrics is not None else None,
         back_arm_bases[i] if back_arm_bases is not None and
         (bundles is None or bundles[i] is None) else None,
         transfers[i] if transfers is not None else None)
        for i in range(n)
    )

    def advance(root, record, mode):
        arm, gate, weight, vector, metric, basis, overlap = record
        if not arm:
            return root, (arm, overlap, jnp.zeros((), dtype=root.dtype))
        exact = 'e0' if mode == 'e0' else vector
        bundle, heads = weight if weight is not None else (basis, None)
        root, arm, overlap, scale = update_arm(
            root, arm, gate, arm_rank, bundle=bundle, heads=heads,
            exact=exact, alpha=alpha, metric=metric,
        )
        return root, (arm, overlap, scale)

    # The constraint kind is static. Its covector and the complete prepared
    # metric are ordinary PyTrees scanned together with the site tensors.
    center = roots[0]
    prefix, frames = [], []
    for mode, indices in groupby(range(n - 1), key=modes.__getitem__):
        def move(cur, pair):
            record, right = pair
            cur, frame = advance(cur, record, mode)
            iso, right = shift_right(cur, right, exact=back_exact)
            return right, (iso, frame)
        center, run = tdvp.sweep_sites(
            move, center, ((data[i], roots[i + 1]) for i in indices), scan=True,
        )
        for root, frame in run:
            prefix.append(root)
            frames.append(frame)
    final, frame = advance(center, data[-1], modes[-1])
    new_arms, overlaps, scales = zip(*frames, frame)
    return (*prefix, final), new_arms, overlaps if transfers is not None else None, scales


# ---------------------------------------------------------------------------
# 5. Observability Gramians, backbone bundle, and dual/primal pass
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=('pad_bond', 'primal'))
def root_grams(roots, pad_bond, *, primal=False):
    """Trace out the system in physical HS coordinates around each bath arm.

    An observable arrives in physical Pauli coordinates. A primal state uses
    the scaled Pauli basis. Its HS expansion has one factor S/√2 per site.
    """
    n = len(roots)
    if primal:
        scale = pauli_metric(n).to_ortho.diagonal() / math.sqrt(2.)
        cores = tuple(r * scale[None, :, None, None] for r in roots)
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
        proj_roots = [pullback_leg(p, metric, axis=2, adjoint_guide=True) for p in proj_roots]
    terms = proj_roots[0].shape[0]
    edge = jnp.ones((terms, 1, 1), dtype=proj_roots[0].dtype)
    def select(core, left, right, site):
        tensor, head, overlap = _compress_backbone_site(core, left, right, site, cap, seed, exact)
        return pullback_leg(tensor, metric if not adjoint_guide else None, axis=1), head, overlap
    return comb.compress_backbone(proj_roots, edge, edge, _backbone_left_factor_step, select)


def _project_and_compress_backbone(
    root_terms, arm_overlaps, backbone_bundle_rank, n_sites, seed, adjoint_guide,
):
    bond_dims = [1] + [0] * (n_sites - 1) + [1]
    for s in range(n_sites - 1):
        bond_dims[s + 1] = max(r_t.shape[3] for r_t in root_terms[s])
    proj_roots = []
    for s in range(n_sites):
        ov_s = arm_overlaps[s]
        projected = [comb.project_root(root, ov_s, i, bond_dims[s], bond_dims[s + 1])
                     for i, root in enumerate(root_terms[s])]
        root_terms[s] = None
        proj_roots.append(jnp.stack(projected, axis=0))
    return compress_backbone(
        proj_roots, backbone_bundle_rank, seed=seed,
        metric=pauli_metric(n_sites), adjoint_guide=adjoint_guide,
    )


def normalized_ensemble(observables, adjoint):
    """Quotient the conserved identity and apply one scale to the whole ensemble."""
    prepped = []
    for obs0 in observables:
        obs_eff = strip_global_identity(obs0) if adjoint else list(obs0)
        f0 = vacuum_frame(obs_eff)
        nrm0 = float(jnp.sqrt(jnp.maximum(inner_product_frames(f0, f0, alpha=1.0), 0.0)))
        prepped.append((obs_eff, nrm0))
    common_scale = math.hypot(*(n for _, n in prepped))
    return [(index, [roots[0] / common_scale, *roots[1:]])
            for index, (roots, norm) in enumerate(prepped) if norm > 0.]


def _train_pauli(states, active_idx, advance, n_sites, *, arm_bt, backbone_bt, strip,
                 observables, max_lags, stop_tol, bundle_rank, backbone_bundle_rank,
                 seed, adjoint, basis, metrics, compress_arm, frame):
    samples = trajectories(states, advance, max_lags=max_lags, stop_tol=stop_tol)
    fut = comb.fit_samples(samples, n_sites, bundle_rank, partial(_project_and_compress_backbone,
        backbone_bundle_rank=backbone_bundle_rank, n_sites=n_sites, seed=seed, adjoint_guide=not adjoint),
        arm_bt=arm_bt, backbone_bt=backbone_bt, strip=strip, metrics=metrics,
        primal=not adjoint, compress_arm=compress_arm, seed=seed)
    fut['frame'] = frame
    used = fut['sample_count'] // len(states) if states else 0
    lags_used = [0] * len(observables)
    for idx in active_idx:
        lags_used[idx] = used
    fut['info'] = dict(basis=basis, observables=len(observables), lags_used=lags_used,
                       arm_bt=arm_bt, backbone_bt=backbone_bt,
                       bundle_rank=fut['bundle_rank'],
                       backbone_bundle_rank=backbone_bundle_rank if backbone_bt else None)
    return fut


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
        if has_bath else [LocalMetric()] * n_sites
    )
    init_vecs = [(lm.dual_init_vec if adjoint_bath else lm.init_vec) if has_bath else None for lm in leg_metrics]
    adj_trace_vecs = [(lm.dual_trace_vec if adjoint_bath else lm.trace_vec) if has_bath else None for lm in leg_metrics]
    arm_exacts = tuple('e0' if tv is None else tv for tv in adj_trace_vecs)
    alpha_pass = 1.0 if adjoint_bath else pauli_alpha(n_sites)
    pass_metrics = None if adjoint_bath else tuple(leg_metrics)
    vac_frames = comb.vacuum_frames(leg_metrics, mode_counts, adjoint_bath)
    if has_bath:
        raw_gates = bath.step_gates(
            basis, site_params, shared_bath, step_fs, degree,
            n_sites=n_sites, adjoint=adjoint_bath, metrics=leg_metrics,
        )
        step_gates = [tuple(g[k] for k in range(g.shape[0])) for g in raw_gates]
        site_dims = tuple(tuple(dim for _ in range(m)) for m in mode_counts)
    else:
        step_gates = site_dims = None

    with_backbone = backbone_bt and n_sites > 1


    sub_half, sub_full = strang_substeps(n_substeps, has_bath=has_bath)
    half_arr = jnp.asarray(0.5 * step_fs, dtype=jnp.float64)
    step_arr = jnp.asarray(step_fs, dtype=jnp.float64)
    g_bundles = guide['bundles'] if guide is not None else None
    g_back = guide['back_bundle'] if guide is not None else None
    g_back_arm_bases = guide.get('back_arm_bases') if guide is not None else None
    g_back_tensors, g_back_heads = g_back if g_back is not None else (None, None)

    @jax.jit
    def _open_half_fn(r_cur, a_cur, at_cur):
        return _tdvp_core(
            r_cur, mpo_adj, half_arr, 0, dual_back_rank,
            k_exp, krylov_dim, sub_half, True, g_back_tensors, g_back_heads, at_cur, 'e0', comb.arm_support(a_cur),
        )

    @jax.jit
    def _lag_step_fn(r_cur, a_cur, at_cur):
        if has_bath:
            r_cur, a_cur, at_cur, _ = _arm_sweep_trace(
                r_cur, a_cur, at_cur, step_gates, g_bundles, dual_arm_rank,
                arm_exacts, 'e0', alpha=alpha_pass,
                leg_metrics=pass_metrics, back_arm_bases=g_back_arm_bases,
            )
            center = n_sites - 1
        else:
            center = 0
        r_cur = _tdvp_core(
            r_cur, mpo_adj, step_arr, center, dual_back_rank,
            k_exp, krylov_dim, sub_full, True, g_back_tensors, g_back_heads, at_cur, 'e0', comb.arm_support(a_cur),
        )
        grams, vacs = root_grams(r_cur, dual_arm_rank if has_bath else 1, primal=not adjoint_bath)
        if stop_tol <= 0:
            lag_w = 0.
        elif has_bath:
            lag_w = comb.memory_weight(a_cur, grams, vac_frames)
        else:
            lag_w = sum(vacs)
        return (r_cur, a_cur, at_cur), grams, lag_w

    states, active_idx = [], []
    for idx, obs_eff in normalized_ensemble(observables, adjoint_bath):
        arms = (
            [arm_ops.product_arm(site_dims[s], init_vecs[s], dual_arm_rank)
             for s in range(n_sites)]
            if has_bath else None
        )
        arm_dims = ([a[0].shape[0] if len(a) > 0 else 1 for a in arms] if has_bath else None)
        roots = canonicalize(
            obs_eff,
            cap=dual_back_rank, exact='e0', arm_dims=arm_dims,
        )
        roots_t = tuple(roots)
        arms_t = tuple(arms) if arms is not None else None
        overlaps = comb.initial_overlaps(guide, arms_t)
        at_t = tuple(overlaps) if overlaps is not None else None
        if has_bath:
            roots_t = _open_half_fn(roots_t, arms_t, at_t)
        states.append([roots_t, arms_t, at_t])
        active_idx.append(idx)

    return _train_pauli(states, active_idx, _lag_step_fn, n_sites, arm_bt=has_bath and arm_bt, backbone_bt=with_backbone,
                        strip=partial(strip_global_identity, id_vecs=init_vecs) if adjoint_bath else None, observables=observables,
                        max_lags=max_lags, stop_tol=stop_tol, bundle_rank=bundle_rank,
                        backbone_bundle_rank=backbone_bundle_rank, seed=seed, adjoint=adjoint_bath,
                        basis=basis, metrics=leg_metrics, compress_arm=comb.compress_gaussian_arm,
                        frame=('pauli', basis, site_dims or ((),) * n_sites, tuple(leg_metrics) if has_bath else ()))


def sweep_coupled_arms(roots, arms, transfers, mpos, trace_vecs, duration, *, arm_rank,
                       branch_rank, krylov_dim, alpha, guide, exact, global_trace):
    """Sweep from root zero to the last site in the coupled MPO representation.

    The physical state carries its global trace through each center. An
    observable carries the branch functionals of its adjoint generator.
    """
    sites = len(roots)
    right = [None] * sites
    left = None
    if global_trace:
        left = right[-1] = jnp.ones((1,), dtype=roots[0].dtype)
        for s in range(sites - 1, 0, -1):
            right[s - 1] = roots[s][:, 0, 0, :] @ right[s]
    bundles = guide['bundles'] if guide is not None else None
    scale = []
    for s in range(sites):
        if s:
            roots[s - 1], roots[s] = shift_right(roots[s - 1], roots[s], exact=exact)
            if global_trace:
                left = left @ roots[s - 1][:, 0, 0, :]
        basis, head = bundles[s] if bundles is not None else (None, None)
        roots[s], arms[s], overlap, log_tau = update_coupled_arm(
            roots[s], arms[s], mpos, trace_vecs, duration, cap=arm_rank, tdvp_cap=branch_rank,
            krylov_dim=krylov_dim, bundle=basis, heads=head, left_tr=left, right_tr=right[s], alpha=alpha,
        )
        if transfers is not None:
            transfers[s] = (overlap if basis is not None else
                            arm_ops.bundle_overlap(guide['back_arm_bases'][s], arms[s]))
        scale.append(log_tau)
    return scale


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

    g_back = guide['back_bundle'] if guide is not None else None

    states, active_idx = [], []
    for idx, obs_eff in normalized_ensemble(observables, adjoint):
        r_b = canonicalize(
            obs_eff,
            cap=dual_back_rank, exact='e0',
        )
        r_b, a_b, _ = init_coupled_arms(r_b, init_vecs)
        at_b = comb.initial_overlaps(guide, a_b)
        r_b = apply_tdvp(
            r_b, mpo, 0.5 * dt, 0, dual_back_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_half,
            back_bundle=g_back, arm_transfers=at_b, exact='e0', arm_support=comb.arm_support(a_b),
        )
        states.append([r_b, a_b, at_b])
        active_idx.append(idx)


    def advance(r_b, a_b, at_b):
        sweep_coupled_arms(r_b, a_b, at_b, mpos, t_vecs, dt, arm_rank=dual_arm_rank,
                           branch_rank=dual_arm_rank, krylov_dim=arm_krylov_dim, alpha=alpha_pass,
                           guide=guide, exact='e0', global_trace=not adjoint)
        r_b = apply_tdvp(
            r_b, mpo, dt, n_sites - 1, dual_back_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_full,
            back_bundle=g_back, arm_transfers=at_b, exact='e0', arm_support=comb.arm_support(a_b),
        )
        grams, _ = root_grams(tuple(r_b), dual_arm_rank, primal=not adjoint)
        signal = comb.memory_weight(a_b, grams, [(vac_rows, None)] * n_sites) if stop_tol > 0 else 0.
        return (r_b, a_b, at_b), grams, signal

    return _train_pauli(states, active_idx, advance, n_sites, arm_bt=arm_bt, backbone_bt=with_back_bt,
                        strip=partial(strip_global_identity, id_vecs=[built['e_ids']] * n_sites) if adjoint else None, observables=observables,
                        max_lags=max_lags, stop_tol=stop_tol, bundle_rank=bundle_rank,
                        backbone_bundle_rank=backbone_bundle_rank, seed=seed, adjoint=adjoint,
                        basis='coupled', metrics=(), compress_arm=comb.compress_coupled_arm,
                        frame=('pauli', 'coupled', (built['dims'],) * n_sites, built['t_vecs']))
