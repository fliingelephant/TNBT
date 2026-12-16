"""General 2^N many-body spin-boson comb in trace-anchored Pauli coordinates.

Public primal tensors store a**w times the moment of each weight-w Pauli
string. The forward MPS evolves in gamma**w coordinates. Adjoint observables
and pilot marginals use physical Pauli coordinates.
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
from tnbt.observability import provenance, quadrature, sampling_info, trajectories
from tnbt.tn import arm as arm_ops, comb

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


# ---------------------------------------------------------------------------
# 1. Trace-anchored Pauli B^(alpha) basis, LocalMetric, and MPO builders
# ---------------------------------------------------------------------------

def _real_dtype(*values):
    """Real Pauli coefficient precision of the supplied physical parameters."""
    types = (np.asarray(x).dtype if isinstance(x, (list, tuple)) else x
             for x in values if x is not None)
    return np.empty((), dtype=jnp.result_type(*types, 0.)).real.dtype


def _pauli_matrices(dtype=complex):
    dtype = np.result_type(dtype, 1j)
    i2 = np.eye(2, dtype=dtype)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=dtype)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=dtype)
    return (i2, sx, sy, sz)


def pauli_alpha(n_sites):
    """Storage scale of the public primal state, forward MPO and readout frame."""
    return 1.0 / math.sqrt(max(2, int(n_sites)))


def evolution_gamma(n_sites, gamma):
    """Per-traceless-site weight of the electronic MPS evolution norm."""
    if gamma is None:
        return 1.0 / math.sqrt(max(2, n_sites))
    value = np.asarray(gamma)
    if value.ndim != 0 or value.dtype.kind not in 'fiu' or not np.isfinite(value) or value <= 0:
        raise ValueError('gamma must be a positive finite real scalar.')
    return float(value)


def pauli_metric(n_sites, dtype=float, *, scale=None):
    """Map scaled primal coefficients to physical moments for HS guide fitting."""
    alpha = pauli_alpha(n_sites) if scale is None else scale
    s_diag = jnp.asarray([1.0, 1.0 / alpha, 1.0 / alpha, 1.0 / alpha], dtype=dtype)
    si_diag = jnp.asarray([1.0, alpha, alpha, alpha], dtype=dtype)
    return LocalMetric(to_ortho=jnp.diag(s_diag), from_ortho=jnp.diag(si_diag), trace_vec=None)


def _apply_pauli_scale(w, alpha):
    scale = np.asarray([1., alpha, alpha, alpha], dtype=w.dtype)
    return w * (scale[:, None] / scale[None, :])


def superop_matrix(fn, dtype=float):
    basis = tuple(m * _INV_SQRT2 for m in _pauli_matrices(dtype))
    mat = np.zeros((4, 4), dtype=dtype)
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
    ne_dn = sm @ sp
    px = superop_matrix(lambda r: -0.5j * (sx @ r - r @ sx))
    py = superop_matrix(lambda r: -0.5j * (sy @ r - r @ sy))
    pz = superop_matrix(lambda r: -0.5j * (sz @ r - r @ sz))
    qx = superop_matrix(lambda r: 0.5 * (sx @ r + r @ sx))
    qy = superop_matrix(lambda r: 0.5 * (sy @ r + r @ sy))
    qz = superop_matrix(lambda r: 0.5 * (sz @ r + r @ sz))
    diss = superop_matrix(lambda r: sm @ r @ sp - 0.5 * (ne @ r + r @ ne))
    pump = superop_matrix(lambda r: sp @ r @ sm - 0.5 * (ne_dn @ r + r @ ne_dn))
    deph = superop_matrix(lambda r: 0.5 * (sz @ r @ sz - r))
    return dict(eye=np.eye(4, dtype=np.float64), px=px, py=py, pz=pz, qx=qx, qy=qy, qz=qz, diss=diss, pump=pump, deph=deph)


_OPS = _single_site_building_blocks()


def build_superradiance_mpo(n_sites, gamma_coll, *, detunings=None, gamma_loc=0.0,
                            gamma_deph=0.0, drive_x=None, j_coll=0.0, adjoint=False):
    dtype = _real_dtype(gamma_coll, detunings, gamma_loc, gamma_deph, drive_x, j_coll)
    eye, px, py, pz, qx, qy, diss, deph = (
        _OPS[k].astype(dtype, copy=False) for k in ('eye', 'px', 'py', 'pz', 'qx', 'qy', 'diss', 'deph'))
    det, g_loc, g_dep, drv = (
        np.broadcast_to(np.asarray(v, dtype=dtype), (n_sites,))
        for v in (0. if detunings is None else detunings, gamma_loc, gamma_deph, 0. if drive_x is None else drive_x))
    gamma_coll, j2 = (np.asarray(v, dtype=dtype) for v in (gamma_coll, j_coll))
    g2 = 0.5 * gamma_coll
    r1, r2 = g2 * (qx + 2.0 * py) + j2 * qy, g2 * (-qy + 2.0 * px) + j2 * qx
    r3, r4 = g2 * py + j2 * px, -g2 * px + j2 * py
    alpha = pauli_alpha(n_sites)
    sites = []
    for s in range(n_sites):
        m_loc = det[s] * pz + drv[s] * px + (gamma_coll + g_loc[s]) * diss + g_dep[s] * deph
        if n_sites == 1:
            w = m_loc[None, None, :, :]
        elif s == 0:
            w = np.zeros((1, 6, 4, 4), dtype=dtype)
            w[0, 0], w[0, 1], w[0, 2], w[0, 3], w[0, 4], w[0, 5] = eye, py, px, qx, qy, m_loc
        elif s == n_sites - 1:
            w = np.zeros((6, 1, 4, 4), dtype=dtype)
            w[0, 0], w[1, 0], w[2, 0], w[3, 0], w[4, 0], w[5, 0] = m_loc, r1, r2, r3, r4, eye
        else:
            w = np.zeros((6, 6, 4, 4), dtype=dtype)
            w[0, 0], w[0, 1], w[0, 2], w[0, 3], w[0, 4], w[0, 5] = eye, py, px, qx, qy, m_loc
            w[1, 1] = w[2, 2] = w[3, 3] = w[4, 4] = w[5, 5] = eye
            w[1, 5], w[2, 5], w[3, 5], w[4, 5] = r1, r2, r3, r4
        w = np.swapaxes(w, 2, 3) if adjoint else _apply_pauli_scale(w, alpha)
        sites.append(jnp.asarray(w))
    return tuple(sites)


def build_ising_mpo(n_sites, j_zz, delta_x, *, h_z=0.0, gamma_deph=0.0, adjoint=False):
    dtype = _real_dtype(j_zz, delta_x, h_z, gamma_deph)
    eye, px, pz, qz, deph = (_OPS[k].astype(dtype, copy=False) for k in ('eye', 'px', 'pz', 'qz', 'deph'))
    js = np.broadcast_to(np.asarray(j_zz, dtype=dtype), (n_sites - 1,))
    dx, hz, gd = (np.broadcast_to(np.asarray(v, dtype=dtype), (n_sites,)) for v in (delta_x, h_z, gamma_deph))
    alpha = pauli_alpha(n_sites)
    sites = []
    for s in range(n_sites):
        m_loc = -2.0 * dx[s] * px - 2.0 * hz[s] * pz + gd[s] * deph
        if n_sites == 1:
            w = m_loc[None, None, :, :]
        elif s == 0:
            w = np.zeros((1, 4, 4, 4), dtype=dtype)
            w[0, 0], w[0, 1], w[0, 2], w[0, 3] = eye, qz, pz, m_loc
        elif s == n_sites - 1:
            w = np.zeros((4, 1, 4, 4), dtype=dtype)
            w[0, 0], w[1, 0], w[2, 0], w[3, 0] = m_loc, -2.0 * js[s - 1] * pz, -2.0 * js[s - 1] * qz, eye
        else:
            w = np.zeros((4, 4, 4, 4), dtype=dtype)
            w[0, 0], w[0, 1], w[0, 2], w[0, 3] = eye, qz, pz, m_loc
            w[1, 3], w[2, 3], w[3, 3] = -2.0 * js[s - 1] * pz, -2.0 * js[s - 1] * qz, eye
        w = np.swapaxes(w, 2, 3) if adjoint else _apply_pauli_scale(w, alpha)
        sites.append(jnp.asarray(w))
    return tuple(sites)


def build_xyz_mpo(
    n_sites,
    *,
    j_x=0.0,
    j_y=0.0,
    j_z=0.0,
    h_x=0.0,
    h_y=0.0,
    h_z=0.0,
    gamma_down=0.0,
    gamma_up=0.0,
    gamma_deph=0.0,
    adjoint=False,
):
    """Exact Pauli-MPO Liouvillian for 1D XYZ spin chain with fields and local Lindblad channels.

    H = sum_{j=1}^{N-1} (J_{x,j} X_j X_{j+1} + J_{y,j} Y_j Y_{j+1} + J_{z,j} Z_j Z_{j+1})
        + sum_{j=1}^N (h_{x,j} X_j + h_{y,j} Y_j + h_{z,j} Z_j),
    D(rho) = sum_j [gamma_down_j D_{sigma^-_j} + gamma_up_j D_{sigma^+_j} + gamma_deph_j D_{Z_j/sqrt(2)}].
    """
    dtype = _real_dtype(j_x, j_y, j_z, h_x, h_y, h_z, gamma_down, gamma_up, gamma_deph)
    eye, px, py, pz, qx, qy, qz, diss, pump, deph = (
        _OPS[k].astype(dtype, copy=False)
        for k in ('eye', 'px', 'py', 'pz', 'qx', 'qy', 'qz', 'diss', 'pump', 'deph')
    )
    nb = max(0, n_sites - 1)
    jx, jy, jz = (np.broadcast_to(np.asarray(v, dtype=dtype), (nb,)) for v in (j_x, j_y, j_z))
    hx, hy, hz, gd, gu, gp = (
        np.broadcast_to(np.asarray(v, dtype=dtype), (n_sites,))
        for v in (h_x, h_y, h_z, gamma_down, gamma_up, gamma_deph)
    )
    active = [(arr, q_op, p_op) for arr, q_op, p_op in ((jx, qx, px), (jy, qy, py), (jz, qz, pz)) if np.any(arr != 0.0)]
    d_mpo = 2 + 2 * len(active)
    alpha = pauli_alpha(n_sites)
    sites = []
    for s in range(n_sites):
        m_loc = (
            2.0 * (hx[s] * px + hy[s] * py + hz[s] * pz)
            + gd[s] * diss + gu[s] * pump + gp[s] * deph
        )
        if n_sites == 1:
            w = m_loc[None, None, :, :]
        elif s == 0:
            w = np.zeros((1, d_mpo, 4, 4), dtype=dtype)
            w[0, 0], w[0, d_mpo - 1] = eye, m_loc
            for a, (_, q_op, p_op) in enumerate(active):
                w[0, 1 + 2 * a], w[0, 2 + 2 * a] = q_op, p_op
        elif s == n_sites - 1:
            w = np.zeros((d_mpo, 1, 4, 4), dtype=dtype)
            w[0, 0], w[d_mpo - 1, 0] = m_loc, eye
            for a, (arr, q_op, p_op) in enumerate(active):
                w[1 + 2 * a, 0], w[2 + 2 * a, 0] = 2.0 * arr[s - 1] * p_op, 2.0 * arr[s - 1] * q_op
        else:
            w = np.zeros((d_mpo, d_mpo, 4, 4), dtype=dtype)
            w[0, 0], w[0, d_mpo - 1], w[d_mpo - 1, d_mpo - 1] = eye, m_loc, eye
            for a, (arr, q_op, p_op) in enumerate(active):
                w[0, 1 + 2 * a], w[0, 2 + 2 * a] = q_op, p_op
                w[1 + 2 * a, d_mpo - 1] = 2.0 * arr[s - 1] * p_op
                w[2 + 2 * a, d_mpo - 1] = 2.0 * arr[s - 1] * q_op
        w = np.swapaxes(w, 2, 3) if adjoint else _apply_pauli_scale(w, alpha)
        sites.append(jnp.asarray(w))
    return tuple(sites)


def build_exciton_mpo(hamiltonian, *, adjoint=False, tol=None):
    raw_h = np.asarray(hamiltonian)
    is_cplx = np.iscomplexobj(raw_h)
    dtype = _real_dtype(raw_h)
    h = raw_h.astype(np.result_type(dtype, raw_h.dtype), copy=False) * bath.CM_TO_RAD_FS
    n = h.shape[0]
    eye, px, py, pz, qx, qy = (_OPS[k].astype(dtype, copy=False) for k in ('eye', 'px', 'py', 'pz', 'qx', 'qy'))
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
            w = np.zeros((1, 2 + rr_tot, 4, 4), dtype=dtype)
            w[0, 0], w[0, 1 + rr_tot] = eye, m_loc
            off_r = 1
            for factors, _ in parts:
                _, rr, start, _, _ = factors[s]
                for op in ch_ops:
                    for k in range(rr):
                        w[0, off_r + k] = start[0, k] * op
                    off_r += rr
        elif s == n - 1:
            w = np.zeros((2 + rl_tot, 1, 4, 4), dtype=dtype)
            w[0, 0], w[1 + rl_tot, 0] = m_loc, eye
            off_l = 1
            for factors, comp_ops in parts:
                rl, _, _, _, finish = factors[s]
                for op in comp_ops:
                    for k in range(rl):
                        w[off_l + k, 0] = finish[k, 0] * op
                    off_l += rl
        else:
            w = np.zeros((2 + rl_tot, 2 + rr_tot, 4, 4), dtype=dtype)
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
        sites.append(jnp.asarray(w))
    return tuple(sites)


# ---------------------------------------------------------------------------
# 2. Initial states, observables, and O(N B^2) readouts
# ---------------------------------------------------------------------------

def _single_exciton_automaton(mat, v_bg, v_e, v_x, v_y):
    n = mat.shape[0]
    dtype = _real_dtype(mat)
    v_bg, v_e, v_x, v_y = (np.asarray(v, dtype=dtype) for v in (v_bg, v_e, v_x, v_y))
    if n == 1:
        return [jnp.asarray((mat[0, 0].real * v_e).reshape(1, 4, 1, 1))]
    roots = []
    for s in range(n):
        b_l = 1 if s == 0 else (2 + 2 * s)
        b_r = 1 if s == n - 1 else (2 + 2 * (s + 1))
        done_l, done_r = b_l - 1, b_r - 1
        t = np.zeros((b_l, 4, 1, b_r), dtype=dtype)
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
        roots.append(jnp.asarray(t))
    return canonicalize(roots, exact='e0')


def single_exciton_roots(rho0):
    rho = np.asarray(rho0)
    alpha = pauli_alpha(rho.shape[0])
    return _single_exciton_automaton(
        rho,
        np.array([1.0, 0.0, 0.0, -alpha]), np.array([1.0, 0.0, 0.0, alpha]),
        np.array([0.0, 2.0 * alpha, 0.0, 0.0]), np.array([0.0, 0.0, 2.0 * alpha, 0.0]),
    )


def single_exciton_observable_roots(n_sites, seed=0, *, dtype=float):
    rng = np.random.default_rng(int(seed))
    a = (rng.normal(size=(n_sites, n_sites)) + 1j * rng.normal(size=(n_sites, n_sites))).astype(
        np.result_type(dtype, 1j), copy=False)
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
    dtype = _real_dtype(*local_rhos)
    paulis = _pauli_matrices(dtype)
    scales = np.array([1.0, alpha, alpha, alpha], dtype=dtype)
    roots = []
    for rho in local_rhos:
        rho = np.asarray(rho)
        vec = scales * np.asarray([np.trace(p @ rho).real for p in paulis], dtype=dtype)
        roots.append(jnp.asarray(vec.reshape(1, 4, 1, 1)))
    return roots


def all_excited_roots(n_sites, *, dtype=float):
    return all_polarized_roots(n_sites, dtype=dtype)


def all_polarized_roots(n_sites, axis='z', sign=+1, *, dtype=float):
    component = ('x', 'y', 'z').index(axis) + 1
    vec = np.zeros(4, dtype=dtype)
    vec[0] = 1.
    vec[component] = pauli_alpha(n_sites) * (1. if sign >= 0 else -1.)
    return [jnp.asarray(vec).reshape(1, 4, 1, 1)] * n_sites


def all_infinite_temp_roots(n_sites, *, dtype=float):
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=dtype)
    return [jnp.asarray(vec).reshape(1, 4, 1, 1)] * n_sites


def local_pauli_roots(n_sites, site, axis='z', *, dtype=float):
    """Exact bond-dim-1 local Pauli observable `sigma^axis_site` in physical dual coordinates."""
    component = ('i', 'x', 'y', 'z').index(axis)
    v_id = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=dtype).reshape(1, 4, 1, 1)
    v_op = jnp.zeros((4,), dtype=dtype).at[component].set(1.0).reshape(1, 4, 1, 1)
    return [v_op if s == site else v_id for s in range(n_sites)]


def spin_current_roots(n_sites, bond, *, dtype=float):
    """Exact bond-dim-2 spin current observable `2 (X_b Y_{b+1} - Y_b X_{b+1})` in dual coordinates."""
    v_id = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=dtype).reshape(1, 4, 1, 1)
    left = np.zeros((1, 4, 1, 2), dtype=dtype)
    left[0, 1, 0, 0], left[0, 2, 0, 1] = 2.0, -2.0
    right = np.zeros((2, 4, 1, 1), dtype=dtype)
    right[0, 2, 0, 0], right[1, 1, 0, 0] = 1.0, 1.0
    out = [v_id] * n_sites
    out[bond] = jnp.asarray(left)
    out[bond + 1] = jnp.asarray(right)
    return out


def sum_local_observable_roots(n_sites, local_op, weights=None):
    dtype = _real_dtype(local_op, weights)
    op = np.asarray(local_op)
    v_op = np.array([0.5 * np.trace(sa @ op).real for sa in _pauli_matrices(dtype)], dtype=dtype)
    v_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=dtype)
    ws = np.ones(n_sites, dtype=dtype) if weights is None else np.asarray(weights, dtype=dtype)
    if n_sites == 1:
        return [jnp.asarray((ws[0] * v_op).reshape(1, 4, 1, 1))]
    roots = []
    for s in range(n_sites):
        if s == 0:
            t = np.zeros((1, 4, 1, 2), dtype=dtype)
            t[0, :, 0, 0], t[0, :, 0, 1] = v_id, ws[s] * v_op
        elif s == n_sites - 1:
            t = np.zeros((2, 4, 1, 1), dtype=dtype)
            t[0, :, 0, 0], t[1, :, 0, 0] = ws[s] * v_op, v_id
        else:
            t = np.zeros((2, 4, 1, 2), dtype=dtype)
            t[0, :, 0, 0], t[0, :, 0, 1], t[1, :, 0, 1] = v_id, ws[s] * v_op, v_id
        roots.append(jnp.asarray(t))
    return roots


def excitation_number_roots(n_sites, weights=None):
    return sum_local_observable_roots(n_sites, np.diag(np.array([1., 0.], dtype=_real_dtype(weights))), weights)


def sum_sz_roots(n_sites, weights=None):
    return sum_local_observable_roots(n_sites, np.diag(np.array([1., -1.], dtype=_real_dtype(weights))), weights)


def collective_intensity_roots(n_sites, *, dtype=float):
    v_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=dtype)
    v_ne = np.array([0.5, 0.0, 0.0, 0.5], dtype=dtype)
    v_sx = np.array([0.0, 1.0, 0.0, 0.0], dtype=dtype)
    v_sy = np.array([0.0, 0.0, 1.0, 0.0], dtype=dtype)
    if n_sites == 1:
        return [jnp.asarray(v_ne.reshape(1, 4, 1, 1))]
    roots = []
    for s in range(n_sites):
        if s == 0:
            t = np.zeros((1, 4, 1, 4), dtype=dtype)
            t[0, :, 0, 0], t[0, :, 0, 1], t[0, :, 0, 2], t[0, :, 0, 3] = v_id, v_sx, v_sy, v_ne
        elif s == n_sites - 1:
            t = np.zeros((4, 4, 1, 1), dtype=dtype)
            t[0, :, 0, 0], t[1, :, 0, 0], t[2, :, 0, 0], t[3, :, 0, 0] = v_ne, 0.5 * v_sx, 0.5 * v_sy, v_id
        else:
            t = np.zeros((4, 4, 1, 4), dtype=dtype)
            t[0, :, 0, 0], t[0, :, 0, 1], t[0, :, 0, 2], t[0, :, 0, 3] = v_id, v_sx, v_sy, v_ne
            t[1, :, 0, 1], t[2, :, 0, 2], t[3, :, 0, 3] = v_id, v_id, v_id
            t[1, :, 0, 3], t[2, :, 0, 3] = 0.5 * v_sx, 0.5 * v_sy
        roots.append(jnp.asarray(t))
    return roots


def nn_sz_sz_roots(n_sites, *, dtype=float):
    v_id, v_sz = np.eye(4, dtype=dtype)[[0, 3]]
    if n_sites <= 1:
        return [jnp.zeros((1, 4, 1, 1), dtype=dtype)]
    roots = []
    for s in range(n_sites):
        if s == 0:
            t = np.zeros((1, 4, 1, 3), dtype=dtype)
            t[0, :, 0, 0], t[0, :, 0, 1] = v_id, v_sz
        elif s == n_sites - 1:
            t = np.zeros((3, 4, 1, 1), dtype=dtype)
            t[1, :, 0, 0], t[2, :, 0, 0] = v_sz, v_id
        else:
            t = np.zeros((3, 4, 1, 3), dtype=dtype)
            t[0, :, 0, 0], t[0, :, 0, 1], t[1, :, 0, 2], t[2, :, 0, 2] = v_id, v_sz, v_sz, v_id
        roots.append(jnp.asarray(t))
    return roots


@jax.jit
def vacuum_frame(roots, log_taus=None):
    if log_taus is None:
        return tuple(r[:, :, 0, :] for r in roots)
    return tuple(r[:, :, 0, :] * jnp.exp(lt) for r, lt in zip(roots, log_taus))


def reduced_frame(roots, arms, trace_vecs, log_taus=None, *, to_storage=None):
    """Contract the bath trace and return electronic cores in the readout coordinates."""
    if arms is None or log_taus is not None:
        frame = vacuum_frame(roots, log_taus)
    else:
        frame = tuple(jnp.einsum('lpib,i->lpb', r, arm_ops.contract_arm(a, row))
                      for r, a, row in zip(roots, arms, evaluation_rows(trace_vecs)))
    return frame if to_storage is None else tuple(core * to_storage for core in frame)


@jax.jit
def trace_frame(frame):
    v = jnp.ones((1,), dtype=frame[0].dtype)
    for c in frame:
        v = v @ c[:, 0, :]
    return v[0]


@jax.jit
def _inner_product_weighted(frame_a, frame_b, weight):
    env = jnp.ones((1, 1), dtype=weight.dtype)
    for ca, cb in zip(frame_a, frame_b):
        tmp = jnp.einsum('ab,bpq->apq', env, cb)
        env = jnp.einsum('apx,apq->xq', ca * weight[None, :, None], tmp)
    return env[0, 0]


def inner_product_frames(frame_a, frame_b, alpha=None):
    a = pauli_alpha(len(frame_a)) if alpha is None else alpha
    weight = jnp.asarray([1., 1. / a, 1. / a, 1. / a], dtype=jnp.result_type(frame_a[0], frame_b[0]))
    return _inner_product_weighted(frame_a, frame_b, weight)


def _readout_channels(frame):
    """Electronic Pauli transfer matrices and identity-channel environments at every cut."""
    width = max(max(c.shape[0], c.shape[2]) for c in frame)
    packed = jnp.stack([jnp.pad(c, ((0, width-c.shape[0]), (0, 0), (0, width-c.shape[2])))
                        for c in frame])
    identity, x, y, z = jnp.moveaxis(packed, 2, 0)
    scale = 1.0 / pauli_alpha(len(frame))
    left = comb.prefixes(identity)
    right = comb.prefixes(identity.swapaxes(1, 2), reverse=True)
    trace = left[-1] @ identity[-1, :, 0]
    return identity, x * scale, y * scale, z * scale, left, right, trace


@jax.jit
def observe_single_exciton(frame):
    identity, x, y, z, left, right, trace = _readout_channels(frame)
    pop = 0.5 * jnp.einsum('si,sij,sj->s', left, identity + z, right)
    starts = jnp.einsum('si,sij->sj', left, 0.5 * (x - 1j * y))
    ends = jnp.einsum('sij,sj->si', 0.5 * (x + 1j * y), right)
    upper = comb.coherences(starts, identity, ends)
    return trace, jnp.diag(pop) + upper + upper.conj().T


@jax.jit
def observe_superradiance(frame):
    identity, x, y, z, left, right, trace = _readout_channels(frame)
    pops = 0.5 * jnp.einsum('si,sij,sj->s', left, identity + z, right)
    spin = jnp.stack((x, y), axis=1)

    def pairs(acc, local):
        transfer, ops, prefix, suffix = local
        # Each row carries all earlier insertions of the same Pauli operator.
        pair = jnp.einsum('pa,pab,b->', acc, ops, suffix)
        return acc @ transfer + jnp.einsum('a,pab->pb', prefix, ops), pair

    edge = jnp.zeros((2, left.shape[1]), dtype=left.dtype)
    _, pair_terms = lax.scan(pairs, edge, (identity, spin, left, right))
    n_ex = pops.sum()
    return trace, pops, n_ex, n_ex + 0.5 * pair_terms.sum()


@jax.jit
def observe_ising(frame):
    identity, x, _, z, left, right, trace = _readout_channels(frame)
    z_left = jnp.einsum('si,sij->sj', left, z)
    z_right = jnp.einsum('sij,sj->si', z, right)
    sz = jnp.einsum('si,si->s', z_left, right)
    sx = jnp.einsum('si,sij,sj->s', left, x, right)
    zz_nn = jnp.einsum('si,si->', z_left[:-1], z_right[1:]) / max(1, len(frame) - 1)
    c = len(frame) // 2

    def after(v, data):
        matrix, end = data
        return v @ matrix, v @ end

    def before(v, data):
        matrix, start = data
        return matrix @ v, start @ v

    _, first = lax.scan(before, z_right[c], (identity[:c], z_left[:c]), reverse=True)
    _, last = lax.scan(after, z_left[c], (identity[c + 1:], z_right[c + 1:]))
    return trace, sz, sx, sz.mean(), zz_nn, jnp.concatenate((first, trace[None], last))


@jax.jit
def observe_xyz(frame):
    identity, x, y, z, left, right, trace = _readout_channels(frame)
    x_left = jnp.einsum('si,sij->sj', left, x)
    y_left = jnp.einsum('si,sij->sj', left, y)
    z_left = jnp.einsum('si,sij->sj', left, z)
    x_right = jnp.einsum('sij,sj->si', x, right)
    y_right = jnp.einsum('sij,sj->si', y, right)
    z_right = jnp.einsum('sij,sj->si', z, right)
    sx = jnp.einsum('si,si->s', x_left, right)
    sy = jnp.einsum('si,si->s', y_left, right)
    sz = jnp.einsum('si,si->s', z_left, right)
    xx_nn = jnp.einsum('si,si->s', x_left[:-1], x_right[1:])
    spin_current = 2.0 * (
        jnp.einsum('si,si->s', x_left[:-1], y_right[1:])
        - jnp.einsum('si,si->s', y_left[:-1], x_right[1:])
    )
    return trace, sx, sy, sz, xx_nn, spin_current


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
    def factor():
        if exact == 'action':
            return bt._cut_anchored(mat.T, jnp.ones(1, dtype=mat.dtype), cap,
                                    active=True, trace_stride=mat.shape[0], trim_tol=trim_tol)[:2]
        return bt._cut(mat.T, cap, exact=exact, trim_tol=trim_tol, active=True)
    left, right = comb.physical_frame(mat.T, mask, full, budget, factor)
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
    def factor():
        if exact == 'action':
            return bt._cut_anchored(mat, jnp.ones(1, dtype=mat.dtype), cap, weight=weight,
                                    active=True, trace_stride=mat.shape[1], trim_tol=trim_tol)[:2]
        return bt._cut(mat, cap, exact=exact, weight=weight, trim_tol=trim_tol, active=True)
    left, right = comb.physical_frame(mat, mask, full, budget, factor)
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


def update_coupled_arm(root, arm, branch_step, trace_vecs, cap=16, *, tdvp_cap=None,
                       krylov_dim=10, bundle=None, heads=None,
                       left_tr=None, right_tr=None, alpha=1.0):
    factors, centers = enter_arm(root, alpha)
    root_t_lefts = None
    if trace_vecs is not None and left_tr is not None and right_tr is not None:
        lr_tr = jnp.outer(left_tr, right_tr).reshape(-1)
        root_t_lefts = (factors[0].T @ lr_tr, factors[1].T @ lr_tr, None)
    t_cap = cap if tdvp_cap is None else tdvp_cap
    centers, updated, transfer, log_tau = arm_ops.advance_coupled_arm(
        centers, arm, branch_step, trace_vecs, (0, 3, 1), cap=cap,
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


@partial(jax.jit, static_argnames=('krylov_dim', 'conserve_trace'))
def evolve_site(root, left_env, w_site, right_env, dt, krylov_dim=10, conserve_trace=False):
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
    # Both canonical environments pin the product trace in their first coordinate.
    velocity = (lambda x: action(x).at[(0,) * x.ndim].set(0)) if conserve_trace else action
    return tdvp.arnoldi_expm(velocity, root, dt, krylov_dim, conserve=conserve_trace)


@partial(jax.jit, static_argnames=('krylov_dim', 'conserve_trace'))
def evolve_bond(bond, left_env, right_env, dt, krylov_dim=10, conserve_trace=False):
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
    # Both canonical environments pin the product trace in their first coordinate.
    velocity = (lambda x: action(x).at[(0,) * x.ndim].set(0)) if conserve_trace else action
    return tdvp.arnoldi_expm(velocity, bond, dt, krylov_dim, conserve=conserve_trace)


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

    sample = partial(jax.random.normal, jax.random.key(131 * site + 7))
    q, center = tdvp.expand_frame(q, center, generator, cap + k_exp, sample)
    return q.reshape(b_l, 4, a_l, q.shape[-1]), center


@jax.jit
def _backbone_step_prep(bundle_site, head_site, arm_transfer, transfer_back):
    reading = jnp.einsum('lpak,kb->lpab', jnp.einsum('lpuk,ua->lpak', bundle_site, arm_transfer), transfer_back)
    return reading, head_site @ reading.reshape(reading.shape[0], -1)


@jax.jit
def _backbone_carry(reading, root_site):
    return jnp.einsum('lpab,qpab->lq', reading, root_site)


def _tdvp_core(roots, mpo, duration, center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
               back_tensors, back_heads, arm_transfers, exact, arm_support=None, right_trial=False, conserve_trace=False):
    """Bind dense MPO contractions to the shared one-site sweep.

    Online isometries use the Euclidean norm of the evolution coordinates.
    For a string of weight w this weights its physical moment by gamma**w.
    Training marginals instead use the physical Hilbert–Schmidt inner product.
    right_trial certifies a previous return to site zero with the same MPO,
    arm coordinates and rank budget. Such a suffix is ready for the next step.
    """
    dtype = jnp.result_type(*jax.tree.leaves((roots, mpo, back_tensors, back_heads, arm_transfers)), 0.)
    roots = tuple(jnp.asarray(r, dtype=dtype) for r in roots)
    duration = jnp.asarray(duration, dtype=dtype)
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

    def split(site, left, right, env_left, env_right, extra, select=None):
        i, w, w_next, _, _, complete, _ = site
        shape = left.shape

        def truncate():
            return expand_bond_cbe(left, right, w, w_next, env_left, env_right, cap, extra, i,
                                   exact=exact, selected=select() if select is not None else None)

        if complete is None:
            return truncate()

        def packed():
            q, c = truncate()
            return c.T, q.reshape(-1, q.shape[-1]).T

        arm = True if complete.arm is None else complete.arm
        parent = (jnp.arange(shape[0]) < complete.parents[()])[:, None, None]
        mask = jnp.broadcast_to(parent & arm, shape[:-1]).ravel()
        c, q = comb.physical_frame(left.reshape(-1, shape[-1]).T, mask, complete, cap, packed)
        return q.T.reshape(*shape[:-1], q.shape[0]), c.T

    def expand_left(site, left, right, env_left, env_right, select=None):
        i, w, _, w_prev, _, _, full = site
        reflected = (n - i, w.swapaxes(0, 1), w_prev.swapaxes(0, 1), None, None, full, None)
        iso, bond = split(reflected, right.swapaxes(0, 3), left.swapaxes(0, 3),
                          env_right, env_left, 0, select)
        return bond.T, iso.swapaxes(0, 3)

    def return_cut(site, left, right, weight, env_left, env_right):
        if not expand:
            return split_left(right, cap=cap, exact=exact, weight=weight)

        def select():
            # The BT rows act on the original suffix. Reflect only its selected factors.
            bond, iso = split_left(right, cap=cap, exact=exact, weight=weight)
            return iso.swapaxes(0, 3), bond.T
        return expand_left(site, left, right, env_left, env_right, select)

    def transport_left(site, left, right):
        bond, iso = split_left(right, exact=exact, full=site[6], budget=cap)
        return absorb_right(left, bond), iso

    def transport_right(site, left, right):
        iso, bond = split_right(left, exact=exact, full=site[5], budget=cap)
        return iso, absorb_left(bond, right)

    return tuple(tdvp.make_1site_sweep(
        shift_left_fn=transport_left,
        update_left_env_fn=lambda s, e, r: update_left_env(e, r, s[1]),
        update_right_env_fn=lambda s, e, r: update_right_env(e, r, s[1]),
        evolve_site_fn=lambda s, r, el, er, dt: evolve_site(r, el, s[1], er, dt, krylov_dim, conserve_trace),
        evolve_bond_fn=lambda _, b, el, er, dt: evolve_bond(b, el, er, dt, krylov_dim, conserve_trace),
        split_or_expand_right_fn=(partial(split, extra=k_exp) if expand
                                  else lambda _, l, r, el, er: split_right(l, exact=exact)),
        return_cut_fn=return_cut,
        absorb_left_fn=absorb_left, absorb_right_fn=absorb_right,
        prep_weight_fn=(lambda s, carry, _: _backbone_step_prep(*s[4], carry)) if weighted else None,
        carry_back_fn=_backbone_carry,
        shift_right_fn=transport_right,
        pre_expand_left_fn=expand_left if expand and not right_trial else None,
    )(roots, duration, center, n_substeps=n_substeps, sites=sites, edge=edge,
      transfer=edge[:, 0, :] if weighted else None))


_apply_tdvp_jit = jax.jit(
    _tdvp_core,
    static_argnames=('center', 'cap', 'k_exp', 'krylov_dim', 'n_substeps', 'use_cbe', 'exact', 'right_trial', 'conserve_trace'),
)


def apply_tdvp(roots, mpo, duration, center, cap=16, *, k_exp=4, krylov_dim=10,
               n_substeps=1, use_cbe=True, back_bundle=None, arm_transfers=None, exact='e0', arm_support=None, right_trial=False,
               conserve_trace=False):
    tensors, heads = back_bundle if back_bundle is not None else (None, None)
    return list(_apply_tdvp_jit(
        tuple(roots), tuple(mpo), duration,
        center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
        tensors, heads, arm_transfers, exact, arm_support, right_trial, conserve_trace,
    ))


def _arm_sweep_trace(roots, arms, transfers, gates, bundles, arm_rank, arm_exacts, back_exact, *, alpha=1.0,
                     leg_metrics=None, back_arm_bases=None):
    """Advance each Gaussian arm at the moving center. Exit at the last root."""
    n = len(roots)
    exacts = arm_exacts if isinstance(arm_exacts, (list, tuple)) else (arm_exacts,) * n
    modes, vectors = zip(*(arm_ops._split_exact_arg(exact) for exact in exacts))
    return _gaussian_arm_sweep(tuple(roots), arms, transfers, gates, bundles, arm_rank, modes, vectors,
                               back_exact, alpha, leg_metrics, back_arm_bases)


@partial(jax.jit, static_argnames=('arm_rank', 'modes', 'back_exact'))
def _gaussian_arm_sweep(roots, arms, transfers, gates, bundles, arm_rank, modes, vectors,
                        back_exact, alpha, leg_metrics, back_arm_bases):
    n = len(roots)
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
def root_grams(roots, pad_bond, *, primal=False, gamma=None):
    """Trace out the system in physical HS coordinates around each bath arm.

    An observable arrives in physical Pauli coordinates. A primal state uses
    the scaled Pauli basis. Its HS expansion has one factor S/√2 per site.
    """
    n = len(roots)
    if primal:
        scale = pauli_metric(n, roots[0].dtype, scale=gamma).to_ortho.diagonal() / math.sqrt(2.)
        cores = tuple(r * scale[None, :, None, None] for r in roots)
    else:
        cores = roots
    edge = jnp.ones((1, 1), dtype=roots[0].dtype)
    left_env = [edge]
    for s in range(n - 1):
        core = cores[s]
        left_env.append(jnp.einsum('apib,apid->bd', core, jnp.einsum('ac,cpid->apid', left_env[-1], core)))
    right_env = [None] * n
    right_env[-1] = edge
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
    c_next = jax.vmap(bt.qr_r)(moved)
    return bt.unit_factors(c_next)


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


def compress_backbone(proj_roots, cap, seed=0, *, metric=None, adjoint_guide=False, exact=True):
    if metric is not None and adjoint_guide:
        proj_roots = [pullback_leg(p, metric, axis=2, adjoint_guide=True) for p in proj_roots]
    terms = proj_roots[0].shape[0]
    edge = jnp.ones((terms, 1, 1), dtype=proj_roots[0].dtype)
    def select(core, left, right, site):
        tensor, head, overlap = _compress_backbone_site(core, left, right, site, cap, seed, exact)
        return pullback_leg(tensor, metric if not adjoint_guide else None, axis=1), head, overlap
    return comb.compress_backbone(proj_roots, edge, edge, _backbone_left_factor_step, select)


def _project_and_compress_backbone(
    root_terms, arm_overlaps, backbone_bundle_rank, n_sites, seed, adjoint_guide, gamma=None,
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
        metric=pauli_metric(n_sites, proj_roots[0].dtype, scale=gamma), adjoint_guide=adjoint_guide,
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
                 observables, max_lags, lag_weights, step, stop_tol, bundle_rank, backbone_bundle_rank,
                 seed, adjoint, basis, metrics, compress_arm, frame, gamma, vac_frames, pilot_ranks):
    def snapshot(roots, arms):
        centers = strip(roots, arms) if strip is not None else roots
        grams, vacs = root_grams(tuple(centers), pilot_ranks[0] if arms else 1,
                                 primal=not adjoint, gamma=gamma)
        signal = (comb.memory_weight(arms, grams, vac_frames) if arms else sum(vacs)) if stop_tol else 0.
        return centers, grams, signal

    measure = quadrature(range(1, max_lags + 1) if max_lags else [0]) if lag_weights is None else lag_weights
    sampled = []
    samples = trajectories(states, advance, snapshot, measure, stop_tol=stop_tol, sampled=sampled)
    fut = comb.fit_samples(samples, n_sites, bundle_rank, partial(_project_and_compress_backbone,
        backbone_bundle_rank=backbone_bundle_rank, n_sites=n_sites, seed=seed, adjoint_guide=not adjoint, gamma=gamma),
        arm_bt=arm_bt, backbone_bt=backbone_bt, metrics=metrics,
        primal=not adjoint, compress_arm=compress_arm, seed=seed)
    fut['frame'] = frame
    lags_used = [0] * len(observables)
    for idx in active_idx:
        lags_used[idx] = sum(k > 0 for k in sampled)
    fut['info'] = dict(basis=basis, observables=len(observables), lags_used=lags_used,
                       targets=provenance(observables), step_fs=step,
                       arm_bt=arm_bt, backbone_bt=backbone_bt, pilot_ranks=list(pilot_ranks),
                       bundle_rank=fut['bundle_rank'],
                       backbone_bundle_rank=backbone_bundle_rank if backbone_bt else None,
                       **sampling_info(sampled, measure, step, stop_tol))
    return fut


def build_future(
    n_sites, mpo_adj, site_params, shared_bath, step_fs, *,
    degree=4, observables=None, max_lags=60, stop_tol=0., lag_weights=None,
    dual_arm_rank=6, dual_back_rank=12, bundle_rank=12,
    arm_bt=True, backbone_bt=True, backbone_bundle_rank=16,
    k_exp=4, krylov_dim=10, n_substeps=1, seed=0,
    basis='bargmann', adjoint_bath=True, guide=None, custom_metric=None, gamma=None,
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
    gamma = evolution_gamma(n_sites, gamma)
    alpha_pass = 1.0 if adjoint_bath else gamma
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
    comb.validate_guide(guide)
    g_bundles = guide['bundles'] if guide is not None else None
    g_back = guide['back_bundle'] if guide is not None else None
    g_back_arm_bases = guide.get('back_arm_bases') if guide is not None else None
    electronic = partial(apply_tdvp, mpo=mpo_adj, cap=dual_back_rank, k_exp=k_exp,
                         krylov_dim=krylov_dim, back_bundle=g_back, conserve_trace=not adjoint_bath)
    def advance(roots, arms, transfers):
        if has_bath:
            roots, arms, transfers, _ = _arm_sweep_trace(
                roots, arms, transfers, step_gates, g_bundles, dual_arm_rank,
                arm_exacts, 'e0', alpha=alpha_pass, leg_metrics=pass_metrics, back_arm_bases=g_back_arm_bases,
            )
        roots = electronic(roots, duration=step_fs, center=n_sites - 1 if has_bath else 0,
                           n_substeps=sub_full, arm_transfers=transfers, arm_support=comb.arm_support(arms))
        return roots, arms, transfers

    states, active_idx = [], []
    for idx, obs_eff in normalized_ensemble(observables, adjoint_bath):
        arms = (
            [arm_ops.product_arm(site_dims[s], init_vecs[s], dual_arm_rank, dtype=obs_eff[s].dtype)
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
            roots_t = electronic(roots_t, duration=0.5 * step_fs, center=0, n_substeps=sub_half,
                                 arm_transfers=at_t, arm_support=comb.arm_support(arms_t))
        states.append([roots_t, arms_t, at_t])
        active_idx.append(idx)

    return _train_pauli(states, active_idx, advance, n_sites, arm_bt=has_bath and arm_bt, backbone_bt=with_backbone,
                        strip=partial(strip_global_identity, id_vecs=init_vecs) if adjoint_bath else None, observables=observables,
                        max_lags=max_lags, stop_tol=stop_tol, bundle_rank=bundle_rank,
                        backbone_bundle_rank=backbone_bundle_rank, seed=seed, adjoint=adjoint_bath,
                        basis=basis, metrics=leg_metrics, compress_arm=comb.compress_gaussian_arm, gamma=gamma,
                        lag_weights=lag_weights, step=step_fs, vac_frames=vac_frames, pilot_ranks=(dual_arm_rank, dual_back_rank),
                        frame=('pauli', basis, site_dims or ((),) * n_sites, tuple(leg_metrics) if has_bath else (), gamma))


def pad_back_bundle(back_bundle, bond_widths, head_widths):
    """Zero-pad a backbone bundle `(tensors, heads)` to uniform widths without altering Q = W^H W."""
    tensors, heads = back_bundle
    padded_t, padded_h = [], []
    for s, (t, h) in enumerate(zip(tensors, heads)):
        if t is None:
            padded_t.append(None)
            padded_h.append(None)
            continue
        rl, _, _, rr = t.shape
        hr, hl = h.shape
        padded_t.append(jnp.pad(t, ((0, bond_widths[s] - rl), (0, 0), (0, 0), (0, bond_widths[s + 1] - rr))))
        padded_h.append(jnp.pad(h, ((0, head_widths[s] - hr), (0, bond_widths[s] - hl))))
    return tuple(padded_t), tuple(padded_h)


def evolve_adjoint(
    mpo_adj,
    observable,
    step,
    n_steps,
    *,
    init_roots=None,
    back_rank=16,
    k_exp=4,
    krylov_dim=10,
    n_substeps=1,
    gamma=None,
    build_step_guides=False,
    backbone_bundle_rank=16,
    seed=0,
):
    """Evolve one bath-free Pauli observable backward for `0..n_steps`, measuring direct readout and identity collapse.

    When `build_step_guides=True`, fits one padded single-lag backbone guide per lag `0..n_steps-1`
    so `solve_manybody(..., future_metric=list(reversed(guides)))` runs dynamic single-endpoint TNBT
    without JAX shape recompilation.
    """
    n_sites = len(mpo_adj)
    gamma = evolution_gamma(n_sites, gamma)
    roots = canonicalize(observable, cap=back_rank, exact='e0')
    f0_init = vacuum_frame(init_roots) if init_roots is not None else None
    frame_meta = ('pauli', 'bargmann', ((),) * n_sites, (), gamma)
    times, values, id_fracs, dyn_norms, raw_guides, max_bonds = [], [], [], [], [], []
    arm_ov = [None] * n_sites

    for lag in range(n_steps + 1):
        if lag:
            roots = apply_tdvp(
                roots, mpo_adj, step, 0, back_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps,
                exact='e0', right_trial=lag > 1, conserve_trace=False,
            )
        f_cur = vacuum_frame(roots)
        id_coeff = float(jax.device_get(trace_frame(f_cur)))
        norm2 = float(jax.device_get(inner_product_frames(f_cur, f_cur, alpha=1.0)))
        dyn2 = max(0.0, norm2 - id_coeff * id_coeff)
        times.append(lag * step)
        id_fracs.append((id_coeff * id_coeff / norm2) if norm2 > 0.0 else 0.0)
        dyn_norms.append(math.sqrt(dyn2))
        max_bonds.append(max(r.shape[-1] for r in roots))
        if f0_init is not None:
            values.append(float(jax.device_get(inner_product_frames(f0_init, f_cur))))
        if build_step_guides and lag < n_steps:
            stripped = strip_global_identity(roots)
            if dyn2 > 0.0:
                stripped = [stripped[0] / math.sqrt(dyn2), *stripped[1:]]
            bb = _project_and_compress_backbone(
                [[r] for r in stripped], arm_ov, backbone_bundle_rank, n_sites, seed, False, gamma=gamma,
            )
            raw_guides.append(bb)

    step_guides = None
    if build_step_guides and raw_guides:
        bond_widths = [1] + [max(bb[0][s].shape[0] for bb in raw_guides) for s in range(1, n_sites)] + [1]
        head_widths = [0] + [max(bb[1][s].shape[0] for bb in raw_guides) for s in range(1, n_sites)]
        step_guides = [
            dict(
                bundles=None,
                back_arm_bases=[None] * n_sites,
                back_bundle=pad_back_bundle(bb, bond_widths, head_widths),
                frame=frame_meta,
                info=dict(
                    arm_bt=False, backbone_bt=n_sites > 1, step_fs=step,
                    backbone_bundle_rank=backbone_bundle_rank if n_sites > 1 else None,
                    bundle_rank=None, pilot_ranks=[0, back_rank],
                ),
            )
            for bb in raw_guides
        ]

    return dict(
        times=np.asarray(times, dtype=float),
        values=np.asarray(values, dtype=float) if f0_init is not None else None,
        id_fraction=np.asarray(id_fracs, dtype=float),
        norm_dyn=np.asarray(dyn_norms, dtype=float),
        step_guides=step_guides,
        max_bond_reached=max(max_bonds),
    )


def sweep_coupled_arms(roots, arms, transfers, branch_step, trace_vecs, *, arm_rank,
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
            roots[s], arms[s], branch_step, trace_vecs, cap=arm_rank, tdvp_cap=branch_rank,
            krylov_dim=krylov_dim, bundle=basis, heads=head, left_tr=left, right_tr=right[s], alpha=alpha,
        )
        if transfers is not None:
            transfers[s] = (overlap if basis is not None else
                            arm_ops.bundle_overlap(guide['back_arm_bases'][s], arms[s]))
        scale.append(log_tau)
    return scale


def build_coupled_future(
    n_sites, mpo, built, dt, *, branch_step,
    observables=None, max_lags=30, stop_tol=0., lag_weights=None,
    dual_arm_rank=8, dual_back_rank=12,
    bundle_rank=12, arm_bt=True, backbone_bt=True, backbone_bundle_rank=16,
    k_exp=4, krylov_dim=10, arm_krylov_dim=10, n_substeps=1,
    seed=0, adjoint=True, guide=None, gamma=None,
):
    """Run one primal or dual observability pass for coupled-bosonic-MPO arms on `comb_pauli`."""
    if not observables:
        raise ValueError("observability='full' requires explicit non-empty `observables` for comb_pauli.")
    t_vecs = built['adj_t_vecs'] if adjoint else built['t_vecs']
    init_vecs = built['e_ids'] if adjoint else built['v_vac']
    vac_rows = tuple(v / jnp.linalg.norm(v) for v in init_vecs)
    gamma = evolution_gamma(n_sites, gamma)
    alpha_pass = 1.0 if adjoint else gamma

    sub_half, sub_full = strang_substeps(n_substeps, has_bath=True)
    with_back_bt = backbone_bt and n_sites > 1

    comb.validate_guide(guide)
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
            conserve_trace=not adjoint,
        )
        states.append([r_b, a_b, at_b])
        active_idx.append(idx)


    def advance(r_b, a_b, at_b):
        sweep_coupled_arms(r_b, a_b, at_b, branch_step, t_vecs, arm_rank=dual_arm_rank,
                           branch_rank=dual_arm_rank, krylov_dim=arm_krylov_dim, alpha=alpha_pass,
                           guide=guide, exact='e0', global_trace=not adjoint)
        r_b = apply_tdvp(
            r_b, mpo, dt, n_sites - 1, dual_back_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_full,
            back_bundle=g_back, arm_transfers=at_b, exact='e0', arm_support=comb.arm_support(a_b),
            conserve_trace=not adjoint,
        )
        return r_b, a_b, at_b

    return _train_pauli(states, active_idx, advance, n_sites, arm_bt=arm_bt, backbone_bt=with_back_bt,
                        strip=partial(strip_global_identity, id_vecs=[built['e_ids']] * n_sites) if adjoint else None, observables=observables,
                        max_lags=max_lags, stop_tol=stop_tol, bundle_rank=bundle_rank,
                        backbone_bundle_rank=backbone_bundle_rank, seed=seed, adjoint=adjoint,
                        basis='coupled', metrics=(), compress_arm=comb.compress_coupled_arm, gamma=gamma,
                        lag_weights=lag_weights, step=dt, vac_frames=[(vac_rows, None)] * n_sites, pilot_ranks=(dual_arm_rank, dual_back_rank),
                        frame=('pauli', 'coupled', (built['dims'],) * n_sites, built['t_vecs'], gamma))
