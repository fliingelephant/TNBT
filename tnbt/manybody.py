"""General 2^N many-body spin-boson comb with trace-pinned Arnoldi TDVP + CBE and Balanced Truncation.

Uses the orthonormal real Pauli basis E = (I, sigma_x, sigma_y, sigma_z) / sqrt(2) on
every site so that any Hermitian operator (density matrix, observable, Lindblad
generator, and adjoint generator) is strictly real (float64) and Hermitian by
construction. Pinning index 0 (E_0 = I/sqrt(2) on every site and vacuum e_0 on every
phonon arm) preserves Tr(rho) = 1 to machine precision across every truncation cut.
"""
import math
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import numpy as np
from jax import lax

from tnbt import comb, coupled_arm, future, gaussian

jax.config.update('jax_enable_x64', True)

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_SQRT2 = math.sqrt(2.0)
_CBE_OVERSAMPLE = 4
_OVERSAMPLE = 8


# ---------------------------------------------------------------------------
# 1. Elementary 4x4 real superoperators in E = (I, sx, sy, sz) / sqrt(2)
# ---------------------------------------------------------------------------

def _pauli_basis_matrices():
    e0 = np.eye(2, dtype=np.complex128) * _INV_SQRT2
    e1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128) * _INV_SQRT2
    e2 = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128) * _INV_SQRT2
    e3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128) * _INV_SQRT2
    return (e0, e1, e2, e3)


def superop_matrix(fn):
    """Exact 4x4 real superoperator matrix M[a, b] = Re Tr(E_a fn(E_b))."""
    basis = _pauli_basis_matrices()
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
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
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
    return dict(
        eye=np.eye(4, dtype=np.float64),
        px=px, py=py, pz=pz, qx=qx, qy=qy, qz=qz,
        u=qx + py, v=qy - px,
        diss=diss, deph=deph,
    )


_OPS = _single_site_building_blocks()


def build_superradiance_mpo(
    n_sites,
    gamma_coll,
    *,
    detunings=None,
    gamma_loc=0.0,
    gamma_deph=0.0,
    drive_x=None,
    j_coll=0.0,
    adjoint=False,
):
    """Exact constant-rank (D_MPO = 6) real MPO for collective waveguide superradiance.

    Generator (in whatever inverse-time units gamma_coll, detunings, etc. are given):
        L(rho) = sum_s [ -i (w_s / 2) [sz_s, rho] - i (Omega_s / 2) [sx_s, rho]
                         + gamma_loc_s D[sm_s](rho) + gamma_deph_s D[sz_s/sqrt(2)](rho) ]
                 + gamma_coll D[sum_s sm_s](rho)
                 - i j_coll sum_{i != j} [sp_i sm_j, rho]

    Returns tuple of N real float64 arrays of shape (w_l, w_r, 4, 4) with axes
    (left_bond, right_bond, p_out, p_in). Adjoint simply transposes (p_out, p_in).
    """
    eye = _OPS['eye']
    px, py, pz, qx, qy = _OPS['px'], _OPS['py'], _OPS['pz'], _OPS['qx'], _OPS['qy']
    u, v = _OPS['u'], _OPS['v']
    diss, deph = _OPS['diss'], _OPS['deph']

    det = np.zeros(n_sites, dtype=np.float64) if detunings is None else np.asarray(detunings, dtype=np.float64)
    g_loc = np.full(n_sites, float(gamma_loc), dtype=np.float64) if np.ndim(gamma_loc) == 0 else np.asarray(gamma_loc, dtype=np.float64)
    g_dep = np.full(n_sites, float(gamma_deph), dtype=np.float64) if np.ndim(gamma_deph) == 0 else np.asarray(gamma_deph, dtype=np.float64)
    drv = np.zeros(n_sites, dtype=np.float64) if drive_x is None else np.asarray(drive_x, dtype=np.float64)

    # Coherent dipole-dipole -i j_coll [sp_i sm_j + sp_j sm_i, rho]
    # = -i (j_coll/2) [sx_i sx_j + sy_i sy_j, rho]
    # = (j_coll/2) * (P_x^(i) Q_x^(j) + Q_x^(i) P_x^(j) + P_y^(i) Q_y^(j) + Q_y^(i) P_y^(j))
    # Combine with dissipator:
    # D_ij = (gamma_coll/2) * (P_y^(i) U^(j) - P_x^(i) V^(j) + U^(i) P_y^(j) - V^(i) P_x^(j))
    # Notice both span {P_x, P_y, Q_x, Q_y} -> exact D_MPO = 6!
    # Left signals: [1: P_y, 2: P_x, 3: Q_x, 4: Q_y]
    # Right completions:
    #   from P_y: (gamma/2)*U + (j/2)*Q_y
    #   from P_x: -(gamma/2)*V + (j/2)*Q_x
    #   from Q_x: (gamma/2)*P_y + (j/2)*P_x
    #   from Q_y: -(gamma/2)*P_x + (j/2)*P_y
    #Wait: check P_y^(i) P_y^(j) and P_x^(i) P_x^(j) in U = Q_x+P_y, V = Q_y-P_x!
    # In D_ij = (gamma/2) * [ P_y U - P_x V + U P_y - V P_x ]:
    #   P_y^(i) * (Q_x + P_y)^(j) + (Q_x + P_y)^(i) * P_y^(j)
    #   = P_y^(i) (Q_x + 2 P_y)^(j) + Q_x^(i) P_y^(j)
    #   - P_x^(i) * (Q_y - P_x)^(j) - (Q_y - P_x)^(i) * P_x^(j)
    #   = P_x^(i) (-Q_y + 2 P_x)^(j) - Q_y^(i) P_x^(j)
    # Check! That uses ONLY 4 channels (P_y, P_x, Q_x, Q_y), exact D_MPO = 6 even with j_coll != 0!
    g2 = 0.5 * float(gamma_coll)
    j2 = float(j_coll)
    r1 = g2 * (qx + 2.0 * py) + j2 * qy
    r2 = g2 * (-qy + 2.0 * px) + j2 * qx
    r3 = g2 * py + j2 * px
    r4 = -g2 * px + j2 * py

    sites = []
    for s in range(n_sites):
        m_loc = det[s] * pz + drv[s] * px + (float(gamma_coll) + g_loc[s]) * diss + g_dep[s] * deph
        if n_sites == 1:
            w = m_loc[None, None, :, :]
        elif s == 0:
            w = np.zeros((1, 6, 4, 4), dtype=np.float64)
            w[0, 0] = eye
            w[0, 1] = py
            w[0, 2] = px
            w[0, 3] = qx
            w[0, 4] = qy
            w[0, 5] = m_loc
        elif s == n_sites - 1:
            w = np.zeros((6, 1, 4, 4), dtype=np.float64)
            w[0, 0] = m_loc
            w[1, 0] = r1
            w[2, 0] = r2
            w[3, 0] = r3
            w[4, 0] = r4
            w[5, 0] = eye
        else:
            w = np.zeros((6, 6, 4, 4), dtype=np.float64)
            w[0, 0] = eye
            w[0, 1] = py
            w[0, 2] = px
            w[0, 3] = qx
            w[0, 4] = qy
            w[0, 5] = m_loc
            w[1, 1] = eye
            w[2, 2] = eye
            w[3, 3] = eye
            w[4, 4] = eye
            w[1, 5] = r1
            w[2, 5] = r2
            w[3, 5] = r3
            w[4, 5] = r4
            w[5, 5] = eye
        if adjoint:
            w = np.swapaxes(w, 2, 3)
        sites.append(jnp.asarray(w, dtype=jnp.float64))
    return tuple(sites)


def build_ising_mpo(
    n_sites,
    j_zz,
    delta_x,
    *,
    h_z=0.0,
    gamma_deph=0.0,
    adjoint=False,
):
    """Exact constant-rank (D_MPO = 4) real MPO for the 1D transverse-field Ising chain.

    Generator:
        H_S = -sum_{s=0}^{N-2} J_s sz_s sz_{s+1} - sum_{s=0}^{N-1} (Delta_s sx_s + h_s sz_s)
        L(rho) = -i [H_S, rho] + sum_s gamma_deph_s D[sz_s / sqrt(2)](rho)

    Matches Werner-Volker-Troyer-Chakravarty PRL 94, 047201 (2005) Eq. 1 verbatim.
    """
    eye = _OPS['eye']
    px, pz, qz, deph = _OPS['px'], _OPS['pz'], _OPS['qz'], _OPS['deph']
    js = np.full(max(n_sites - 1, 0), float(j_zz), dtype=np.float64) if np.ndim(j_zz) == 0 else np.asarray(j_zz, dtype=np.float64)
    dx = np.full(n_sites, float(delta_x), dtype=np.float64) if np.ndim(delta_x) == 0 else np.asarray(delta_x, dtype=np.float64)
    hz = np.full(n_sites, float(h_z), dtype=np.float64) if np.ndim(h_z) == 0 else np.asarray(h_z, dtype=np.float64)
    gd = np.full(n_sites, float(gamma_deph), dtype=np.float64) if np.ndim(gamma_deph) == 0 else np.asarray(gamma_deph, dtype=np.float64)

    sites = []
    for s in range(n_sites):
        m_loc = -2.0 * dx[s] * px - 2.0 * hz[s] * pz + gd[s] * deph
        if n_sites == 1:
            w = m_loc[None, None, :, :]
        elif s == 0:
            w = np.zeros((1, 4, 4, 4), dtype=np.float64)
            w[0, 0] = eye
            w[0, 1] = qz
            w[0, 2] = pz
            w[0, 3] = m_loc
        elif s == n_sites - 1:
            w = np.zeros((4, 1, 4, 4), dtype=np.float64)
            w[0, 0] = m_loc
            w[1, 0] = -2.0 * js[s - 1] * pz
            w[2, 0] = -2.0 * js[s - 1] * qz
            w[3, 0] = eye
        else:
            w = np.zeros((4, 4, 4, 4), dtype=np.float64)
            w[0, 0] = eye
            w[0, 1] = qz
            w[0, 2] = pz
            w[0, 3] = m_loc
            w[1, 3] = -2.0 * js[s - 1] * pz
            w[2, 3] = -2.0 * js[s - 1] * qz
            w[3, 3] = eye
        if adjoint:
            w = np.swapaxes(w, 2, 3)
        sites.append(jnp.asarray(w, dtype=jnp.float64))
    return tuple(sites)


def build_exciton_mpo(hamiltonian, *, adjoint=False, tol=1e-13):
    """Exact SVD-compressed real Pauli MPO for any symmetric N x N exciton Hamiltonian H (cm^-1).

    Generator (in rad/fs, h = hamiltonian * CM_TO_RAD_FS):
        H_S = sum_s h_{ss} |e_s><e_s| + sum_{i < j} h_{ij} (sigma_i^+ sigma_j^- + sigma_j^+ sigma_i^-)
        L(rho) = -i [H_S, rho]
    """
    h = np.asarray(hamiltonian, dtype=np.float64) * gaussian.CM_TO_RAD_FS
    n = h.shape[0]
    h = h - (np.trace(h) / n) * np.eye(n, dtype=np.float64)
    cutoff = tol * max(float(np.linalg.norm(h)), 1e-30)
    eye = _OPS['eye']
    px, py, pz, qx, qy = _OPS['px'], _OPS['py'], _OPS['pz'], _OPS['qx'], _OPS['qy']
    ch_ops = (px, py, qx, qy)
    # Pairwise completion: -i h_{ij} [sp_i sm_j + sp_j sm_i, rho] = h_{ij} (px qx + qx px + py qy + qy py)
    comp_ops = (qx, qy, px, py)

    # First pass: compute SVD-compressed scalar MPO factors for upper triangle h_{i<j}
    tail = np.zeros((0, n), dtype=np.float64)
    left_ranks, right_ranks = [], []
    finishes, starts, passes = [], [], []
    for s in range(n):
        r_prev = tail.shape[0]
        left_ranks.append(r_prev)
        finishes.append(tail[:, 0] if r_prev > 0 else np.zeros((0,), dtype=np.float64))
        if s < n - 1:
            block = np.vstack((tail[:, 1:], h[s:s + 1, s + 1:]))
            u, sv, vh = np.linalg.svd(block, full_matrices=False)
            keep = int(np.sum(sv > cutoff))
            if keep > 0:
                u, sv, vh = u[:, :keep], sv[:keep], vh[:keep, :]
                starts.append(u[-1, :])
                passes.append(u[:-1, :] if r_prev > 0 else np.zeros((0, keep), dtype=np.float64))
                tail = sv[:, None] * vh
                right_ranks.append(keep)
            else:
                starts.append(np.zeros((0,), dtype=np.float64))
                passes.append(np.zeros((r_prev, 0), dtype=np.float64))
                tail = np.zeros((0, n - s - 1), dtype=np.float64)
                right_ranks.append(0)
        else:
            starts.append(np.zeros((0,), dtype=np.float64))
            passes.append(np.zeros((r_prev, 0), dtype=np.float64))
            right_ranks.append(0)

    sites = []
    for s in range(n):
        m_loc = h[s, s] * pz
        rl, rr = left_ranks[s], right_ranks[s]
        if n == 1:
            w = m_loc[None, None, :, :]
        elif s == 0:
            w = np.zeros((1, 2 + 4 * rr, 4, 4), dtype=np.float64)
            w[0, 0] = eye
            for c_idx, op in enumerate(ch_ops):
                for k in range(rr):
                    w[0, 1 + c_idx * rr + k] = starts[s][k] * op
            w[0, 1 + 4 * rr] = m_loc
        elif s == n - 1:
            w = np.zeros((2 + 4 * rl, 1, 4, 4), dtype=np.float64)
            w[0, 0] = m_loc
            for c_idx, op in enumerate(comp_ops):
                for k in range(rl):
                    w[1 + c_idx * rl + k, 0] = finishes[s][k] * op
            w[1 + 4 * rl, 0] = eye
        else:
            w = np.zeros((2 + 4 * rl, 2 + 4 * rr, 4, 4), dtype=np.float64)
            w[0, 0] = eye
            w[0, 1 + 4 * rr] = m_loc
            w[1 + 4 * rl, 1 + 4 * rr] = eye
            for c_idx in range(4):
                for k in range(rr):
                    w[0, 1 + c_idx * rr + k] = starts[s][k] * ch_ops[c_idx]
                for k in range(rl):
                    w[1 + c_idx * rl + k, 1 + 4 * rr] = finishes[s][k] * comp_ops[c_idx]
                for a in range(rl):
                    for b in range(rr):
                        w[1 + c_idx * rl + a, 1 + c_idx * rr + b] = passes[s][a, b] * eye
        if adjoint:
            w = np.swapaxes(w, 2, 3)
        sites.append(jnp.asarray(w, dtype=jnp.float64))
    return tuple(sites)


def single_exciton_roots(rho0):
    """Encode any N x N Hermitian single-exciton density matrix rho0 as an exact 2^N Pauli comb MPS."""
    rho = np.asarray(rho0, dtype=np.complex128)
    n = rho.shape[0]
    v_g = np.array([_INV_SQRT2, 0.0, 0.0, -_INV_SQRT2], dtype=np.float64)
    v_e = np.array([_INV_SQRT2, 0.0, 0.0, _INV_SQRT2], dtype=np.float64)
    v_x = np.array([0.0, _SQRT2, 0.0, 0.0], dtype=np.float64)
    v_y = np.array([0.0, 0.0, _SQRT2, 0.0], dtype=np.float64)
    if n == 1:
        return [jnp.asarray((rho[0, 0].real * v_e).reshape(1, 4, 1, 1), dtype=jnp.float64)]

    # Build exact automaton over sites:
    # state 0 = START (all |0><0| so far)
    # states 1..s = sx started at site i < s; states 1+s..2s = sy started at site i < s
    # last state = DONE (all |0><0| after)
    roots = []
    for s in range(n):
        b_l = 1 if s == 0 else (2 + 2 * s)
        b_r = 1 if s == n - 1 else (2 + 2 * (s + 1))
        done_l = b_l - 1
        done_r = b_r - 1
        t = np.zeros((b_l, 4, 1, b_r), dtype=np.float64)
        if s < n - 1:
            t[0, :, 0, 0] = v_g
            t[0, :, 0, 1 + s] = v_x
            t[0, :, 0, 1 + (s + 1) + s] = v_y
        t[0, :, 0, done_r] = rho[s, s].real * v_e
        if s > 0:
            t[done_l, :, 0, done_r] = v_g
            for i in range(s):
                re_ij = 0.5 * rho[i, s].real
                im_ij = 0.5 * rho[i, s].imag
                # sx_i -> (re*sx + im*sy)_s ; sy_i -> (re*sy - im*sx)_s
                t[1 + i, :, 0, done_r] = re_ij * v_x + im_ij * v_y
                t[1 + s + i, :, 0, done_r] = re_ij * v_y - im_ij * v_x
                if s < n - 1:
                    t[1 + i, :, 0, 1 + i] = v_g
                    t[1 + s + i, :, 0, 1 + (s + 1) + i] = v_g
        roots.append(jnp.asarray(t, dtype=jnp.float64))
    return canonicalize(roots, protect_trace=True)


def single_exciton_observable_roots(n_sites, seed=0):
    """Compact real Pauli observable MPS for random Hermitian single-exciton shadow O = sum_{ij} O_{ij} sp_i sm_j."""
    rng = np.random.default_rng(int(seed))
    a = rng.normal(size=(n_sites, n_sites)) + 1j * rng.normal(size=(n_sites, n_sites))
    o_mat = 0.5 * (a + a.conj().T)
    o_mat /= max(float(np.linalg.norm(o_mat)), 1e-12)
    return single_exciton_roots(o_mat)


@jax.jit
def observe_single_exciton(frame):
    """Extract exact Tr(rho) and N x N single-exciton density matrix rho_{ij} = Tr(sp_j sm_i rho)."""
    n = len(frame)
    s2 = _SQRT2
    is2 = _INV_SQRT2
    m_id = [s2 * c[:, 0, :] for c in frame]
    m_ne = [is2 * (c[:, 0, :] + c[:, 3, :]) for c in frame]
    m_sm = [is2 * (c[:, 1, :] - 1j * c[:, 2, :]) for c in frame]
    m_sp = [is2 * (c[:, 1, :] + 1j * c[:, 2, :]) for c in frame]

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
        pii = (left[i] @ m_ne[i] @ right[i])
        rho = rho.at[i, i].set(pii)
        v_sm = left[i].astype(jnp.complex128) @ m_sm[i]
        for j in range(i + 1, n):
            val = (v_sm @ m_sp[j] @ right[j].astype(jnp.complex128))
            rho = rho.at[i, j].set(val).at[j, i].set(val.conj())
            if j < n - 1:
                v_sm = v_sm @ m_id[j].astype(jnp.complex128)
    return tr, rho


# ---------------------------------------------------------------------------
# 2. Exact initial states & collective observables as low-rank Pauli MPSs
# ---------------------------------------------------------------------------

def product_state_roots(local_rhos):
    """Encode product density matrix rho_0 x ... x rho_{N-1} into Pauli-basis roots.

    Each root has shape (1, 4, 1, 1) with axes (b_l, p, a, b_r).
    """
    basis = _pauli_basis_matrices()
    roots = []
    for rho in local_rhos:
        rho = np.asarray(rho, dtype=np.complex128)
        vec = np.array([np.trace(ea @ rho).real for ea in basis], dtype=np.float64)
        roots.append(jnp.asarray(vec.reshape(1, 4, 1, 1), dtype=jnp.float64))
    return roots


def all_excited_roots(n_sites):
    """Exact initial state |e><e|^{otimes N} as a bond-dim-1 Pauli comb."""
    rho_e = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    return product_state_roots([rho_e] * n_sites)


def sum_local_observable_roots(n_sites, local_op, weights=None):
    """Exact bond-dim-2 Pauli comb MPS for O = sum_s w_s O_s."""
    basis = _pauli_basis_matrices()
    op = np.asarray(local_op, dtype=np.complex128)
    v_op = np.array([np.trace(ea @ op).real for ea in basis], dtype=np.float64)
    v_id = np.array([_SQRT2, 0.0, 0.0, 0.0], dtype=np.float64)  # I = sqrt(2) E_0
    ws = np.ones(n_sites, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if n_sites == 1:
        return [jnp.asarray((ws[0] * v_op).reshape(1, 4, 1, 1), dtype=jnp.float64)]
    roots = []
    for s in range(n_sites):
        if s == 0:
            t = np.zeros((1, 4, 1, 2), dtype=np.float64)
            t[0, :, 0, 0] = v_id
            t[0, :, 0, 1] = ws[s] * v_op
        elif s == n_sites - 1:
            t = np.zeros((2, 4, 1, 1), dtype=np.float64)
            t[0, :, 0, 0] = ws[s] * v_op
            t[1, :, 0, 0] = v_id
        else:
            t = np.zeros((2, 4, 1, 2), dtype=np.float64)
            t[0, :, 0, 0] = v_id
            t[0, :, 0, 1] = ws[s] * v_op
            t[1, :, 0, 1] = v_id
        roots.append(jnp.asarray(t, dtype=jnp.float64))
    return roots


def collective_intensity_roots(n_sites):
    """Exact bond-dim-4 Pauli comb MPS for L^dag L = sum_i n_i + 1/2 sum_{i<j} (sx_i sx_j + sy_i sy_j)."""
    # Local vectors in E = (I, sx, sy, sz)/sqrt(2):
    # I   = [sqrt(2), 0, 0, 0]
    # n_e = [1/sqrt(2), 0, 0, 1/sqrt(2)]
    # sx  = [0, sqrt(2), 0, 0]
    # sy  = [0, 0, sqrt(2), 0]
    v_id = np.array([_SQRT2, 0.0, 0.0, 0.0], dtype=np.float64)
    v_ne = np.array([_INV_SQRT2, 0.0, 0.0, _INV_SQRT2], dtype=np.float64)
    v_sx = np.array([0.0, _SQRT2, 0.0, 0.0], dtype=np.float64)
    v_sy = np.array([0.0, 0.0, _SQRT2, 0.0], dtype=np.float64)
    if n_sites == 1:
        return [jnp.asarray(v_ne.reshape(1, 4, 1, 1), dtype=jnp.float64)]
    # FSM states: 0=START, 1=sx, 2=sy, 3=DONE
    roots = []
    for s in range(n_sites):
        if s == 0:
            t = np.zeros((1, 4, 1, 4), dtype=np.float64)
            t[0, :, 0, 0] = v_id
            t[0, :, 0, 1] = v_sx
            t[0, :, 0, 2] = v_sy
            t[0, :, 0, 3] = v_ne
        elif s == n_sites - 1:
            t = np.zeros((4, 4, 1, 1), dtype=np.float64)
            t[0, :, 0, 0] = v_ne
            t[1, :, 0, 0] = 0.5 * v_sx
            t[2, :, 0, 0] = 0.5 * v_sy
            t[3, :, 0, 0] = v_id
        else:
            t = np.zeros((4, 4, 1, 4), dtype=np.float64)
            t[0, :, 0, 0] = v_id
            t[0, :, 0, 1] = v_sx
            t[0, :, 0, 2] = v_sy
            t[0, :, 0, 3] = v_ne
            t[1, :, 0, 1] = v_id
            t[2, :, 0, 2] = v_id
            t[1, :, 0, 3] = 0.5 * v_sx
            t[2, :, 0, 3] = 0.5 * v_sy
            t[3, :, 0, 3] = v_id
        roots.append(jnp.asarray(t, dtype=jnp.float64))
    return roots


def excitation_number_roots(n_sites, weights=None):
    """Exact bond-dim-2 Pauli comb MPS for N_ex = sum_s w_s |e_s><e_s|."""
    ne = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    return sum_local_observable_roots(n_sites, ne, weights=weights)


def all_polarized_roots(n_sites, axis='z', sign=+1):
    """Exact bond-dim-1 Pauli comb for |+axis><+axis|^{otimes N} (axis in {'x','y','z'})."""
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


def sum_sz_roots(n_sites, weights=None):
    """Exact bond-dim-2 Pauli comb MPS for M_z = sum_s w_s sz_s."""
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    return sum_local_observable_roots(n_sites, sz, weights=weights)


def nn_sz_sz_roots(n_sites):
    """Exact bond-dim-3 Pauli comb MPS for sum_{s=0}^{N-2} sz_s sz_{s+1}."""
    v_id = np.array([_SQRT2, 0.0, 0.0, 0.0], dtype=np.float64)
    v_sz = np.array([0.0, 0.0, 0.0, _SQRT2], dtype=np.float64)
    if n_sites <= 1:
        return [jnp.zeros((1, 4, 1, 1), dtype=jnp.float64)]
    roots = []
    for s in range(n_sites):
        if s == 0:
            t = np.zeros((1, 4, 1, 3), dtype=np.float64)
            t[0, :, 0, 0] = v_id
            t[0, :, 0, 1] = v_sz
        elif s == n_sites - 1:
            t = np.zeros((3, 4, 1, 1), dtype=np.float64)
            t[1, :, 0, 0] = v_sz
            t[2, :, 0, 0] = v_id
        else:
            t = np.zeros((3, 4, 1, 3), dtype=np.float64)
            t[0, :, 0, 0] = v_id
            t[0, :, 0, 1] = v_sz
            t[1, :, 0, 2] = v_sz
            t[2, :, 0, 2] = v_id
        roots.append(jnp.asarray(t, dtype=jnp.float64))
    return roots


# ---------------------------------------------------------------------------
# 3. Trace-pinned real backbone canonicalization, cuts, and arm updates
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=('cap', 'protect_trace'))
def split_right(a, cap=math.inf, protect_trace=True):
    """Left-orthogonalize site `a (b_l, 4, a_s, b_r)` into `(q_root, bond_c)`."""
    b_l, _, a_s, b_r = a.shape
    mat = a.reshape(b_l * 4 * a_s, b_r)
    if protect_trace:
        left_t, right_t = comb.cut(mat.T, cap, pin_zero=True)
        q, r = right_t.T, left_t.T
    elif cap == math.inf:
        q, r = comb.qr(mat)
    else:
        left_t, right_t = comb.svd_right(mat.T, cap)
        q, r = right_t.T, left_t.T
    return q.reshape(b_l, 4, a_s, q.shape[1]), r


@jax.jit
def absorb_left(c, b):
    return jnp.einsum('ab,bpcr->apcr', c, b)


@partial(jax.jit, static_argnames=('cap', 'protect_trace'))
def shift_right(a, b, cap=math.inf, protect_trace=True):
    q, c = split_right(a, cap=cap, protect_trace=protect_trace)
    return q, absorb_left(c, b)


@partial(jax.jit, static_argnames=('cap', 'protect_trace'))
def split_left(b, cap=math.inf, protect_trace=True, weight=None):
    """Right-orthogonalize site `b (b_l, 4, a_s, b_r)` into `(bond_c, q_root)`."""
    b_l, _, a_s, b_r = b.shape
    mat = b.reshape(b_l, 4 * a_s * b_r)
    left, right = comb.cut(mat, cap, weight=weight, pin_zero=protect_trace)
    return left, right.reshape(right.shape[0], 4, a_s, b_r)


@jax.jit
def absorb_right(a, c):
    return jnp.einsum('apcb,bd->apcd', a, c)


@partial(jax.jit, static_argnames=('cap', 'protect_trace'))
def shift_left(a, b, cap=math.inf, protect_trace=True, weight=None):
    c, q = split_left(b, cap=cap, protect_trace=protect_trace, weight=weight)
    return absorb_right(a, c), q


def canonicalize(roots, protect_trace=True):
    """Sweep R then L so canonical center sits at site 0 with trace pinned at index 0."""
    n = len(roots)
    roots = list(roots)
    for s in range(n - 1):
        roots[s], roots[s + 1] = shift_right(roots[s], roots[s + 1], protect_trace=protect_trace)
    for s in range(n - 1, 0, -1):
        roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], protect_trace=protect_trace)
    return roots


def pad_roots(roots, arm_rank, back_rank, site_dims=None, protect_trace=True):
    """Zero-pad Pauli comb roots to static `(b[s], 4, a_s, b[s+1])` and right-canonicalize."""
    n = len(roots)
    if site_dims is None:
        a_site = [int(r.shape[2]) for r in roots]
    else:
        a_site = []
        for dims in site_dims:
            r = 1
            for d in reversed(dims):
                r = min(arm_rank, d * r)
            a_site.append(r)

    l_max = [1] * (n + 1)
    for s in range(n):
        l_max[s + 1] = min(back_rank, l_max[s] * 4 * a_site[s])
    r_max = [1] * (n + 1)
    for s in range(n - 1, -1, -1):
        r_max[s] = min(back_rank, r_max[s + 1] * 4 * a_site[s])
    b = [min(back_rank, l_max[s], r_max[s]) for s in range(n + 1)]
    for s, r in enumerate(roots):
        b[s] = max(b[s], r.shape[0])
        a_site[s] = max(a_site[s], r.shape[2])
        b[s + 1] = max(b[s + 1], r.shape[3])

    padded = [
        jnp.pad(
            r,
            ((0, b[s] - r.shape[0]), (0, 0),
             (0, a_site[s] - r.shape[2]), (0, b[s + 1] - r.shape[3])),
        )
        for s, r in enumerate(roots)
    ]
    for s in range(n - 1, 0, -1):
        padded[s - 1], padded[s] = shift_left(
            padded[s - 1], padded[s], cap=min(back_rank, b[s]), protect_trace=protect_trace,
        )
    return padded


@jax.jit
def enter_arm(root):
    """Rotate Pauli root `(b_l, 4, a, b_r)` into `(ch0:|g><g|, ch3:|e><e|, ch1:|g><e|)` and QR."""
    b_l, _, a_s, b_r = root.shape
    r0 = ((root[:, 0] - root[:, 3]) * _INV_SQRT2).transpose(0, 2, 1).reshape(b_l * b_r, a_s)
    r3 = ((root[:, 0] + root[:, 3]) * _INV_SQRT2).transpose(0, 2, 1).reshape(b_l * b_r, a_s)
    r1 = (lax.complex(root[:, 1], root[:, 2]) * _INV_SQRT2).transpose(0, 2, 1).reshape(b_l * b_r, a_s)
    q0, c0 = comb.qr(r0)
    q3, c3 = comb.qr(r3)
    q1, c1 = comb.qr(r1)
    if c0.shape[0] < a_s:
        extra = a_s - c0.shape[0]
        q0 = jnp.pad(q0, ((0, 0), (0, extra)))
        q3 = jnp.pad(q3, ((0, 0), (0, extra)))
        q1 = jnp.pad(q1, ((0, 0), (0, extra)))
        c0 = jnp.pad(c0, ((0, extra), (0, 0)))
        c3 = jnp.pad(c3, ((0, extra), (0, 0)))
        c1 = jnp.pad(c1, ((0, extra), (0, 0)))
    return (q0, q3, q1), (c0, c3, c1)


@partial(jax.jit, static_argnames=('root_shape_lr',))
def leave_arm(root_shape_lr, factors, centers):
    """Recombine `(ch0, ch3, ch1)` back into real Pauli root `(b_l, 4, a_new, b_r)`."""
    b_l, b_r = root_shape_lr
    q0, q3, q1 = factors
    c0, c3, c1 = centers
    a_new = c0.shape[1]
    r0 = (q0 @ c0).reshape(b_l, b_r, a_new).transpose(0, 2, 1)
    r3 = (q3 @ c3).reshape(b_l, b_r, a_new).transpose(0, 2, 1)
    r1 = (q1 @ c1).reshape(b_l, b_r, a_new).transpose(0, 2, 1)
    p0 = (r3 + r0) * _INV_SQRT2
    p3 = (r3 - r0) * _INV_SQRT2
    p1 = r1.real * _SQRT2
    p2 = r1.imag * _SQRT2
    return jnp.stack((p0, p1, p2, p3), axis=1)


def update_arm(root, arm, gates, cap=16, bundle=None, heads=None,
               trace_vec=None, bundle_scale=1.0, protect_trace=True,
               preserve_vacuum=True):
    """Apply site phonon gates along one arm using exact `comb.advance_arm`."""
    factors, centers = enter_arm(root)
    centers, updated, transfer = comb.advance_arm(
        centers, arm, gates, (0, 3, 1), cap, bundle, heads,
        trace_vec=trace_vec, bundle_scale=bundle_scale, protect_trace=protect_trace,
    )
    new_root = leave_arm((root.shape[0], root.shape[3]), factors, centers)
    if protect_trace and preserve_vacuum and trace_vec is None:
        # Charges 0 (|g><g|) and 3 (|e><e|) are trace-preserving on the bath arm
        # (G_0[0,:] = G_3[0,:] = e_0^T), so bath-vacuum slices p0[:,0,:] and p3[:,0,:]
        # are mathematically invariant. Restoring them avoids O(2^{N/2}) float64
        # cancellation in (p0 +- p3)/sqrt(2) at large N.
        new_root = new_root.at[:, 0, 0, :].set(root[:, 0, 0, :]).at[:, 3, 0, :].set(root[:, 3, 0, :])
    return new_root, updated, transfer


def update_coupled_arm_mb(
    root, arm, mpos, trace_vecs, dt, cap=16, tdvp_cap=None, krylov_dim=10,
    bundle=None, heads=None, bundle_scales=None, left_tr=None, right_tr=None,
):
    """Apply coupled-bath MPO evolution along one site's arm on a 2^N Pauli comb.

    When `left_tr` and `right_tr` (global backbone trace covectors of shape (b_l,) and (b_r,))
    are provided, projects the single global trace functional onto `factors` for charges (0, 3)
    so L->R coupled-arm TDVP2 preserves global Tr(rho) to machine precision for any N and B.
    """
    factors, centers = enter_arm(root)
    root_t_lefts = None
    if left_tr is not None and right_tr is not None:
        lr_tr = jnp.outer(left_tr, right_tr).reshape(-1)
        root_t_lefts = (factors[0].T @ lr_tr, factors[1].T @ lr_tr, None)
    t_cap = cap if tdvp_cap is None else tdvp_cap
    centers, updated, transfer = coupled_arm.advance_coupled_arm(
        centers, arm, mpos, trace_vecs, (0, 3, 1), dt, cap=cap,
        tdvp_cap=t_cap, krylov_dim=krylov_dim,
        bundle=bundle, heads=heads, bundle_scales=bundle_scales,
        root_t_lefts=root_t_lefts,
    )
    new_root = leave_arm((root.shape[0], root.shape[3]), factors, centers)
    return new_root, updated, transfer


# ---------------------------------------------------------------------------
# 4. Exact readouts: Tr(rho), site populations, collective <L^dag L>, and <O | rho>
# ---------------------------------------------------------------------------

@jax.jit
def vacuum_frame(roots):
    """Extract bath-traced Pauli MPS cores `root[:, :, 0, :]` -> `(b_l, 4, b_r)`."""
    return tuple(r[:, :, 0, :] for r in roots)


@jax.jit
def trace_of_frame(frame):
    """Exact Tr(rho) = 2^{N/2} <E_0^{otimes N} | rho>."""
    vec = jnp.ones((1,), dtype=jnp.float64)
    for core in frame:
        vec = vec @ core[:, 0, :]
    return vec[0] * (2.0 ** (0.5 * len(frame)))


@jax.jit
def inner_product_frames(frame_a, frame_b):
    """Exact Hilbert-Schmidt inner product Tr(A B) of two real Pauli MPS frames."""
    env = jnp.ones((1, 1), dtype=jnp.float64)
    for ca, cb in zip(frame_a, frame_b):
        tmp = jnp.einsum('ab,bpq->apq', env, cb)
        env = jnp.einsum('apx,apq->xq', ca, tmp)
    return env[0, 0]


@jax.jit
def observe_superradiance(frame):
    """Exact site populations n_i = <e_i><e_i>, Tr(rho), N_ex, and <L^dag L> in O(N B^2)."""
    n = len(frame)
    # Prefix/suffix contractions with I = sqrt(2) * E_0
    left_id = [jnp.ones((1,), dtype=jnp.float64)]
    for s in range(n - 1):
        left_id.append((left_id[-1] @ frame[s][:, 0, :]) * _SQRT2)
    right_id = [None] * n
    right_id[-1] = jnp.ones((1,), dtype=jnp.float64)
    for s in range(n - 1, 0, -1):
        right_id[s - 1] = (frame[s][:, 0, :] @ right_id[s]) * _SQRT2

    tr_rho = (left_id[-1] @ frame[-1][:, 0, :] * _SQRT2)[0]

    # Single-site populations n_s = Tr(|e_s><e_s| rho) = (E_0 + E_3)/sqrt(2)
    pops = []
    for s in range(n):
        mat_ne = (frame[s][:, 0, :] + frame[s][:, 3, :]) * _INV_SQRT2
        pops.append(left_id[s] @ mat_ne @ right_id[s])
    pops = jnp.stack(pops)
    n_ex = jnp.sum(pops)

    # Pairwise coherence sum: 1/2 sum_{i < j} (<sx_i sx_j> + <sy_i sy_j>)
    # In E-basis: sx = sqrt(2) E_1, sy = sqrt(2) E_2
    # Carry sum_{i < s} left_id[i] @ (sqrt(2) E_1[i]) @ prod_{k=i+1}^{s-1} (sqrt(2) E_0[k])
    acc_x = jnp.zeros((frame[0].shape[0],), dtype=jnp.float64)
    acc_y = jnp.zeros((frame[0].shape[0],), dtype=jnp.float64)
    pair_sum = jnp.asarray(0.0, dtype=jnp.float64)
    for s in range(n):
        c = frame[s]
        if s > 0:
            pair_sum = pair_sum + 0.5 * (
                (acc_x @ (c[:, 1, :] * _SQRT2) @ right_id[s])
                + (acc_y @ (c[:, 2, :] * _SQRT2) @ right_id[s])
            )
        if s < n - 1:
            acc_x = (acc_x @ (c[:, 0, :] * _SQRT2)) + (left_id[s] @ (c[:, 1, :] * _SQRT2))
            acc_y = (acc_y @ (c[:, 0, :] * _SQRT2)) + (left_id[s] @ (c[:, 2, :] * _SQRT2))

    ldag_l = n_ex + pair_sum
    return tr_rho, pops, n_ex, ldag_l


@jax.jit
def observe_ising(frame):
    """Exact O(N B^2) Ising observables: Tr(rho), <sz_i>, <sx_i>, M_z, C_zz^(1), and C_zz(c, j)."""
    n = len(frame)
    left_id = [jnp.ones((1,), dtype=jnp.float64)]
    for s in range(n - 1):
        left_id.append((left_id[-1] @ frame[s][:, 0, :]) * _SQRT2)
    right_id = [None] * n
    right_id[-1] = jnp.ones((1,), dtype=jnp.float64)
    for s in range(n - 1, 0, -1):
        right_id[s - 1] = (frame[s][:, 0, :] @ right_id[s]) * _SQRT2

    tr_rho = (left_id[-1] @ frame[-1][:, 0, :] * _SQRT2)[0]
    sz_list, sx_list = [], []
    for s in range(n):
        sz_list.append(left_id[s] @ (frame[s][:, 3, :] * _SQRT2) @ right_id[s])
        sx_list.append(left_id[s] @ (frame[s][:, 1, :] * _SQRT2) @ right_id[s])
    sz_sites = jnp.stack(sz_list)
    sx_sites = jnp.stack(sx_list)
    mz = jnp.mean(sz_sites)

    # Nearest-neighbor <sz_s sz_{s+1}>
    if n > 1:
        nn_vals = []
        for s in range(n - 1):
            v = left_id[s] @ (frame[s][:, 3, :] * _SQRT2)
            v = v @ (frame[s + 1][:, 3, :] * _SQRT2)
            nn_vals.append(v @ right_id[s + 1])
        czz_nn = jnp.mean(jnp.stack(nn_vals))
    else:
        czz_nn = jnp.asarray(0.0, dtype=jnp.float64)

    # Center-site spin-spin correlator C(c, j) = <sz_c sz_j> for all j = 0..N-1
    c = n // 2
    corr = [None] * n
    corr[c] = tr_rho
    # Sweep right from c
    vec_r = left_id[c] @ (frame[c][:, 3, :] * _SQRT2)
    for j in range(c + 1, n):
        corr[j] = vec_r @ (frame[j][:, 3, :] * _SQRT2) @ right_id[j]
        vec_r = vec_r @ (frame[j][:, 0, :] * _SQRT2)
    # Sweep left from c
    vec_l = (frame[c][:, 3, :] * _SQRT2) @ right_id[c]
    for j in range(c - 1, -1, -1):
        corr[j] = left_id[j] @ (frame[j][:, 3, :] * _SQRT2) @ vec_l
        vec_l = (frame[j][:, 0, :] * _SQRT2) @ vec_l
    czz_center = jnp.stack(corr)
    return tr_rho, sz_sites, sx_sites, mz, czz_nn, czz_center


# ---------------------------------------------------------------------------
# 5. Real Arnoldi 1-site TDVP + CBE + Backbone BT on the dense Pauli backbone
# ---------------------------------------------------------------------------

@jax.jit
def update_left_env(left_env, root, w_site):
    """L_next (b_r', w_r, b_r) from L (b_l', w_l, b_l), root (b_l, p, a, b_r), W (w_l, w_r, p', p)."""
    # Contraction order: O(B^3 A D_MPO)
    t1 = jnp.einsum('xwy,ypab->xwpa b'.replace(' ', ''), left_env, root)
    t2 = jnp.einsum('xwpab,wvqp->xvqab', t1, w_site)
    return jnp.einsum('xqac,xvqab->cvb', root, t2)


@jax.jit
def update_right_env(right_env, root, w_site):
    """R_next (b_l', w_l, b_l) from R (b_r', w_r, b_r), root (b_l, p, a, b_r), W (w_l, w_r, p', p)."""
    t1 = jnp.einsum('ypab,zvb->ypazv', root, right_env)
    t2 = jnp.einsum('ypazv,wvqp->ywqaz', t1, w_site)
    return jnp.einsum('xqaz,ywqaz->xwy', root, t2)


def _apply_site_L(x, left_env, w_site, right_env):
    """Effective 1-site superoperator L_eff(x) on (b_l, 4, a, b_r)."""
    t1 = jnp.einsum('xwy,ypab->xwpab', left_env, x)
    t2 = jnp.einsum('xwpab,wvqp->xvqab', t1, w_site)
    return jnp.einsum('xvqab,zvb->xqaz', t2, right_env)


def _apply_bond_L(c, left_env, right_env):
    """Effective 0-site bond superoperator L_bond(c) on (b_l, b_r)."""
    t1 = jnp.einsum('xwy,yb->xwb', left_env, c)
    return jnp.einsum('xwb,zwb->xz', t1, right_env)


def _arnoldi_expm(matvec, x0, dt, krylov_dim):
    """Real Arnoldi approximation to exp(dt * L) x0 for non-symmetric real operator L."""
    norm0 = jnp.linalg.norm(x0)
    safe_norm0 = jnp.where(norm0 > 0.0, norm0, 1.0)
    v0 = jnp.where(norm0 > 0.0, x0 / safe_norm0, jnp.zeros_like(x0))

    basis = jnp.zeros((krylov_dim,) + x0.shape, dtype=jnp.float64).at[0].set(v0)
    hess = jnp.zeros((krylov_dim, krylov_dim), dtype=jnp.float64)

    def step(carry, j):
        v_cur, basis_buf, h_buf = carry
        w = matvec(v_cur)
        # Double modified Gram-Schmidt against basis[0..j]
        mask = (jnp.arange(krylov_dim) <= j).astype(jnp.float64)
        flat_axes = tuple(range(1, basis_buf.ndim))
        h_col = jnp.tensordot(basis_buf, w, axes=(flat_axes, tuple(range(w.ndim)))) * mask
        w = w - jnp.tensordot(h_col, basis_buf, axes=1)
        dh = jnp.tensordot(basis_buf, w, axes=(flat_axes, tuple(range(w.ndim)))) * mask
        w = w - jnp.tensordot(dh, basis_buf, axes=1)
        h_col = h_col + dh
        h_buf = h_buf.at[:, j].set(h_col)

        beta = jnp.linalg.norm(w)
        active = (beta > 1e-14) & (j + 1 < krylov_dim)
        safe_beta = jnp.where(active, beta, 1.0)
        v_next = jnp.where(active, w / safe_beta, jnp.zeros_like(w))
        next_idx = jnp.minimum(j + 1, krylov_dim - 1)
        basis_buf = lax.cond(
            j + 1 < krylov_dim,
            lambda b: b.at[next_idx].set(v_next),
            lambda b: b,
            basis_buf,
        )
        h_buf = lax.cond(
            j + 1 < krylov_dim,
            lambda h: h.at[next_idx, j].set(jnp.where(active, beta, 0.0)),
            lambda h: h,
            h_buf,
        )
        return (v_next, basis_buf, h_buf), None

    (_, basis, hess), _ = lax.scan(step, (v0, basis, hess), jnp.arange(krylov_dim))
    exp_h = jsp_linalg.expm(dt * hess)
    coeffs = exp_h[:, 0]
    return norm0 * jnp.tensordot(coeffs, basis, axes=1)


@partial(jax.jit, static_argnames=('krylov_dim',))
def evolve_site(root, left_env, w_site, right_env, dt, krylov_dim=10):
    return _arnoldi_expm(
        lambda x: _apply_site_L(x, left_env, w_site, right_env), root, dt, krylov_dim,
    )


@partial(jax.jit, static_argnames=('krylov_dim',))
def evolve_bond(bond, left_env, right_env, dt, krylov_dim=10):
    return _arnoldi_expm(
        lambda c: _apply_bond_L(c, left_env, right_env), bond, dt, krylov_dim,
    )


def _orthogonal_expand_real(q_l, cand, k_add, key):
    """Select `k_add` real orthonormal vectors in Q_L^perp maximizing projection of `cand`."""
    rows, _ = q_l.shape
    n_cand = cand.shape[1]
    p = cand - q_l @ (q_l.T @ cand)
    p = p - q_l @ (q_l.T @ p)

    k1, k2 = jax.random.split(key)
    backup = jax.random.normal(k2, (rows, k_add), dtype=jnp.float64)
    backup = backup - q_l @ (q_l.T @ backup)
    backup = backup - q_l @ (q_l.T @ backup)
    backup, _ = comb.qr(backup)

    if n_cand == 0:
        return backup

    sketch_dim = min(n_cand, k_add + _CBE_OVERSAMPLE)
    if n_cand > sketch_dim:
        omega = jax.random.normal(k1, (n_cand, sketch_dim), dtype=jnp.float64)
        y = p @ omega
        y = y - q_l @ (q_l.T @ y)
        scale = 1e-13 * jnp.maximum(jnp.linalg.norm(y), 1.0)
        frame = comb.svd_left_basis(jnp.concatenate((y, scale * backup), axis=1))
        frame = frame - q_l @ (q_l.T @ frame)
        frame, _ = comb.qr(frame)
        proj = frame.T @ jnp.concatenate((p, scale * backup), axis=1)
        u_small = comb.svd_left_basis(proj, cap=k_add)
        u_exp = frame @ u_small
    else:
        scale = 1e-13 * jnp.maximum(jnp.linalg.norm(p), 1.0)
        u_exp = comb.svd_left_basis(jnp.concatenate((p, scale * backup), axis=1), cap=k_add)

    u_exp = u_exp - q_l @ (q_l.T @ u_exp)
    u_exp = u_exp - q_l @ (q_l.T @ u_exp)
    u_exp, _ = comb.qr(u_exp)
    return u_exp


@partial(jax.jit, static_argnames=('cap', 'k_exp', 'protect_trace'))
def expand_bond_cbe(root_l, root_r, w_l, w_r, env_l, env_r_next, cap, k_exp, site=0, protect_trace=True):
    """Exact 2-site tangent Controlled Bond Expansion (CBE) on bond (s | s+1)."""
    b_l, _, a_l, b_m = root_l.shape
    q_root, r_mat = split_right(root_l, cap=math.inf, protect_trace=protect_trace)
    q_l = q_root.reshape(b_l * 4 * a_l, q_root.shape[3])
    rows_q, b_cur = q_l.shape
    k_add = max(0, min(k_exp, rows_q - b_cur, (cap + k_exp) - b_cur))
    if k_add == 0:
        return q_root, r_mat

    # Right 2-site factor M_R: (w_m * b_m, 4 * a_r * b_r')
    # t_r[w_m, b_m, p_r', a_r, b_r'] = sum_{w_r, p_r, b_r} W_r[w_m, w_r, p_r', p_r] root_r[b_m, p_r, a_r, b_r] R[b_r', w_r, b_r]
    tr1 = jnp.einsum('bpaz,uvz->bpauv', root_r, env_r_next)  # (b_m, p_r, a_r, b_r', w_r)
    tr2 = jnp.einsum('wvqp,bpauv->wbqau', w_r, tr1)          # (w_m, b_m, p_r', a_r, b_r')
    rmat = tr2.reshape(w_r.shape[0] * b_m, -1)
    gram_r = rmat @ rmat.T
    vals, vecs = jnp.linalg.eigh(gram_r)
    f_r = vecs * jnp.sqrt(jnp.clip(vals, 0.0))[None, :]

    # Left factor M_L: (b_l' * 4 * a_l, w_m * b_m)
    tl1 = jnp.einsum('xwy,ypab->xwpab', env_l, root_l)       # (b_l', w_l, p_l, a_l, b_m)
    tl2 = jnp.einsum('xwpab,wvqp->xqavb', tl1, w_l)          # (b_l', p_l', a_l, w_m, b_m)
    lmat = tl2.reshape(rows_q, w_l.shape[1] * b_m)
    cand = lmat @ f_r

    u_exp = _orthogonal_expand_real(q_l, cand, k_add, jax.random.PRNGKey(131 * site + 7))
    q_exp = jnp.concatenate((q_l, u_exp), axis=1).reshape(b_l, 4, a_l, b_cur + k_add)
    r_exp = jnp.pad(r_mat, ((0, k_add), (0, 0)))
    return q_exp, r_exp


@jax.jit
def _backbone_step_prep(bundle_site, head_site, arm_transfer, transfer_back):
    """Factorized TN contraction of future backbone bundle with arm & right suffix overlaps."""
    a_dim = arm_transfer.shape[1]
    arm_t = jnp.zeros((arm_transfer.shape[0] + 1, a_dim), dtype=jnp.float64)
    arm_t = arm_t.at[0, 0].set(1.0)
    if a_dim > 1:
        arm_t = arm_t.at[1:, 1:].set(arm_transfer[:, 1:])
    # bundle_site: (k_l, 4, 1+bundle_rank, k_r)
    tmp = jnp.einsum('lpuk,ua->lpak', bundle_site, arm_t)
    reading = jnp.einsum('lpak,kb->lpab', tmp, transfer_back)
    weight = head_site @ reading.reshape(reading.shape[0], -1)
    return reading, weight


@jax.jit
def _backbone_carry(reading, root_site):
    return jnp.einsum('lpab,qpab->lq', reading, root_site)


def _uniform_interior(roots, mpo, cap, k_exp, back_tensors=None, back_heads=None, arm_transfers=None):
    """Return maximal contiguous uniform interior slice `(i0, i1)` safe for `lax.scan`.

    Every site `s in [i0, i1)` has identical `(b_l, 4, a, b_r)` with `b_l == b_r`,
    identical MPO shape, identical BT metadata shapes, and `roots[i0 - 1]` has enough
    left rows (`b_l * 4 * a >= cap + max(k_exp, 2)`) that CBE/shift_right produces
    the exact same bond width entering `i0` as between interior sites.
    """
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
    # Ensure site i0 - 1 is guaranteed full-width after L->R absorption so its output bond matches interior
    min_rows = cap + max(k_exp, 2)
    while i0 < i1 and (
        roots[i0 - 1].shape[0] * 4 * roots[i0 - 1].shape[2] < min_rows
        or (i0 >= 2 and roots[i0 - 2].shape[0] * 4 * roots[i0 - 2].shape[2] < roots[i0 - 1].shape[0]
            and roots[i0 - 2].shape[0] * 4 * roots[i0 - 2].shape[2] * 4 * roots[i0 - 1].shape[2] < min_rows)
    ):
        i0 += 1
    if i1 - i0 < 2:
        return 0, 0
    return i0, i1


def _tdvp_substep_trace(
    roots, mpo, right_envs, half_dt, cap, k_exp, krylov_dim, use_cbe,
    back_tensors, back_heads, arm_transfers, protect_trace,
):
    """One symmetric (L->R, R->L) 1-site Arnoldi TDVP + CBE + BT substep using `lax.scan`."""
    n = len(roots)
    use_bt = back_tensors is not None and arm_transfers is not None
    i0, i1 = _uniform_interior(roots, mpo, cap, k_exp, back_tensors, back_heads, arm_transfers)
    has_scan = (i1 - i0) >= 2
    scan_end = i1 - 1  # sites s in [i0, scan_end) have both roots[s] and roots[s+1] uniform

    left_envs = [None] * (n + 1)
    left_envs[0] = jnp.ones((1, 1, 1), dtype=jnp.float64)
    q_roots = list(roots)

    def _lr_step(s, cur, next_r, w_l, w_r, env_l, env_r_next, env_r_next2):
        cur = evolve_site(cur, env_l, w_l, env_r_next, half_dt, krylov_dim)
        if use_cbe and k_exp > 0:
            q_s, bond = expand_bond_cbe(
                cur, next_r, w_l, w_r, env_l, env_r_next2, cap, k_exp, s, protect_trace=protect_trace,
            )
        else:
            q_s, bond = split_right(cur, protect_trace=protect_trace)
        env_l_next = update_left_env(env_l, q_s, w_l)
        bond = evolve_bond(bond, env_l_next, env_r_next, -half_dt, krylov_dim)
        return q_s, bond, env_l_next

    # --- L -> R sweep ---
    if not has_scan or scan_end <= i0:
        for s in range(n - 1):
            q_roots[s], bond, left_envs[s + 1] = _lr_step(
                jnp.asarray(s, dtype=jnp.int64), q_roots[s], q_roots[s + 1],
                mpo[s], mpo[s + 1], left_envs[s], right_envs[s + 1], right_envs[s + 2],
            )
            q_roots[s + 1] = absorb_left(bond, q_roots[s + 1])
        q_roots[n - 1] = evolve_site(q_roots[n - 1], left_envs[n - 1], mpo[n - 1], right_envs[n], half_dt, krylov_dim)
    else:
        for s in range(i0):
            q_roots[s], bond, left_envs[s + 1] = _lr_step(
                jnp.asarray(s, dtype=jnp.int64), q_roots[s], q_roots[s + 1],
                mpo[s], mpo[s + 1], left_envs[s], right_envs[s + 1], right_envs[s + 2],
            )
            if s < i0 - 1:
                q_roots[s + 1] = absorb_left(bond, q_roots[s + 1])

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
            cur = absorb_left(b_in, r_cur)
            q_s, b_out, el_out = _lr_step(sid, cur, r_next, wl, wr, el_in, er1, er2)
            return (b_out, el_out), (q_s, el_out)

        (bond, left_envs[scan_end]), (q_scan, el_scan) = lax.scan(
            lr_scan_fn, (bond, left_envs[i0]), (r_mid, r_nxt, w_mid, w_nxt, re_1, re_2, s_ids),
        )
        q_roots[scan_end] = absorb_left(bond, q_roots[scan_end])
        for s in range(scan_end, n - 1):
            q_roots[s], bond, left_envs[s + 1] = _lr_step(
                jnp.asarray(s, dtype=jnp.int64), q_roots[s], q_roots[s + 1],
                mpo[s], mpo[s + 1], left_envs[s], right_envs[s + 1], right_envs[s + 2],
            )
            q_roots[s + 1] = absorb_left(bond, q_roots[s + 1])
        q_roots[n - 1] = evolve_site(q_roots[n - 1], left_envs[n - 1], mpo[n - 1], right_envs[n], half_dt, krylov_dim)

    # --- R -> L sweep ---
    out_roots = [None] * n
    new_renvs = list(right_envs)
    transfer_back = jnp.ones((1, 1), dtype=jnp.float64) if use_bt else None

    def _rl_step(cur, el, w_s, er_next, bt_s, bh_s, at_s, tb_in):
        cur = evolve_site(cur, el, w_s, er_next, half_dt, krylov_dim)
        if use_bt:
            reading, weight = _backbone_step_prep(bt_s, bh_s, at_s, tb_in)
        else:
            reading, weight = None, None
        bond, r_out = split_left(cur, cap=cap, protect_trace=protect_trace, weight=weight)
        tb_out = _backbone_carry(reading, r_out) if use_bt else tb_in
        er_out = update_right_env(er_next, r_out, w_s)
        bond = evolve_bond(bond, el, er_out, -half_dt, krylov_dim)
        return bond, r_out, er_out, tb_out

    if not has_scan or scan_end <= i0:
        cur = q_roots[n - 1]
        for s in range(n - 1, 0, -1):
            bond, out_roots[s], new_renvs[s], transfer_back = _rl_step(
                cur, left_envs[s], mpo[s], new_renvs[s + 1],
                back_tensors[s] if use_bt else None,
                back_heads[s] if use_bt else None,
                arm_transfers[s] if use_bt else None,
                transfer_back,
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
                transfer_back,
            )
            if s > scan_end:
                cur = absorb_right(q_roots[s - 1], bond)

        el_mid = jnp.concatenate((left_envs[i0][None], el_scan[:-1]), axis=0)
        if use_bt:
            bt_mid = jnp.stack(back_tensors[i0:scan_end])
            bh_mid = jnp.stack(back_heads[i0:scan_end])
            at_mid = jnp.stack(arm_transfers[i0:scan_end])
        else:
            bt_mid = bh_mid = at_mid = jnp.zeros((scan_end - i0,), dtype=jnp.float64)

        def rl_scan_fn(carry, data):
            b_in, er_in, tb_in = carry
            q_s, el_s, w_s, bt_s, bh_s, at_s = data
            cur_s = absorb_right(q_s, b_in)
            b_out, r_out, er_out, tb_out = _rl_step(cur_s, el_s, w_s, er_in, bt_s, bh_s, at_s, tb_in)
            return (b_out, er_out, tb_out), (r_out, er_out)

        tb_init = jnp.zeros((1,), dtype=jnp.float64) if not use_bt else transfer_back
        (bond, new_renvs[i0], tb_end), (r_scan, er_scan) = lax.scan(
            rl_scan_fn, (bond, new_renvs[scan_end], tb_init),
            (q_scan, el_mid, w_mid, bt_mid, bh_mid, at_mid), reverse=True,
        )
        if use_bt:
            transfer_back = tb_end
        for k in range(scan_end - i0):
            out_roots[i0 + k] = r_scan[k]
            new_renvs[i0 + k] = er_scan[k]

        cur = absorb_right(q_roots[i0 - 1], bond)
        for s in range(i0 - 1, 0, -1):
            bond, out_roots[s], new_renvs[s], transfer_back = _rl_step(
                cur, left_envs[s], mpo[s], new_renvs[s + 1],
                back_tensors[s] if use_bt else None,
                back_heads[s] if use_bt else None,
                arm_transfers[s] if use_bt else None,
                transfer_back,
            )
            cur = absorb_right(q_roots[s - 1], bond)
        out_roots[0] = evolve_site(cur, left_envs[0], mpo[0], new_renvs[1], half_dt, krylov_dim)

    return tuple(out_roots), tuple(new_renvs)


def _tdvp_core(
    roots, mpo, duration, center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
    back_tensors, back_heads, arm_transfers, protect_trace,
):
    """Traceable full symmetric 1-site Arnoldi TDVP (+ CBE + BT) with interior `lax.scan`."""
    n = len(roots)
    roots = list(roots)
    if n == 1:
        e1 = jnp.ones((1, 1, 1), dtype=jnp.float64)
        dt_sub = jnp.asarray(duration / n_substeps, dtype=jnp.float64)
        def _single(r, _):
            return evolve_site(r, e1, mpo[0], e1, dt_sub, krylov_dim), None
        r0, _ = lax.scan(_single, roots[0], None, length=n_substeps)
        return (r0,)

    # Move canonical center back to site 0 using interior scan when possible
    if center > 0:
        if center == n - 1:
            i0_sh, i1_sh = _uniform_interior(roots, mpo, cap, 0)
            if i1_sh - i0_sh >= 2:
                b_mid = roots[i0_sh].shape[0]
                target_cols = (b_mid + 1) if protect_trace else b_mid
                for s in range(n - 1, i1_sh - 1, -1):
                    c_b, roots[s] = split_left(roots[s], cap=math.inf, protect_trace=protect_trace)
                    if s > i1_sh:
                        roots[s - 1] = absorb_right(roots[s - 1], c_b)
                while i1_sh - i0_sh >= 2 and c_b.shape != (b_mid, target_cols):
                    i1_sh -= 1
                    roots[i1_sh] = absorb_right(roots[i1_sh], c_b)
                    c_b, roots[i1_sh] = split_left(roots[i1_sh], cap=math.inf, protect_trace=protect_trace)
                if i1_sh - i0_sh >= 2 and c_b.shape == (b_mid, target_cols):
                    r_sh_in = jnp.stack(roots[i0_sh:i1_sh])
                    def _shl_scan(c_in, r_s):
                        cur = absorb_right(r_s, c_in)
                        c_out, q_out = split_left(cur, cap=math.inf, protect_trace=protect_trace)
                        return c_out, q_out
                    c_b, r_sh_out = lax.scan(_shl_scan, c_b, r_sh_in, reverse=True)
                    for k in range(i1_sh - i0_sh):
                        roots[i0_sh + k] = r_sh_out[k]
                    roots[i0_sh - 1] = absorb_right(roots[i0_sh - 1], c_b)
                    for s in range(i0_sh - 1, 0, -1):
                        roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], protect_trace=protect_trace)
                else:
                    roots[i1_sh - 1] = absorb_right(roots[i1_sh - 1], c_b)
                    for s in range(i1_sh - 1, 0, -1):
                        roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], protect_trace=protect_trace)
            else:
                for s in range(n - 1, 0, -1):
                    roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], protect_trace=protect_trace)
        else:
            for s in range(center, 0, -1):
                roots[s - 1], roots[s] = shift_left(roots[s - 1], roots[s], protect_trace=protect_trace)

    # Build initial right environments using interior scan
    right_envs = [None] * (n + 1)
    right_envs[n] = jnp.ones((1, 1, 1), dtype=jnp.float64)
    i0_re, i1_re = _uniform_interior(roots, mpo, cap, 0)
    if i1_re - i0_re >= 2:
        for s in range(n - 1, i1_re - 1, -1):
            right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])
        def _re_scan(er_next, data):
            r_s, w_s = data
            er_cur = update_right_env(er_next, r_s, w_s)
            return er_cur, er_cur
        _, re_mid = lax.scan(
            _re_scan, right_envs[i1_re],
            (jnp.stack(roots[i0_re:i1_re]), jnp.stack(mpo[i0_re:i1_re])),
            reverse=True,
        )
        for k in range(i1_re - i0_re):
            right_envs[i0_re + k] = re_mid[k]
        for s in range(i0_re - 1, 0, -1):
            right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])
    else:
        for s in range(n - 1, 0, -1):
            right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])

    # Zero-error CBE pre-expansion when any bond is still unpadded below cap (direct unpadded callers)
    needs_pre = use_cbe and k_exp > 0 and any(
        roots[s].shape[3] < min(
            cap,
            roots[s].shape[0] * 4 * roots[s].shape[2],
            roots[s + 1].shape[3] * 4 * roots[s + 1].shape[2],
        )
        for s in range(n - 1)
    )
    if needs_pre:
        left_env = jnp.ones((1, 1, 1), dtype=jnp.float64)
        for s in range(n - 1):
            roots[s], bond = expand_bond_cbe(
                roots[s], roots[s + 1], mpo[s], mpo[s + 1],
                left_env, right_envs[s + 2], cap, k_exp, jnp.asarray(s, dtype=jnp.int64),
                protect_trace=protect_trace,
            )
            left_env = update_left_env(left_env, roots[s], mpo[s])
            roots[s + 1] = absorb_left(bond, roots[s + 1])
        for s in range(n - 1, 0, -1):
            bond, roots[s] = split_left(roots[s], cap=math.inf, protect_trace=protect_trace)
            right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])
            roots[s - 1] = absorb_right(roots[s - 1], bond)

    half_dt = jnp.asarray(duration / (2.0 * n_substeps), dtype=jnp.float64)
    roots_t, renvs_t = tuple(roots), tuple(right_envs)

    # Run substep 0; if subsequent substeps are stationary, compile once via lax.scan
    prev_shapes = tuple(r.shape for r in roots_t)
    roots_t, renvs_t = _tdvp_substep_trace(
        roots_t, mpo, renvs_t, half_dt, cap, k_exp, krylov_dim, use_cbe,
        back_tensors, back_heads, arm_transfers, protect_trace,
    )
    rem = n_substeps - 1
    if rem > 0 and tuple(r.shape for r in roots_t) != prev_shapes:
        prev_shapes = tuple(r.shape for r in roots_t)
        roots_t, renvs_t = _tdvp_substep_trace(
            roots_t, mpo, renvs_t, half_dt, cap, k_exp, krylov_dim, use_cbe,
            back_tensors, back_heads, arm_transfers, protect_trace,
        )
        rem -= 1
    if rem > 0:
        if tuple(r.shape for r in roots_t) == prev_shapes:
            def _sub_body(carry, _):
                r_c, re_c = carry
                return _tdvp_substep_trace(
                    r_c, mpo, re_c, half_dt, cap, k_exp, krylov_dim, use_cbe,
                    back_tensors, back_heads, arm_transfers, protect_trace,
                ), None
            (roots_t, _), _ = lax.scan(_sub_body, (roots_t, renvs_t), None, length=rem)
        else:
            for _ in range(rem):
                roots_t, renvs_t = _tdvp_substep_trace(
                    roots_t, mpo, renvs_t, half_dt, cap, k_exp, krylov_dim, use_cbe,
                    back_tensors, back_heads, arm_transfers, protect_trace,
                )
    return roots_t


@partial(jax.jit, static_argnames=('center', 'cap', 'k_exp', 'krylov_dim', 'n_substeps', 'use_cbe', 'protect_trace'))
def _apply_tdvp_jit(
    roots, mpo, duration, center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
    back_tensors, back_heads, arm_transfers, protect_trace,
):
    return _tdvp_core(
        roots, mpo, duration, center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
        back_tensors, back_heads, arm_transfers, protect_trace,
    )


def apply_tdvp(
    roots,
    mpo,
    duration,
    center,
    cap=16,
    *,
    k_exp=4,
    krylov_dim=10,
    n_substeps=1,
    use_cbe=True,
    back_bundle=None,
    arm_transfers=None,
    protect_trace=True,
):
    """Symmetric 2nd-order 1-site Arnoldi TDVP (+ CBE + Backbone BT)."""
    n = len(roots)
    use_bt = back_bundle is not None and arm_transfers is not None
    back_tensors, back_heads = back_bundle if use_bt else (None, None)
    arm_t = tuple(arm_transfers) if use_bt else None
    out = _apply_tdvp_jit(
        tuple(roots), tuple(mpo), jnp.asarray(duration, dtype=jnp.float64),
        center, cap, k_exp, krylov_dim, n_substeps, use_cbe,
        back_tensors, back_heads, arm_t, protect_trace,
    )
    return list(out)


def _arm_sweep_trace(
    r_cur, a_cur, at_cur, mpo, gates, bundles, arm_rank, back_rank, k_exp,
    trace_vec, bundle_scale, protect_trace, uniform_arms, preserve_vacuum=True,
):
    """Traceable L->R arm update sweep using `lax.scan` over uniform interior sites."""
    n_sites = len(r_cur)
    r_list = list(r_cur)
    a_list = list(a_cur)
    at_list = list(at_cur) if at_cur is not None else None
    i0_a, i1_a = (_uniform_interior(r_list, mpo, back_rank, k_exp) if uniform_arms else (0, 0))
    if i1_a - i0_a >= 2:
        for s in range(i0_a):
            if s:
                r_list[s - 1], r_list[s] = shift_right(r_list[s - 1], r_list[s], protect_trace=protect_trace)
            if bundles is not None:
                r_list[s], a_list[s], tr = update_arm(
                    r_list[s], a_list[s], gates[s], arm_rank, *bundles[s],
                    trace_vec=trace_vec, bundle_scale=bundle_scale,
                    protect_trace=protect_trace, preserve_vacuum=preserve_vacuum,
                )
                if at_list is not None:
                    at_list[s] = tr
            else:
                r_list[s], a_list[s], _ = update_arm(
                    r_list[s], a_list[s], gates[s], arm_rank,
                    trace_vec=trace_vec, bundle_scale=bundle_scale,
                    protect_trace=protect_trace, preserve_vacuum=preserve_vacuum,
                )
        r_list[i0_a - 1], c_b = split_right(r_list[i0_a - 1], protect_trace=protect_trace)
        r_mid = jnp.stack(r_list[i0_a:i1_a])
        a_mid = tuple(jnp.stack([a_list[s][m] for s in range(i0_a, i1_a)]) for m in range(len(a_list[0])))
        g_mid = tuple(jnp.stack([gates[s][m] for s in range(i0_a, i1_a)]) for m in range(len(gates[0])))
        if bundles is not None:
            b_mid = tuple(jnp.stack([bundles[s][0][m] for s in range(i0_a, i1_a)]) for m in range(len(bundles[0][0])))
            h_mid = tuple(jnp.stack([bundles[s][1][m] for s in range(i0_a, i1_a)]) for m in range(len(bundles[0][1])))
        else:
            b_mid = h_mid = None

        def _arm_scan(c_in, data):
            r_s, a_s, g_s, b_s, h_s = data
            cur = absorb_left(c_in, r_s)
            if bundles is not None:
                cur, a_new, tr = update_arm(
                    cur, a_s, g_s, arm_rank, b_s, h_s,
                    trace_vec=trace_vec, bundle_scale=bundle_scale,
                    protect_trace=protect_trace, preserve_vacuum=preserve_vacuum,
                )
            else:
                cur, a_new, tr = update_arm(
                    cur, a_s, g_s, arm_rank,
                    trace_vec=trace_vec, bundle_scale=bundle_scale,
                    protect_trace=protect_trace, preserve_vacuum=preserve_vacuum,
                )
            q_s, c_out = split_right(cur, protect_trace=protect_trace)
            return c_out, (q_s, a_new, tr)

        scan_data = (
            r_mid, a_mid, g_mid,
            b_mid if bundles is not None else jnp.zeros((i1_a - i0_a,), dtype=jnp.float64),
            h_mid if bundles is not None else jnp.zeros((i1_a - i0_a,), dtype=jnp.float64),
        )
        c_b, (q_mid, a_mid_new, tr_mid) = lax.scan(_arm_scan, c_b, scan_data)
        for k in range(i1_a - i0_a):
            s = i0_a + k
            r_list[s] = q_mid[k]
            a_list[s] = tuple(a_mid_new[m][k] for m in range(len(a_mid_new)))
            if at_list is not None and bundles is not None:
                at_list[s] = tr_mid[k]
        r_list[i1_a] = absorb_left(c_b, r_list[i1_a])
        for s in range(i1_a, n_sites):
            if s > i1_a:
                r_list[s - 1], r_list[s] = shift_right(r_list[s - 1], r_list[s], protect_trace=protect_trace)
            if bundles is not None:
                r_list[s], a_list[s], tr = update_arm(
                    r_list[s], a_list[s], gates[s], arm_rank, *bundles[s],
                    trace_vec=trace_vec, bundle_scale=bundle_scale,
                    protect_trace=protect_trace, preserve_vacuum=preserve_vacuum,
                )
                if at_list is not None:
                    at_list[s] = tr
            else:
                r_list[s], a_list[s], _ = update_arm(
                    r_list[s], a_list[s], gates[s], arm_rank,
                    trace_vec=trace_vec, bundle_scale=bundle_scale,
                    protect_trace=protect_trace, preserve_vacuum=preserve_vacuum,
                )
    else:
        for s in range(n_sites):
            if s:
                r_list[s - 1], r_list[s] = shift_right(r_list[s - 1], r_list[s], protect_trace=protect_trace)
            if bundles is not None:
                r_list[s], a_list[s], tr = update_arm(
                    r_list[s], a_list[s], gates[s], arm_rank, *bundles[s],
                    trace_vec=trace_vec, bundle_scale=bundle_scale,
                    protect_trace=protect_trace, preserve_vacuum=preserve_vacuum,
                )
                if at_list is not None:
                    at_list[s] = tr
            else:
                r_list[s], a_list[s], _ = update_arm(
                    r_list[s], a_list[s], gates[s], arm_rank,
                    trace_vec=trace_vec, bundle_scale=bundle_scale,
                    protect_trace=protect_trace, preserve_vacuum=preserve_vacuum,
                )
    return tuple(r_list), tuple(a_list), (tuple(at_list) if at_list is not None else None)


def _pre_expand_cbe(roots, mpo, cap, k_exp, protect_trace=True):
    """Single zero-error 2-site CBE L->R + R->L sweep at t=0 to seed tangent space."""
    n = len(roots)
    if n <= 1 or k_exp <= 0:
        return list(roots)
    roots = list(roots)
    right_envs = [None] * (n + 1)
    right_envs[n] = jnp.ones((1, 1, 1), dtype=jnp.float64)
    for s in range(n - 1, 0, -1):
        right_envs[s] = update_right_env(right_envs[s + 1], roots[s], mpo[s])
    left_env = jnp.ones((1, 1, 1), dtype=jnp.float64)
    for s in range(n - 1):
        roots[s], bond = expand_bond_cbe(
            roots[s], roots[s + 1], mpo[s], mpo[s + 1],
            left_env, right_envs[s + 2], cap, k_exp, jnp.asarray(s, dtype=jnp.int64),
            protect_trace=protect_trace,
        )
        left_env = update_left_env(left_env, roots[s], mpo[s])
        roots[s + 1] = absorb_left(bond, roots[s + 1])
    for s in range(n - 1, 0, -1):
        bond, roots[s] = split_left(roots[s], cap=cap, protect_trace=protect_trace)
        roots[s - 1] = absorb_right(roots[s - 1], bond)
    return roots


# ---------------------------------------------------------------------------
# 6. Backward future comb, whitening, arm bundles, and backbone bundle
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=('pad_bond',))
def root_grams(roots, pad_bond):
    """Exact real arm Gram matrices G_s[i, j] for every site on the real Pauli comb."""
    frame = vacuum_frame(roots)
    n = len(roots)
    left_env = [jnp.ones((1, 1), dtype=jnp.float64)]
    for s in range(n - 1):
        tmp = jnp.einsum('ac,cpd->apd', left_env[-1], frame[s])
        left_env.append(jnp.einsum('apb,apd->bd', frame[s], tmp))
    right_env = [None] * n
    right_env[-1] = jnp.ones((1, 1), dtype=jnp.float64)
    for s in range(n - 1, 0, -1):
        tmp = jnp.einsum('apb,bd->apd', frame[s], right_env[s])
        right_env[s - 1] = jnp.einsum('apd,cpd->ac', tmp, frame[s])

    grams, vacs = [], []
    for s in range(n):
        core = roots[s]  # (b_l, 4, a, b_r)
        b_arm = core.shape[2]
        tmp = jnp.einsum('ac,cpjb->apjb', left_env[s], core)
        tmp = jnp.einsum('apjb,bd->apjd', tmp, right_env[s])
        g = jnp.einsum('apid,apjd->ij', core, tmp)
        # Active weight: exclude pure identity component if desired; g[0,0] = ||O||_F^2
        vacs.append(g[0, 0])
        grams.append(jnp.pad(g, ((0, pad_bond - b_arm), (0, pad_bond - b_arm))))
    return tuple(grams), tuple(vacs)


@partial(jax.jit, static_argnames=('cap',))
def _compress_backbone_site(site_core, left_gram, right_overlap, site, cap, seed):
    """Compress one real backbone site `(terms, b_l, 4, p_arm, b_r)` via factorized TN sketching."""
    # right_overlap: (terms, b_r, cap_r)
    contracted = jnp.einsum('tlpuk,tkr->tlpur', site_core, right_overlap)
    terms, b_l, d_p, p_arm, cap_r = contracted.shape
    tails = contracted.reshape(terms, b_l, d_p * p_arm * cap_r)
    cols = tails.shape[2]
    rank = min(cap, cols)
    if cols <= cap:
        basis = jnp.eye(cols, dtype=jnp.float64)
        ov = tails
    else:
        sketch_dim = min(cols, rank + _OVERSAMPLE)
        omega = jax.random.normal(jax.random.PRNGKey(seed + 31 * site), (cols, sketch_dim), dtype=jnp.float64)
        weighted = jnp.einsum('tab,tbc->tac', left_gram, tails)
        sketch = jnp.einsum('tac,taq->cq', tails, jnp.einsum('tac,cq->taq', weighted, omega))
        frame, _ = comb.qr(sketch)
        reduced = jnp.einsum('tac,cq->taq', tails, frame)
        core_mat = jnp.einsum('taq,tas->qs', reduced, jnp.einsum('tab,tbs->tas', left_gram, reduced))
        _, vecs = jnp.linalg.eigh(core_mat)
        top = vecs[:, ::-1][:, :rank]
        basis = (frame @ top).T  # (rank, cols)
        ov = jnp.einsum('taq,qk->tak', reduced, top)

    h_gram = jnp.einsum('tak,tal->kl', ov, jnp.einsum('tab,tbl->tal', left_gram, ov))
    vals, vecs = jnp.linalg.eigh(h_gram)
    head = jnp.sqrt(jnp.clip(vals, 0.0))[:, None] * vecs.T
    tensor = basis.reshape(rank, d_p, p_arm, cap_r)
    return tensor, head, ov


@jax.jit
def _backbone_left_gram_step(left_gram, site_core):
    tmp = jnp.einsum('tab,tbpur->tapur', left_gram, site_core)
    return jnp.einsum('tapur,tapus->trs', site_core, tmp)


def compress_backbone(proj_roots, cap, seed=0):
    n = len(proj_roots)
    terms = proj_roots[0].shape[0]
    left_grams = [jnp.ones((terms, 1, 1), dtype=jnp.float64)]
    for s in range(n - 1):
        left_grams.append(_backbone_left_gram_step(left_grams[-1], proj_roots[s]))

    back_tensors = [None] * n
    back_heads = [None] * n
    overlap = jnp.ones((terms, 1, 1), dtype=jnp.float64)
    for s in range(n - 1, 0, -1):
        back_tensors[s], back_heads[s], overlap = _compress_backbone_site(
            proj_roots[s], left_grams[s], overlap, s, cap, seed,
        )
    return tuple(back_tensors), tuple(back_heads)


def build_future_mb(
    n_sites,
    mpo_adj,
    site_params,
    shared_bath,
    step_fs,
    *,
    degree=4,
    metric='full',
    observables=None,
    max_lags=60,
    stop_tol=2e-3,
    dual_arm_rank=6,
    dual_back_rank=12,
    bundle_rank=12,
    backbone_bt=True,
    backbone_bundle_rank=16,
    k_exp=4,
    krylov_dim=10,
    n_substeps=1,
    seed=0,
    guard_ratio=5.0,
    basis='bargmann',
    skip_whitening=False,
    adjoint_bath=True,
    guide=None,
):
    """Build per-site whitening, arm bundles, and backbone bundle from backward (or pilot forward) comb."""
    dim = (degree + 1) * (degree + 2) // 2
    has_bath = site_params is not None and len(site_params) > 0 and site_params[0].shape[0] > 0
    mode_counts = (
        ([site_params[0].shape[0]] * n_sites if shared_bath else [p.shape[0] for p in site_params])
        if has_bath else [0] * n_sites
    )
    if metric == 'plain':
        return dict(whitening=None, inverse=None, bundles=None, back_bundle=None,
                    info=dict(metric='plain', basis=basis))
    if (basis == 'wh' or skip_whitening) and metric == 'local':
        raise ValueError("metric='local' requires single-mode Bargmann whitening.")

    if observables is None:
        observables = [excitation_number_roots(n_sites), collective_intensity_roots(n_sites)]

    use_wh = basis == 'wh'
    if use_wh and has_bath:
        t_vec = gaussian.wh_trace_vector(degree)
        t_norm = float(jnp.linalg.norm(t_vec))
        init_vec = (t_vec / t_norm) if adjoint_bath else None
        adj_trace_vec = (jnp.zeros((dim,), dtype=jnp.float64).at[0].set(t_norm) if adjoint_bath else t_vec)
        gate_fn = gaussian.wh_mode_gates
    else:
        t_norm, init_vec, adj_trace_vec = 1.0, None, None
        gate_fn = gaussian.mode_gates

    if has_bath:
        raw_shared = (gate_fn(site_params[0], jnp.asarray(step_fs), degree, adjoint=adjoint_bath)
                      if shared_bath else None)
        step_gates = []
        for s in range(n_sites):
            raw_g = (raw_shared if shared_bath
                     else gate_fn(site_params[s], jnp.asarray(step_fs), degree, adjoint=adjoint_bath))
            if guide is not None and guide['whitening'] is not None:
                w_g, wi_g = guide['whitening'][s], guide['inverse'][s]
                raw_g = w_g[:, None] @ (raw_g @ wi_g[:, None])
            step_gates.append(tuple(raw_g[k] for k in range(raw_g.shape[0])))
        site_dims = tuple(tuple(dim for _ in range(m)) for m in mode_counts)
    else:
        step_gates = None
        site_dims = None

    total = ([jnp.zeros((m, dim, dim), dtype=jnp.float64) for m in mode_counts]
             if (has_bath and not use_wh) else None)
    vac_sum = [jnp.asarray(0.0, dtype=jnp.float64) for _ in range(n_sites)]
    with_bundles = metric == 'full' and has_bath
    with_backbone = metric == 'full' and backbone_bt and n_sites > 1
    terms = [([], []) for _ in range(n_sites)] if with_bundles else None
    root_terms = [[] for _ in range(n_sites)] if with_backbone else None
    lags_used = []

    uniform_dual_arms = (
        has_bath and n_sites >= 4 and len(set(mode_counts)) == 1
    )
    step_arr = jnp.asarray(step_fs, dtype=jnp.float64)
    g_bundles = guide['bundles'] if guide is not None else None
    g_back = guide['back_bundle'] if guide is not None else None
    g_back_tensors, g_back_heads = g_back if g_back is not None else (None, None)
    g_b_rank = (guide['info'].get('bundle_rank') or 0) if (guide is not None and g_bundles is not None) else 0

    @jax.jit
    def _lag_step_fn(r_cur, a_cur, at_cur):
        if has_bath:
            r_cur, a_cur, at_cur = _arm_sweep_trace(
                r_cur, a_cur, at_cur, mpo_adj, step_gates, g_bundles,
                dual_arm_rank, dual_back_rank, k_exp,
                adj_trace_vec, t_norm, True, uniform_dual_arms,
                preserve_vacuum=not adjoint_bath,
            )
            center = n_sites - 1
        else:
            center = 0
        r_cur = _tdvp_core(
            r_cur, mpo_adj, step_arr, center, dual_back_rank,
            k_exp, krylov_dim, n_substeps, True, g_back_tensors, g_back_heads, at_cur, True,
        )
        grams, vacs = root_grams(r_cur, dual_arm_rank if has_bath else 1)
        return r_cur, a_cur, at_cur, grams, vacs

    for obs0 in observables:
        # Normalize observable so all observables contribute comparably to Gramian
        f0 = vacuum_frame(obs0)
        nrm0 = float(jnp.sqrt(jnp.maximum(inner_product_frames(f0, f0), 1e-30)))
        roots = [obs0[0] / nrm0] + list(obs0[1:])
        roots = canonicalize(roots, protect_trace=True)
        arms = (comb.initial_arms(site_dims, n_sites, init_vec=init_vec, bond=dual_arm_rank)
                if has_bath else None)
        roots = pad_roots(roots, dual_arm_rank, dual_back_rank, site_dims, protect_trace=True)
        roots = _pre_expand_cbe(roots, mpo_adj, dual_back_rank, k_exp, protect_trace=True)
        roots_t = tuple(roots)
        arms_t = tuple(arms) if arms is not None else None
        at_t = (
            tuple(jnp.zeros((g_b_rank, roots_t[s].shape[2]), dtype=jnp.float64) for s in range(n_sites))
            if g_back is not None else None
        )

        cum_norm, quiet, used, norm_init = 0.0, 0, 0, 0.0
        for lag in range(max_lags):
            roots_t, arms_t, at_t, grams, vacs = _lag_step_fn(roots_t, arms_t, at_t)
            v_mean = sum(float(x) for x in vacs) / n_sites
            if lag == 0:
                norm_init = v_mean
            elif adjoint_bath and guard_ratio > 0.0 and used >= 3 and norm_init > 0.0 and v_mean > guard_ratio * norm_init:
                break

            lag_weight = 0.0
            for s in range(n_sites):
                vac_sum[s] = vac_sum[s] + vacs[s]
                if has_bath:
                    padded = future.pad_arm(arms_t[s], dual_arm_rank)
                    if not use_wh:
                        marginal = future.mode_marginals(padded, grams[s])
                        total[s] = total[s] + marginal
                        lag_weight += float(jnp.sum(jnp.diagonal(marginal[:, 1:, 1:], axis1=-2, axis2=-1)))
                    else:
                        lag_weight += float(jnp.sum(jnp.diagonal(grams[s])[1:]))
                    if with_bundles:
                        terms[s][0].append(padded)
                        terms[s][1].append(grams[s])
                else:
                    lag_weight += float(vacs[s])
                if with_backbone:
                    root_terms[s].append(roots_t[s])
            used = lag + 1
            if stop_tol > 0.0:
                cum_norm += lag_weight
                quiet = quiet + 1 if (used >= 3 and cum_norm > 0.0 and lag_weight <= stop_tol * cum_norm) else 0
                if quiet >= 2:
                    break
        lags_used.append(used)

    whitening = inverse = bundles = None
    min_eigs = []
    arm_overlaps = [None] * n_sites
    if has_bath:
        if not (use_wh or skip_whitening):
            whitening, inverse = [], []
            for s in range(n_sites):
                site_tot = total[s]
                if guide is not None and guide['inverse'] is not None:
                    wi_g = guide['inverse'][s]
                    site_tot = jnp.einsum('mia,mab,mjb->mij', wi_g, site_tot, wi_g)
                vac = jnp.maximum(vac_sum[s], 1e-30)
                w, w_inv, ready, min_eig = future.whiten_metric(site_tot / vac)
                if not bool(jnp.all(ready)):
                    raise RuntimeError(f'Many-body whitening failed on site {s}.')
                whitening.append(w)
                inverse.append(w_inv)
                min_eigs.append(float(jnp.min(min_eig)))
        if with_bundles:
            bundles = []
            for s in range(n_sites):
                padded_list, gram_list = terms[s]
                m = mode_counts[s]
                tests = jax.random.normal(
                    jax.random.PRNGKey(seed + s),
                    (m, dim * bundle_rank, bundle_rank + _OVERSAMPLE),
                )
                arms_arr = jnp.stack(padded_list, axis=1)
                if guide is not None and guide['inverse'] is not None:
                    arms_arr = jnp.einsum('mtink,mpn->mtipk', arms_arr, guide['inverse'][s])
                tensors, weight, arm_ov = future.compress_bundle(
                    arms_arr, jnp.stack(gram_list), tests, bundle_rank,
                )
                terms[s] = None
                factors = future.bundle_heads(tensors, weight, scale=t_norm)
                if inverse is not None:
                    tensors = future.change_coordinates(tensors, inverse[s])
                bundles.append((
                    tuple(tensors[k] for k in range(m - 1)) + (tensors[-1][:, :, :1],),
                    tuple(factors[k] for k in range(m)),
                ))
                arm_overlaps[s] = arm_ov

    back_bundle = None
    if with_backbone:
        bond_dims = [1] + [0] * (n_sites - 1) + [1]
        for s in range(n_sites - 1):
            bond_dims[s + 1] = max(r_t.shape[3] for r_t in root_terms[s])
        proj_roots = []
        for s in range(n_sites):
            projected = []
            for t_idx, r_t in enumerate(root_terms[s]):
                # r_t: (b_l, 4, b_arm, b_r)
                if has_bath and with_bundles:
                    b_arm = r_t.shape[2]
                    vac = r_t[:, :, :1, :]
                    if b_arm > 1:
                        mem = jnp.einsum('lpib,ik->lpkb', r_t[:, :, 1:, :], arm_overlaps[s][t_idx, 1:b_arm, :])
                    else:
                        mem = jnp.zeros((r_t.shape[0], 4, bundle_rank, r_t.shape[3]), dtype=jnp.float64)
                    proj = jnp.concatenate((vac, mem), axis=2)
                else:
                    proj = r_t[:, :, :1, :]
                padded = jnp.pad(
                    proj,
                    ((0, bond_dims[s] - proj.shape[0]), (0, 0), (0, 0), (0, bond_dims[s + 1] - proj.shape[3])),
                )
                projected.append(padded)
            root_terms[s] = None
            proj_roots.append(jnp.stack(projected, axis=0))
        back_bundle = compress_backbone(proj_roots, backbone_bundle_rank, seed=seed)

    info = dict(
        metric=metric,
        basis=basis,
        observables=len(observables),
        lags_used=lags_used,
        min_scaled_eigenvalue=min(min_eigs) if min_eigs else None,
        bundle_rank=bundle_rank if with_bundles else None,
        backbone_bt=with_backbone,
        backbone_bundle_rank=backbone_bundle_rank if with_backbone else None,
    )
    return dict(whitening=whitening, inverse=inverse, bundles=bundles,
                back_bundle=back_bundle, info=info)


# ---------------------------------------------------------------------------
# 7. High-level driver for N-QD collective waveguide superradiance + phonon bath
# ---------------------------------------------------------------------------

def solve_superradiance(
    n_sites,
    gamma_coll_inv_fs,
    t_max_fs,
    step_fs,
    *,
    bath=None,
    detunings_rad_fs=None,
    gamma_loc_inv_fs=0.0,
    gamma_deph_inv_fs=0.0,
    j_coll_inv_fs=0.0,
    init_roots=None,
    degree=4,
    arm_rank=8,
    back_rank=16,
    metric='full',
    backbone_bt=True,
    observables=None,
    max_lags=60,
    stop_tol=2e-3,
    dual_arm_rank=6,
    dual_back_rank=12,
    bundle_rank=12,
    backbone_bundle_rank=16,
    k_exp=4,
    krylov_dim=10,
    n_substeps=None,
    seed=0,
    emit=None,
    basis='bargmann',
    protect_trace=True,
    skip_whitening=False,
    dual_guide=False,
    future_metric=None,
):
    """Simulate N two-level quantum dots with collective waveguide emission and local phonon baths.

    All times in fs, rates (gamma_coll_inv_fs, detunings_rad_fs) in fs^-1 (rad/fs).
    Bath dict uses tnbt.gaussian conventions: freq, rate in cm^-1, hr dimensionless, temp in K.
    """
    if basis not in ('bargmann', 'wh'):
        raise ValueError(f"basis must be 'bargmann' or 'wh', got {basis!r}.")
    if basis == 'wh' and degree % 2 != 0:
        raise ValueError(f"basis='wh' requires an even degree for exact trace preservation, got {degree}.")
    if metric != 'plain' and not protect_trace:
        raise ValueError('Balanced truncation requires protect_trace=True to separate the trace mode.')
    if (basis == 'wh' or skip_whitening) and metric == 'local':
        raise ValueError("metric='local' requires single-mode Bargmann whitening.")
    if n_substeps is None:
        # Keep ||half_dt * L_eff||_op ~ gamma * N * dt / (2 * n_substeps) <= 0.25
        rate_scale = (gamma_coll_inv_fs + abs(j_coll_inv_fs)) * n_sites + gamma_loc_inv_fs + gamma_deph_inv_fs
        if detunings_rad_fs is not None:
            rate_scale += float(np.max(np.abs(detunings_rad_fs)))
        n_substeps = max(1, int(math.ceil(rate_scale * step_fs / 0.5)))

    mpo_fwd = build_superradiance_mpo(
        n_sites, gamma_coll_inv_fs, detunings=detunings_rad_fs,
        gamma_loc=gamma_loc_inv_fs, gamma_deph=gamma_deph_inv_fs,
        j_coll=j_coll_inv_fs, adjoint=False,
    )
    mpo_adj = build_superradiance_mpo(
        n_sites, gamma_coll_inv_fs, detunings=detunings_rad_fs,
        gamma_loc=gamma_loc_inv_fs, gamma_deph=gamma_deph_inv_fs,
        j_coll=j_coll_inv_fs, adjoint=True,
    )

    has_bath = bath is not None
    if has_bath:
        raw_baths, shared_bath = gaussian.normalize_bath(bath, n_sites)
        site_params = [gaussian.bath_parameters(raw) for raw in raw_baths]
        has_bath = site_params[0].shape[0] > 0
    else:
        site_params, shared_bath = None, True

    if basis == 'wh' and has_bath:
        gate_fn = gaussian.wh_mode_gates
        trace_vec = gaussian.wh_trace_vector(degree)
        bundle_scale = float(jnp.linalg.norm(trace_vec))
        max_modes = max(p.shape[0] for p in site_params)
        if protect_trace and (bundle_scale ** max_modes) > 1e12:
            raise ValueError(
                f"basis='wh' with protect_trace=True has trace condition number "
                f"||t||^M = {bundle_scale ** max_modes:.2e} > 1e12 (M={max_modes}, D={degree}); "
                f"use basis='bargmann' (thermal-weighted orthonormal Hermite, ||t||=1) for large mode counts."
            )
    else:
        gate_fn = gaussian.mode_gates
        trace_vec, bundle_scale = None, 1.0

    if future_metric is not None:
        fut = future_metric
    else:
        guide = None
        if dual_guide and metric != 'plain':
            init_pilot = all_excited_roots(n_sites) if init_roots is None else init_roots
            guide = build_future_mb(
                n_sites, mpo_fwd, site_params, shared_bath, step_fs,
                degree=degree, metric=metric, observables=[init_pilot],
                max_lags=max_lags, stop_tol=stop_tol,
                dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=backbone_bundle_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps, seed=seed,
                basis=basis, skip_whitening=skip_whitening, adjoint_bath=False,
            )
        fut = build_future_mb(
            n_sites, mpo_adj, site_params, shared_bath, step_fs,
            degree=degree, metric=metric, observables=observables,
            max_lags=max_lags, stop_tol=stop_tol,
            dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
            bundle_rank=bundle_rank, backbone_bt=backbone_bt,
            backbone_bundle_rank=backbone_bundle_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps, seed=seed,
            basis=basis, skip_whitening=skip_whitening, guide=guide,
        )
    bundles = fut['bundles']
    back_bundle = fut['back_bundle']

    if has_bath:
        step_arr = jnp.asarray(step_fs, dtype=jnp.float64)
        if shared_bath:
            raw_g = gate_fn(site_params[0], step_arr, degree, adjoint=False)
            raw_gates_list = [raw_g] * n_sites
        else:
            raw_gates_list = [gate_fn(p, step_arr, degree, adjoint=False) for p in site_params]
        gates = []
        for s in range(n_sites):
            sg = raw_gates_list[s]
            if fut['whitening'] is not None:
                w, wi = fut['whitening'][s], fut['inverse'][s]
                sg = w[:, None] @ (sg @ wi[:, None])
            gates.append(tuple(sg[k] for k in range(sg.shape[0])))
        gates = tuple(gates)
        site_dims = tuple(tuple(g.shape[-1] for g in sg) for sg in gates)
        arms = comb.initial_arms(site_dims, n_sites, bond=arm_rank)
    else:
        gates = arms = site_dims = None

    roots = canonicalize(
        all_excited_roots(n_sites) if init_roots is None else init_roots,
        protect_trace=protect_trace,
    )
    roots = pad_roots(roots, arm_rank, back_rank, site_dims, protect_trace=protect_trace)
    roots = _pre_expand_cbe(roots, mpo_fwd, back_rank, k_exp, protect_trace=protect_trace)
    eff_bundle_rank = (fut['info'].get('bundle_rank') or 0) if (has_bath and bundles is not None) else 0
    arm_transfers = (
        tuple(
            jnp.zeros((eff_bundle_rank, roots[s].shape[2]), dtype=jnp.float64)
            for s in range(n_sites)
        )
        if back_bundle is not None else None
    )

    n_steps = int(round(t_max_fs / step_fs))
    times, traces, pops_list, nex_list, intensity_list, max_bonds = [], [], [], [], [], []
    sub_half = max(1, n_substeps // 2)
    half_step = jnp.asarray(0.5 * step_fs, dtype=jnp.float64)
    back_tensors, back_heads = back_bundle if back_bundle is not None else (None, None)
    uniform_arms = (
        has_bath and n_sites >= 4
        and all(len(a) == len(arms[0]) and all(x.shape == y.shape for x, y in zip(a, arms[0])) for a in arms)
    )

    def _observe_state(r_cur, a_cur):
        if protect_trace or not has_bath:
            frame = vacuum_frame(r_cur)
        else:
            frame = tuple(
                jnp.einsum(
                    'lpib,i->lpb', r_cur[s],
                    comb.contract_arm(a_cur[s], (trace_vec,) * len(a_cur[s]) if trace_vec is not None else ()),
                )
                for s in range(n_sites)
            )
        return observe_superradiance(frame)

    @jax.jit
    def _step_fn(r_cur, a_cur, at_cur):
        r_cur = _tdvp_core(
            r_cur, mpo_fwd, half_step, 0, back_rank, k_exp, krylov_dim, sub_half, True,
            back_tensors, back_heads, at_cur, protect_trace,
        )
        if has_bath:
            r_cur, a_cur, at_cur = _arm_sweep_trace(
                r_cur, a_cur, at_cur, mpo_fwd, gates, bundles, arm_rank, back_rank, k_exp,
                trace_vec, bundle_scale, protect_trace, uniform_arms,
            )
            center_after = n_sites - 1
        else:
            center_after = 0
        r_cur = _tdvp_core(
            r_cur, mpo_fwd, half_step, center_after, back_rank, k_exp, krylov_dim, sub_half, True,
            back_tensors, back_heads, at_cur, protect_trace,
        )
        obs = _observe_state(r_cur, a_cur)
        return r_cur, a_cur, at_cur, obs

    def _append_obs(t_val, r_cur, obs):
        tr, pops, nex, ldl = obs
        b_max = max(int(t.shape[3]) for t in r_cur)
        tr_f, nex_f, ldl_f = float(tr), float(nex), float(ldl)
        inten_f = float(gamma_coll_inv_fs) * ldl_f
        pops_np = np.asarray(pops, dtype=np.float64)
        times.append(t_val)
        traces.append(tr_f)
        pops_list.append(pops_np)
        nex_list.append(nex_f)
        intensity_list.append(inten_f)
        max_bonds.append(b_max)
        if emit is not None:
            emit(t_val, tr_f, nex_f, inten_f, b_max, pops_np)

    roots_t = tuple(roots)
    arms_t = tuple(arms) if arms is not None else None
    _append_obs(0.0, roots_t, _observe_state(roots_t, arms_t))
    for step_idx in range(1, n_steps + 1):
        roots_t, arms_t, arm_transfers, obs = _step_fn(roots_t, arms_t, arm_transfers)
        _append_obs(step_idx * step_fs, roots_t, obs)

    info = dict(
        n_sites=n_sites,
        step_fs=step_fs,
        n_substeps=n_substeps,
        degree=degree if has_bath else None,
        arm_rank=arm_rank if has_bath else None,
        back_rank=back_rank,
        protect_trace=protect_trace,
        max_bond_reached=max(max_bonds),
        max_tr_err=float(np.max(np.abs(np.asarray(traces) - 1.0))),
        **fut['info'],
    )
    return dict(
        times_fs=np.asarray(times, dtype=np.float64),
        traces=np.asarray(traces, dtype=np.float64),
        pops=np.stack(pops_list),
        n_ex=np.asarray(nex_list, dtype=np.float64),
        intensity_inv_fs=np.asarray(intensity_list, dtype=np.float64),
        max_bonds=np.asarray(max_bonds, dtype=np.int32),
        info=info,
    )


def solve_exciton_mb(
    hamiltonian,
    rho0,
    bath,
    t_max_fs,
    step_fs=8.0,
    *,
    degree=6,
    arm_rank=8,
    back_rank=16,
    metric='full',
    backbone_bt=True,
    observables=2,
    max_lags=75,
    stop_tol=2e-3,
    dual_arm_rank=6,
    dual_back_rank=12,
    bundle_rank=16,
    backbone_bundle_rank=16,
    k_exp=2,
    krylov_dim=8,
    n_substeps=1,
    seed=0,
    basis='bargmann',
    protect_trace=True,
    skip_whitening=True,
    dual_guide=False,
    future_metric=None,
):
    """Evolve an N-site exciton network (e.g. FMO7) in the full 2^N Pauli space (1-to-1 with CCTEMPO)."""
    if basis not in ('bargmann', 'wh'):
        raise ValueError(f"basis must be 'bargmann' or 'wh', got {basis!r}.")
    if metric != 'plain' and not protect_trace:
        raise ValueError('Balanced truncation requires protect_trace=True to separate the trace mode.')
    h = np.asarray(hamiltonian, dtype=np.float64)
    n_sites = h.shape[0]
    mpo_fwd = build_exciton_mpo(h, adjoint=False)
    mpo_adj = build_exciton_mpo(h, adjoint=True)

    has_bath = bath is not None
    if has_bath:
        raw_baths, shared_bath = gaussian.normalize_bath(bath, n_sites)
        site_params = [gaussian.bath_parameters(raw) for raw in raw_baths]
        has_bath = site_params[0].shape[0] > 0
    else:
        site_params, shared_bath = None, True

    gate_fn = gaussian.wh_mode_gates if basis == 'wh' else gaussian.mode_gates
    trace_vec = gaussian.wh_trace_vector(degree) if (basis == 'wh' and has_bath) else None
    bundle_scale = float(jnp.linalg.norm(trace_vec)) if trace_vec is not None else 1.0

    obs_list = [single_exciton_observable_roots(n_sites, seed=seed + i) for i in range(observables)]
    init_roots = single_exciton_roots(rho0)

    if future_metric is not None:
        fut = future_metric
    else:
        guide = None
        if dual_guide and metric != 'plain':
            guide = build_future_mb(
                n_sites, mpo_fwd, site_params, shared_bath, step_fs,
                degree=degree, metric=metric, observables=[init_roots],
                max_lags=min(max_lags, 25), stop_tol=stop_tol,
                dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
                bundle_rank=bundle_rank, backbone_bt=backbone_bt,
                backbone_bundle_rank=backbone_bundle_rank,
                k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps, seed=seed,
                basis=basis, skip_whitening=skip_whitening, adjoint_bath=False,
            )
        fut = build_future_mb(
            n_sites, mpo_adj, site_params, shared_bath, step_fs,
            degree=degree, metric=metric, observables=obs_list,
            max_lags=max_lags, stop_tol=stop_tol,
            dual_arm_rank=dual_arm_rank, dual_back_rank=dual_back_rank,
            bundle_rank=bundle_rank, backbone_bt=backbone_bt,
            backbone_bundle_rank=backbone_bundle_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps, seed=seed,
            basis=basis, skip_whitening=skip_whitening, guide=guide,
        )
    bundles = fut['bundles']
    back_bundle = fut['back_bundle']

    if has_bath:
        step_arr = jnp.asarray(step_fs, dtype=jnp.float64)
        raw_gates_list = (
            [gate_fn(site_params[0], step_arr, degree, adjoint=False)] * n_sites
            if shared_bath else
            [gate_fn(p, step_arr, degree, adjoint=False) for p in site_params]
        )
        gates = []
        for s in range(n_sites):
            sg = raw_gates_list[s]
            if fut['whitening'] is not None:
                w, wi = fut['whitening'][s], fut['inverse'][s]
                sg = w[:, None] @ (sg @ wi[:, None])
            gates.append(tuple(sg[k] for k in range(sg.shape[0])))
        gates = tuple(gates)
        site_dims = tuple(tuple(g.shape[-1] for g in sg) for sg in gates)
        arms = comb.initial_arms(site_dims, n_sites, bond=arm_rank)
    else:
        gates = arms = site_dims = None

    roots = pad_roots(init_roots, arm_rank, back_rank, site_dims, protect_trace=protect_trace)
    roots = _pre_expand_cbe(roots, mpo_fwd, back_rank, k_exp, protect_trace=protect_trace)
    eff_bundle_rank = (fut['info'].get('bundle_rank') or 0) if (has_bath and bundles is not None) else 0
    arm_transfers = (
        tuple(jnp.zeros((eff_bundle_rank, roots[s].shape[2]), dtype=jnp.float64) for s in range(n_sites))
        if back_bundle is not None else None
    )

    n_steps = int(round(t_max_fs / step_fs))
    half_step = jnp.asarray(0.5 * step_fs, dtype=jnp.float64)
    back_tensors, back_heads = back_bundle if back_bundle is not None else (None, None)
    uniform_arms = (
        has_bath and n_sites >= 4
        and all(len(a) == len(arms[0]) and all(x.shape == y.shape for x, y in zip(a, arms[0])) for a in arms)
    )

    def _observe(r_cur, a_cur):
        if protect_trace or not has_bath:
            frame = vacuum_frame(r_cur)
        else:
            frame = tuple(
                jnp.einsum(
                    'lpib,i->lpb', r_cur[s],
                    comb.contract_arm(a_cur[s], (trace_vec,) * len(a_cur[s]) if trace_vec is not None else ()),
                )
                for s in range(n_sites)
            )
        return observe_single_exciton(frame)

    @jax.jit
    def _step_fn(r_cur, a_cur, at_cur):
        r_cur = _tdvp_core(
            r_cur, mpo_fwd, half_step, 0, back_rank, k_exp, krylov_dim, n_substeps, True,
            back_tensors, back_heads, at_cur, protect_trace,
        )
        if has_bath:
            r_cur, a_cur, at_cur = _arm_sweep_trace(
                r_cur, a_cur, at_cur, mpo_fwd, gates, bundles, arm_rank, back_rank, k_exp,
                trace_vec, bundle_scale, protect_trace, uniform_arms,
            )
            center_after = n_sites - 1
        else:
            center_after = 0
        r_cur = _tdvp_core(
            r_cur, mpo_fwd, half_step, center_after, back_rank, k_exp, krylov_dim, n_substeps, True,
            back_tensors, back_heads, at_cur, protect_trace,
        )
        return r_cur, a_cur, at_cur, _observe(r_cur, a_cur)

    roots_t = tuple(roots)
    arms_t = tuple(arms) if arms is not None else None
    times, traces, rhos = [], [], []
    tr0, r0 = _observe(roots_t, arms_t)
    times.append(0.0); traces.append(float(tr0)); rhos.append(np.asarray(r0))
    for step_idx in range(1, n_steps + 1):
        roots_t, arms_t, arm_transfers, (tr_k, rho_k) = _step_fn(roots_t, arms_t, arm_transfers)
        times.append(step_idx * step_fs)
        traces.append(float(tr_k))
        rhos.append(np.asarray(rho_k))

    info = dict(
        n_sites=n_sites,
        step_fs=step_fs,
        degree=degree if has_bath else None,
        arm_rank=arm_rank if has_bath else None,
        back_rank=back_rank,
        protect_trace=protect_trace,
        max_tr_err=float(np.max(np.abs(np.asarray(traces) - 1.0))),
        **fut['info'],
    )
    return np.asarray(times, dtype=np.float64), np.stack(rhos), info


def solve_dissipative_ising(
    n_sites,
    j_zz,
    delta_x,
    t_max,
    dt,
    *,
    coupled_bath=None,
    h_z=0.0,
    gamma_deph=0.0,
    init_roots=None,
    init_axis='z',
    arm_rank=8,
    arm_tdvp_rank=None,
    back_rank=16,
    metric='full',
    arm_bt=True,
    backbone_bt=True,
    observables=None,
    max_lags=30,
    dual_arm_rank=8,
    dual_back_rank=12,
    bundle_rank=12,
    backbone_bundle_rank=16,
    k_exp=4,
    krylov_dim=10,
    arm_krylov_dim=10,
    n_substeps=None,
    seed=0,
    emit=None,
):
    """Simulate N-site 1D dissipative transverse-field Ising chain with coupled CPTP bosonic baths.

    Hamiltonian (verbatim Werner-Volker-Troyer-Chakravarty PRL 94, 047201 (2005)):
        H_S = -J sum sz_i sz_{i+1} - Delta sum sx_i - h_z sum sz_i
        H_SB = sum_i sz_i sum_k (c_k b_{i,k}^dag + c_k^* b_{i,k})
        coupled_bath = dict(omega=..., gamma=..., c=..., nfs=...)  (optional; None = closed chain)
    """
    import time as _time
    t_start = _time.perf_counter()

    if n_substeps is None:
        rate_scale = (abs(float(np.max(np.abs(j_zz)))) + abs(float(np.max(np.abs(delta_x))))
                      + abs(float(np.max(np.abs(h_z)))) + abs(float(np.max(np.abs(gamma_deph)))))
        n_substeps = max(1, int(math.ceil(4.0 * rate_scale * dt / 0.4)))

    mpo_fwd = build_ising_mpo(
        n_sites, j_zz, delta_x, h_z=h_z, gamma_deph=gamma_deph, adjoint=False,
    )
    mpo_adj = build_ising_mpo(
        n_sites, j_zz, delta_x, h_z=h_z, gamma_deph=gamma_deph, adjoint=True,
    )

    has_bath = coupled_bath is not None
    built = None
    scale_prod = 1.0
    if has_bath:
        # enter_arm maps ch0 = |down><down| (sz = -1), ch3 = |up><up| (sz = +1), ch1 = |down><up| (-1, +1)
        eig_vals = coupled_bath.get('eig_vals', (-1.0, +1.0))
        built = coupled_arm.build_coupled_mpos(
            coupled_bath['omega'], coupled_bath['gamma'], coupled_bath['c'],
            coupled_bath['nfs'], eig_vals=eig_vals,
        )
        scale_prod = float(np.prod(built['scales']))

    t_bt_s = _time.perf_counter()
    arm_bundles = None
    back_bundle = None
    if metric == 'full':
        obs_list = observables
        if obs_list is None:
            obs_list = [sum_sz_roots(n_sites)]
            if n_sites > 1:
                obs_list.append(nn_sz_sz_roots(n_sites))
        with_arm_bt = has_bath and arm_bt
        with_back_bt = backbone_bt and n_sites > 1
        arm_terms = [([], []) for _ in range(n_sites)] if with_arm_bt else None
        root_terms = [[] for _ in range(n_sites)] if with_back_bt else None
        d_arm_cap = min(dual_arm_rank, arm_rank) if not has_bath else dual_arm_rank

        for obs0 in obs_list:
            f0 = vacuum_frame(obs0)
            nrm0 = float(jnp.sqrt(jnp.maximum(inner_product_frames(f0, f0), 1e-30)))
            r_b = canonicalize([obs0[0] / nrm0] + list(obs0[1:]), protect_trace=True)
            a_b = [tuple(e[None, :, None] for e in built['e_ids']) for _ in range(n_sites)] if has_bath else None
            for _ in range(max_lags):
                if has_bath:
                    for s in range(n_sites):
                        if s:
                            r_b[s - 1], r_b[s] = shift_right(r_b[s - 1], r_b[s], protect_trace=True)
                        r_b[s], a_b[s], _ = update_coupled_arm_mb(
                            r_b[s], a_b[s], built['adj_mpos'], built['adj_t_vecs'], dt,
                            cap=d_arm_cap, tdvp_cap=d_arm_cap, krylov_dim=arm_krylov_dim,
                        )
                    center_b = n_sites - 1
                else:
                    center_b = 0
                r_b = apply_tdvp(
                    r_b, mpo_adj, dt, center_b, dual_back_rank,
                    k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=n_substeps,
                )
                grams, _ = root_grams(r_b, d_arm_cap if has_bath else 1)
                for s in range(n_sites):
                    if with_arm_bt:
                        arm_terms[s][0].append(a_b[s])
                        arm_terms[s][1].append(grams[s])
                    if with_back_bt:
                        root_terms[s].append(r_b[s])

        arm_overlaps = [None] * n_sites
        if with_arm_bt:
            arm_bundles = []
            for s in range(n_sites):
                tensors, heads, ov = coupled_arm.compress_coupled_bundle(
                    arm_terms[s][0], arm_terms[s][1], bundle_rank, built['adj_t_vecs'],
                )
                arm_bundles.append((tensors, heads))
                arm_overlaps[s] = ov
                arm_terms[s] = None

        if with_back_bt:
            bond_dims = [1] + [0] * (n_sites - 1) + [1]
            for s in range(n_sites - 1):
                bond_dims[s + 1] = max(r_t.shape[3] for r_t in root_terms[s])
            proj_roots = []
            for s in range(n_sites):
                projected = []
                for t_idx, r_t in enumerate(root_terms[s]):
                    if with_arm_bt:
                        b_arm = r_t.shape[2]
                        vac = r_t[:, :, :1, :]
                        if b_arm > 1:
                            mem = jnp.einsum(
                                'lpib,ik->lpkb',
                                r_t[:, :, 1:, :],
                                arm_overlaps[s][t_idx, 1:b_arm, :],
                            )
                        else:
                            mem = jnp.zeros((r_t.shape[0], 4, bundle_rank, r_t.shape[3]), dtype=jnp.float64)
                        proj = jnp.concatenate((vac, mem), axis=2)
                    else:
                        proj = r_t[:, :, :1, :]
                    padded = jnp.pad(
                        proj,
                        ((0, bond_dims[s] - proj.shape[0]), (0, 0), (0, 0), (0, bond_dims[s + 1] - proj.shape[3])),
                    )
                    projected.append(padded)
                root_terms[s] = None
                proj_roots.append(jnp.stack(projected, axis=0))
            back_bundle = compress_backbone(proj_roots, backbone_bundle_rank, seed=seed)
    wall_bt = _time.perf_counter() - t_bt_s

    roots = canonicalize(
        all_polarized_roots(n_sites, axis=init_axis, sign=+1) if init_roots is None else init_roots,
        protect_trace=True,
    )
    arms = [tuple(v[None, :, None] for v in built['v_vac']) for _ in range(n_sites)] if has_bath else None
    arm_transfers = (
        [jnp.zeros((bundle_rank if (has_bath and arm_bundles is not None) else 0, 1), dtype=jnp.float64)
         for _ in range(n_sites)]
        if back_bundle is not None else None
    )

    n_steps = int(round(t_max / dt))
    times, traces, sz_hist, sx_hist, mz_hist, czz_nn_hist, czz_c_hist, max_bonds = [], [], [], [], [], [], [], []
    t_fwd_s = _time.perf_counter()

    def record(t_val, r_cur):
        frame = vacuum_frame(r_cur)
        tr, sz_s, sx_s, mz, czz_nn, czz_c = observe_ising(frame)
        b_max = max(int(t.shape[3]) for t in r_cur)
        tr_f, mz_f, czz_f = float(tr), float(mz), float(czz_nn)
        times.append(t_val)
        traces.append(tr_f)
        sz_hist.append(np.asarray(sz_s, dtype=np.float64))
        sx_hist.append(np.asarray(sx_s, dtype=np.float64))
        mz_hist.append(mz_f)
        czz_nn_hist.append(czz_f)
        czz_c_hist.append(np.asarray(czz_c, dtype=np.float64))
        max_bonds.append(b_max)
        if emit is not None:
            emit(t_val, tr_f, mz_f, czz_f, b_max)

    record(0.0, roots)
    center = 0
    a_tcap = arm_rank if arm_tdvp_rank is None else arm_tdvp_rank
    sub_half = max(1, n_substeps // 2)
    for step_idx in range(1, n_steps + 1):
        roots = apply_tdvp(
            roots, mpo_fwd, 0.5 * dt, center, back_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_half,
            back_bundle=back_bundle, arm_transfers=arm_transfers,
        )
        center = 0
        if has_bath:
            # Precompute exact right backbone trace covectors so every site's L->R TDVP2 pins global Tr(rho)!
            right_trs = [None] * n_sites
            right_trs[-1] = jnp.ones((1,), dtype=jnp.float64)
            for s in range(n_sites - 1, 0, -1):
                right_trs[s - 1] = roots[s][:, 0, 0, :] @ right_trs[s]
            left_tr = jnp.ones((1,), dtype=jnp.float64)
            for s in range(n_sites):
                if s:
                    roots[s - 1], roots[s] = shift_right(roots[s - 1], roots[s], protect_trace=True)
                    left_tr = left_tr @ roots[s - 1][:, 0, 0, :]
                if arm_bundles is not None:
                    b_tens, b_heads = arm_bundles[s]
                    roots[s], arms[s], transfer = update_coupled_arm_mb(
                        roots[s], arms[s], built['mpos'], built['t_vecs'], dt,
                        cap=arm_rank, tdvp_cap=a_tcap, krylov_dim=arm_krylov_dim,
                        bundle=b_tens, heads=b_heads, bundle_scales=built['scales'],
                        left_tr=left_tr, right_tr=right_trs[s],
                    )
                    if arm_transfers is not None:
                        arm_transfers[s] = transfer / scale_prod
                else:
                    roots[s], arms[s], _ = update_coupled_arm_mb(
                        roots[s], arms[s], built['mpos'], built['t_vecs'], dt,
                        cap=arm_rank, tdvp_cap=a_tcap, krylov_dim=arm_krylov_dim,
                        left_tr=left_tr, right_tr=right_trs[s],
                    )
            center = n_sites - 1
        roots = apply_tdvp(
            roots, mpo_fwd, 0.5 * dt, center, back_rank,
            k_exp=k_exp, krylov_dim=krylov_dim, n_substeps=sub_half,
            back_bundle=back_bundle, arm_transfers=arm_transfers,
        )
        center = 0
        record(step_idx * dt, roots)

    wall_fwd = _time.perf_counter() - t_fwd_s
    info = dict(
        n_sites=n_sites, dt=dt, n_substeps=n_substeps,
        arm_rank=arm_rank if has_bath else None,
        back_rank=back_rank, metric=metric,
        arm_bt=(arm_bundles is not None), backbone_bt=(back_bundle is not None),
        max_bond_reached=max(max_bonds),
        max_tr_err=float(np.max(np.abs(np.asarray(traces) - 1.0))),
        wall_bt=wall_bt, wall_fwd=wall_fwd, wall_total=_time.perf_counter() - t_start,
        mpo_bonds=(built['mpo_bonds'] if has_bath else None),
        dims=(built['dims'] if has_bath else None),
    )
    return dict(
        times=np.asarray(times, dtype=np.float64),
        traces=np.asarray(traces, dtype=np.float64),
        sz_sites=np.stack(sz_hist),
        sx_sites=np.stack(sx_hist),
        mz=np.asarray(mz_hist, dtype=np.float64),
        czz_nn=np.asarray(czz_nn_hist, dtype=np.float64),
        czz_center=np.stack(czz_c_hist),
        max_bonds=np.asarray(max_bonds, dtype=np.int32),
        info=info,
    )
