r"""Verbatim literature benchmark definitions and exact machine-precision reference solvers.

Four physical benchmarks spanning non-Markovian bath relaxation, bulk-dissipative NESS,
boundary-driven transport NESS, and globally unitary many-body chaos:
  1. FMO-7 (77 K, 1 ps): Adolphs & Renger (2006) / Ishizaki & Fleming (2009), main-text reference.
  2. 1D Driven-Dissipative XYZ: Jin et al., PRX 6, 031011 (2016), arXiv:1602.06553, Fig. 6
     (J_x=0.9, J_y=1.3, J_z=1.0, gamma=1.0).
  3. Boundary-Driven Open XXZ: Prosen, PRL 107, 137201 (2011), arXiv:1106.2978, Eqs. (1)-(3)
     (J_x=J_y=1.0, Delta=0.5, eps=1.0 -> gamma_up[0]=2.0, gamma_down[-1]=2.0).
  4. Chaotic Tilted-Field Ising: Banuls, Cirac & Hastings, PRL 106, 050405 (2011), arXiv:1007.3957
     (H = -sum Z_j Z_{j+1} - g sum X_j - h sum Z_j, g=-1.05, h=0.5, init=|Y+>^{\otimes L}).
"""
from functools import partial
import math
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

jax.config.update('jax_enable_x64', True)

from tnbt.tn import comb_pauli


# ---------------------------------------------------------------------------
# 1. Exact 2^L state-vector propagator (4th-order Yoshida) for BCH Ising
# ---------------------------------------------------------------------------

_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_W0 = 1.0 - 2.0 * _W1
_YOSHIDA_C = (0.5 * _W1, 0.5 * (_W1 + _W0), 0.5 * (_W1 + _W0), 0.5 * _W1)
_YOSHIDA_D = (_W1, _W0, _W1)


def _ising_diag_energy(n_sites, j_zz, h_z):
    """Exact diagonal eigenvalues of H_Z = -j_zz sum Z_j Z_{j+1} - h_z sum Z_j via bitwise popcount."""
    idx = jnp.arange(1 << n_sites, dtype=jnp.uint32)
    mask = jnp.uint32((1 << (n_sites - 1)) - 1)
    n_diff = lax.population_count((idx ^ (idx >> jnp.uint32(1))) & mask).astype(jnp.float64)
    n_down = lax.population_count(idx).astype(jnp.float64)
    sum_zz = (n_sites - 1.0) - 2.0 * n_diff
    sum_z = float(n_sites) - 2.0 * n_down
    return -j_zz * sum_zz - h_z * sum_z


def _apply_rx_layer(psi, theta, n_sites):
    """Apply prod_j exp(i * theta * X_j) = prod_j (cos(theta) I + i sin(theta) X_j) in-place."""
    c = jnp.cos(theta)
    s = 1j * jnp.sin(theta)
    for j in range(n_sites):
        v = psi.reshape(1 << j, 2, 1 << (n_sites - 1 - j))
        v0, v1 = v[:, 0, :], v[:, 1, :]
        psi = jnp.stack((c * v0 + s * v1, s * v0 + c * v1), axis=1).reshape(-1)
    return psi


def _measure_sz_all(psi, n_sites):
    p = psi.real * psi.real + psi.imag * psi.imag
    vals = []
    for j in range(n_sites):
        v = p.reshape(1 << j, 2, 1 << (n_sites - 1 - j))
        vals.append(jnp.sum(v[:, 0, :]) - jnp.sum(v[:, 1, :]))
    return jnp.stack(vals)


@partial(jax.jit, static_argnames=('n_sites', 'n_substeps'))
def _yoshida_ising_advance(psi, e_z, delta_x, dt, n_sites, n_substeps):
    h = dt / n_substeps

    def substep(state, _):
        state = state * jnp.exp((-1j * _YOSHIDA_C[0] * h) * e_z)
        state = _apply_rx_layer(state, _YOSHIDA_D[0] * delta_x * h, n_sites)
        state = state * jnp.exp((-1j * _YOSHIDA_C[1] * h) * e_z)
        state = _apply_rx_layer(state, _YOSHIDA_D[1] * delta_x * h, n_sites)
        state = state * jnp.exp((-1j * _YOSHIDA_C[2] * h) * e_z)
        state = _apply_rx_layer(state, _YOSHIDA_D[2] * delta_x * h, n_sites)
        state = state * jnp.exp((-1j * _YOSHIDA_C[3] * h) * e_z)
        return state, None

    psi_out, _ = lax.scan(substep, psi, None, length=n_substeps)
    return psi_out, _measure_sz_all(psi_out, n_sites)


def exact_ising_statevector(n_sites, t_max, step, *, j_zz=1.0, delta_x=-1.05, h_z=0.5,
                            init_axis='y', init_sign=+1, n_substeps=10):
    """Exact 2^L state-vector trajectory for H = -j_zz sum Z_j Z_{j+1} - delta_x sum X_j - h_z sum Z_j."""
    n_steps = int(round(t_max / step))
    e_z = _ising_diag_energy(n_sites, float(j_zz), float(h_z))
    if init_axis == 'y':
        one = np.array([1.0, 1.0j * init_sign], dtype=np.complex128) / math.sqrt(2.0)
    elif init_axis == 'x':
        one = np.array([1.0, 1.0 * init_sign], dtype=np.complex128) / math.sqrt(2.0)
    elif init_axis == 'z':
        one = np.array([1.0, 0.0] if init_sign >= 0 else [0.0, 1.0], dtype=np.complex128)
    else:
        raise ValueError(f'Unsupported init_axis={init_axis!r}')
    psi = jnp.asarray(one)
    for _ in range(n_sites - 1):
        psi = jnp.kron(psi, jnp.asarray(one))

    times = np.arange(n_steps + 1, dtype=float) * step
    sz_hist = [np.asarray(jax.device_get(_measure_sz_all(psi, n_sites)), dtype=float)]
    for _ in range(n_steps):
        psi, sz = _yoshida_ising_advance(psi, e_z, float(delta_x), float(step), n_sites, n_substeps)
        sz_hist.append(np.asarray(jax.device_get(sz), dtype=float))
    return dict(times=times, sz=np.stack(sz_hist))


# ---------------------------------------------------------------------------
# 2. Exact 4^L matrix-free Lindblad RK4 propagator for 1D XYZ / XXZ (L <= 12)
# ---------------------------------------------------------------------------

def _two_site_xyz_mat(j_x, j_y, j_z):
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    return j_x * np.kron(sx, sx) + j_y * np.kron(sy, sy) + j_z * np.kron(sz, sz)


def _apply_xyz_liouvillian(rho, h2, n_sites, gamma_down, gamma_up):
    """Matrix-free exact L(rho) = -i[H, rho] + sum_j (gd_j D_{sigma^-_j} + gu_j D_{sigma^+_j}) on (2^L, 2^L)."""
    dim = 1 << n_sites
    h_rho = jnp.zeros_like(rho)
    for j in range(n_sites - 1):
        v = rho.reshape(1 << j, 4, 1 << (n_sites - 2 - j), dim)
        h_rho = h_rho + jnp.einsum('ab,lbrc->larc', h2, v).reshape(dim, dim)
    out = -1j * (h_rho - h_rho.conj().T)
    for j in range(n_sites):
        gd = gamma_down[j]
        gu = gamma_up[j]
        if gd == 0.0 and gu == 0.0:
            continue
        left, right = 1 << j, 1 << (n_sites - 1 - j)
        v = rho.reshape(left, 2, right, left, 2, right)
        v00, v01, v10, v11 = v[:, 0, :, :, 0, :], v[:, 0, :, :, 1, :], v[:, 1, :, :, 0, :], v[:, 1, :, :, 1, :]
        d00 = -gd * v00 + gu * v11
        d11 = gd * v00 - gu * v11
        half_g = -0.5 * (gd + gu)
        d01 = half_g * v01
        d10 = half_g * v10
        row0 = jnp.stack((d00, d01), axis=3)
        row1 = jnp.stack((d10, d11), axis=3)
        out = out + jnp.stack((row0, row1), axis=1).reshape(dim, dim)
    return out


def _measure_xyz_dense(rho, n_sites):
    dim = 1 << n_sites
    diag = jnp.diag(rho).real
    sz = []
    for j in range(n_sites):
        v = diag.reshape(1 << j, 2, 1 << (n_sites - 1 - j))
        sz.append(jnp.sum(v[:, 0, :]) - jnp.sum(v[:, 1, :]))
    cur_op = jnp.asarray(
        2.0 * (
            np.kron(np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex))
            - np.kron(np.array([[0, -1j], [1j, 0]], complex), np.array([[0, 1], [1, 0]], complex))
        )
    )
    xx_op = jnp.asarray(np.kron(np.array([[0, 1], [1, 0]], complex), np.array([[0, 1], [1, 0]], complex)))
    cur, xx_nn = [], []
    for j in range(n_sites - 1):
        left, right = 1 << j, 1 << (n_sites - 2 - j)
        v = rho.reshape(left, 4, right, left, 4, right)
        # Reduced 2-site density matrix rho_{j, j+1}[a, b] = sum_{l, r} rho[l, a, r; l, b, r]
        # Equivalent O(4^L) trace without forming intermediate big array:
        rho2 = jnp.einsum('larlbr->ab', v)
        cur.append(jnp.sum(cur_op.T * rho2).real)
        xx_nn.append(jnp.sum(xx_op.T * rho2).real)
    return jnp.trace(rho).real, jnp.stack(sz), jnp.stack(xx_nn), jnp.stack(cur)


@partial(jax.jit, static_argnames=('n_sites', 'n_substeps', 'gd_tuple', 'gu_tuple'))
def _rk4_xyz_advance(rho, h2, dt, n_sites, n_substeps, gd_tuple, gu_tuple):
    h = dt / n_substeps

    def substep(r, _):
        k1 = _apply_xyz_liouvillian(r, h2, n_sites, gd_tuple, gu_tuple)
        k2 = _apply_xyz_liouvillian(r + 0.5 * h * k1, h2, n_sites, gd_tuple, gu_tuple)
        k3 = _apply_xyz_liouvillian(r + 0.5 * h * k2, h2, n_sites, gd_tuple, gu_tuple)
        k4 = _apply_xyz_liouvillian(r + h * k3, h2, n_sites, gd_tuple, gu_tuple)
        r = r + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        r = 0.5 * (r + r.conj().T)
        return r, None

    rho_out, _ = lax.scan(substep, rho, None, length=n_substeps)
    return rho_out, _measure_xyz_dense(rho_out, n_sites)


def exact_xyz_dense(n_sites, t_max, step, *, j_x, j_y, j_z, gamma_down, gamma_up, init_kind='up', n_substeps=10):
    """Exact 4^L matrix-free RK4 Lindblad reference for 1D XYZ / boundary-driven XXZ."""
    n_steps = int(round(t_max / step))
    dim = 1 << n_sites
    h2 = jnp.asarray(_two_site_xyz_mat(j_x, j_y, j_z))
    gd_tuple = tuple(float(x) for x in np.broadcast_to(np.asarray(gamma_down, float), (n_sites,)))
    gu_tuple = tuple(float(x) for x in np.broadcast_to(np.asarray(gamma_up, float), (n_sites,)))
    if init_kind == 'up':
        rho = jnp.zeros((dim, dim), dtype=jnp.complex128).at[0, 0].set(1.0)
    elif init_kind == 'inf_temp':
        rho = jnp.eye(dim, dtype=jnp.complex128) / float(dim)
    else:
        raise ValueError(f'Unsupported init_kind={init_kind!r}')

    times = np.arange(n_steps + 1, dtype=float) * step
    tr0, sz0, xx0, cur0 = jax.device_get(_measure_xyz_dense(rho, n_sites))
    tr_h, sz_h, xx_h, cur_h = [float(tr0)], [np.asarray(sz0)], [np.asarray(xx0)], [np.asarray(cur0)]
    for _ in range(n_steps):
        rho, (tr, sz, xx, cur) = _rk4_xyz_advance(rho, h2, float(step), n_sites, n_substeps, gd_tuple, gu_tuple)
        tr, sz, xx, cur = jax.device_get((tr, sz, xx, cur))
        tr_h.append(float(tr))
        sz_h.append(np.asarray(sz))
        xx_h.append(np.asarray(xx))
        cur_h.append(np.asarray(cur))
    return dict(
        times=times,
        tr=np.asarray(tr_h),
        sz=np.stack(sz_h),
        xx_nn=np.stack(xx_h),
        spin_current=np.stack(cur_h),
    )


# ---------------------------------------------------------------------------
# 3. Canonical benchmark specs (all verbatim from published papers)
# ---------------------------------------------------------------------------

def default_fmo_root():
    env = os.environ.get('FMO_ROOT')
    if env:
        return Path(env).expanduser().resolve()
    return (Path(__file__).resolve().parents[3] / 'FMO').resolve()


def make_case(name):
    """Return verbatim literature benchmark specification dict for `name`."""
    if name == 'fmo7_77K':
        return dict(
            name=name, kind='fmo', temp_k=77, step=8.0, t_max=1000.0, n_steps=125,
            degree=6, target_site=2,  # Site 3 (0-indexed 2), sink site in FMO-7
            label='FMO-7 (77 K, Site 3)',
        )
    if name in ('xyz_jin_L12', 'xyz_jin_L32'):
        L = 12 if name.endswith('L12') else 32
        t_max, step = 6.0, 0.1
        params = dict(j_x=0.9, j_y=1.3, j_z=1.0, gamma_down=1.0, gamma_up=0.0)
        return dict(
            name=name, kind='pauli', n_sites=L, step=step, t_max=t_max, n_steps=int(round(t_max / step)),
            n_substeps=2, params=params, init_kind='up',
            target_kind='sz', target_index=L // 2,
            mpo_fwd=comb_pauli.build_xyz_mpo(L, **params, adjoint=False),
            mpo_adj=comb_pauli.build_xyz_mpo(L, **params, adjoint=True),
            init_roots=comb_pauli.all_polarized_roots(L, axis='z', sign=+1),
            observable_roots=comb_pauli.local_pauli_roots(L, L // 2, 'z'),
            label=f'Jin et al. PRX 2016 1D XYZ (L={L}, Z_{L // 2})',
        )
    if name in ('xxz_prosen_L12', 'xxz_prosen_L32'):
        L = 12 if name.endswith('L12') else 32
        t_max, step = 8.0, 0.1
        eps = 1.0
        g_up = np.zeros(L, dtype=float); g_up[0] = 2.0 * eps
        g_dn = np.zeros(L, dtype=float); g_dn[-1] = 2.0 * eps
        params = dict(j_x=1.0, j_y=1.0, j_z=0.5, gamma_up=g_up, gamma_down=g_dn)
        return dict(
            name=name, kind='pauli', n_sites=L, step=step, t_max=t_max, n_steps=int(round(t_max / step)),
            n_substeps=2, params=params, init_kind='inf_temp',
            target_kind='sz', target_index=1,  # near-boundary Z_2 (0-indexed 1)
            mpo_fwd=comb_pauli.build_xyz_mpo(L, **params, adjoint=False),
            mpo_adj=comb_pauli.build_xyz_mpo(L, **params, adjoint=True),
            init_roots=comb_pauli.all_infinite_temp_roots(L),
            observable_roots=comb_pauli.local_pauli_roots(L, 1, 'z'),
            label=f'Prosen PRL 2011 Boundary-Driven XXZ (L={L}, Z_1)',
        )
    if name in ('xxz_prosen_cur_L12', 'xxz_prosen_cur_L32'):
        L = 12 if name.endswith('L12') else 32
        t_max, step = 8.0, 0.1
        eps = 1.0
        g_up = np.zeros(L, dtype=float); g_up[0] = 2.0 * eps
        g_dn = np.zeros(L, dtype=float); g_dn[-1] = 2.0 * eps
        params = dict(j_x=1.0, j_y=1.0, j_z=0.5, gamma_up=g_up, gamma_down=g_dn)
        return dict(
            name=name, kind='pauli', n_sites=L, step=step, t_max=t_max, n_steps=int(round(t_max / step)),
            n_substeps=2, params=params, init_kind='inf_temp',
            target_kind='spin_current', target_index=1,  # J_{1,2}
            mpo_fwd=comb_pauli.build_xyz_mpo(L, **params, adjoint=False),
            mpo_adj=comb_pauli.build_xyz_mpo(L, **params, adjoint=True),
            init_roots=comb_pauli.all_infinite_temp_roots(L),
            observable_roots=comb_pauli.spin_current_roots(L, 1),
            label=f'Prosen PRL 2011 Boundary-Driven XXZ (L={L}, J_{{1,2}})',
        )
    if name in ('ising_bch_L16', 'ising_bch_L24', 'ising_bch_L28'):
        L = 16 if name.endswith('L16') else (24 if name.endswith('L24') else 28)
        t_max, step = (6.0, 0.1) if L == 16 else (4.0, 0.1)
        return dict(
            name=name, kind='pauli', n_sites=L, step=step, t_max=t_max, n_steps=int(round(t_max / step)),
            n_substeps=2, params=dict(j_zz=1.0, delta_x=-1.05, h_z=0.5),
            init_kind='y_plus', target_kind='sz', target_index=L // 2,
            mpo_fwd=comb_pauli.build_ising_mpo(L, j_zz=1.0, delta_x=-1.05, h_z=0.5, adjoint=False),
            mpo_adj=comb_pauli.build_ising_mpo(L, j_zz=1.0, delta_x=-1.05, h_z=0.5, adjoint=True),
            init_roots=comb_pauli.all_polarized_roots(L, axis='y', sign=+1),
            observable_roots=comb_pauli.local_pauli_roots(L, L // 2, 'z'),
            label=f'Banuls-Cirac-Hastings PRL 2011 Chaotic Ising (L={L}, Z_{L // 2})',
        )
    raise ValueError(f'Unknown benchmark case: {name!r}')
