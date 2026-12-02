"""ACE-faithful half-step Taylor MPO propagator for collective waveguide emitters."""
import math

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm as jax_expm
import numpy as np

from tnbt import bt
from tnbt.tn import comb_pauli


@jax.jit
def _mul_site_qr(carry, a_site, b_site):
    """Contract carry (q, la, lb) with MPO sites a (la, ra, o, m) and b (lb, rb, m, i), then QR."""
    q, _, _ = carry.shape
    _, ra, o, _ = a_site.shape
    _, rb, _, i = b_site.shape
    t = jnp.einsum('qab,acom->qbcom', carry, a_site)
    t = jnp.einsum('qbcom,bdmi->qoicd', t, b_site)
    u, rmat = bt.qr(t.reshape(q * o * i, ra * rb))
    k = u.shape[1]
    return u.reshape(q, o, i, k).transpose(0, 3, 1, 2), rmat.reshape(k, ra, rb)


@jax.jit
def _mul_last(carry, a_site, b_site):
    t = jnp.einsum('qab,acom->qbcom', carry, a_site)
    t = jnp.einsum('qbcom,bdmi->qoicd', t, b_site)
    return t.reshape(carry.shape[0], 1, a_site.shape[2], b_site.shape[3])


@jax.jit
def _svd_left_step(site, rel_tol):
    l, r, o, i = site.shape
    u, sv, vh = jnp.linalg.svd(site.reshape(l, r * o * i), full_matrices=False)
    keep = jnp.maximum(1, jnp.sum(sv > rel_tol * sv[0]))
    return u * sv, vh, keep


@jax.jit
def _absorb_mpo_left(site, factor):
    return jnp.einsum('aboi,bk->akoi', site, factor)


@jax.jit
def _qr_mpo_step(site, nxt):
    l, r, o, i = site.shape
    q, rmat = bt.qr(site.transpose(0, 2, 3, 1).reshape(l * o * i, r))
    return (q.reshape(l, o, i, q.shape[1]).transpose(0, 3, 1, 2),
            jnp.einsum('ab,bcoi->acoi', rmat, nxt))


def _compress_rl(cores, rel_tol, max_bond):
    cores = list(cores)
    for s in range(len(cores) - 1, 0, -1):
        us, vh, keep = _svd_left_step(cores[s], rel_tol)
        k = min(max_bond, int(keep))
        _, r, o, i = cores[s].shape
        cores[s] = vh[:k].reshape(k, r, o, i)
        cores[s - 1] = _absorb_mpo_left(cores[s - 1], us[:, :k])
    return tuple(cores)


def _mpo_mul(a, b, rel_tol, max_bond=256):
    """Exact-QR L->R followed by left-canonical R->L SVD MPO product."""
    carry = jnp.ones((1, 1, 1), dtype=jnp.result_type(a[0], b[0]))
    cores = []
    for s in range(len(a) - 1):
        core, carry = _mul_site_qr(carry, a[s], b[s])
        cores.append(core)
    cores.append(_mul_last(carry, a[-1], b[-1]))
    return _compress_rl(cores, rel_tol, max_bond)


def _mpo_add(a, b, rel_tol, max_bond=256):
    """Direct-sum two MPOs, orthogonalize L->R with exact QR, and compress R->L."""
    n = len(a)
    out = []
    for s, (ca, cb) in enumerate(zip(a, b)):
        if s == 0:
            out.append(jnp.concatenate((ca, cb), axis=1))
        elif s == n - 1:
            out.append(jnp.concatenate((ca, cb), axis=0))
        else:
            la, ra, o, i = ca.shape
            lb, rb, _, _ = cb.shape
            c = jnp.zeros((la + lb, ra + rb, o, i), dtype=jnp.result_type(ca, cb))
            out.append(c.at[:la, :ra].set(ca).at[la:, ra:].set(cb))
    for s in range(n - 1):
        out[s], out[s + 1] = _qr_mpo_step(out[s], out[s + 1])
    return _compress_rl(out, rel_tol, max_bond)


def prepare(n_sites, rate_fs, dt_fs, detunings=None, *, tol=1e-6, gamma=1.0, order=4):
    """Build half-step `exp(dt L / 2)` as a compressed MPO (ACE `CCTEMPO::add_collective_decay`).

    Uses 4th-order Taylor expansion with exact-QR L->R and left-canonical R->L SVD
    compression, adding scaling-and-squaring only when `dt/2 * ||L||` exceeds the
    Taylor error tolerance. Each core has axes `(left, right, Pauli out, Pauli in)`.
    """
    if n_sites < 1 or rate_fs < 0 or dt_fs <= 0 or not 0 < tol < 1 or order < 1:
        raise ValueError('A collective channel needs positive time, N, order, tol in (0, 1), and rate >= 0.')
    detuning = np.broadcast_to(0. if detunings is None else detunings, (n_sites,))
    gen_adj = comb_pauli.build_superradiance_mpo(n_sites, rate_fs, detunings=detuning, adjoint=True)
    gen = tuple(w.swapaxes(2, 3) for w in gen_adj)
    if gamma != 1.0:
        scale = jnp.asarray([1., gamma, gamma, gamma], dtype=gen[0].dtype)
        gen = tuple(w * (scale[:, None] / scale[None, :]) for w in gen)
    half_dt = 0.5 * dt_fs
    if n_sites == 1:
        return (jax_expm(half_dt * gen[0][0, 0])[None, None],)

    # Effective action norm scale: collective superradiant rate ~ N(N+1)/4 * rate + sum |det|.
    eff_norm = rate_fs * n_sites * (n_sites + 1) / 4.0 + float(np.sum(np.abs(detuning)))
    n_squarings = 0
    step = half_dt
    while eff_norm * step > 0 and (eff_norm * step) ** (order + 1) / math.factorial(order + 1) > 10.0 * tol:
        n_squarings += 1
        step *= 0.5
    svd_tol = tol / max(1.0, 2.0 * (n_squarings + 1))

    eye = (jnp.eye(4, dtype=gen[0].dtype)[None, None],) * n_sites
    term = (gen[0] * step, *gen[1:])
    acc = _mpo_add(eye, term, svd_tol)
    for k in range(2, order + 1):
        term = _mpo_mul(term, gen, svd_tol)
        term = (term[0] * (step / k), *term[1:])
        acc = _mpo_add(acc, term, svd_tol)
    for _ in range(n_squarings):
        acc = _mpo_mul(acc, acc, svd_tol)
    return acc
