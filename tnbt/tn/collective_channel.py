"""Compressed electronic propagator for waveguide emitters in physical Pauli coordinates."""
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bt
from tnbt.tn import comb_pauli


@partial(jax.jit, static_argnames=('last',))
def _product_site(carry, base, generator, term, *, last):
    """Left QR of one site of base + generator × term, with both virtual paths explicit."""
    prefix = carry[:, :base.shape[0]]
    path = carry[:, base.shape[0]:].reshape(carry.shape[0], generator.shape[0], term.shape[0])
    direct = bt.contract('as,sroi->aroi', prefix, base)
    joined = jnp.einsum('axy,xbot,ycti->abcoi', path, generator, term, optimize='optimal')
    joined = joined.reshape(carry.shape[0], generator.shape[1]*term.shape[1], 4, 4)
    if last:
        return direct + joined, None
    both = jnp.concatenate((direct, joined), axis=1)
    matrix = both.transpose(0, 2, 3, 1).reshape(-1, both.shape[1])
    iso, transfer = bt.qr(matrix)
    return iso.reshape(carry.shape[0], 4, 4, -1).transpose(0, 3, 1, 2), transfer


@jax.jit
def _right_svd(site, transfer, abs_tol):
    matrix = bt.contract('aboi,bs->aois', site, transfer).reshape(site.shape[0], -1)
    u, singular, vh = jnp.linalg.svd(matrix, full_matrices=False)
    # The left prefix is isometric. The discarded tail here is a global Frobenius error.
    tail = jnp.cumsum(singular[::-1] ** 2)
    rank = jnp.maximum(1, singular.size - jnp.sum(tail <= abs_tol**2))
    return u * singular, vh, rank


@partial(jax.jit, static_argnames=('bond_axis',))
def shift_scale_right(site, following, *, bond_axis):
    """Move the center right by thin QR, with no truncation or protected direction."""
    data = jnp.moveaxis(site, bond_axis, -1)
    q, factor = bt.qr(data.reshape(-1, data.shape[-1]))
    updated = factor @ following.reshape(following.shape[0], -1)
    return (jnp.moveaxis(q.reshape(*data.shape[:-1], q.shape[1]), -1, bond_axis),
            updated.reshape(factor.shape[0], *following.shape[1:]))


def prepare(n_sites, rate_fs, dt_fs, detunings=None, *, tol=1e-12):
    """Prepare exp(dt L/2) and exp(dt L) using compressed MPO polynomial arithmetic.

    rate_fs and detunings are angular rates in fs⁻¹ and dt_fs is in fs.
    Each core has axes (left bond, right bond, Pauli output, Pauli input).
    Their prefixes are left-isometric for right-to-left zip-up. Transposing each physical pair gives
    the literal adjoint. The tolerance controls error in Frobenius norm
    relative to the identity channel norm, 2**n_sites.
    """
    if n_sites < 1 or rate_fs < 0 or dt_fs <= 0 or not 0 < tol < 1:
        raise ValueError('A collective channel needs positive time, N and tolerance below one, and a nonnegative rate.')
    detuning = np.broadcast_to(0. if detunings is None else detunings, (n_sites,))
    # The public adjoint generator is already in the physical Pauli frame.
    generator = tuple(g.swapaxes(2, 3) for g in
                      comb_pauli.build_superradiance_mpo(n_sites, rate_fs, detunings=detuning, adjoint=True))
    unit = jnp.eye(4, dtype=generator[0].dtype)[None, None, :, :] / 2
    identity = (unit * 2.**n_sites, *((unit,) * (n_sites-1)))
    # ||D[S⁻]||₂ ≤ 2||S⁻||², and the eigenvalue span bounds the commutator.
    norm = 2 * rate_fs * ((n_sites + 1)**2 // 4) + np.sum(np.abs(detuning))
    channels = []
    for time in (dt_fs / 2, dt_fs):
        subdivisions = max(1, math.ceil(time * norm / 2))
        step = time / subdivisions
        argument = step * norm
        order, bound = 0, math.exp(argument) * argument
        while bound > tol / (4 * subdivisions):
            order += 1
            bound *= argument / (order + 1)
        # An error inside level k of Horner reaches the output weighted by
        # (h||L||)^(k−1)/(k−1)!. Resolve each product only to this budget.
        # Sum 1/[k(k+1)] < 1; independent Schmidt cuts add in quadrature.
        weight = [1.]
        for k in range(1, order):
            weight.append(weight[-1] * argument / k)
        amplification = math.exp(min(time*norm - argument, n_sites*math.log(2)/2))
        cut_budget = tol * 2.**n_sites / (4*max(1., math.sqrt(n_sites-1)) * subdivisions * amplification)
        channel = identity
        for _ in range(subdivisions):
            base = channel
            for power in range(order, 0, -1):
                cut_tol = cut_budget / (power * (power+1) * weight[power-1])
                carry = jnp.asarray([[1., step / power]], dtype=generator[0].dtype)
                cores = []
                for i, (b, g, t) in enumerate(zip(base, generator, channel)):
                    core, carry = _product_site(carry, b, g, t, last=i == n_sites-1)
                    cores.append(core)
                transfer = jnp.ones((1, 1), dtype=generator[0].dtype)
                for i in range(n_sites-1, 0, -1):
                    factor, frame, count = _right_svd(cores[i], transfer, cut_tol)
                    rank = int(count)
                    cores[i] = frame[:rank].reshape(rank, 4, 4, transfer.shape[1]).transpose(0, 3, 1, 2)
                    transfer = factor[:, :rank]
                cores[0] = jnp.einsum('aboi,br->aroi', cores[0], transfer)
                channel = tuple(cores)
        channel = list(channel)
        for s in range(n_sites - 1):
            channel[s:s + 2] = shift_scale_right(*channel[s:s + 2], bond_axis=1)
        channels.append(tuple(channel))
    return tuple(channels)
