"""Electronic channels and canonical compression on a Pauli CCTEMPO backbone."""
from functools import partial

import jax
import jax.numpy as jnp

from tnbt.tn import comb_pauli


@partial(jax.jit, static_argnames=('cap_fwd', 'exact'))
def _apply_fwd_site(root, gate, carry, cap_fwd, exact):
    """Contract carry (q, ml, al), root (al, i, h, ar), gate (ml, mr, p, i) and split right."""
    q, ml, al = carry.shape
    _, _, h, ar = root.shape
    _, mr, p, _ = gate.shape
    if q * al * p * mr * (ml + h * ar) <= q * ml * h * ar * (al + p * mr):
        tmp = jnp.einsum('qma,mnpi->qapin', carry, gate)
        center = jnp.einsum('qapin,aihb->qphnb', tmp, root)
    else:
        tmp = jnp.einsum('qma,aihb->qmihb', carry, root)
        center = jnp.einsum('qmihb,mnpi->qphnb', tmp, gate)
    iso, bond = comb_pauli.split_right(center.reshape(q, p, h, mr * ar), cap=cap_fwd, exact=exact)
    return iso, bond.reshape(bond.shape[0], mr, ar)


@jax.jit
def _apply_last_site(root, gate, carry):
    q, _, _ = carry.shape
    _, _, h, ar = root.shape
    _, mr, p, _ = gate.shape
    tmp = jnp.einsum('qma,aihb->qmihb', carry, root)
    center = jnp.einsum('qmihb,mnpi->qphnb', tmp, gate)
    return center.reshape(q, p, h, mr * ar)


def apply_pauli(roots, mpo, cap, exact, *, cap_fwd=None, back_bundle=None, arm_transfers=None):
    """ACE-faithful canonical MPO application: L->R split_right(2*cap) + R->L split_left(cap)."""
    n = len(roots)
    fwd = 2 * cap if cap_fwd is None else cap_fwd
    dtype = jnp.result_type(roots[0], mpo[0])
    carry = jnp.ones((1, 1, 1), dtype=dtype)
    state = [None] * n
    for s in range(n - 1):
        state[s], carry = _apply_fwd_site(roots[s], mpo[s], carry, fwd, exact)
    state[n - 1] = _apply_last_site(roots[n - 1], mpo[n - 1], carry)
    right = jnp.ones((1, 1), dtype=state[-1].dtype) if back_bundle is not None else None
    for s in range(n - 1, 0, -1):
        weight = None
        if back_bundle is not None:
            bases, heads = back_bundle
            reading, weight = comb_pauli._backbone_step_prep(bases[s], heads[s], arm_transfers[s], right)
        bond, state[s] = comb_pauli.split_left(state[s], cap=cap, exact=exact, weight=weight)
        state[s - 1] = comb_pauli.absorb_right(state[s - 1], bond)
        if back_bundle is not None:
            right = comb_pauli._backbone_carry(reading, state[s])
    return state


@jax.jit
def emission(frame, mpo):
    """Read total and site occupations and S⁺S⁻ through a half-step channel in physical Pauli units."""
    edge = jnp.ones((1, 1), dtype=frame[0].dtype)
    right = [edge]
    for root, gate in zip(frame[:0:-1], mpo[:0:-1]):
        right.append(jnp.einsum('nb,aib,mni->ma', right[-1], root, gate[:, :, 0]))
    left = edge
    previous = jnp.zeros((2, 1, 1), dtype=edge.dtype)
    populations = []
    pairs = 0.
    for root, gate, end in zip(frame, mpo, reversed(right)):
        local = jnp.einsum('ma,aib,mnpi->pnb', left, root, gate)
        populations.append(.5 * jnp.sum((local[0] + local[3]) * end))
        pairs += jnp.einsum('xma,aib,mnxi,nb->', previous, root, gate[:, :, 1:3], end)
        previous = jnp.einsum('xma,aib,mni->xnb', previous, root, gate[:, :, 0]) + local[1:3]
        left = local[0]
    pops = jnp.stack(populations)
    number = pops.sum()
    return left[0, 0], pops, number, number + .5 * pairs
