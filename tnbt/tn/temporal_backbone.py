"""Electronic channels and compression on a CCTEMPO backbone."""
import jax
import jax.numpy as jnp

from tnbt.tn import collective_channel, comb_pauli


@jax.jit
def _join_pauli(root, gate, carry):
    """Contract the cheaper bounded path, keeping the right bond at its chosen rank."""
    a, _, h, b = root.shape
    m, n, p, _ = gate.shape
    if a * h * n * (b + m * p) < m * p * b * (n + a * h):
        tmp = jnp.einsum('aihb,nbk->aihnk', root, carry)
        joined = jnp.einsum('aihnk,mnpi->maphk', tmp, gate)
    else:
        tmp = jnp.einsum('mnpi,nbk->mpibk', gate, carry)
        joined = jnp.einsum('mpibk,aihb->maphk', tmp, root)
    return joined.reshape(m * a, *joined.shape[2:])


def apply_pauli(roots, mpo, cap, exact, *, back_bundle=None, arm_transfers=None):
    """Apply a left-isometric physical MPO, truncating each product bond with its right-hand guide."""
    state = list(roots)
    for s in range(len(state) - 1):
        state[s:s + 2] = collective_channel.shift_scale_right(*state[s:s + 2], bond_axis=-1)
    carry = jnp.ones((1, 1, 1), dtype=state[-1].dtype)
    right = carry[0] if back_bundle is not None else None
    for s in range(len(state) - 1, 0, -1):
        root, gate = state[s], mpo[s]
        joined = _join_pauli(root, gate, carry)
        weight = None
        if back_bundle is not None:
            bases, heads = back_bundle
            reading, weight = comb_pauli._backbone_step_prep(bases[s], heads[s], arm_transfers[s], right)
        bond, state[s] = comb_pauli.split_left(joined, cap=cap, exact=exact, weight=weight)
        carry = bond.reshape(gate.shape[0], root.shape[0], -1)
        if back_bundle is not None:
            right = comb_pauli._backbone_carry(reading, state[s])
    state[0] = _join_pauli(state[0], mpo[0], carry)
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
