"""Electronic channels and compression on a CCTEMPO backbone."""
import jax
import jax.numpy as jnp

from tnbt.tn import collective_channel, comb_1ex, comb_pauli


@jax.jit
def unitary_factors(unitary):
    """Resolve an exact one-excitation unitary into phases and adjacent Givens rotations."""
    angles = []
    for col in range(unitary.shape[0] - 1):
        for row in range(unitary.shape[0] - 1, col, -1):
            a, b = unitary[row - 1, col], unitary[row, col]
            length = jnp.hypot(jnp.abs(a), jnp.abs(b))
            scale = jnp.where(length == 0, 1., length)
            phase = jnp.where(a == 0, 1., a / jnp.where(a == 0, 1., jnp.abs(a)))
            c = jnp.where(length == 0, 1., jnp.abs(a) / scale)
            s = phase * b.conj() / scale
            first, second = unitary[row - 1], unitary[row]
            unitary = unitary.at[row - 1].set(c * first + s * second)
            unitary = unitary.at[row].set(-s.conj() * first + c * second)
            theta = jnp.arctan2(jnp.abs(s), c)
            angles.append(-1j * s * theta / jnp.where(s == 0, 1., jnp.abs(s)))
    return jnp.diag(unitary), tuple(angles)


def rotate_exciton(roots, factors, cap, exact, *, adjoint, back_bundle=None, arm_transfers=None):
    """Apply the electronic channel with a right-isometric cut after every Givens gate."""
    n = len(roots)
    phases, angles = factors
    pairs = [(row - 1, angle) for row, angle in zip(
        (r for col in range(n - 1) for r in range(n - 1, col, -1)), angles, strict=True)]
    if adjoint:
        pairs = [(s, -angle) for s, angle in pairs]
    else:
        roots = [comb_1ex._apply_onsite_phase(root, phase) for root, phase in zip(roots, phases)]
        pairs.reverse()
    roots = list(roots)
    if back_bundle is not None:
        bases, heads = back_bundle
        # Both orders begin at the last bond. A change at site j retains
        # every suffix starting to its right, including the empty boundary.
        suffix = [None] * n + [{3: jnp.ones((1, 1), dtype=roots[-1][0, 3].dtype)}]
    center = 0
    for index, (s, angle) in enumerate(pairs):
        while center < s:
            roots[center:center + 2] = comb_1ex.shift_right(
                *roots[center:center + 2], exact=exact, prefix_sites=center + 1)
            center += 1
        while center > s + 1:
            roots[center - 1:center + 1] = comb_1ex.shift_left(
                *roots[center - 1:center + 1], exact=exact, suffix_sites=n - center)
            if back_bundle is not None:
                reading, _ = comb_1ex.backbone_step_prep(
                    bases[center], heads[center], arm_transfers[center], suffix[center + 1])
                suffix[center] = comb_1ex.backbone_carry(reading, roots[center])
            center -= 1
        weights = None
        if back_bundle is not None:
            reading, weights = comb_1ex.backbone_step_prep(
                bases[s + 1], heads[s + 1], arm_transfers[s + 1], suffix[s + 2])
        roots[s:s + 2] = comb_1ex._pair_gate_swap(
            *roots[s:s + 2], angle, cap, exact, False, s + 1, n - s - 1, swap=False, right_weights=weights)
        if back_bundle is not None and index + 1 < len(pairs) and pairs[index + 1][0] < s:
            suffix[s + 1] = comb_1ex.backbone_carry(reading, roots[s + 1])
        center = s
    for s in range(center, 0, -1):
        roots[s - 1:s + 1] = comb_1ex.shift_left(*roots[s - 1:s + 1], exact=exact, suffix_sites=n - s)
    if adjoint:
        roots = [comb_1ex._apply_onsite_phase(root, phase.conj()) for root, phase in zip(roots, phases)]
    return roots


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
