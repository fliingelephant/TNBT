"""The full one-exciton electronic channel on a Hermitian charge-packed comb."""

import math
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bt
from tnbt.tn import comb_1ex as ex


@jax.jit
def prepare(unitary):
    """Build exact forward and Hilbert–Schmidt adjoint MPOs in single-exciton sectors."""
    n = unitary.shape[0]
    one = jnp.ones((1, 1), dtype=unitary.dtype)
    forward, adjoint = [], []
    tails = [jnp.zeros((0, n), dtype=unitary.dtype) for _ in range(2)]
    # Each tail is the exact block crossing the current spatial cut. Reduced QR
    # bounds its rank by min(s, n-s) while preserving all off-diagonal amplitudes.
    for s in range(n):
        op = {(0, 3): unitary[s:s + 1, s:s + 1]}
        if s:
            op[3, 3] = one
        if s + 1 < n:
            op[0, 0] = one
        for i, (charge, values) in enumerate(((2, unitary), (1, unitary.T))):
            tail = tails[i]
            if s:
                op[charge, 3] = tail[:, :1]
            if s + 1 < n:
                q, tails[i] = bt.qr(jnp.concatenate((tail[:, 1:], values[s:s + 1, s + 1:])))
                op[0, charge] = q[-1:]
                if s:
                    op[charge, charge] = q[:-1]
        site, dual = {}, {}
        for (k, l), ket in op.items():
            for (b, c), bra in op.items():
                out_l, out_r = 2 * (k // 2) + b // 2, 2 * (l // 2) + c // 2
                in_l, in_r = 2 * (k % 2) + b % 2, 2 * (l % 2) + c % 2
                block = jnp.einsum('ab,cd->acbd', ket, bra.conj())
                if (out_l, out_r) <= (ex.SWAP[out_l], ex.SWAP[out_r]):
                    site[out_l, out_r, in_l, in_r] = block
                if (in_l, in_r) <= (ex.SWAP[in_l], ex.SWAP[in_r]):
                    dual[in_l, in_r, out_l, out_r] = block.conj()
        forward.append(site)
        adjoint.append(dual)
    return tuple(forward), tuple(adjoint)


def _layout(site, root, axis):
    """Offsets and conjugate pairs of the virtual product (input state, ket MPO, bra MPO)."""
    widths = {key[axis]: v.shape[2 * axis] for key, v in root.items()}
    dims = {(key[axis], key[axis + 2]): w.shape[2 * axis:2 * axis + 2] for key, w in site.items()}
    groups, pairs = {}, {}
    for out in sorted({out for out, _ in dims}):
        labels = []
        slices = {}
        for inc in sorted(widths):
            if (out, inc) not in dims:
                continue
            k, b = dims[out, inc]
            off = len(labels)
            labels.extend((inc, a, i, j) for a in range(widths[inc]) for i in range(k) for j in range(b))
            slices[inc] = (slice(off, len(labels)), k * b)
        if not slices:
            continue
        groups[out] = slices
        if out in (0, 3):
            index = {label: i for i, label in enumerate(labels)}
            partner = [index[ex.SWAP[inc], a, j, i] for inc, a, i, j in labels]
            left = np.flatnonzero(np.arange(len(partner)) < partner)
            pairs[out] = left, np.asarray(partner)[left]
    return groups, pairs


def _hermitian_columns(matrix, pair, inverse):
    """Unitary sum/difference coordinates for a self-conjugate output bond."""
    if pair is None or not len(pair[0]):
        return matrix
    i, j = pair
    a, b = matrix[..., i], matrix[..., j]
    matrix = matrix.astype(jnp.result_type(matrix, 0j))
    if inverse:
        left, right = a - 1j * b, a + 1j * b
    else:
        left, right = a + b, 1j * (a - b)
    scale = 1 / math.sqrt(2.)
    return matrix.at[..., i].set(scale * left).at[..., j].set(scale * right)


@jax.jit
def _join(root, site, carry):
    left, conjugates = _layout(site, root, 0)
    right, right_conjugates = _layout(site, root, 1)
    arm = next(iter(root.values())).shape[1]
    transitions = {(q, t) for q, t, _, _ in site}
    joined = {}
    for l, groups in left.items():
        coefficient = _hermitian_columns(carry[l], conjugates.get(l), True)
        for r, suffix in right.items():
            if (l, r) not in transitions:
                continue
            columns = []
            for b, (_, nw) in suffix.items():
                block = None
                for a, (segment, mw) in groups.items():
                    key = l, r, a, b
                    if key not in site or (a, b) not in root:
                        continue
                    v = root[a, b]
                    old, _, end = v.shape
                    gate = site[key].reshape(mw, nw)
                    c = coefficient[:, segment].reshape(coefficient.shape[0], old, mw)
                    if old * nw * (mw + arm * end) <= mw * arm * end * (old + nw):
                        cw = jnp.einsum('kam,mw->kaw', c, gate)
                        value = jnp.einsum('kaw,ahb->khbw', cw, v)
                    else:
                        cv = jnp.einsum('kam,ahb->kmhb', c, v)
                        value = jnp.einsum('kmhb,mw->khbw', cv, gate)
                    block = value if block is None else block + value
                if block is None:
                    end = next(v.shape[2] for (a, t), v in root.items() if t == b)
                    block = jnp.zeros((coefficient.shape[0], arm, end, nw), dtype=coefficient.dtype)
                columns.append(block.reshape(coefficient.shape[0], arm, -1))
            tensor = _hermitian_columns(jnp.concatenate(columns, axis=-1), right_conjugates.get(r), False)
            partner = ex.SWAP[l], ex.SWAP[r]
            joined[l, r] = tensor.real if (l, r) == partner else tensor
            if (l, r) != partner:
                joined[partner] = tensor.conj()
    return joined


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class _Prefix:
    panel: jax.Array
    taus: jax.Array
    layout: tuple = field(metadata={'static': True})
    inverse: float = field(metadata={'static': True})
    arm: int = field(metadata={'static': True})


@jax.jit
def _left_qr(root):
    """Store the physical prefix QR; the reverse sweep needs Q only on its retained columns."""
    out, carry = {}, {}
    for q in sorted({r for _, r in root} - {2}):
        blocks = {key: v.reshape(-1, v.shape[2]) for key, v in root.items() if key[1] == q}
        matrix, layout, inverse = ex._pack(blocks, 0, real=q in (0, 3))
        raw, taus = jnp.linalg.qr(matrix, mode='raw')
        panel = raw.T
        carry[q] = jnp.triu(panel[:taus.size])
        out[q] = _Prefix(panel[:, :taus.size], taus, layout, inverse, next(iter(root.values())).shape[1])
    return out, carry


@jax.jit
def _absorb_prefix(prefix, bond):
    out = {}
    for q, block in prefix.items():
        padded = jnp.pad(bond[q], ((0, block.panel.shape[0] - bond[q].shape[0]), (0, 0)))
        center = jax.lax.linalg.ormqr(block.panel, block.taus, padded)
        for (l, r), v in ex._unpack(center, block.layout, 0, block.inverse).items():
            value = v.reshape(-1, block.arm, v.shape[-1])
            out[l, r] = value
            partner = ex.SWAP[l], ex.SWAP[r]
            if (l, r) != partner:
                out[partner] = value.conj()
    return out


def apply(roots, channel, cap, exact, *, back_bundle=None, arm_transfers=None):
    """Apply UρU† with a single sequence of physical right cuts after exact prefix QR."""
    edge = jnp.ones((1, 1), dtype=next(iter(roots[0].values())).real.dtype)
    carry = {0: edge}
    state = []
    for i, (root, op) in enumerate(zip(roots, channel)):
        center = _join(root, op, carry)
        if i + 1 < len(roots):
            center, carry = _left_qr(center)
        state.append(center)
    right = {3: edge}
    for i in range(len(state) - 1, 0, -1):
        weights = None
        if back_bundle is not None:
            reading, weights = ex.backbone_step_prep(back_bundle[0][i], back_bundle[1][i],
                                                     arm_transfers[i], right)
        bond, state[i] = ex.split_left(state[i], cap=cap, exact=exact, weights=weights,
                                       suffix_sites=len(state) - i)
        state[i - 1] = _absorb_prefix(state[i - 1], bond)
        if back_bundle is not None:
            right = ex.backbone_carry(reading, state[i])
    return state
