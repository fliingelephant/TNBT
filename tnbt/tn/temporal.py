"""CCTEMPO influence teeth for a diagonal two-level occupation coupling.

Each tooth stores the bath response as a function of the next L possible
ket-minus-bra occupations. Its three anchored coordinates evaluate that
function at differences 0, −1 and +1. Both the empty history and the
physical trace use e₀. The electronic backbone supplies one root matrix
per local ket/bra branch and is independent of this representation.
"""
from functools import partial
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp

from tnbt import bath, bt
from tnbt.tn import arm


class TemporalMaps(NamedTuple):
    self_factor: jax.Array
    rows: jax.Array
    gates: jax.Array
    seed: jax.Array | None = None


@partial(jax.jit, static_argnames=('memory',))
def influence_coefficients(bath_spec, step_fs, memory):
    """Integrate C(t) exactly on the self triangle and each lag rectangle."""
    if bath_spec is None:
        return jnp.zeros(memory + 1, dtype=jnp.result_type(step_fs, 0j))
    if isinstance(bath_spec, bath.RationalBath):
        pole = jnp.asarray(bath_spec.exponents)
        weights = jnp.asarray(bath_spec.residues)
        residual = bath_spec.residual
    else:
        raw = jnp.stack([jnp.asarray(bath_spec[k]) for k in ('freq', 'rate', 'hr', 'temp')])
        frequency, rate, coupling, width = bath.bath_parameters(raw).T
        pole = (-rate / 2 - 1j * frequency) * bath.CM_TO_RAD_FS
        weights = (coupling * bath.CM_TO_RAD_FS) ** 2
        # The conjugate thermal pole supplies the coth factor on the real part.
        residual = 0.
    _, first, second = bath._exp_phi12(pole, step_fs)
    phase = jnp.exp(jnp.arange(memory)[:, None] * (pole * step_fs))
    integrals = jnp.concatenate((second[None, :], phase * (first ** 2)))
    if not isinstance(bath_spec, bath.RationalBath):
        integrals = lax.complex(integrals.real * width ** 2, integrals.imag)
    return (integrals @ weights.astype(integrals.dtype)).at[0].add(residual * step_fs)


@jax.jit
def influence_maps(eta):
    """Return the exact local factors for q = 2 ket + bra, each occupation 0 or 1."""
    eta = jnp.asarray(eta)
    ket, bra = jnp.arange(4) // 2, jnp.arange(4) % 2
    difference = ket - bra
    root2 = jnp.sqrt(jnp.asarray(2., dtype=eta.real.dtype))
    rows = jnp.stack((jnp.ones(4, eta.real.dtype), root2 * jnp.abs(difference),
                      -1j * root2 * difference), axis=-1)
    self_factor = jnp.exp(-difference * (eta[0] * ket - eta[0].conj() * bra))

    # In the three evaluation coordinates, a history branch multiplies the
    # future samples by 1, exp(h), exp(-h). Transform once to anchored form.
    h = eta[1:, None] * ket - eta[1:, None].conj() * bra
    even = 2 * jnp.sinh(h / 2) ** 2
    odd = 1j * jnp.sinh(h)
    zero = jnp.zeros_like(h)
    gates = jnp.stack((jnp.stack((jnp.ones_like(h), zero, zero), axis=-1),
                       jnp.stack((even / root2, 1 + even, odd), axis=-1),
                       jnp.stack((-odd / root2, -odd, 1 + even), axis=-1)), axis=-2)
    return TemporalMaps(self_factor, rows, gates)


@jax.jit
def physical_maps(maps):
    """Write the same conditional forward operator in orthonormal history coordinates g.

    g = T c = (c₀, √2 c₀ + 2 c₁, 2 c₂). In these coordinates the three
    history evaluations are orthonormal, the trace covector is e₀, and the
    constant response is T e₀. The formulas are r T⁻¹ and T G T⁻¹.
    """
    rows = (maps.rows / 2).at[:, 0].set(jnp.array([1, 0, 0, 1]))
    gates = maps.gates.at[:, :, 1:, 0].set(0)
    seed = jnp.array([1, 2**.5, 0], dtype=maps.rows.real.dtype)
    return TemporalMaps(maps.self_factor, rows, gates, seed)


@jax.jit
def anchored_covectors(cores):
    """Pull each fitted physical covector back by T for pairing with an anchored forward tooth."""
    constant, even, odd = jnp.moveaxis(cores, -2, 0)
    return jnp.stack((constant + 2**.5 * even, 2 * even, 2 * odd), axis=-2)


@partial(jax.jit, static_argnames=('memory', 'rank', 'dtype'))
def initial_tooth(memory, rank, dtype=jnp.float64):
    """A product of constant temporal responses, padded to fixed storage rank."""
    return jnp.zeros((memory, rank, 3, rank), dtype=dtype).at[:, 0, 0, 0].set(1)


@jax.jit
def closure(tooth):
    """Contract the actual physical trace through an arbitrary truncated tooth."""
    tip = jnp.eye(1, tooth.shape[-1], dtype=tooth.dtype)[0]
    return lax.scan(lambda v, m: (m @ v, None), tip, tooth[:, :, 0, :], reverse=True)[0]


@jax.jit
def project_samples(samples, basis):
    """Exact sample-to-bundle overlaps, with sample amplitudes retained for fitting."""
    count, _, rank, _, _ = samples.shape
    tip = jnp.zeros((count, rank, basis.shape[-1]), dtype=samples.dtype).at[:, 0, 0].set(1)
    def contract(carry, pair):
        sample, core = pair
        return jnp.einsum('tapb,tbk,cpk->tac', sample, carry, core.conj()), None
    return lax.scan(contract, tip, (samples.swapaxes(0, 1), basis), reverse=True)[0]


@partial(jax.jit, static_argnames=('depth',))
def restrict_future(cores, depth):
    """Keep at least one lag and evaluate its suffix at occupation difference zero.

    The new last core carries the entire suffix contraction on tip column
    zero. This holds for an unpinned tooth and for a fitted guide covector.
    """
    if depth == len(cores):
        return cores
    tip = cores[depth - 1] @ closure(cores[depth:])
    return cores[:depth].at[-1].set(jnp.zeros_like(cores[depth - 1]).at[:, :, 0].set(tip))


@partial(jax.jit, static_argnames=('charges', 'rank', 'pin_trace', 'adjoint', 'hermitian'))
def advance(centers, tooth, maps, *, charges, rank, pin_trace=False, adjoint=False,
            guide=None, hermitian=False, remaining=None):
    """Apply the conditional one-bin bath map, or its discrete Hermitian adjoint.

    centers[q] has electronic rows and a temporal bond on its right. tooth
    has axes (lag, left, history, right); only tip column zero is physical.
    A guide supplies the per-lag cores and square-root heads in this same
    coordinate frame. Return new centers, tooth cores and guide overlap.

    Forward evolution consumes the first history coordinate, shifts one
    bin, and appends the constant seed. A finite remaining time evaluates
    every later bin at zero before any rank cut. The adjoint contracts that terminal
    seed, applies the adjoint gates, and prepends the conjugate readout.
    The adjoint refers to the linear evolution before rank truncation.
    """
    length, storage, _, _ = tooth.shape
    if length != len(maps.gates) or (guide is not None and
                                     (len(guide[0]) != length or len(guide[1]) != length)):
        raise ValueError('The temporal maps and guide must cover every active memory lag.')
    fields = range(len(charges))
    factors = tuple(maps.self_factor[q] for q in charges)
    rows = tuple(maps.rows[q] for q in charges)
    if hermitian:
        factors = tuple(value if q == 1 else value.real for value, q in zip(factors, charges))
        rows = tuple(value if q == 1 else value.real for value, q in zip(rows, charges))
    centers = tuple(value * (s.conj() if adjoint else s) for value, s in zip(centers, factors))
    if not length:
        return centers, tooth, None
    gates = maps.gates
    if remaining is not None:
        # e₀ᵀ G[q] = e₀ᵀ for all branches. Keep the scalar physical response
        # on each unused bin and remove its two unused coordinates.
        keep = (jnp.arange(length) < remaining)[:, None] | (jnp.arange(3) == 0)
        gates = jnp.where(keep[:, None, :, None], gates, 0)

    def apply_gates(carry, core, gs):
        blocks = []
        for center, q in zip(carry, charges):
            block = center @ core.reshape(core.shape[0], -1)
            block = block.reshape(center.shape[0], 3, core.shape[-1])
            if q:
                g = gs[q].real if hermitian and q != 1 else gs[q]
                block = bt.contract('pd,adr->apr', g, block)
            elif remaining is not None:
                block = jnp.where(gs[0].diagonal().real[None, :, None] != 0, block, 0)
            blocks.append(block)
        return tuple(blocks)

    def orthogonalize(blocks):
        following, isometries = [], []
        for v in blocks:
            q, r = bt.qr(v.reshape(-1, storage))
            missing = storage - r.shape[0]
            following.append(jnp.pad(r, ((0, missing), (0, 0))))
            isometries.append(jnp.pad(q, ((0, 0), (0, missing))).reshape(v.shape))
        return tuple(following), tuple(isometries)

    def rightward(carry, data):
        return orthogonalize(apply_gates(carry, *data))

    tip = gates[-1, :, :, 0] if maps.seed is None else gates[-1] @ maps.seed
    tail_response = tuple(tip[q] for q in charges)
    if hermitian:
        tail_response = tuple(v if q == 1 else v.real for v, q in zip(tail_response, charges))
    if adjoint:
        tail = tuple(tooth[-1, :, :, 0] @ v.conj() for v in tail_response)
        first = tuple(c[:, None, :] * row.conj()[None, :, None] for c, row in zip(centers, rows))
        if length == 1:
            last = tuple((v @ t)[..., None] for v, t in zip(first, tail))
        else:
            current, head = orthogonalize(first)
            operators = gates.conj().swapaxes(-2, -1)
            current, middle = lax.scan(rightward, current, (tooth[:-2], operators[:-2]))
            last = tuple((v @ t)[..., None] for v, t in
                         zip(apply_gates(current, tooth[-2], operators[-2]), tail))
    else:
        current = tuple(c @ (row @ tooth[0]) for c, row in zip(centers, rows))
        if length > 1:
            current, head = orthogonalize(apply_gates(current, tooth[1], gates[0]))
            current, middle = lax.scan(rightward, current, (tooth[2:], gates[1:-1]))
        last = tuple(c[:, 0, None, None] * v[None, :, None] for c, v in zip(current, tail_response))

    bundle, heads = guide if guide is not None else (None, None)
    tip_overlap = (None if bundle is None else
                   jnp.eye(bundle.shape[-1], 1, dtype=jnp.result_type(bundle, tooth)))

    def split(branches, overlap, basis, weight_head):
        right = branches[0].shape[-1]
        reading = None if basis is None else bt.contract('lpk,kr->lpr', basis, overlap)
        weight = None if reading is None else weight_head @ reading.reshape(reading.shape[0], -1)
        matrix, unpack = arm._branch_matrix(branches, charges, hermitian)
        # The e₀ index is invariant under every constrained reverse cut.
        # bt._cut is the checked public bt.cut kernel after guide validation.
        left, frame = bt._cut(matrix, rank, exact='e0' if pin_trace else None,
                              weight=weight, active=True)
        core = frame.reshape(frame.shape[0], 3, right)
        overlap = None if reading is None else bt.contract('lpr,spr->ls', reading, core.conj())
        padded = jnp.pad(core, ((0, rank-core.shape[0]), (0, 0), (0, rank-right)))
        return (unpack(left), overlap), padded

    def leftward(carry, data):
        current, overlap = carry
        blocks, basis, weight_head = data
        branches = tuple(v @ c for v, c in zip(blocks, current))
        return split(branches, overlap, basis, weight_head)

    state, tip = split(last, tip_overlap, None if bundle is None else bundle[-1],
                       None if heads is None else heads[-1])
    if length == 1:
        output = tip[None]
    else:
        end = length - 2
        tail_cores = [tip]
        while end and state[0][0].shape[-1] < rank:
            data = (tuple(middle[i][end-1] for i in fields), None if bundle is None else bundle[end],
                    None if heads is None else heads[end])
            state, core = leftward(state, data)
            tail_cores.append(core)
            end -= 1
        interior = ()
        if end:
            data = (tuple(v[:end] for v in middle), None if bundle is None else bundle[1:end+1],
                    None if heads is None else heads[1:end+1])
            sweep = partial(lax.scan, leftward, reverse=True)
            if jax.default_backend() == 'cpu':
                sweep = jax.custom_batching.sequential_vmap(sweep)
            state, bulk = sweep(state, data)
            interior = (bulk,)
        state, start = leftward(state, (head, None if bundle is None else bundle[0],
                                         None if heads is None else heads[0]))
        output = jnp.concatenate((start[None], *interior, jnp.stack(tail_cores[::-1])))
    result, overlap = state
    result = tuple(jnp.pad(c, ((0, 0), (0, rank-c.shape[-1]))) for c in result)
    if overlap is not None:
        overlap = jnp.pad(overlap, ((0, 0), (0, rank-overlap.shape[-1])))
    return result, output, overlap
