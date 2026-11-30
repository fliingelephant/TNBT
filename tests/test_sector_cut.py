"""The packed electronic cuts use the same physical projections and Gaussian streams."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tnbt.tn import comb, comb_multi as sparse, sector_cut
from tnbt.tn.sector_electronic import charge_edges, pack_mpo
from tnbt.tn.sector_layout import cut_indices, frame_sizes


@pytest.mark.parametrize('right', [False, True])
def test_packed_physical_and_weighted_cuts(right):
    rng = np.random.default_rng(117)
    sector = (1, 1)
    charges, edges = charge_edges(sector)
    n, b, a, d, cap = len(charges), 5, 3, 2, 2
    left, right_dims = np.array([2, 2, 3, 2]), np.array([2, 3, 2, 2])
    raw, packed = {}, np.zeros((len(edges), b, a, b), complex)
    on = np.array([r != (0, 1) for l, r in edges])
    for i, (l, r) in enumerate(edges):
        if on[i]:
            shape = (left[charges.index(l)], d, right_dims[charges.index(r)])
            x = rng.normal(size=shape) + 1j*rng.normal(size=shape)
            raw[l, r] = jnp.array(x)
            packed[i, :shape[0], :d, :shape[2]] = x
    weights = np.zeros((len(edges), 3, a, b), complex)
    by_charge = {}
    for i, (l, r) in enumerate(edges):
        if not on[i]:
            continue
        q = r if right else l
        if q == (1, 0):
            continue
        dim = left[charges.index(l)] if right else right_dims[charges.index(r)]
        v = rng.normal(size=(3, d, dim)) + 1j*rng.normal(size=(3, d, dim))
        weights[i, :, :d, :dim] = v
        col = v.swapaxes(1, 2) if right else v
        by_charge.setdefault(q, []).append(col.reshape(3, -1))
    by_charge = {q: jnp.asarray(np.concatenate(bits, axis=1)) for q, bits in by_charge.items()}
    identity = jnp.asarray(rng.normal(size=(2, 2, d)) + 1j*rng.normal(size=(2, 2, d)))
    identities = np.zeros((n, 2, a), complex)
    for i, (k, j) in enumerate(charges):
        if k == j:
            identities[i, :, :d] = identity[k]
    parents = dict.fromkeys(charges, 1)
    complete = (0, 0) if right else (1, 1)
    spaces = {complete: comb.PhysicalSide(2, parents, jnp.array([True, True]), True)}
    cuts = sector_cut.CutSide(jnp.array(on), jnp.array(left), jnp.array(right_dims), d,
                              jnp.array([2 if q == complete else 3 for q in charges]),
                              jnp.ones(n, dtype=int), jnp.array([True, True, False]), jnp.array(identities), cap)
    c, q = sparse._sector_split(raw, by_charge, spaces, identity, right=right, cap=cap, budget=cap)
    expected = sparse.absorb_right(c, q) if right else sparse.absorb_left(c, q)
    fn = jax.jit(partial(sector_cut.split, right=right, sector=sector, cap=cap))
    head_rows = jnp.array([by_charge[q].shape[0] if q in by_charge else 0 for q in charges])
    sizes, _ = frame_sizes(cuts, sector, right, cap, cap, True, {complete: (True, 0)})
    indices = cut_indices(cuts, sector, right, b, a, sizes)
    iso, center = fn(jnp.array(packed), cuts, (jnp.array(weights), head_rows), indices=indices)
    for i, (l, r) in enumerate(edges):
        if on[i]:
            dl, _, dr = raw[l, r].shape
            if right:
                data = jnp.einsum('aix,xy->aiy', iso[i], center[charges.index(r)])
            else:
                data = jnp.einsum('ax,xiy->aiy', center[charges.index(l)], iso[i])
            np.testing.assert_allclose(data[:dl, :d, :dr], expected[l, r], atol=2.5e-13)


def test_packed_guide_padding_preserves_a_resolvable_measured_action():
    # The first row is weakly visible through a cancellation. The second row is
    # larger in the state norm and completely dark in the single measured channel.
    delta = 16 * np.finfo(float).eps
    matrix = jnp.array([[1., 1. + delta, 0., 0.], [0., 0., 10., 0.], [0., 0., 0., .2]])
    head = jnp.array([[1., -1., 0., 0.]])
    q = (0, 0)
    center, core = sparse.split_left({(q, q): matrix[..., None]}, {q: head}, cap=1, budget=1)
    expected = center[q] @ core[q, q][..., 0]

    sector = (1, 0)
    charges, edges = charge_edges(sector)
    active = jnp.array([e == (q, q) for e in edges])
    blocks = jnp.zeros((len(edges), 3, 4, 3)).at[0, :, :, 0].set(matrix)
    weights = jnp.zeros((len(edges), 32, 4, 3)).at[0, 0, :, 0].set(head[0])
    side = sector_cut.CutSide(active, jnp.array([3, 0]), jnp.array([1, 0]), 4,
                             jnp.full(len(charges), 2), jnp.ones(len(charges)), jnp.ones(4, bool), None, 1)
    sizes, _ = frame_sizes(side, sector, False, 1, 1, False, {})
    indices = cut_indices(side, sector, False, 3, 4, sizes)
    split = jax.jit(partial(sector_cut.split, sector=sector, right=False, cap=1))
    iso, factors = split(blocks, side, (weights, jnp.array([1, 0])), indices=indices)
    np.testing.assert_allclose(factors[0] @ iso[0, :, :, 0], expected, atol=1e-14)
    np.testing.assert_allclose(expected[0], matrix[0], atol=1e-14)


@pytest.mark.parametrize('reverse', [False, True])
def test_packed_ragged_cbe_preserves_generator_and_trial(reverse):
    rng = np.random.default_rng(191)
    sector, n, cut, b, a, cap = (2, 1), 5, 1, 5, 2, 2
    charges, edges = charge_edges(sector)
    template = sparse.ensure_sectors(sparse.kick_ket(sparse.identity_network(n), np.ones(n)))
    def width(s, q):
        return 1 if s in (0, n) else 2 + (s+2*q[0]+q[1])%2
    raw, packed = [], []
    for s, keys in enumerate(template):
        site, tensor = {}, np.zeros((len(edges), b, a, b), complex)
        for k in keys:
            dl, dr = width(s, k[0]), width(s+1, k[1])
            block = rng.normal(size=(dl, a, dr)) + 1j*rng.normal(size=(dl, a, dr))
            site[k] = jnp.array(block)
            tensor[edges.index(k), :dl, :, :dr] = block
        raw.append(site)
        packed.append(jnp.array(tensor))
    h = rng.normal(size=(n, n))
    mpo = sparse.build_mpo(h+h.T)
    l, r = raw[cut:cut+2]
    wl, wr = mpo[cut:cut+2]
    el, er = [], []
    for leg in range(2):
        l_env, r_env = {}, {}
        for s in range(cut):
            l_env = sparse._update_left_env(l_env, raw[s], mpo[s], leg)
        for s in range(n-1, cut+1, -1):
            r_env = sparse._update_right_env(r_env, raw[s], mpo[s], leg)
        el.append(l_env)
        er.append(r_env)
    def flip(q):
        return tuple(i-j for i, j in zip(sector, q))
    targets = sorted({flip(p) if reverse else q for p, q in (r if reverse else l)})
    target = r if reverse else l
    selected = {k: jnp.zeros_like(v) for k, v in target.items()}
    shapes = lambda tree: jax.tree.map(lambda v: v.shape, tree)
    rank, samples = sector_cut.cbe_extent(*(shapes(x) for x in (l, r, wl, wr, el, er)), targets, cap,
                                          sector=sector, reverse=reverse)
    *operands, geometry = sparse._cbe_coordinates(selected, l, r, wl, wr, *el, *er,
                        charges=tuple(targets), reverse=sector if reverse else None, use_ket=True,
                        use_bra=True, capacity=cap)
    assert (rank, samples) == (geometry.rank, geometry.samples)
    args = sparse._pack_cbe(*operands, [cap+1]*len(geometry.charges), geometry.rows, geometry.mask, cap,
                            charges=geometry.coordinates, use_ket=True, use_bra=True, batch_axis=None)
    streams = jnp.array(rng.normal(size=(len(charges), 600)) + 1j*rng.normal(size=(len(charges), 600)))
    ref = sparse._grow_cbe(*args, streams[[charges.index(q) for q in geometry.charges], :],
                           cap, rank, samples)
    hwidth = max(max(v.shape) for w in (wl, wr) for v in w.values())
    def env(values):
        out = np.zeros((4, len(charges), b, hwidth, b), complex)
        for (m, q, p), v in values.items():
            x, h, y = v.shape
            out[m, charges.index(q), :x, :h, :y] = v
        return jnp.array(out)
    def side(s):
        return sector_cut.CutSide(jnp.array([k in raw[s] for k in edges]),
            jnp.array([width(s, q) for q in charges]), jnp.array([width(s+1, q) for q in charges]),
            a, jnp.full(len(charges), cap+1), jnp.zeros(len(charges), int), jnp.ones(a, bool), None, cap)
    i = cut+int(reverse)
    grown, _ = jax.jit(partial(sector_cut.expand, sector=sector, reverse=reverse, capacity=cap))(
        jnp.zeros_like(packed[i]), jnp.zeros((len(charges), b, b)), *packed[cut:cut+2],
        pack_mpo(wl, hwidth), pack_mpo(wr, hwidth), tuple(map(env, el)), tuple(map(env, er)),
        side(i), streams, (rank, samples))
    panel = next(iter(operands[0].values())).shape[0]
    for q in targets:
        qi = geometry.charges.index(q)
        keys = [k for k in geometry.charges if all(n-j in (0, 1) for j, n in zip(k, q))]
        candidate, expected = [], []
        for p in keys:
            key = (flip(q), flip(p)) if reverse else (p, q)
            if key in target:
                dl = target[key].shape[2 if reverse else 0]
                offset = keys.index(p)*panel*a
                z = grown[edges.index(key)].transpose(2, 1, 0) if reverse else grown[edges.index(key)]
                candidate.append(np.asarray(z[:dl, :, :cap]).reshape(dl*a, cap))
                expected.append(np.asarray(ref[qi, offset:offset+dl*a, :cap]))
        u, v = np.concatenate(candidate), np.concatenate(expected)
        np.testing.assert_allclose(u@u.conj().T, v@v.conj().T, atol=1e-11)
