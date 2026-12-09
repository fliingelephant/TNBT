"""The packed electronic cuts use the same physical projections and Gaussian streams."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.sector_reference import charge_environment, dense_environments, dense_mpo, dense_root
from tnbt import bt
from tnbt.evolve import tdvp
from tnbt.tn import comb_multi as sparse, sector_cut
from tnbt.tn.sector_electronic import charge_edges, electronic_plan, pack_mpo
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
    complete = (0, 0) if right else (1, 1)
    cuts = sector_cut.CutSide(jnp.array(on), jnp.array(left), jnp.array(right_dims), d,
                              jnp.array([2 if q == complete else 3 for q in charges]),
                              jnp.ones(n, dtype=int), jnp.array([True, True, False]), jnp.array(identities), cap)
    fn = jax.jit(partial(sector_cut.split, right=right, sector=sector, cap=cap))
    head_rows = jnp.array([by_charge[q].shape[0] if q in by_charge else 0 for q in charges])
    sizes, _ = frame_sizes(cuts, sector, right, cap, cap, True, {complete: (True, 0)})
    indices = cut_indices(cuts, sector, right, b, a, sizes)
    iso, center = fn(jnp.array(packed), cuts, (jnp.array(weights), head_rows), indices=indices)
    for q in charges:
        keys = [e for e in sorted(raw) if e[int(right)] == q]
        if not keys:
            continue
        matrices, traces, outputs = [], [], []
        for l, r in keys:
            i = edges.index((l, r))
            val = raw[l, r]
            dl, _, dr = val.shape
            if right:
                data = jnp.einsum('aix,xy->aiy', iso[i], center[charges.index(r)])
                matrices.append(val.reshape(dl*d, dr).conj().T)
                outputs.append(data[:dl, :d, :dr].reshape(dl*d, dr).conj().T)
            else:
                data = jnp.einsum('ax,xiy->aiy', center[charges.index(l)], iso[i])
                matrices.append(val.reshape(dl, d*dr))
                outputs.append(data[:dl, :d, :dr].reshape(dl, d*dr))
            other = l if right else r
            row = identity[q[0], r[0]-l[0]] if other[0] == other[1] else np.zeros(d)
            first = np.eye(1, dl if right else dr).ravel()
            traces.append(np.kron(first, row) if right else np.kron(row, first))
        matrix = jnp.concatenate(matrices, axis=1)
        trace = jnp.concatenate(traces) if q[0] == q[1] else None
        if q == complete:
            # This terminal charge has one live parent coordinate and both arm coordinates.
            mask = np.kron(first, np.ones(d)) if right else np.kron(np.ones(d), first)
            expected = matrix*mask
        else:
            left_factor, frame = bt._cut(matrix, cap, exact=trace, weight=by_charge.get(q), active=True)
            expected = left_factor @ frame
        np.testing.assert_allclose(jnp.concatenate(outputs, axis=1), expected, atol=2.5e-13)


def test_packed_guide_padding_preserves_a_resolvable_measured_action():
    # The first row is weakly visible through a cancellation. The second row is
    # larger in the state norm and completely dark in the single measured channel.
    delta = 16 * np.finfo(float).eps
    matrix = jnp.array([[1., 1. + delta, 0., 0.], [0., 0., 10., 0.], [0., 0., 0., .2]])
    head = jnp.array([[1., -1., 0., 0.]])
    q = (0, 0)
    expected = jnp.zeros_like(matrix).at[0].set(matrix[0])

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
    width_h = max(max(v.shape) for w in mpo for v in w.values())
    original_dense = [dense_root(x, charges, edges) for x in packed]
    el, er = [], []
    for leg in range(2):
        operators = [dense_mpo(site, width_h, leg) for site in mpo]
        left = dense_environments(original_dense[:cut], operators[:cut])[-1]
        right = dense_environments(original_dense[:cut+1:-1], operators[:cut+1:-1], True)[-1]
        el.append(jnp.asarray(charge_environment(left, charges, leg)))
        er.append(jnp.asarray(charge_environment(right, charges, leg, True)))

    # Orient the reference by reversing the physical chain, then contract dense
    # MPO channels into the two adjacent MPS tensors. The direct channel stops
    # on the first site. The two hopping channels also contract the second site.
    plan = electronic_plan(sector)
    left, right = packed[cut:cut+2]
    wl, wr = (pack_mpo(w, width_h) for w in mpo[cut:cut+2])
    if reverse:
        tensors = [x[plan.mirror].swapaxes(1, 3) for x in reversed(packed)]
        operators = [{(3-mr, 3-ml): v.T for (ml, mr), v in w.items()} for w in reversed(mpo)]
        position = n-2-cut
        left_op, right_op = (w[::-1, ::-1].transpose(1, 0, 3, 2) for w in (wr, wl))
        prefix, suffix = (tuple(e[::-1, ::-1] for e in env) for env in (er, el))
    else:
        tensors, operators, position = packed, mpo, cut
        left_op, right_op, prefix, suffix = wl, wr, el, er
    parents = sector_cut._cut_indices(sector, True)[0]
    children = sector_cut._cut_indices(sector, False)[0]
    direct, lhs, rhs = sector_cut._factors(*tensors[position:position+2], left_op, right_op,
                                          prefix, suffix, plan, parents, children)
    dense = [dense_root(x, charges, edges) for x in tensors]
    channels = []
    for leg in range(2):
        ops = [dense_mpo(w, width_h, leg) for w in operators]
        env_l = dense_environments(dense[:position], ops[:position])[-1]
        env_r = dense_environments(dense[:position+1:-1], ops[:position+1:-1], True)[-1]
        precursor = np.einsum('uxy,uvop,pyak->voxak', env_l, ops[position], dense[position], optimize=True)
        successor = np.einsum('uvop,pkaw,vzw->uokaz', ops[position+1], dense[position+1], env_r, optimize=True)
        channels.append((precursor, successor))

    targets = sorted({(tuple(x-y for x,y in zip(sector, e[0])) if reverse else e[1])
                       for e in raw[cut+int(reverse)]})
    def sizes(env, boundary):
        values = []
        for leg, array in enumerate(env):
            side = {}
            for m, change in enumerate((0, -1, 1, 0)):
                for qi, q in enumerate(charges):
                    p = list(q)
                    p[leg] -= change
                    if tuple(p) in charges and np.any(np.asarray(array[m, qi])):
                        side[m, q, tuple(p)] = (width(boundary, q), width_h if m in (1, 2) else 1,
                                                width(boundary, tuple(p)))
            values.append(side)
        return values
    left_shapes, right_shapes = ({e: v.shape for e, v in site.items()} for site in raw[cut:cut+2])
    op_shapes = [{e: v.shape for e, v in w.items()} for w in mpo[cut:cut+2]]
    rank, samples = sector_cut.cbe_extent(left_shapes, right_shapes, *op_shapes, sizes(el, cut), sizes(er, cut+2),
                                          targets, cap, sector=sector, reverse=reverse)
    assert (rank, samples) == (cap, cap + tdvp._CBE_OVERSAMPLE)
    streams = jnp.asarray(rng.normal(size=(len(charges), 600)) + 1j*rng.normal(size=(len(charges), 600)))
    i = cut+int(reverse)
    side = sector_cut.CutSide(jnp.array([k in raw[i] for k in edges]),
        jnp.array([width(i, q) for q in charges]), jnp.array([width(i+1, q) for q in charges]),
        a, jnp.full(len(charges), cap+1), jnp.zeros(len(charges), int), jnp.ones(a, bool), None, cap)
    grown, _ = jax.jit(partial(sector_cut.expand, sector=sector, reverse=reverse, capacity=cap))(
        jnp.zeros_like(packed[i]), jnp.zeros((len(charges), b, b)), left, right,
        wl, wr, tuple(el), tuple(er), side, streams, (rank, samples))
    if reverse:
        grown = grown[plan.mirror].swapaxes(1, 3)
    for q in targets:
        qi = charges.index(q)
        rows = [(i, p) for i, (p, r) in enumerate(edges) if r == q]
        cols = [(i, r) for i, (p, r) in enumerate(edges) if p == q]
        expected_direct, expected_hop = [], []
        for leg, (precursor, successor) in enumerate(channels):
            for m in (3, 2, 1):
                strips = []
                for _, p in rows:
                    occ = 2*(q[0]-p[0]) + q[1]-p[1]
                    pos = charges.index(p)*b
                    strip = precursor[m*width_h:(m+1)*width_h, occ, pos:pos+b]
                    strips.append(strip.transpose(1, 2, 0, 3).reshape(b*a, -1))
                l = np.concatenate(strips)
                if m == 3:
                    expected_direct.append(l[:, np.any(l != 0, axis=0)])
                    continue
                strips = []
                for _, child in cols:
                    occ = 2*(child[0]-q[0]) + child[1]-q[1]
                    pos = charges.index(child)*b
                    strip = successor[m*width_h:(m+1)*width_h, occ, :, :, pos:pos+b]
                    strips.append(strip.reshape(l.shape[1], a*b))
                r = np.concatenate(strips, axis=1)
                live = np.any(l != 0) & np.any(r != 0, axis=0)
                expected_hop.append(l @ r[:, live])
        generator = np.concatenate((*expected_direct, *expected_hop), axis=1)
        row_count = len(rows)*b*a
        d = np.asarray(direct[qi])[:row_count]
        produced = [d[:, np.any(d != 0, axis=0)]]
        for l, r in zip(np.asarray(lhs[qi]), np.asarray(rhs[qi])):
            l = l[:row_count]
            live = np.any(l != 0) & np.any(r != 0, axis=0)
            produced.append(l @ r[:, live])
        np.testing.assert_allclose(np.concatenate(produced, axis=1), generator, rtol=3e-13, atol=1e-13)
        # Left-probed Block-Krylov consumes rows of this charge's Gaussian stream
        # and is invariant to any right-gauge unitary on the generator columns.
        omega = np.asarray(streams[qi, :row_count * samples]).reshape(row_count, samples)
        cur = np.linalg.qr(omega, mode='reduced')[0]
        blocks = []
        for _ in range(tdvp._CBE_POWER_ITERS):
            nxt = generator @ (generator.conj().T @ cur)
            for _ in range(2):
                for prev in blocks:
                    nxt = nxt - prev @ (prev.conj().T @ nxt)
            cur = np.linalg.qr(nxt, mode='reduced')[0]
            blocks.append(cur)
        basis = np.linalg.qr(np.concatenate(blocks, axis=1), mode='reduced')[0]
        u, singular, _ = np.linalg.svd(basis.conj().T @ generator, full_matrices=False)
        gap_tol = max(max(generator.shape) * np.finfo(float).eps, np.sqrt(np.finfo(float).eps)) * singular[0]
        count = int(bt.wedin_keep(jnp.asarray(singular), cap, gap_tol, allow_empty=True).sum())
        expected = basis @ u[:, :count]
        actual = np.concatenate([np.asarray(grown[e, :, :, :cap]).reshape(b*a, cap) for e, _ in rows])
        np.testing.assert_allclose(actual@actual.conj().T, expected@expected.conj().T, atol=1e-11)


def test_zero_charge_dust_is_not_promoted_to_unit_basis():
    """Floating-point dust in empty charge blocks stays zero through leave_arm and sector_cut.split."""
    sector = (2, 1)
    charges, edges = charge_edges(sector)
    b, a = 3, 2
    root = {}
    for e in edges:
        root[e] = jnp.zeros((1, a, 1), dtype=jnp.complex128)
    # Populate one edge in local charge (0, 1) while leaving its sibling ((0,0),(0,1)) identically zero.
    nonzero_edge = ((1, 0), (1, 1))
    zero_edge = ((0, 0), (0, 1))
    root[nonzero_edge] = jnp.array([[[1.0 + 0.2j], [-0.4 + 0.7j]]], dtype=jnp.complex128)
    local_charges = tuple(sorted({sparse._local_charge(*k) for k in root}))
    factors, centers = sparse.enter_arm(root, local_charges)
    restored = sparse.leave_arm(root, factors, centers, local_charges)
    np.testing.assert_array_equal(np.asarray(restored[zero_edge]), 0.0)

    # Inject 1e-35 dust directly into an empty charge block and verify both unweighted and weighted splits ignore it.
    packed = np.zeros((len(edges), b, a, b), dtype=np.complex128)
    packed[edges.index(nonzero_edge), 0, :, 0] = [1.0 + 0.2j, -0.4 + 0.7j]
    packed[edges.index(zero_edge), 0, :, 0] = [1.7e-35, -2.3e-35j]
    active = jnp.array([e in (nonzero_edge, zero_edge) for e in edges])
    dims = jnp.ones(len(charges), dtype=jnp.int32)
    side = sector_cut.CutSide(active, dims, dims, a, jnp.full(len(charges), 4, dtype=jnp.int32),
                              dims, jnp.ones(a, dtype=bool), None, 2)
    sizes, _ = frame_sizes(side, sector, True, 2, 2, False, {})
    indices = cut_indices(side, sector, True, b, a, sizes)
    weights = np.zeros((len(edges), 2, a, b), dtype=np.complex128)
    weights[edges.index(zero_edge), 0, :, 0] = [1.0, 0.5j]
    weights[edges.index(nonzero_edge), 0, :, 0] = [0.7, -0.3]
    head_rows = jnp.ones(len(charges), dtype=jnp.int32)
    for sensor in (None, (jnp.asarray(weights), head_rows)):
        iso, center = jax.jit(partial(sector_cut.split, sector=sector, right=True, cap=2))(
            jnp.asarray(packed), side, sensor, indices=indices,
        )
        np.testing.assert_array_equal(np.asarray(iso[edges.index(zero_edge)]), 0.0)
        np.testing.assert_array_equal(np.asarray(center[charges.index((0, 1))]), 0.0)
