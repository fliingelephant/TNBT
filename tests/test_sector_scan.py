"""Stationary optical backbone recurrences and dark columns of their detector weights."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tnbt.evolve import tdvp
from tnbt.tn import comb, comb_multi as multi, sector_cut, sector_electronic as electronic, sector_sweep
from tnbt.tn.sector_layout import root_shapes


@pytest.mark.parametrize('reverse', [False, True])
def test_bra_transfer_equals_conjugate_ket_after_exchanging_charges(reverse):
    rng = np.random.default_rng(104)
    h = rng.normal(size=(5, 5)) + 1j*rng.normal(size=(5, 5))
    mpo = electronic.pack_mpo(multi.build_mpo(h + h.conj().T)[2])
    sector = (1, 1)
    plan = electronic.electronic_plan(sector)
    charges, edges = electronic.charge_edges(sector)
    x = rng.normal(size=(len(edges), 2, 2, 2)) + 1j*rng.normal(size=(len(edges), 2, 2, 2))
    root = jnp.asarray(x)
    swapped = np.array([edges.index((l[::-1], r[::-1])) for l, r in edges])
    perm = np.array([charges.index(q[::-1]) for q in charges])
    ket, bra = (electronic.empty_env(root, mpo, plan) for _ in range(2))
    for _ in range(2):
        bra = electronic.transfer(bra, root, mpo, plan, 1, reverse=reverse)
        ket = electronic.transfer(ket, root[swapped], mpo.conj(), plan, 0, reverse=reverse)
        np.testing.assert_allclose(bra, ket[:, perm], atol=2e-13, rtol=2e-14)


def test_sector_detector_has_zero_columns_for_a_dark_child():
    sector = (1, 1)
    charges, edges = electronic.charge_edges(sector)
    source, target = edges[0], ((0, 0), (1, 1))
    iq, ir, edge = 0, charges.index((1, 1)), edges.index(target)
    guide = sector_sweep.Guide(
        jnp.zeros((len(edges), 2, 2, 2)).at[edge, :, :, 0].set(jnp.arange(4.).reshape(2, 2)),
        jnp.zeros((len(charges), 2, 2)).at[iq, 0].set(jnp.array([1., .5])),
        jnp.array([e == target for e in edges]), jnp.array([1, 0, 0, 0]))
    coeff = jnp.zeros((len(charges), 2, 3)).at[ir, 0, 0].set(1.)
    _, (weight, rows) = sector_sweep._read(guide, (coeff, jnp.arange(len(charges)) == ir),
        jnp.eye(2), jnp.array([e in (source, target) for e in edges]), sector=sector)
    np.testing.assert_array_equal(weight[edges.index(source)], 0.)
    np.testing.assert_array_equal(weight[edge, 0, :, 0], [1., 2.5])
    np.testing.assert_array_equal(rows, [1, 0, 0, 0])


@pytest.mark.parametrize('extra', [0, 2])
def test_sector_scan_preserves_physical_amplitudes(monkeypatch, extra):
    rng = np.random.default_rng(319)
    n, cap, width = 9, 2, 2
    template = multi.ensure_sectors(multi.identity_network(n, 1))
    roots = []
    for i, site in enumerate(template):
        shape = (1 if i == 0 else cap, width, 1 if i == n-1 else cap)
        roots.append({q: jnp.asarray((rng.normal(size=shape) + 1j*rng.normal(size=shape)) / 2) for q in site})
    rows = rng.normal(size=(n,width)) + 1j*rng.normal(size=(n,width))
    rows /= np.linalg.norm(rows, axis=1)[:,None]
    cuts = multi._identity_cuts(tuple(map(jnp.asarray, rows)), multi._identity_weights(n, 1))
    arms = tuple(jnp.eye(width, dtype=complex)[None,:,:,None] for _ in range(n))
    roots = multi.canonicalize(roots, cap, storage=comb.bond_storage((width,)*n, (1,1), cap), identities=cuts)
    h = np.diag(rng.normal(size=n)*80) + np.diag(50.*np.ones(n-1), 1) + np.diag(50.*np.ones(n-1), -1)
    h[0,-1] = h[-1,0] = -25.
    mpo = multi.build_mpo(h)
    probes = sector_sweep.bond_probes(root_shapes(roots), arms, cap, extra, jnp.complex128) if extra else None
    panel = jax.tree.map(lambda x: x[None], arms)
    spaces = jax.tree.map(lambda x: x[0], multi._physical_plan((width,)*n, (1,1), cap)(panel))
    options = dict(probes=probes, k_exp=extra, krylov_dim=3, spaces=spaces, identities=cuts)
    # Move the canonical center to the right so the incoming prefix is isometric.
    state = sector_sweep.Backbone.pack(jax.tree.map(lambda x: x[None], roots), protected=1)
    blocks, shapes = list(state.blocks), list(state.shapes)
    for i in range(n-1):
        sector_sweep.gauge_move(blocks, shapes, i, cuts[i][0][None], sector=(1, 1), right=True, storage=0)
    roots = jax.tree.map(lambda x: x[0], sector_sweep.Backbone(tuple(blocks), tuple(shapes)).unpack())
    original = tdvp.sweep_sites
    with monkeypatch.context() as patch:
        patch.setattr(tdvp, 'sweep_sites', lambda f, c, xs, *, scan: original(f, c, xs, scan=False))
        plain = multi.apply_tdvp(roots, mpo, 2., n-1, cap, **options)
    scanned = []
    run = tdvp._scan_run
    def count(f, c, xs):
        scanned.append((f.__name__, len(xs)))
        return run(f, c, xs)
    monkeypatch.setattr(tdvp, '_scan_run', count)
    packed = multi.apply_tdvp(roots, mpo, 2., n-1, cap, **options)
    assert any(length > 1 for fn, length in scanned if fn in ('prefix_env', 'right_environment'))
    product = rng.normal(size=(n,width)) + 1j*rng.normal(size=(n,width))
    for ket in range(n):
        for bra in range(n):
            coeffs = []
            for state in (plain, packed):
                v = np.ones(1, complex)
                for i, core in enumerate(state):
                    key = ((int(ket < i), int(bra < i)), (int(ket <= i), int(bra <= i)))
                    v = v @ np.einsum('aib,i->ab', core[key], product[i])
                coeffs.append(v[0])
            np.testing.assert_allclose(*coeffs, rtol=2e-11, atol=2e-12)


def test_padded_weighted_sector_cut_preserves_the_physical_objective():
    from tnbt import bt

    rng = np.random.default_rng(571)
    matrix, weight = [jnp.asarray(rng.normal(size=shape) + 1j*rng.normal(size=shape))
                      for shape in ((7,13), (4,13))]
    trace = jnp.asarray(rng.normal(size=13) + 1j*rng.normal(size=13))
    padded = jnp.pad(matrix, ((0, 1), (0, 3)))
    center, frame = sector_cut._cut_frame(
        padded, None, jnp.pad(trace, (0, 3)), jnp.asarray(True), jnp.pad(weight, ((0, 0), (0, 3))),
        weight_rows=jnp.int32(4), height=jnp.int32(8), width=jnp.int32(16), allocated=jnp.int32(4),
        columns=jnp.int32(13), count=None, budget=0, cap=4)
    physical_left, physical_frame = bt._cut(matrix, 4, exact=trace, weight=weight, active=True)
    approximation = (center @ frame)[:7, :13]
    np.testing.assert_allclose(approximation, physical_left @ physical_frame, atol=1e-13)
    np.testing.assert_allclose(approximation @ trace, matrix @ trace, atol=4e-14)


@pytest.mark.parametrize(('ar', 'br', 'extra', 'init_rank', 'center'), [
    (4, 4, 1, None, 0),
    (4, 4, 2, None, 0),
    (6, 8, 1, None, 0),
    (8, 10, 2, None, 0),
    (8, 10, 2, None, 5),      # last-site resumed cursor
    (8, 10, 2, 16, 0),        # pulse-admitted initial rank above cap (e.g. (2,1)->(1,1) kick)
    (8, 10, 2, 16, 5),
])
def test_diagonal_sector_bond_probes_cover_pinned_sweep_capacity(ar, br, extra, init_rank, center):
    from tnbt.tn import sector_layout

    n = 6
    sector = (1, 1)
    _, edges = electronic.charge_edges(sector)
    rng = np.random.default_rng(7)
    h = rng.normal(size=(n, n))
    mpo = multi.build_mpo(0.5 * (h + h.T) * 50.0)
    widths = (ar,) * n
    storage = comb.bond_storage(widths, sector, br)
    init_cap = br if init_rank is None else init_rank
    init_storage = comb.bond_storage(widths, sector, init_cap)
    roots = [
        {(l, r): jnp.ones((1 if i == 0 else min(init_cap, init_storage[i]), ar,
                           1 if i == n - 1 else min(init_cap, init_storage[i + 1])),
                          dtype=jnp.complex128)
         for l, r in edges
         if all(0 <= x <= i for x in l) and all(0 <= s - x <= n - i - 1 for x, s in zip(r, sector))}
        for i in range(n)
    ]
    arms = [jnp.ones((4, ar, 6, ar), dtype=jnp.complex128) for _ in range(n)]
    shapes = root_shapes(roots)
    probes = sector_sweep.bond_probes(shapes, arms, br, extra, jnp.complex128, arm_rank=ar)
    spaces = comb.physical_sides(widths, None, sector, br)
    identities = [(jnp.ones(ar), jnp.ones(ar))] * n
    sw = sector_layout.layout(shapes, mpo, probes, spaces, identities, sector, br, extra, center)
    orbitals = 2 ** sum(bool(k) for k in sector)
    channels = sum(1 + min(2, k) * orbitals * ar for k in sector if k)
    max_samples = max(
        getattr(sc, ph).extent[1]
        for sc in sw.sites for ph in ('pre', 'forward', 'back')
        if getattr(sc, ph) is not None and getattr(sc, ph).extent != (0, 0)
    )
    min_alloc = min(v.size for pair in probes for side in pair for v in side.values())
    assert min_alloc >= sw.capacity * channels * max_samples

