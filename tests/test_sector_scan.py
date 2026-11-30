"""Stationary optical backbone recurrences and dark columns of their detector weights."""

import jax.numpy as jnp
import numpy as np
import pytest

from tnbt.evolve import tdvp
from tnbt.tn import comb_multi as multi


@pytest.mark.parametrize('transfer', [multi._update_left_env, multi._update_right_env])
def test_bra_transfer_matches_explicit_dual_hamiltonian_in_translated_charge_labels(transfer):
    rng = np.random.default_rng(104)
    h = rng.normal(size=(5, 5)) + 1j*rng.normal(size=(5, 5))
    mpo = multi.build_mpo(h + h.conj().T)[2]
    site = multi.ensure_sectors(multi.identity_network(5, 1))[2]
    blocks = {k: jnp.asarray(rng.normal(size=(2, 2, 2)) + 1j*rng.normal(size=(2, 2, 2))) for k in site}

    def label(q):
        return q[1] + 4, q[0] + 2

    seed = transfer({}, blocks, mpo, 1)
    bra = transfer(seed, blocks, mpo, 1)
    other_seed = {(m, label(l), label(r)): v for (m, l, r), v in seed.items()}
    other_blocks = {(label(l), label(r)): v for (l, r), v in blocks.items()}
    ket = transfer(other_seed, other_blocks, {k: v.conj() for k, v in mpo.items()}, 0)
    assert len(bra) == len(ket) > 1
    for (m, l, r), value in bra.items():
        np.testing.assert_allclose(value, ket[m, label(l), label(r)], atol=2e-13, rtol=2e-14)


def test_sector_detector_has_zero_columns_for_a_dark_child():
    q, r = (0, 0), (1, 1)
    root = {(q,q): jnp.ones((2,2,3)), (q,r): jnp.ones((2,2,1))}
    guide = {(q,r): jnp.arange(4.).reshape(2,2,1)}
    heads = {q: jnp.array([[1., .5]])}
    read, weight = multi._backbone_step_prep(guide, heads, jnp.eye(2), {r: jnp.ones((1,1))}, root)
    assert set(read) == {(q,r)}
    np.testing.assert_array_equal(weight[q], [[0.,0.,0.,0.,0.,0.,1.,2.5]])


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
    roots = multi.canonicalize(roots, cap, storage=multi._bond_storage((width,)*n, (1,1), cap), identities=cuts)
    h = np.diag(rng.normal(size=n)*80) + np.diag(50.*np.ones(n-1), 1) + np.diag(50.*np.ones(n-1), -1)
    h[0,-1] = h[-1,0] = -25.
    mpo = multi.build_mpo(h)
    options = dict(probes=multi._bond_probes(roots, arms, mpo, cap, extra) if extra else None,
                   k_exp=extra, krylov_dim=3, spaces=multi._physical_plan((width,)*n, (1,1), cap, False)(arms),
                   identities=cuts)
    # All left environments are physical on entry when the center is at the right edge.
    for i in range(n-1):
        roots[i], roots[i+1] = multi.shift_right(roots[i], roots[i+1], identity=cuts[i][0])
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
    q, child = (0, 0), (1, 1)
    matrix, weight = [jnp.asarray(rng.normal(size=shape) + 1j*rng.normal(size=shape))
                      for shape in ((7,13), (4,13))]
    trace = jnp.asarray(rng.normal(size=13) + 1j*rng.normal(size=13))
    identity = jnp.zeros((2,2,13), dtype=trace.dtype).at[0,1].set(trace)
    left, core = multi.split_left({(q,child): matrix[...,None]}, {q: weight}, identity=identity, cap=4)
    physical_left, physical_frame = bt._cut(matrix, 4, exact=trace, weight=weight, active=True)
    approximation = left[q] @ core[q,child][...,0]
    np.testing.assert_allclose(approximation, physical_left @ physical_frame, atol=1e-13)
    np.testing.assert_allclose(approximation @ trace, matrix @ trace, atol=4e-14)


@pytest.mark.parametrize('reverse', [False, True])
def test_cbe_panels_preserve_live_generator_columns_on_ragged_bonds(reverse):
    rng = np.random.default_rng(513)
    n, sector, cut = 5, (2,1), 1
    template = multi.ensure_sectors(multi.kick_ket(multi.identity_network(n), np.ones(n)))
    def width(s, q):
        return 1 if s in (0,n) else 1 + (s + 3*q[0] + q[1]) % 3
    blocks = []
    for s, site in enumerate(template):
        shapes = {key: (width(s, key[0]), 2, width(s+1, key[1])) for key in site}
        blocks.append({q: jnp.asarray(rng.normal(size=shape) + 1j*rng.normal(size=shape)) for q,shape in shapes.items()})
    h = rng.normal(size=(n,n)) + 1j*rng.normal(size=(n,n))
    mpo = multi.build_mpo(h+h.conj().T)
    left, right = blocks[cut:cut+2]
    wl, wr = mpo[cut:cut+2]
    el, er = [], []
    for leg in (0,1):
        prefix, suffix = {}, {}
        for s in range(cut):
            prefix = multi._update_left_env(prefix, blocks[s], mpo[s], leg)
        for s in range(n-1, cut+1, -1):
            suffix = multi._update_right_env(suffix, blocks[s], mpo[s], leg)
        el.append(prefix)
        er.append(suffix)
    def reflect(q):
        return tuple(n-k for n,k in zip(sector, q))
    iso = {q: jnp.zeros_like(v) for q,v in (right if reverse else left).items()}
    charges = tuple(sorted({reflect(p) if reverse else q for p,q in iso}))
    *operands, geometry = multi._cbe_coordinates(iso, left, right, wl, wr, *el, *er,
        reverse=sector if reverse else None, charges=charges, use_ket=True, use_bra=True, capacity=5)
    data = multi._pack_cbe(*operands, [6]*len(geometry.charges), geometry.rows, geometry.mask, 1,
                           charges=geometry.coordinates, use_ket=True, use_bra=True, batch_axis=None)
    assert bool(data[-1])
    if reverse:
        left, right = ({(reflect(q), reflect(p)): v.transpose(2,1,0) for (p,q),v in site.items()} for site in (right,left))
        wl, wr = ({(3-b,3-a): v.T for (a,b),v in w.items()} for w in (wr,wl))
        el, er = ([{(3-m,reflect(p),reflect(q)): v for (m,p,q),v in e.items()} for e in pair] for pair in (er,el))
    raw = multi._cbe_channels(left, right, wl, wr, *el, *er, charges=charges, use_ket=True, use_bra=True)
    def columns(parts, i):
        direct, lhs, rhs = (np.asarray(x[i]) for x in parts)
        live = np.any(rhs != 0, axis=1) & np.any(lhs != 0, axis=(1,2))[:,None]
        return np.concatenate([direct[:,np.any(direct != 0, axis=0)],
                               *((l@r)[:,mask] for l,r,mask in zip(lhs,rhs,live))], axis=1)
    for i, q in enumerate(charges):
        j = geometry.charges.index(q)
        mask = np.asarray(geometry.mask[j])
        expected = columns(raw, i)[:np.count_nonzero(mask)]
        np.testing.assert_allclose(columns(data[1:4], j)[mask], expected, rtol=1e-13, atol=1e-14)
