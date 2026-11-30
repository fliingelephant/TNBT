"""Packed electronic contractions on complex charge-sector states with unequal live extents."""

import jax
import jax.numpy as jnp
import numpy as np

from tnbt.tn import comb_multi as multi, sector_electronic as packed


def test_packed_environments_and_generators_match_the_physical_charge_blocks():
    rng = np.random.default_rng(593)
    h = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    mpo = multi.build_mpo(100 * (h + h.conj().T))
    charges, edges = packed.charge_edges((1, 1))
    plan = jax.device_put(packed.electronic_plan((1, 1)))
    width = max(max(v.shape[-2:]) for site in mpo for v in site.values())
    ops = [packed.pack_mpo(site, width) for site in mpo]
    # Storage admits asymmetric virtual dimensions and a dark arm coordinate.
    extents = [{q: (1 if i in (0, 5) else 1 + ((q[0] + i) % 2)) for q in charges} for i in range(6)]
    sites = multi.ensure_sectors(multi.identity_network(5, 1))
    roots = []
    arrays = []
    for i, site in enumerate(sites):
        root = {}
        data = np.zeros((len(edges), 3, 2, 3), complex)
        for key in site:
            l, r = key
            shape = (extents[i][l], 1, extents[i + 1][r])
            value = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            root[key] = jnp.asarray(value)
            data[edges.index(key), :shape[0], :shape[1], :shape[2]] = value
        roots.append(root)
        arrays.append(jnp.asarray(data))
    transfer = jax.jit(packed.transfer, static_argnames=('leg', 'reverse'))
    raw = []
    envs = []
    for reverse, order in ((False, (0, 1)), (True, (4, 3))):
        advance = multi._update_right_env if reverse else multi._update_left_env
        segment, blocks = [], []
        for leg in range(2):
            env = {}
            full = packed.empty_env(arrays[order[0]], ops[order[0]], plan)
            for i in order:
                env = advance(env, roots[i], mpo[i], leg)
                full = transfer(full, arrays[i], ops[i], plan, leg, reverse=reverse)
                expected = np.zeros(full.shape, complex)
                for (ch, q, _), v in env.items():
                    a, b, c = v.shape
                    expected[ch, charges.index(q), :a, :b, :c] = v
                np.testing.assert_allclose(full, expected, atol=4e-12, rtol=5e-14)
            segment.append(env)
            blocks.append(full)
        raw.append(tuple(segment))
        envs.append(tuple(blocks))

    # Remove one otherwise reachable block. Its matrix elements must stay out
    # of every Krylov recurrence, even when its neighboring charges are live.
    site = {k: v for k, v in roots[2].items() if k != ((0, 0), (1, 1))}
    live = jnp.asarray([k in site for k in edges])
    state = arrays[2] * live[:, None, None, None]
    args = dict(krylov_dim=3, conserve=True)
    expected = multi._evolve_site(site, *raw[0], mpo[2], *raw[1], -.8, **args, use_ket=True, use_bra=True)
    actual = jax.jit(packed.evolve_site, static_argnames=('krylov_dim', 'conserve'))(
        state, envs[0], ops[2], envs[1], -.8, plan, live, **args)
    for i, k in enumerate(edges):
        full = np.zeros(actual[i].shape, complex)
        if k in expected:
            a, b, c = expected[k].shape
            full[:a, :b, :c] = expected[k]
        np.testing.assert_allclose(actual[i], full, atol=5e-13, rtol=3e-13)

    bonds = {}
    data = np.zeros((len(charges), 3, 3), complex)
    for i, q in enumerate(charges[1:], 1):
        shape = (extents[2][q], extents[3][q])
        value = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        bonds[q] = jnp.asarray(value)
        data[i, :shape[0], :shape[1]] = value
    expected = multi._evolve_bond(bonds, *raw[0], *raw[1], .6,
                                  use_ket=True, use_bra=True, krylov_dim=3, conserve=False)
    actual = jax.jit(packed.evolve_bond, static_argnames=('krylov_dim', 'conserve'))(
        jnp.asarray(data), envs[0], envs[1], .6, plan, jnp.asarray([q in bonds for q in charges]),
        krylov_dim=3, conserve=False)
    for i, q in enumerate(charges):
        full = np.zeros((3, 3), complex)
        if q in expected:
            a, b = expected[q].shape
            full[:a, :b] = expected[q]
        np.testing.assert_allclose(actual[i], full, atol=5e-13, rtol=3e-13)
