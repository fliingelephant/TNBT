"""Electronic transfers and projected generators in the physical ket/bra basis."""
import jax
import jax.numpy as jnp
import numpy as np

from tests.sector_reference import charge_environment, dense_environments, dense_mpo, dense_root
from tnbt.tn import comb_multi as multi, sector_electronic as electronic


def test_packed_environments_and_generators_match_the_physical_charge_blocks():
    rng = np.random.default_rng(593)
    h = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    mpo = multi.build_mpo(100 * (h + h.conj().T))
    sector = (1, 1)
    charges, edges = electronic.charge_edges(sector)
    plan = electronic.electronic_plan(sector)
    width = max(max(v.shape[-2:]) for site in mpo for v in site.values())
    ops = [electronic.pack_mpo(site, width) for site in mpo]
    # Each virtual charge has a different live extent. The second arm coordinate is dark.
    bond, arm = 3, 2
    extents = [{q: (1 if i in (0, 5) else 1 + ((q[0] + i) % 2)) for q in charges} for i in range(6)]
    sites = multi.ensure_sectors(multi.identity_network(5))
    blocks = []
    for i, site in enumerate(sites):
        state = np.zeros((len(edges), bond, arm, bond), complex)
        for key in site:
            p, q = key
            shape = (extents[i][p], 1, extents[i+1][q])
            state[edges.index(key), :shape[0], :1, :shape[2]] = (
                rng.normal(size=shape) + 1j*rng.normal(size=shape))
        blocks.append(state)
    dense = [dense_root(x, charges, edges) for x in blocks]
    reference, environments = [], []
    for reverse, order in ((False, (0, 1)), (True, (4, 3))):
        side, physical = [], []
        for leg in range(2):
            values = dense_environments([dense[i] for i in order], [dense_mpo(mpo[i], width, leg) for i in order],
                                        reverse)
            env = electronic.empty_env(blocks[0], ops[0], plan)
            advance = jax.jit(lambda e, x, w: electronic.transfer(e, x, w, plan, leg, reverse=reverse))
            for step, i in enumerate(order):
                env = advance(env, blocks[i], ops[i])
                expected = charge_environment(values[step+1], charges, leg, reverse)
                np.testing.assert_allclose(env, expected, atol=4e-12, rtol=5e-14)
            side.append(env)
            physical.append(values[-1])
        reference.append(physical)
        environments.append(tuple(side))

    # Compare d/dt exp(-itH)x to the ordinary dense MPO contraction. Exclude
    # an otherwise reachable edge so H cannot populate it through another channel.
    live = np.array([k in sites[2] and k != ((0, 0), (1, 1)) for k in edges])
    state = blocks[2]*live[:, None, None, None]
    physical_state = dense_root(state, charges, edges)
    action = sum((-1)**leg * np.einsum('uxy,uvop,pyaw,vzw->oxaz', reference[0][leg],
                 dense_mpo(mpo[2], width, leg), physical_state, reference[1][leg], optimize=True)
                 for leg in range(2))
    def evolve(dt):
        return electronic.evolve_site(jnp.asarray(state), environments[0], ops[2], environments[1],
                                      dt, plan, live, krylov_dim=3, conserve=True)
    _, velocity = jax.jvp(jax.jit(evolve), (0.,), (1.,))
    for i, (p, q) in enumerate(edges):
        x, y = charges.index(p)*bond, charges.index(q)*bond
        occupation = 2*(q[0]-p[0]) + q[1]-p[1]
        expected = -1j*action[occupation, x:x+bond, :, y:y+bond] if live[i] else 0
        np.testing.assert_allclose(velocity[i], expected, atol=5e-13, rtol=3e-13)
