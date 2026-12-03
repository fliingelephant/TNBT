"""Electronic MPO contractions on the fixed charge graph of a Frenkel sector."""

from functools import lru_cache, partial
from itertools import product
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bt
from tnbt.evolve import tdvp


_LOCAL_MPO_TRANS = {
    (0, 0): ((0, 0), (1, 1), (2, 2), (3, 3)),
    (1, 1): ((0, 0), (1, 1), (2, 2), (3, 3), (0, 3)),
    (1, 0): ((0, 2), (1, 3)),
    (0, 1): ((0, 1), (2, 3)),
}
_MPO_CHANNELS = tuple(sorted(set().union(*_LOCAL_MPO_TRANS.values())))


def reduction_indices(destinations, size):
    """List the contributing terms for each output in their original order."""
    groups = [[] for _ in range(size)]
    for i, target in enumerate(destinations):
        groups[target].append(i)
    rows = np.full((size, max(map(len, groups))), len(destinations), np.int32)
    for target, group in enumerate(groups):
        rows[target, :len(group)] = group
    return rows


def gather_sum(values, rows):
    """Sum terms without atomic updates. Unused table entries read zero."""
    return jnp.take(values, rows, axis=0, mode='fill', fill_value=0).sum(axis=rows.ndim - 1)


def add_terms(array, targets, values, rows):
    if jax.default_backend() == 'gpu':
        return array + gather_sum(values, rows)
    return array.at[targets].add(values)


@lru_cache(maxsize=None)
def charge_edges(sector):
    """Enumerate the allowed cumulative charges and local hard-core transitions."""
    charges = tuple(product(range(sector[0] + 1), range(sector[1] + 1)))
    edges = tuple((q, (q[0] + k, q[1] + b))
                  for q in charges for k, b in product(range(2), repeat=2)
                  if q[0] + k <= sector[0] and q[1] + b <= sector[1])
    return charges, edges


class _Leg(NamedTuple):
    site: tuple
    bond: tuple
    starts: object
    env_rows: tuple
    closing_edges: object


class ElectronicPlan(NamedTuple):
    charges: object
    edges: object
    occupations: object
    mirror: object
    legs: tuple
    by_charge: tuple
    action_rows: dict


@lru_cache(maxsize=None)
def electronic_plan(sector):
    """Gather/scatter indices depend only on the total sector, including at either chain end.

    Each column of a table selects the output block, input block, left and
    right output charges, and MPO channel. For a given leg and MPO channel,
    the input charge is fixed by the output charge.
    """
    charges, edges = charge_edges(sector)
    charge_id = {q: i for i, q in enumerate(charges)}
    edge_id = {edge: i for i, edge in enumerate(edges)}
    reverse_charge = {q: (sector[0] - q[0], sector[1] - q[1]) for q in charges}
    mirror = [edge_id[reverse_charge[r], reverse_charge[l]] for l, r in edges]
    endpoints = np.array([(charge_id[l], charge_id[r]) for l, r in edges], dtype=np.int32)
    charges = np.array(charges, dtype=np.int32)
    nq = len(charges)
    occupancy = charges[endpoints[:, 1]] - charges[endpoints[:, 0]]
    # The two identity MPO channels preserve charge. Channels 1 and 2
    # transport minus and plus one excitation respectively.
    delta = (0, -1, 1, 0)
    legs = []
    for leg in range(2):
        shift = [np.eye(2, dtype=np.int32)[leg] * d for d in delta]
        tables = [[], [], []]
        starts = []
        for dst, (l, r) in enumerate(edges):
            for ml, mr in _MPO_CHANNELS:
                src = edge_id.get((tuple(l - shift[ml]), tuple(r - shift[mr])))
                if src is None or (ml, mr) not in _LOCAL_MPO_TRANS[occupancy[dst, leg], occupancy[src, leg]]:
                    continue
                ch = mr if ml == 0 else ml
                row = (dst, src, charge_id[l], charge_id[r], ch)
                if ml == 0 and mr:
                    starts.append(row)
                if (ml, mr) != (0, 3):
                    group = 0 if ml == 0 else 1 if mr == 3 else 2
                    tables[group].append(row)
        # Preserve the order of the source-sector sums within each output.
        site = tuple(np.asarray(sorted(rows), np.int32).reshape(-1, 5).T for rows in tables)
        starts = np.asarray(sorted(starts), np.int32).reshape(-1, 5).T
        tables = [[], [], []]
        for dst, q in enumerate(charges):
            for ch in range(4):
                src = charge_id.get(tuple(q - shift[ch]))
                if src is not None:
                    group = 0 if ch == 0 else 1 if ch == 3 else 2
                    tables[group].append((dst, src, dst, dst, ch))
        bond = tuple(np.asarray(sorted(rows), np.int32).reshape(-1, 5).T for rows in tables)
        env_rows = tuple(reduction_indices(table[3], nq) if group == 1 else
                         reduction_indices(nq * table[4] + table[3], 4*nq).reshape(4, nq, -1)
                         for group, table in enumerate((starts, *site[1:])))
        legs.append(_Leg(site, bond, starts, env_rows, reduction_indices(site[1][0], len(edges))))

    by_charge = tuple(reduction_indices(ends, nq) for ends in endpoints.T)
    action_rows = {}
    for site, size in ((True, len(edges)), (False, nq)):
        for active in ((0,), (1,), (0, 1)):
            paths = [legs[i].site if site else legs[i].bond for i in active]
            action_rows[site, active] = tuple(
                reduction_indices(np.concatenate([leg[group][0] for leg in paths]), size)
                for group in range(3))
    return ElectronicPlan(charges, endpoints, occupancy, np.asarray(mirror, np.int32), tuple(legs),
                          by_charge, action_rows)


def pack_mpo(site, width=None):
    """Store a site operator in its four channels, preserving any outer draw axes."""
    if width is None:
        width = max(max(v.shape[-2:]) for v in site.values())
    shape = np.broadcast_shapes(*(v.shape[:-2] for v in site.values()))
    op = jnp.zeros((*shape, 4, 4, width, width), dtype=jnp.result_type(*site.values()))
    for (ml, mr), v in site.items():
        op = op.at[..., ml, mr, :v.shape[-2], :v.shape[-1]].set(v)
    return op


def absorb_left(bond, root, plan):
    """Contract a bond matrix onto the left virtual leg of each charge block."""
    return jnp.einsum('exy,eyar->exar', bond[plan.edges[:, 0]], root)


def empty_env(root, op, plan):
    """The outer environment is empty. Boundary identity channels enter implicitly."""
    return jnp.zeros((*root.shape[:-4], 4, len(plan.charges), root.shape[-1], op.shape[-1], root.shape[-1]),
                     dtype=jnp.result_type(root, op, 0j))


def transfer(env, root, op, plan, leg, *, reverse=False):
    """Advance one electronic leg, combining all blocks of a given MPO transition."""
    if reverse:
        root = root[plan.mirror].swapaxes(1, 3)
        op = op[::-1, ::-1].transpose(1, 0, 3, 2)
        env = env[::-1, ::-1]
    if leg:
        op = op.conj()
    paths = plan.legs[leg]
    out = jnp.zeros(env.shape, dtype=jnp.result_type(env, root, op))
    dst, src, _, qr, mr = paths.starts
    cross = jnp.einsum('txia,txib->tab', root[dst].conj(), root[src])
    terms = bt.contract('tab,th->tahb', cross, op[0, mr, 0, :])
    out = add_terms(out, (mr, qr), terms, paths.env_rows[0])
    for group in (1, 2):
        dst, src, ql, qr, ml = paths.site[group]
        if not src.size:
            continue
        left = env[ml, ql]
        work = jnp.einsum('txhy,tyib->txhib', left, root[src])
        cross = jnp.einsum('txia,txhib->tahb', root[dst].conj(), work)
        if group == 1:
            closed = bt.contract('tahb,th->tab', cross, op[ml, 3, :, 0])
            channel = add_terms(out[3, :, :, 0, :], qr, closed, paths.env_rows[1])
            out = out.at[3, :, :, 0, :].set(channel)
        else:
            passed = bt.contract('tahb,thv->tavb', cross, op[ml, ml])
            out = add_terms(out, (ml, qr), passed, paths.env_rows[2])
    return out[::-1, ::-1] if reverse else out


@partial(jax.jit, static_argnames=('krylov_dim', 'conserve'))
def _electronic_expm(action, state, dt, krylov_dim, conserve):
    """Apply the allowed MPO transitions. Zero extensions of the blocks remain zero."""
    onsite, groups = action
    def matvec(x):
        result = jnp.zeros_like(x) if onsite is None else onsite[:, None, None, None] * x
        for (kind, _), (src, dst, a, b) in groups.items():
            v = x[src]
            if kind == 'both':
                tmp = jnp.einsum('txwy,tyib->txwib', a, v)
                out = jnp.einsum('txwib,tzwb->txiz', tmp, b)
            elif kind == 'right':
                out = jnp.einsum('txib,tzb->txiz', v, a)
            else:
                out = jnp.einsum('txy,tyib->txib', a, v)
            if dst.ndim == 2:
                result += gather_sum(out, dst)
            else:
                result = result.at[dst].add(out)
        return result

    if conserve:
        # Every Krylov increment lies in the range of the unmodified commutator.
        return state + tdvp.lanczos_hermitian_expm(matvec, matvec(state), dt, krylov_dim, integrate=True)
    return tdvp.lanczos_hermitian_expm(matvec, state, dt, krylov_dim)


def _evolve(state, left, op, right, dt, plan, mask, krylov_dim, conserve):
    site = op is not None
    onsite = None
    if site:
        energy = op[0, 3, 0, 0]
        onsite = (energy * plan.occupations[:, 0] - energy.conj() * plan.occupations[:, 1]) * mask
    groups = {}
    active_legs = tuple(i for i, e in enumerate(left) if e is not None)
    for group, kind in enumerate(('right', 'left', 'both')):
        sources, targets, first, second = [], [], [], []
        for leg, (el, er) in enumerate(zip(left, right)):
            if el is None:
                continue
            paths = plan.legs[leg].site if site else plan.legs[leg].bond
            dst, src, ql, qr, ch = paths[group]
            if not src.size:
                continue
            w = op.conj() if site and leg else op
            if kind == 'right':
                r = er[ch, qr]
                a = bt.contract('tv,tzvb->tzb', w[0, ch, 0], r) if site else r[:, :, 0, :]
            elif kind == 'left':
                l = el[ch, ql]
                a = bt.contract('txhy,th->txy', l, w[ch, 3, :, 0]) if site else l[:, :, 0, :]
            else:
                a, r = el[ch, ql], er[ch, qr]
                second.append(bt.contract('thv,tzvb->tzhb', w[ch, ch], r) if site else r)
            sources.append(src)
            targets.append(dst)
            active = mask[dst].reshape((-1,) + (1,) * (a.ndim - 1))
            first.append(jnp.where(active, -a if leg else a, 0))
        if sources:
            count = first[0].shape[2] if second else 0
            dst = (plan.action_rows[site, active_legs][group] if jax.default_backend() == 'gpu'
                   else jnp.concatenate(targets))
            groups[kind, count] = (jnp.concatenate(sources), dst,
                                   jnp.concatenate(first), jnp.concatenate(second) if second else None)
    return _electronic_expm((onsite, groups), state, dt, krylov_dim, conserve)


def evolve_site(root, left, op, right, dt, plan, edge_mask, *, krylov_dim, conserve):
    """Apply the projected ket Hamiltonian minus the projected bra Hamiltonian."""
    return _evolve(root, left, op, right, dt, plan, edge_mask, krylov_dim, conserve)


def evolve_bond(bond, left, right, dt, plan, charge_mask, *, krylov_dim, conserve):
    """Propagate the bond factor on the same virtual charge basis as the site sweep."""
    state = bond[:, :, None, :]
    return _evolve(state, left, None, right, dt, plan, charge_mask, krylov_dim, conserve)[:, :, 0, :]
