"""Logical bond extents and physical sketch dimensions along an electronic TDVP sweep."""
from functools import lru_cache
import math
from typing import NamedTuple

import numpy as np

from tnbt.tn import comb
from tnbt.tn.sector_cut import cbe_extent
from tnbt.tn.sector_electronic import charge_edges, electronic_plan


class SiteGeometry(NamedTuple):
    edges: object
    left: object
    right: object
    arm_width: object


class CutEvent(NamedTuple):
    here: SiteGeometry
    extent: tuple
    indices: object


class SiteSchedule(NamedTuple):
    edges: np.ndarray
    left_charges: np.ndarray
    move: CutEvent | None = None
    pre: CutEvent | None = None
    forward: CutEvent | None = None
    back: CutEvent | None = None


class SweepLayout(NamedTuple):
    capacity: int
    sites: tuple
    output_shapes: tuple


class CutIndices(NamedTuple):
    gather: np.ndarray
    scatter: np.ndarray
    columns: np.ndarray
    frame_shape: tuple


def frame_sizes(here, sector, right, cap, budget, pinned, sides):
    """Size each numerical problem in the logical ragged layout."""
    plan = electronic_plan(sector)
    group, parent = plan.edges[:, int(right)], plan.edges[:, 1 - int(right)]
    outer, inner = (here.left, here.right) if right else (here.right, here.left)
    columns = np.zeros(len(plan.charges), np.int32)
    np.add.at(columns, group, np.asarray(here.edges) * np.asarray(outer)[parent] * int(here.arm_width))
    shape = np.zeros((4, len(columns)), np.int32)
    charges = charge_edges(sector)[0]
    for i in np.flatnonzero(columns):
        q = charges[i]
        shape[:, i] = comb.sector_cut_shape(int(inner[i]), int(columns[i]), cap, budget,
                                            pinned and q[0] == q[1], sides.get(q))
    return (columns, *shape[:3]), shape[3]


def cut_indices(here, sector, right, bond, arm, frame_sizes):
    """Maps between compact cut columns and the trajectory's fixed-capacity edge tensors."""
    columns, *shape = frame_sizes
    plan = electronic_plan(sector)
    group, parent = plan.edges[:, int(right)], plan.edges[:, 1 - int(right)]
    outer = np.asarray(here.left if right else here.right)
    width = int(here.arm_width)
    addresses = np.arange(len(group) * arm * bond, dtype=np.int32).reshape(-1, arm, bond)
    storage = int(np.bincount(group).max()) * arm * bond
    gather = np.full((len(columns), storage), addresses.size, np.int32)
    scatter = np.full(addresses.shape, gather.size, np.int32)
    offsets = np.zeros_like(columns)
    for e in np.flatnonzero(here.edges):
        q = group[e]
        occupied = addresses[e, :width, :outer[parent[e]]]
        indices = (occupied.T if right else occupied).ravel()
        start = offsets[q]
        stop = start + len(indices)
        gather[q, start:stop] = indices
        scatter.ravel()[indices] = q * storage + np.arange(start, stop, dtype=np.int32)
        offsets[q] = stop
    return CutIndices(gather, scatter, columns, tuple(shape))


def root_shapes(roots):
    """The shape of a sparse site is independent of dictionary insertion order."""
    return tuple(tuple((key, site[key].shape[-3:]) for key in sorted(site)) for site in roots)


def layout(roots, mpo, probes, spaces, identities, sector, cap, k_exp, center):
    """Use only array shapes and physical charge membership to prepare the sweep."""
    shapes = root_shapes(roots)
    operators = tuple(tuple((k, v.shape[-2:]) for k, v in site.items()) for site in mpo)
    probes = tuple((tuple(fwd), tuple(back)) for fwd, back in probes) if probes is not None else ()
    sides = (tuple(tuple(tuple((q, side.certain, side.static_size) for q, side in cut.items())
                         for cut in pair) for pair in spaces) if spaces is not None else ())
    pins = tuple(tuple(t is not None for t in pair) for pair in identities) if identities is not None else ()
    return _layout(shapes, operators, probes, sides, pins, sector, cap, k_exp, center)


@lru_cache(maxsize=512)
def gauge_layout(pair, sector, right, storage, capacity, arm, pinned):
    """Describe a lossless center move. The physical cut may add one identity direction."""
    charges, edges = charge_edges(sector)
    first, second = map(dict, pair)
    source = first if right else second
    left = {k: shape[0] for (k, _), shape in source.items()}
    end = {k: shape[-1] for (_, k), shape in source.items()}
    geometry = SiteGeometry(np.asarray([e in source for e in edges]),
                            np.asarray([left.get(q, 0) for q in charges], dtype=np.int32),
                            np.asarray([end.get(q, 0) for q in charges], dtype=np.int32),
                            np.int32(next(iter(source.values()))[1]))
    sizes, live = frame_sizes(geometry, sector, right, math.inf, 0, pinned, {})
    widths = dict(zip(charges, np.maximum(live, storage).tolist()))
    shapes = (tuple((e, (l, a, widths[e[1]])) for e, (l, a, r) in first.items()),
              tuple((e, (widths[e[0]], a, r)) for e, (l, a, r) in second.items()))
    return (geometry, cut_indices(geometry, sector, right, capacity, arm, sizes)), shapes


def _environment_keys(roots, operators, sector, *, reverse):
    """Identify the open MPO channels. Their dimensions follow each current bond."""
    _, edges = charge_edges(sector)
    plans = electronic_plan(sector).legs
    n = len(roots)
    boundaries = [None] * (n + 1)
    incoming = (set(), set())
    boundaries[n if reverse else 0] = incoming
    for site in (reversed(range(n)) if reverse else range(n)):
        local, op = roots[site], operators[site]
        following = (set(), set())
        for leg, paths in enumerate(plans):
            if not sector[leg]:
                continue
            for kind, table in enumerate((*paths.site, paths.starts)):
                for dst, src, _, _, channel in table.T:
                    if kind == 3 and channel != 3:
                        continue
                    out, inp = edges[dst], edges[src]
                    ml = 0 if kind in (0, 3) else channel
                    mr = 3 if kind in (1, 3) else channel
                    if out not in local or inp not in local or (ml, mr) not in op:
                        continue
                    l = (ml, out[0], inp[0])
                    r = (mr, out[1], inp[1])
                    if reverse:
                        if ml != 3 and (mr == 3 or r in incoming[leg]):
                            following[leg].add(l)
                    elif mr != 0 and (ml == 0 or l in incoming[leg]):
                        following[leg].add(r)
        boundaries[site if reverse else site+1] = incoming = following
    return boundaries


@lru_cache(maxsize=256)
def _layout(initial, operators, probes, spaces, pins, sector, cap, k_exp, center):
    roots = [dict(site) for site in initial]
    mpo = tuple(map(dict, operators))
    charges, edges = charge_edges(sector)
    n = len(roots)
    widths = tuple(next(iter(site.values()))[1] for site in roots)
    retained = comb.bond_storage(widths, sector, cap)
    trial = comb.bond_storage(widths, sector, cap+k_exp) if k_exp else retained
    # A physical side may supply its full canonical frame even when the current
    # state's row space is smaller. Only that side's static promise affects storage.
    sides = (tuple(tuple({q: (certain, size) for q, certain, size in cut} for cut in pair)
                   for pair in spaces) if spaces else (({}, {}),) * n)
    pins = pins or ((False, False),) * n
    steps = [{} for _ in roots]
    edge_masks = tuple(np.array([e in site for e in edges]) for site in roots)
    bonds = [{q: shape[0] for (q, _), shape in roots[0].items()}]
    bonds.extend({q: shape[2] for (_, q), shape in site.items()} for site in roots)
    capacity = max(max(bd.values()) for bd in bonds)
    if probes:
        prefix = _environment_keys(roots, mpo, sector, reverse=False)
        suffix = _environment_keys(roots, mpo, sector, reverse=True)
        hopping = max(max(v) for op in mpo for v in op.values())

    def geometry(site):
        return SiteGeometry(edge_masks[site],
                            np.array([bonds[site].get(q, 0) for q in charges], dtype=np.int32),
                            np.array([bonds[site+1].get(q, 0) for q in charges], dtype=np.int32),
                            np.int32(widths[site]))

    def split(site, direction, phase, rank, extra, storage):
        nonlocal capacity
        reverse = int(direction < 0)
        other = site + direction
        boundary = max(site, other)
        here = geometry(site)
        use_cbe = phase != 'move' and k_exp and probes
        selected = probes[boundary-1][reverse] if use_cbe else ()
        extent = (0, 0)
        if selected:
            left, right = boundary-1, boundary

            def env_shapes(keys, bond):
                return tuple({(m, q, p): (bond[q], hopping if m in (1, 2) else 1, bond[p])
                              for m, q, p in leg} for leg in keys)

            extent = cbe_extent(roots[left], roots[right], mpo[left], mpo[right],
                                env_shapes(prefix[left], bonds[left]),
                                env_shapes(suffix[right+1], bonds[right+1]),
                                selected, cap+extra, sector=sector, reverse=bool(reverse))
        right = not reverse
        sizes, live = frame_sizes(here, sector, right, rank, cap, pins[site][reverse], sides[site][reverse])
        steps[site][phase] = (here, tuple(map(np.int32, extent)), right, sizes)
        new = {}
        for i in np.flatnonzero(sizes[0]):
            q = charges[i]
            keep = max(live[i], storage)
            rel = tuple(n - k for n, k in zip(sector, q)) if reverse else q
            if rel in selected:
                keep = max(keep, min(sizes[0][i], cap + extra))
            new[q] = int(keep)
        bonds[boundary] = new
        capacity = max(capacity, max(new.values()))
        for i in (boundary-1, boundary):
            roots[i] = {e: (bonds[i][e[0]], shape[1], bonds[i+1][e[1]])
                        for e, shape in roots[i].items()}

    if k_exp:
        for i in range(center, n-1):
            split(i, 1, 'move', math.inf, 0, retained[i+1])
        for i in range(n-1, 0, -1):
            split(i, -1, 'pre', math.inf, 0, trial[i])
    else:
        for i in range(center, 0, -1):
            split(i, -1, 'move', math.inf, 0, retained[i])
    for i in range(n-1):
        split(i, 1, 'forward', math.inf, k_exp, trial[i+1])
    for i in range(n-1, 0, -1):
        split(i, -1, 'back', cap, 0, retained[i])
    schedules = []
    arm = max(widths)
    for events, mask, site in zip(steps, edge_masks, roots):
        cuts = {phase: CutEvent(here, extent, cut_indices(here, sector, right, capacity, arm, sizes))
                for phase, (here, extent, right, sizes) in events.items()}
        left = {q for q, _ in site}
        schedules.append(SiteSchedule(mask, np.array([q in left for q in charges]), **cuts))
    return SweepLayout(capacity, tuple(schedules), tuple(tuple(sorted(site.items())) for site in roots))
