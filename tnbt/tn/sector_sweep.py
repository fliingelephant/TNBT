"""Electronic TDVP on fixed-capacity charge blocks."""
from dataclasses import dataclass, field
from functools import lru_cache, partial
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from tnbt.evolve import tdvp
from tnbt.tn import comb, sector_cut as cut, sector_electronic as electronic
from tnbt.tn.sector_layout import gauge_layout, layout as sweep_layout, root_shapes


def bond_probes(shapes, arms, cap, extra, dtype, *, arm_rank=1):
    """Prepare Gaussian streams only on potentially truncated oriented sectors."""
    sector = shapes[-1][0][0][1]
    widths = tuple(max(a.shape[-3], a.shape[-1], site[0][1][1], arm_rank if a.shape[-4] else 1)
                   for a, site in zip(arms, shapes))
    ambient = tuple(min(w, a.shape[-2] ** a.shape[-4]) for w, a in zip(widths, arms))
    full = comb.physical_sides(ambient, None, sector, cap)
    requests = []
    for i, root in enumerate(shapes[:-1]):
        charges = sorted({r for (_, r), _ in root})
        forward = [q for q in charges if q not in full[i][0]]
        reverse = [tuple(m - k for m, k in zip(sector, q)) for q in charges if q not in full[i + 1][1]]
        requests.append((forward, reverse))

    addresses = [(i, q) for i, (left, right) in enumerate(requests) for q in sorted(set(left) | set(right))]
    bank = {}
    if addresses:
        init_rank = max(max(l, r) for site in shapes for _, (l, _, r) in site)
        pinned = int(sector[0] == sector[1])
        # Diagonal sectors pin one trace direction per uncapped sweep (move, pre, forward).
        rank = max(cap + extra + pinned, init_rank + 3 * pinned)
        # One bond for each local channel; a hopping channel can address every
        # opposite-root occupation, bath coordinate, and incoming bond slot.
        orbitals = 2 ** sum(bool(k) for k in sector)
        width = orbitals * max(widths)
        channels = sum(1 + min(2, k) * width for k in sector if k)
        seeds = jnp.asarray([101 * i + 17 * q[0] + 3 * q[1] for i, q in addresses], dtype=jnp.uint32)
        values = tdvp.gaussian_probes(seeds, rank * channels, cap + extra, dtype)
        bank = dict(zip(addresses, values))
    return tuple(tuple({q: bank[i, q] for q in side} for side in sides) for i, sides in enumerate(requests))


class Operator(NamedTuple):
    value: object
    edges: object
    left: object


class Guide(NamedTuple):
    cores: object
    heads: object
    edges: object
    head_rows: object


@partial(jax.jit, static_argnames=('sector',))
def prepare(mpo, probes, backbone, *, sector):
    """Pack model operators, fixed Gaussian streams and fitted guide once per trajectory."""
    charges, edges = electronic.charge_edges(sector)
    h = max(max(a.shape[-2:]) for w in mpo for a in w.values())
    operators = tuple(electronic.pack_mpo(w, h) for w in mpo)
    streams = ()
    if probes:
        template = next((v for pair in probes for side in pair for v in side.values()), None)
        if template is not None and template.size:
            zero = jnp.zeros_like(template)
            streams = tuple(tuple(jnp.stack([side.get(q, zero) for q in charges]) if side else None for side in pair)
                            for pair in probes)
    guides = None
    if backbone and len(mpo) > 1:
        cores, heads = backbone
        values = [v for site in cores if site for v in site.values()]
        width = max(*(max(v.shape[0], v.shape[-1]) for v in values),
                    *(max(v.shape) for site in heads if site for v in site.values()))
        arm = max(v.shape[1] for v in values)
        core_dtype = jnp.result_type(*(v.dtype for v in values))
        head_dtype = jnp.result_type(*(v.dtype for site in heads if site for v in site.values()))
        gs = []
        for site, head in zip(cores, heads):
            site, head = site or {}, head or {}
            core = jnp.zeros((len(edges), width, arm, width), core_dtype)
            for e, v in site.items():
                l, a, r = v.shape
                core = core.at[edges.index(e), :l, :a, :r].set(v)
            weights = jnp.zeros((len(charges), width, width), head_dtype)
            for q, v in head.items():
                weights = weights.at[charges.index(q), :v.shape[0], :v.shape[1]].set(v)
            rows = jnp.asarray([head[q].shape[0] if q in head else 0 for q in charges], dtype=jnp.int32)
            gs.append(Guide(core, weights, jnp.asarray([e in site for e in edges]), rows))
        guides = tuple(gs)
    return operators, streams, guides


@partial(jax.jit, static_argnames=('sector', 'width', 'arm'))
def pack_roots(roots, *, sector, width, arm):
    edges = electronic.charge_edges(sector)[1]
    packed = []
    for site in roots:
        sample = next(iter(site.values()))
        zero = jnp.zeros((*sample.shape[:-3], width, arm, width), sample.dtype)
        blocks = dict.fromkeys(edges, zero)
        for edge, v in site.items():
            l, d, r = v.shape[-3:]
            blocks[edge] = jnp.pad(v, ((0, 0),) * (v.ndim-3) + ((0, width-l), (0, arm-d), (0, width-r)))
        packed.append(jnp.stack([blocks[e] for e in edges], axis=-4))
    return tuple(packed)


@partial(jax.jit, static_argnames=('sector', 'shapes'))
def unpack_roots(roots, *, sector, shapes):
    edges = electronic.charge_edges(sector)[1]
    return [{key: root[..., edges.index(key), :l, :a, :r] for key, (l, a, r) in site}
            for root, site in zip(roots, shapes)]


@partial(jax.jit, static_argnames=('width', 'arm'))
def _resize(roots, width, arm):
    def resize(site):
        core = site[..., :width, :arm, :width]
        return jnp.pad(core, ((0, 0),) * (core.ndim - 3) +
                       ((0, width-core.shape[-3]), (0, arm-core.shape[-2]), (0, width-core.shape[-1])))
    return tuple(map(resize, roots))


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Backbone:
    """Bounded numerical blocks and the logical shape of each represented edge."""
    blocks: tuple
    shapes: tuple = field(metadata={'static': True})

    @property
    def sector(self):
        return self.shapes[-1][0][0][1]

    @classmethod
    def pack(cls, roots, *, reserve=0, protected=0, arm=0):
        shapes = root_shapes(roots)
        sector = shapes[-1][0][0][1]
        width = max(reserve, max(max(l, r) for site in shapes for _, (l, _, r) in site) + protected)
        arm = max(arm, max(site[0][1][1] for site in shapes))
        return cls(pack_roots(roots, sector=sector, width=width, arm=arm), shapes)

    def resized(self, width, arm):
        if self.blocks[0].shape[-3:] == (width, arm, width):
            return self.blocks
        return _resize(self.blocks, width, arm)

    def unpack(self):
        return unpack_roots(self.blocks, sector=self.sector, shapes=self.shapes)


@partial(jax.jit, static_argnames=('sector', 'arm'))
def pack_identity(rows, *, sector, arm):
    if rows is None:
        return None
    charges = electronic.electronic_plan(sector).charges
    return jnp.pad(rows[:, charges[:, 0], :, :arm],
                   ((0, 0), (0, 0), (0, 0), (0, max(0, arm-rows.shape[-1]))))


class Physical(NamedTuple):
    count: object
    parents: object
    arm_mask: object
    identity: object


@partial(jax.jit, static_argnames=('sector', 'arm', 'budget', 'lanes', 'length'))
def _physical(spaces, identities, *, sector, arm, budget, lanes, length):
    charges = electronic.charge_edges(sector)[0]
    count = jnp.full((lanes, len(charges)), budget+1, dtype=jnp.int32)
    full = jnp.ones((lanes, arm), dtype=bool)
    sides = []
    for i in range(length):
        pair = []
        for d in range(2):
            space = spaces[i][d] if spaces is not None else {}
            sizes, parents, mask = count, count, full
            if space:
                side = next(iter(space.values()))
                sizes = jnp.stack([space[q].count if q in space else count[:, 0] for q in charges], axis=-1)
                parents = jnp.stack([jnp.broadcast_to(side.parents[q], (lanes,)) for q in charges], axis=-1)
                if side.arm is not None:
                    mask = jnp.pad(side.arm[..., :arm], ((0, 0), (0, max(0, arm-side.arm.shape[-1]))))
            identity = pack_identity(identities[i][d], sector=sector, arm=arm) if identities is not None else None
            pair.append(Physical(sizes.astype(jnp.int32), parents.astype(jnp.int32), mask, identity)
                        if budget else Physical(None, None, None, identity))
        sides.append(tuple(pair))
    return tuple(sides)


class Site(NamedTuple):
    op: Operator
    physical: tuple
    geometry: object
    before: object
    after: object
    guide: object


@lru_cache(maxsize=256)
def _batch(fn, axes, **options):
    """Cache the compiled panel operation independently of the surrounding guide pass."""
    return jax.jit(jax.vmap(partial(fn, **options), in_axes=axes, axis_name='trajectory'))


def _update(env, root, op, *, sector, reverse):
    plan = electronic.electronic_plan(sector)
    return tuple(electronic.transfer(e, root, op.value, plan, leg, reverse=reverse) if e is not None else None
                 for leg, e in enumerate(env))


def _evolve(state, el, er, op, dt, *, sector, krylov_dim, conserve, bond):
    plan = electronic.electronic_plan(sector)
    if bond:
        return electronic.evolve_bond(state, el, er, dt, plan, op.left,
                                      krylov_dim=krylov_dim, conserve=conserve)
    return electronic.evolve_site(state, el, op.value, er, dt, plan, op.edges,
                                  krylov_dim=krylov_dim, conserve=conserve)


def _absorb_left(bond, root, *, sector):
    return electronic.absorb_left(bond, root, electronic.electronic_plan(sector))


def _absorb_right(root, bond, *, sector):
    right = electronic.electronic_plan(sector).edges[:, 1]
    return jnp.einsum('elax,exy->elay', root, bond[right])


@partial(jax.jit, static_argnames=('sector', 'right', 'budget', 'cap'))
def _factor(roots, layout, physical, weight, *, sector, right, budget, cap):
    # A complete physical side can share a panel with a truncated trajectory.
    # Keep their branch decisions scalar around the CPU factorizations.
    geometry, indices = layout
    def lane(values):
        root, side, sensor = values
        return cut.split(root, cut.CutSide(*geometry, *side, budget), sensor,
                         indices=indices, sector=sector, right=right, cap=cap)
    if jax.default_backend() == 'gpu':
        return jax.vmap(lane)((roots, physical, weight))
    return jax.lax.map(lane, (roots, physical, weight))


def _expand(iso, bond, left, right, wl, wr, el, er, event, physical, probes, *,
            sector, reverse, budget, capacity):
    geometry, extent = event
    side = cut.CutSide(*geometry, *physical, budget)
    return cut.expand(iso, bond, left, right, wl, wr, el, er, side, probes, extent,
                      sector=sector, reverse=reverse, capacity=capacity)


def _read(guide, transfer, overlap, present, *, sector):
    parents, children = electronic.electronic_plan(sector).edges.T
    coefficients, live = transfer
    cores, head, active, head_rows = guide
    overlap = jnp.pad(overlap, ((0, cores.shape[2] - overlap.shape[0]), (0, 0)))
    tmp = jnp.einsum('ekpu,pa->ekau', cores, overlap)
    valid = active & present & live[children]
    reading = jnp.einsum('ekau,eur->ekar', tmp, coefficients[children]) * valid[:, None, None, None]
    represented = jnp.zeros_like(live).at[parents].max(valid)
    weights = jnp.einsum('esk,ekar->esar', head[parents], reading)
    return (reading, represented), (weights, jnp.where(represented, head_rows, 0))


def _carry(reading, root, *, sector):
    plan = electronic.electronic_plan(sector)
    values, live = reading
    tmp = jnp.einsum('ekar,elar->ekl', values, root.conj())
    empty = jnp.zeros((len(live), *tmp.shape[1:]), tmp.dtype)
    return electronic.add_terms(empty, plan.edges[:, 0], tmp, plan.by_charge[0]), live


@lru_cache(maxsize=128)
def _sweep(sector, cap, extra, krylov_dim, conserve, weighted):
    """Bind the ordinary projector-splitting sweep to fixed-capacity numerical kernels."""
    panel = partial(_batch, sector=sector)
    left_env = panel(_update, (0, 0, None), reverse=False)
    right_env = panel(_update, (0, 0, None), reverse=True)
    settings = dict(krylov_dim=krylov_dim, conserve=conserve)
    evolve_site = panel(_evolve, (0, 0, 0, None, None), bond=False, **settings)
    evolve_bond = panel(_evolve, (0, 0, 0, None, None), bond=True, **settings)
    absorb_left = panel(_absorb_left, (0, 0))
    absorb_right = panel(_absorb_right, (0, 0))
    right_split = partial(_factor, sector=sector, budget=cap, right=True, cap=math.inf)
    left_split = partial(_factor, sector=sector, budget=cap, right=False, cap=math.inf)
    return_split = partial(_factor, sector=sector, budget=cap, right=False, cap=cap)
    expand_axes = (0, 0, 0, 0, None, None, 0, 0, None, 0, None)
    return_axes = (0, 0, 0, None, None, None, 0, 0, None, 0, None)
    enrich_left = panel(_expand, expand_axes, budget=cap, reverse=True, capacity=cap)
    enrich_return = panel(_expand, return_axes, budget=cap, reverse=True, capacity=cap)
    enrich_right = panel(_expand, expand_axes, budget=cap, reverse=False, capacity=cap + extra)

    def forward_split(site, left, right, el, er):
        event, physical = site.geometry.forward, site.physical[0]
        iso, bond = right_split(left, (event.here, event.indices), physical, None)
        neighbor, probes = site.after
        if extra and probes is not None:
            return enrich_right(iso, bond, left, right, site.op.value, neighbor, el, er, (event.here, event.extent), physical, probes)
        return iso, bond

    def reverse_split(site, left, right, el, er, weight=None, *, returning=False):
        event = site.geometry.back if returning else site.geometry.pre
        physical = site.physical[1]
        iso, bond = (return_split if returning else left_split)(right, (event.here, event.indices), physical, weight)
        neighbor, probes = site.before
        if extra and probes is not None:
            fn = enrich_return if returning else enrich_left
            iso, bond = fn(iso, bond, left, None if returning else right, neighbor, site.op.value, el, er, (event.here, event.extent), physical, probes)
        return bond, iso

    def move_left(site, left, right):
        event = site.geometry.move
        iso, bond = left_split(right, (event.here, event.indices), site.physical[1], None)
        return absorb_right(left, bond), iso

    def move_right(site, left, right):
        event = site.geometry.move
        iso, bond = right_split(left, (event.here, event.indices), site.physical[0], None)
        return iso, absorb_left(bond, right)

    measure = panel(_read, (None, 0, 0, None))
    return tdvp.make_1site_sweep(
        shift_left_fn=move_left, update_left_env_fn=lambda op, el, r: left_env(el, r, op),
        update_right_env_fn=lambda op, er, r: right_env(er, r, op),
        evolve_site_fn=lambda s, r, el, er, dt: evolve_site(r, el, er, s.op, dt),
        split_or_expand_right_fn=forward_split,
        evolve_bond_fn=lambda s, b, el, er, dt: evolve_bond(b, el, er, s.op, dt),
        absorb_left_fn=absorb_left,
        return_cut_fn=lambda s, l, r, w, el, er: reverse_split(s, l, r, el, er, w, returning=True),
        absorb_right_fn=absorb_right,
        prep_weight_fn=(lambda s, c, r: measure(s.guide[0], c, s.guide[1], s.op.edges)) if weighted else None,
        carry_back_fn=panel(_carry, (0, 0)) if weighted else None, shift_right_fn=move_right,
        pre_expand_left_fn=reverse_split if extra else None, fuse_updates=False, environment=lambda s: s.op)


def gauge_move(blocks, shapes, i, identity, *, sector, right, storage, cap=math.inf):
    """Move the center across bond i+1 in the given direction."""
    width, arm, _ = blocks[i].shape[-3:]
    layout, out = gauge_layout(tuple(shapes[i:i+2]), sector, right, storage, width, arm,
                               identity is not None, cap)
    side = Physical(None, None, None, pack_identity(identity, sector=sector, arm=arm))
    iso, bond = _factor(blocks[i if right else i+1], layout, side, None,
                        sector=sector, right=right, budget=0, cap=cap)
    if right:
        absorb = _batch(_absorb_left, (0, 0), sector=sector)
        blocks[i:i+2] = iso, absorb(bond, blocks[i+1])
    else:
        absorb = _batch(_absorb_right, (0, 0), sector=sector)
        blocks[i:i+2] = absorb(blocks[i], bond), iso
    shapes[i:i+2] = out


def canonicalize(roots, identities, *, cap=math.inf, storage=(), arm_dims=None):
    """Admit a pulse at site zero. Each traversal can add one protected direction."""
    state = Backbone.pack(roots, reserve=max(storage, default=0), protected=2*int(identities is not None),
                          arm=max(arm_dims or (), default=0))
    blocks, shapes = list(state.blocks), list(state.shapes)
    for right in (True, False):
        indices = range(len(blocks)-1) if right else range(len(blocks)-2, -1, -1)
        for i in indices:
            source = i if right else i+1
            row = identities[source][0 if right else 1] if identities is not None else None
            gauge_move(blocks, shapes, i, row, sector=state.sector, right=right,
                       storage=storage[i+1] if storage and not right else 0,
                       cap=math.inf if right else cap)
    if arm_dims:
        shapes = [tuple((key, (l, max(a, arm_dims[i]), r)) for key, (l, a, r) in site)
                  for i, site in enumerate(shapes)]
    return Backbone(tuple(blocks), tuple(shapes))


def apply(state, mpo, duration, center, cap, *, probes, k_exp, krylov_dim, spaces, identities,
          overlaps, prepared):
    sector = state.sector
    width, geometry, out_shapes = sweep_layout(state.shapes, mpo, probes, spaces, identities,
                                              sector, cap, k_exp, center)
    operators, streams, guide = prepared
    arm = max(site[0][1][1] for site in state.shapes)
    packed = state.resized(width, arm)
    work_dtype = jnp.result_type(packed[0], operators[0], 0j)
    if packed[0].dtype != work_dtype:
        packed = tuple(block.astype(work_dtype) for block in packed)
    lanes = packed[0].shape[0]
    physical = _physical(spaces, identities, sector=sector, arm=arm, budget=cap, lanes=lanes, length=len(packed))
    sites = []
    charges, _ = electronic.charge_edges(sector)
    for i, (g, op) in enumerate(zip(geometry, operators)):
        w = Operator(op, g.edges, g.left_charges)
        before = (operators[i-1], streams[i-1][1] if streams else None) if i else (None, None)
        after = (operators[i+1], streams[i][0] if streams else None) if i+1 < len(packed) else (None, None)
        target = None
        if guide is not None:
            ov = overlaps[i]
            target = guide[i], jnp.pad(ov[..., :arm], ((0, 0), (0, 0), (0, max(0, arm-ov.shape[-1]))))
        sites.append(Site(w, physical[i], g, before, after, target))
    zero = electronic.empty_env(packed[0], operators[0], electronic.electronic_plan(sector))
    edge = tuple(zero if q else None for q in sector)
    transfer = None
    if guide is not None:
        seeds = jnp.zeros((lanes, len(charges), guide[-1].cores.shape[1], width), jnp.result_type(packed[0], 0j))
        last = jnp.arange(len(charges)) == len(charges)-1
        transfer = seeds.at[:, -1, 0, 0].set(1), jnp.broadcast_to(last, (lanes, len(charges)))
    sweep = _sweep(sector, cap, k_exp, krylov_dim, identities is not None, guide is not None)
    result = sweep(packed, duration, center, sites=sites, edge=edge, transfer=transfer)
    return Backbone(tuple(result), out_shapes)
