"""Physical electronic bond cuts on fixed-capacity charge blocks."""
from functools import lru_cache
import math
from typing import NamedTuple

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from tnbt import bt
from tnbt.evolve import tdvp
from tnbt.tn.sector_electronic import absorb_left, add_terms, charge_edges, electronic_plan


class CutSide(NamedTuple):
    edges: object         # physical edge membership at this site
    left: object          # incoming storage extent per charge
    right: object         # outgoing storage extent per charge
    arm_width: object     # physical width of the root
    count: object         # size of the physical side, saturated at budget + 1
    parents: object       # sizes of the physical parent sectors
    arm_mask: object      # supported coordinates of the canonical bath arm
    identity: object      # [charge, local occupation, bath coordinate], or None
    budget: object


@lru_cache(maxsize=None)
def _cut_indices(sector, right):
    plan = electronic_plan(sector)
    axis = int(right)
    take = plan.by_charge[axis]
    slot = np.empty(len(plan.edges), np.int32)
    for i, edges in enumerate(take.T):
        slot[edges[edges < len(slot)]] = i
    group, parent = plan.edges[:, axis], plan.edges[:, 1-axis]
    charges = plan.charges[parent]
    occupation = np.where(charges[:, 0] == charges[:, 1], plan.occupations[:, 0], -1)
    return take, group, parent, slot, occupation


def _choose_frame(condition, yes, no, empty, active):
    """Dispatch each factorization once when its class occurs in the panel."""
    if jax.default_backend() != 'gpu':
        return lax.cond(condition, yes, no)
    selected = lax.cond(bt._all_lanes(~(active & condition)), lambda: empty, yes)
    other = lax.cond(bt._all_lanes(~(active & ~condition)), lambda: empty, no)
    return jax.tree.map(lambda x, y: jnp.where(condition, x, y), selected, other)


def _cut_frame(matrix, mask, trace, pinned, weight, weight_rows, height, width, allocated, columns, count,
               budget, cap, site_norm=0.):
    """Select a frame in the live matrix. Padding cannot consume a physical direction."""
    bond, n = matrix.shape
    limit = min(bond, n) if cap == math.inf else min(cap, bond, n)
    block_norm = bt.unit_norm(matrix.ravel())[1]
    tolerance = jnp.maximum(height, columns) * jnp.finfo(matrix.dtype).eps * jnp.maximum(block_norm, site_norm)
    matrix = jnp.where(block_norm > tolerance, matrix, 0)
    empty = jnp.zeros((bond, bond), matrix.dtype), jnp.zeros_like(matrix)
    present = (height != 0) & (columns != 0)
    needs_cut = present if count is None else present & (count > budget)

    def full_side():
        size = min(bond, n)
        priority = jnp.where(mask, n - jnp.arange(n, dtype=jnp.int32), 0)
        values, indices = lax.top_k(priority, size)
        live = (values > 0) & (jnp.arange(size) < budget)
        c = matrix[:, indices] * live
        q = jax.nn.one_hot(indices, n, dtype=matrix.dtype) * live[:, None]
        if trace is not None:
            def rotate():
                v, norm = bt.unit_norm(q @ trace)
                v = v.at[0].add(norm == 0)
                h = bt.TraceFrame.from_unit(v)
                return h.apply(c).at[:, 0].set(c @ v), h.apply(q.conj().T).conj().T.at[0].set(v.conj() @ q)
            c, q = lax.cond(pinned, rotate, lambda: (c, q))
        return bt._pad_cut_factors(c, q, bond)

    def cut():
        protected = jnp.any(trace != 0) if trace is not None else jnp.asarray(False)

        def solve(m, w, pin, active):
            k = limit - pin
            if k == 0 or m.shape[1] == 0:
                return m[:, :0], m[:0]
            extent = jnp.maximum(height, columns - pin)
            zeros = empty[0][:, :k], empty[1][:k, :m.shape[1]]

            def factor(sensor, eligible):
                # At full row capacity the reference uses pivoted QR (plain) or
                # column equilibration (guided). Its decision uses logical shape.
                def split(rank):
                    c, q, live = bt._supported_split(m, rank, sensor, tolerance, extent=extent,
                                                      weight_rows=weight_rows, wedin=True)
                    c, q = c[:, :k], q[:k]
                    if sensor is not None:
                        # A fully supported short column frame is the coordinate
                        # identity in the physical solver even when its storage
                        # adds zero columns. Keep that exact gauge.
                        exact_columns = (allocated >= width) & (height >= width-pin) & (live >= width-pin)
                        axes = jnp.arange(q.shape[0])
                        c = jnp.where(exact_columns, m[:, :q.shape[0]], c)
                        q = jnp.where(exact_columns,
                                      jax.nn.one_hot(axes, m.shape[1], dtype=m.dtype) *
                                      (axes < width-pin)[:, None], q)
                    return c, q

                if k >= min(m.shape):
                    return split(k)
                full = allocated - pin >= jnp.minimum(height, width - pin)
                return _choose_frame(full, lambda: split(min(m.shape)), lambda: split(k), zeros, eligible)

            if w is None:
                return factor(None, active)
            measured = weight_rows > 0
            return _choose_frame(measured, lambda: factor(w, active & measured),
                                 lambda: factor(None, active & ~measured), zeros, active)

        def free():
            return bt._pad_cut_factors(*solve(matrix, weight, 0, needs_cut & ~protected), bond)

        if trace is None:
            return free()

        def protect():
            v, norm = bt.unit_norm(trace)
            # Other members of a mapped panel can have no trace direction.
            v = v.at[0].add(norm == 0)
            rotation = bt.TraceFrame.from_unit(v)
            m = rotation.apply(matrix).at[:, 0].set(matrix @ v)
            w = None if weight is None else rotation.apply(weight)[:, 1:]
            c, q = solve(m[:, 1:], w, 1, needs_cut & protected)
            c = jnp.concatenate((m[:, :1], c), axis=1)
            q = jnp.pad(q, ((1, 0), (1, 0))).at[0, 0].set(1)
            q = rotation.apply(q, inverse=True).at[0].set(v.conj())
            return bt._pad_cut_factors(c, q, bond)

        return _choose_frame(protected, protect, free, empty, needs_cut)

    factor = cut if count is None else lambda: _choose_frame(count <= budget, full_side, cut, empty, present)
    if jax.default_backend() == 'gpu':
        # A physical side already guards its two solver classes with 'present'.
        result = factor() if count is not None else lax.cond(bt._all_lanes(~present), lambda: empty, cut)
        return jax.tree.map(lambda value: jnp.where(present, value, 0), result)
    return lax.cond(present, factor, lambda: empty)


def split(root, side, weight=None, *, indices, sector, right, cap):
    """Factor each charge in compact physical column order and restore the directed site blocks."""
    _, _, parents, _, occ = _cut_indices(sector, right)
    edges, bond, arm, _ = root.shape
    gather = jnp.asarray(indices.gather)
    # Each address identifies an (edge, oscillator, exterior bond) coordinate.
    # An out-of-bounds address denotes zero storage on both maps.
    edge = jnp.minimum(gather // (arm * bond), edges - 1)
    physical = (gather // bond) % arm
    exterior = gather % bond
    live = gather < edges * arm * bond
    inner = side.right if right else side.left
    oriented = root.transpose(3, 0, 2, 1).conj() if right else root.transpose(1, 0, 2, 3)
    matrix = jnp.take(oriented.reshape(bond, -1), gather, axis=1, mode='fill', fill_value=0).swapaxes(0, 1)
    matrix = jnp.where(jnp.arange(bond)[None, :, None] < inner[:, None, None], matrix, 0)
    mask = (None if side.count is None else
            live & (exterior < side.parents[jnp.asarray(parents)[edge]]) & side.arm_mask[physical])
    ncharges = gather.shape[0]
    trace = None
    pinned_flags = (False,) * ncharges
    pinned = jnp.zeros(ncharges, dtype=bool)
    if side.identity is not None:
        pinned_flags = tuple(k == b for k, b in charge_edges(sector)[0])
        pinned = jnp.asarray(pinned_flags)
        occupation = jnp.asarray(occ)[edge]
        row = side.identity[jnp.arange(ncharges)[:, None], jnp.maximum(0, occupation), physical]
        trace = jnp.where(live & pinned[:, None] & (exterior == 0) & (occupation >= 0), row, 0)
    w = None
    weight_rows = jnp.zeros(ncharges, dtype=jnp.int32)
    if weight is not None:
        values, weight_rows = weight
        measured = values.transpose(1, 0, 2, 3).reshape(values.shape[1], -1)
        w = jnp.take(measured, gather, axis=1, mode='fill', fill_value=0).swapaxes(0, 1)

    dtype = jnp.result_type(matrix, *jax.tree.leaves((trace, w)))
    matrix, trace, w = jax.tree.map(lambda x: x.astype(dtype), (matrix, trace, w))
    site_norm = bt.unit_norm(matrix.ravel())[1]
    data = (matrix, mask, trace, pinned, w, weight_rows, *indices.frame_shape, indices.columns, side.count)
    def factor(x):
        return _cut_frame(*x, side.budget, cap, site_norm)
    if jax.default_backend() == 'gpu':
        if any(pinned_flags) and not all(pinned_flags):
            # Statically separate pinned (diagonal) vs unpinned (off-diagonal) charges so
            # vmap does not execute both protect() and free() on every charge.
            pin_idx = [i for i, p in enumerate(pinned_flags) if p]
            free_idx = [i for i, p in enumerate(pinned_flags) if not p]
            take_sub = lambda idx, drop_trace: tuple(
                None if (arr is None or (drop_trace and pos == 2))
                else arr[jnp.asarray(idx)]
                for pos, arr in enumerate(data)
            )
            f_pin, b_pin = jax.vmap(factor)(take_sub(pin_idx, False))
            f_free, b_free = jax.vmap(factor)(take_sub(free_idx, True))
            perm = np.empty(ncharges, dtype=np.int32)
            for out_i, orig_i in enumerate(pin_idx):
                perm[orig_i] = out_i
            for out_i, orig_i in enumerate(free_idx):
                perm[orig_i] = len(pin_idx) + out_i
            order = jnp.asarray(perm)
            factors = jnp.concatenate((f_pin, f_free), axis=0)[order]
            basis = jnp.concatenate((b_pin, b_free), axis=0)[order]
        else:
            factors, basis = jax.vmap(factor)(data)
    else:
        factors, basis = lax.map(factor, data)
    basis = basis.swapaxes(0, 1).reshape(bond, -1)
    restored = jnp.take(basis, indices.scatter, axis=1, mode='fill', fill_value=0)
    if right:
        return restored.transpose(1, 3, 2, 0).conj(), factors.conj().swapaxes(-1, -2)
    return restored.transpose(1, 0, 2, 3), factors


def cbe_extent(left_shapes, right_shapes, wl_shapes, wr_shapes, el_shapes, er_shapes,
               charges, capacity, *, sector, reverse):
    """Physical shape of the generator sketch, before any storage padding.

    Every internal MPO channel fixes the source charge given its target.
    Count the generator's direct blocks and the shared rows/columns of the
    hopping factors. The resulting sample count fixes the original RNG stride.
    """
    if not charges:
        return 0, 0
    all_charges, edges = charge_edges(sector)
    plan = electronic_plan(sector)
    if reverse:
        def flip(q):
            return tuple(n-v for n, v in zip(sector, q))
        left_shapes, right_shapes = ({(flip(r), flip(p)): v[::-1] for (p, r), v in site.items()}
                                    for site in (right_shapes, left_shapes))
        wl_shapes, wr_shapes = ({(3-r, 3-l): v[::-1] for (l, r), v in op.items()}
                                for op in (wr_shapes, wl_shapes))
        el_shapes, er_shapes = (tuple({(3-m, flip(q), flip(p)): v for (m, q, p), v in e.items()}
                                      if e else {} for e in pair) for pair in (er_shapes, el_shapes))
    direct = dict.fromkeys(charges, 0)
    groups = dict.fromkeys(charges, 0)
    max_columns = 0
    for leg, paths in enumerate(plan.legs):
        if not sector[leg]:
            continue
        inputs, outputs = {}, {}
        # Tables contain physical target/source edges, not stored coordinates.
        for kind, table in enumerate((paths.starts, *paths.site[1:])):
            for dst, src, _, _, m in table.T:
                ml, mr = ((0, m) if kind == 0 else (m, 3) if kind == 1 else (m, m))
                p, q = edges[dst]
                u, v = edges[src]
                if (q in direct and (p, q) in left_shapes and (u, v) in left_shapes and
                    (ml, mr) in wl_shapes and (ml == 0 or (ml, p, u) in el_shapes[leg])):
                    inputs[q, mr] = wl_shapes[ml, mr][1] * left_shapes[u, v][2]
                if (p in direct and ml in (1, 2) and (u, v) in right_shapes and
                    (ml, mr) in wr_shapes and (mr == 3 or (mr, q, v) in er_shapes[leg])):
                    _, arm, outer = right_shapes[u, v]
                    n = outer if mr == 3 else er_shapes[leg][mr, q, v][0]
                    outputs.setdefault((p, ml), {})[q] = arm * n
        for (q, m), n in inputs.items():
            if m == 3:
                direct[q] += n
            elif (q, m) in outputs:
                groups[q] += 1
                max_columns = max(max_columns, sum(outputs[q, m].values()))
    rows = max(sum(l*d for (p, r), (l, d, _) in left_shapes.items() if r == q) for q in charges)
    columns = max(direct.values()) + max(groups.values()) * max_columns
    rank = min(capacity, rows, columns)
    return rank, min(rows, columns, rank + tdvp._CBE_OVERSAMPLE)


def _factors(left, right, wl, wr, el, er, plan, parents, children):
    """Stack C = [D, L₂R₂, L₁R₁, ...] in charge and Gaussian-stream order."""
    e, b, a, _ = left.shape
    h = wl.shape[-1]
    direct, prefixes, suffixes = [], [], []
    for leg, (le, re) in enumerate(zip(el, er)):
        if le is None:
            continue
        w, v = (wl.conj(), wr.conj()) if leg else (wl, wr)
        paths = plan.legs[leg]
        prefix = jnp.zeros((4, e, b, a, h, b), left.dtype)
        suffix = jnp.zeros((4, e, h, b, a, b), right.dtype)
        dst, src, _, _, m = paths.starts
        terms = bt.contract('txib,th->txihb', left[src], w[0, m, 0])
        prefix = prefix.at[m, dst].set(terms, unique_indices=True)
        dst, src, ql, _, m = paths.site[1]
        tensors = jnp.einsum('txy,tyib->txib', bt.contract('txhy,th->txy', le[m, ql], w[m, 3, :, 0]), left[src])
        direct_terms = add_terms(prefix[3, :, :, :, 0], dst, tensors, paths.closing_edges)
        prefix = prefix.at[3, :, :, :, 0].set(direct_terms)
        closed = bt.contract('th,tbiz->thbiz', v[m, 3, :, 0], right[src])
        suffix = suffix.at[m, dst].set(closed, unique_indices=True)
        dst, src, ql, qr, m = paths.site[2]
        passed = jnp.einsum('txvy,tyib->txivb', bt.contract('txhy,thv->txvy', le[m, ql], w[m, m]), left[src])
        prefix = prefix.at[m, dst].add(passed, unique_indices=True)
        passed = jnp.einsum('tzhu,tbiu->thbiz', bt.contract('thv,tzvu->tzhu', v[m, m], re[m, qr]), right[src])
        suffix = suffix.at[m, dst].add(passed, unique_indices=True)
        # Parents/children are lexicographic. For fixed q the source charge
        # of channel 2 precedes q, and the source of channel 1 follows q.
        per_leg = jnp.take(prefix[3, :, :, :, 0], parents, axis=0, mode='fill', fill_value=0)
        direct.append(per_leg.reshape(len(parents), -1, b))
        for m in (2, 1):
            p = jnp.take(prefix[m], parents, axis=0, mode='fill', fill_value=0)
            s = jnp.take(suffix[m], children, axis=0, mode='fill', fill_value=0)
            prefixes.append(p.reshape(len(parents), -1, h*b))
            suffixes.append(s.transpose(0, 2, 3, 1, 4, 5).reshape(len(children), h*b, -1))
    return jnp.concatenate(direct, axis=-1), jnp.stack(prefixes, axis=1), jnp.stack(suffixes, axis=1)


def expand(iso, bond, left, right, wl, wr, el, er, side, probes, extent, *,
           sector, reverse, capacity):
    """Admit supported generator directions in a fixed, directed charge frame."""
    if not any(sector) or probes.shape[-1] == 0:
        return iso, bond
    plan = electronic_plan(sector)
    iso_raw = iso
    rebuild_return = reverse and right is None
    # Reverse charge index is Q-1-i in the rectangular lexicographic lattice.
    if reverse:
        left, right = (None if rebuild_return else right[plan.mirror].swapaxes(1, 3)), left[plan.mirror].swapaxes(1, 3)
        iso = iso[plan.mirror].swapaxes(1, 3)
        wl, wr = (w[::-1, ::-1].transpose(1, 0, 3, 2) for w in (wr, wl))
        el, er = (tuple(None if e is None else e[::-1, ::-1] for e in pair) for pair in (er, el))
        edges, outer, counts = side.edges[plan.mirror], side.right[::-1], side.count[::-1]
    else:
        edges, outer, counts = side.edges, side.left, side.count
    parents, group, parent, slots, _ = _cut_indices(sector, True)
    children = _cut_indices(sector, False)[0]
    _, b, a, _ = iso.shape
    parents_safe = np.minimum(parents, len(iso)-1)
    allowed = (parents < len(iso)) & edges[parents_safe]
    outer = outer[parent[parents_safe]]
    mask = (allowed[:, :, None, None] &
            (jnp.arange(b)[None, None, :, None] < outer[:, :, None, None]) &
            (jnp.arange(a) < side.arm_width)[None, None, None, :]).reshape(len(parents), -1)
    frame = jnp.take(iso, parents, axis=0, mode='fill', fill_value=0).reshape(len(parents), -1, b)
    free = ((jnp.count_nonzero(jnp.any(frame != 0, axis=1), axis=1) < jnp.minimum(capacity, mask.sum(axis=1))) &
            (counts > side.budget) & jnp.any(probes != 0, axis=1))

    def enrich(_):
        local_left = absorb_left(bond, iso_raw, plan)[plan.mirror].swapaxes(1, 3) if rebuild_return else left
        direct, lhs, rhs = _factors(local_left, right, wl, wr, el, er, plan, parents, children)
        count = min(capacity, frame.shape[1], direct.shape[-1] + lhs.shape[1]*rhs.shape[-1])
        samples = min(count + tdvp._CBE_OVERSAMPLE, frame.shape[1], direct.shape[-1] + lhs.shape[1]*rhs.shape[-1])
        return tdvp._grow_cbe(frame, direct * mask[:, :, None], lhs * mask[:, None, :, None], rhs,
                         free, True, probes, capacity, count, samples, extent=extent)

    result = lax.cond(bt._all_lanes(~jnp.any(free) | (extent[0] == 0)), lambda _: frame, enrich, None)
    result = jnp.where(mask[:, :, None], result, 0)
    q = result.reshape(len(parents), parents.shape[1], b, a, b)[group, slots]
    if reverse:
        q = q[plan.mirror].swapaxes(1, 3)
    return q, bond
