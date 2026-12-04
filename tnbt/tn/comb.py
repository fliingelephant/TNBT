"""Canonical comb geometry and physical sample marginals."""

from dataclasses import dataclass, field
from functools import lru_cache, partial
import itertools
import math
import os

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bt
from tnbt.basis import LocalMetric, normalized_maps
from tnbt.optical_memory import balanced_ranges
from tnbt.tn import arm


@jax.jit
def arm_support(arms):
    """Supported coordinates of each fixed, right-canonical arm."""
    if arms is None:
        return None
    return tuple(
        jnp.any(chain[0] != 0, axis=(1, 2)) if len(chain) else jnp.ones(1, dtype=bool)
        for chain in arms
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PhysicalSide:
    """Full physical side, conditional when a compiled arm has inactive slots."""
    count: object
    parents: object
    arm: object
    certain: bool = field(metadata={'static': True})
    static_size: int = field(default=0, metadata={'static': True})


@lru_cache(maxsize=128)
def _side_layout(widths, total, cap, local_dim, masked, reverse):
    """Combinatorial dimensions and the cuts whose size depends on the bath support."""
    charges = tuple(itertools.product(*(range(m + 1) for m in total)))
    measured = [tuple(m - k for m, k in zip(total, q)) if reverse else q for q in charges]
    limit = cap + 1
    lower = upper = 1
    cuts, fixed, variable = [], [], []
    for depth, width in enumerate((1, *widths)):
        if depth:
            upper = min(limit, upper * local_dim * width)
            lower = min(limit, lower * local_dim) if masked else upper
        multiplicities = [min(limit, math.prod(math.comb(depth, k) for k in q)) for q in measured]
        possible = {q: min(limit, upper * mult) for q, mult in zip(charges, multiplicities)
                    if 0 < lower * mult <= cap}
        cuts.append(possible)
        # Every candidate cut needs its own count and the size of its parent sectors.
        fixed.append({q: np.int64(min(limit, upper * mult)) for q, mult in zip(charges, multiplicities)})
        for q, mult in zip(charges, multiplicities):
            if min(limit, lower * mult) != min(limit, upper * mult):
                variable.append((depth, q, mult))
    return tuple(cuts), tuple(fixed), tuple(variable)


@lru_cache(maxsize=128)
def bond_storage(widths, sector, cap):
    """Static bond capacities, bounded by both physical sides in each reachable charge."""
    left = _side_layout(widths, sector, cap, 1, False, False)[1]
    right = _side_layout(widths[::-1], sector, cap, 1, False, True)[1]
    return tuple(int(min(cap, max(min(a[q], b[q]) for q in a))) for a, b in zip(left, reversed(right)))


def sector_cut_shape(rows, columns, cap, budget, pinned, side):
    """Numerical matrix shape, solver rank and output width for one charge cut."""
    certain, size = side if side is not None else (False, 0)
    width = (1 << (columns - 1).bit_length()
             if columns > max(rows, budget) and not certain else columns)
    full = cap >= rows + pinned
    rounded = 1 << (rows - 1).bit_length() if rows else 0
    height = rounded if (cap < rows or full) and rounded + pinned < columns else rows
    keep = min(cap, rows + pinned, width)
    solver_rank = height + pinned if full and height != rows else keep
    physical_width = min(size or budget, width) if side is not None else 0
    return height, width, solver_rank, physical_width if certain else max(keep, physical_width)


@partial(jax.jit, static_argnames=('requests', 'cap', 'local_dim'))
def _support_counts(masks, requests, cap, local_dim):
    """Sizes of all variable cut sectors from one saturated prefix product."""
    widths = jnp.stack([local_dim * jnp.count_nonzero(mask) if mask.size > 1 else local_dim
                        for mask in masks])
    def extend(product, width):
        product = jnp.minimum(cap + 1, product * width)
        return product, product

    _, products = jax.lax.scan(extend, jnp.asarray(1, dtype=widths.dtype), widths)
    depths, multiplicities = zip(*requests)
    counts = jnp.minimum(cap + 1, products[np.asarray(depths) - 1] * np.asarray(multiplicities))
    return tuple(counts)


def physical_sides(widths, masks, total, cap, local_dim=1):
    """Bind both physical cut frames from shared prefix and suffix dimensions."""
    orders = []
    for reverse in (False, True):
        sizes = widths[::-1] if reverse else widths
        cuts, fixed, variable = _side_layout(sizes, total, cap, local_dim, masks is not None, reverse)
        dimensions = [row.copy() for row in fixed]
        if variable:
            supports = masks[::-1] if reverse else masks
            requests = tuple((depth, mult) for depth, q, mult in variable)
            counts = _support_counts(supports[:variable[-1][0]], requests, cap, local_dim)
            for (depth, q, _), count in zip(variable, counts):
                dimensions[depth][q] = count
        groups = []
        for i, eligible in enumerate(cuts[1:]):
            mask = None if masks is None else masks[len(widths) - i - 1 if reverse else i]
            groups.append({q: PhysicalSide(dimensions[i + 1][q], dimensions[i], mask, maximum <= cap,
                                           maximum if masks is None and maximum <= cap else 0)
                           for q, maximum in eligible.items()})
        orders.append(groups[::-1] if reverse else groups)
    return tuple(zip(*orders))


def physical_frame(matrix, mask, space, cap, factor, *, exact=None):
    """Factor M into an isometry on the full physical side and its center.

    Columns of M are the outgoing coordinate frame. The alternate factorization
    is the prescribed state/trace/generator frame for a genuinely truncated cut.
    """
    if space is None:
        return factor()
    size = min(space.static_size or cap, matrix.shape[1])

    def complete():
        if space.static_size == matrix.shape[1]:
            c, q = matrix, jnp.eye(matrix.shape[1], dtype=matrix.dtype)
        else:
            # Positive priorities enumerate supported coordinates in their original order.
            priority = jnp.where(mask, mask.size - jnp.arange(mask.size, dtype=jnp.int32), 0)
            values, indices = jax.lax.top_k(priority, size)
            live = values > 0
            c = matrix[:, indices] * live
            q = jax.nn.one_hot(indices, matrix.shape[1], dtype=matrix.dtype) * live[:, None]
        if exact is not None:
            v, norm = bt.unit_norm(q @ exact)
            v = v.at[0].add(norm == 0)
            frame = bt.TraceFrame.from_unit(v)
            c = frame.apply(c).at[:, 0].set(c @ v)
            q = frame.apply(q.conj().T).conj().T.at[0].set(v.conj() @ q)
        return c, q

    if space.certain:
        return complete()
    original = jax.eval_shape(factor)[0].shape[1]
    width = max(size, original)

    def padded(pair):
        l, q = pair
        extra = width - l.shape[1]
        if extra == 0:
            return pair
        return jnp.pad(l, ((0, 0), (0, extra))), jnp.pad(q, ((0, extra), (0, 0)))

    return jax.lax.cond(space.count <= cap, lambda: padded(complete()), lambda: padded(factor()))


def hopping_mpo_factors(h, tol=None):
    """Exact SVD-compressed upper-triangular hopping factors `(r_prev, r_next, start, passed, finish)`."""
    n = h.shape[0]
    rtol = n * np.finfo(h.dtype).eps if tol is None else tol
    cutoff = rtol * np.linalg.norm(np.triu(h, 1))
    tail = np.zeros((0, n), dtype=h.dtype)
    factors = []
    for s in range(n):
        r_prev = tail.shape[0]
        finish = tail[:, :1] if r_prev > 0 else np.zeros((0, 1), dtype=h.dtype)
        if s < n - 1:
            block = np.vstack((tail[:, 1:], h[s:s + 1, s + 1:]))
            u, sv, vh = np.linalg.svd(block, full_matrices=False)
            keep = int(np.sum(sv > cutoff))
            if keep > 0:
                u, sv, vh = u[:, :keep], sv[:keep], vh[:keep, :]
                start = u[-1:, :]
                passed = u[:-1, :] if r_prev > 0 else np.zeros((0, keep), dtype=h.dtype)
                tail = sv[:, None] * vh
                r_next = keep
            else:
                start = np.zeros((1, 0), dtype=h.dtype)
                passed = np.zeros((r_prev, 0), dtype=h.dtype)
                tail = np.zeros((0, n - s - 1), dtype=h.dtype)
                r_next = 0
        else:
            start = np.zeros((1, 0), dtype=h.dtype)
            passed = np.zeros((r_prev, 0), dtype=h.dtype)
            r_next = 0
        factors.append((r_prev, r_next, start, passed, finish))
    return factors


def prefixes(matrices, reverse=False):
    """Boundary vectors before each ordered local transfer."""
    boundary = jnp.eye(1, matrices.shape[1], dtype=matrices.dtype)[0]
    _, envs = jax.lax.scan(lambda v, a: (v @ a, v), boundary, matrices, reverse=reverse)
    return envs


def coherences(start, transfer, end):
    """Strict upper triangle with entries start[i] T[i+1] ... T[j-1] end[j].

    Adjacent intervals contribute one rectangular block for pairs crossing
    their common bond. Each output pair is formed exactly once.
    """
    n = start.shape[0]
    starts, ends = start[:, None, :], end[:, :, None]
    blocks = jnp.zeros((n, 1, 1), start.dtype)
    while blocks.shape[0] > 1:
        if blocks.shape[0] % 2:
            # The final interval has no sites to its right.
            transfer, starts, ends, blocks = (
                jnp.pad(a, ((0, 1), (0, 0), (0, 0))) for a in (transfer, starts, ends, blocks))
        left, right = slice(None, None, 2), slice(1, None, 2)
        cross = starts[left] @ ends[right]
        upper = jnp.concatenate((blocks[left], cross), axis=2)
        lower = jnp.concatenate((jnp.zeros_like(cross), blocks[right]), axis=2)
        blocks = jnp.concatenate((upper, lower), axis=1)
        starts = jnp.concatenate((starts[left] @ transfer[right], starts[right]), axis=1)
        ends = jnp.concatenate((ends[left], transfer[left] @ ends[right]), axis=2)
        transfer = transfer[left] @ transfer[right]
    return blocks[0, :n, :n]


def canonicalize(roots, split_right, split_left, absorb_left, absorb_right, *, arm_dims=None):
    """Admit a state with a lossless forward gauge sweep and a budgeted return.

    The contracted environment is isometric on the supported virtual space.
    All coefficients of the final state reside at the first backbone site.
    """
    roots = list(roots)
    for i in range(len(roots) - 1):
        roots[i], bond = split_right(i, roots[i])
        roots[i + 1] = absorb_left(bond, roots[i + 1])
    for i in range(len(roots) - 1, 0, -1):
        bond, roots[i] = split_left(i, roots[i])
        roots[i - 1] = absorb_right(roots[i - 1], bond)
    if arm_dims is not None:
        for i, width in enumerate(arm_dims):
            def reserve_arm(v):
                pad = [(0, 0)] * v.ndim
                pad[-2] = (0, max(0, width - v.shape[-2]))
                return jnp.pad(v, pad)
            roots[i] = jax.tree.map(reserve_arm, roots[i])
    return roots


def validate_guide(guide):
    """Check a prebuilt numerical guide at the receiving propagation boundary."""
    if guide is not None:
        bt.require_finite_weights(tuple(guide.get(k) for k in ('bundles', 'back_bundle', 'back_arm_bases')))


def to_host(tree):
    """Copy JAX array leaves to host NumPy arrays one leaf at a time (no async thread burst)."""
    return jax.tree.map(lambda x: np.asarray(x) if isinstance(x, jax.Array) else x, tree)


def transfer_guide(guide, move):
    """Move a guide between host and device without duplicating shared arm bases."""
    if guide is None:
        return None
    bundles, bases = guide.get('bundles'), guide.get('back_arm_bases')
    aliased = (bundles is not None and bases is not None
               and len(bundles) == len(bases)
               and all((b is None and a is None) or (b is not None and a is b[0])
                       for b, a in zip(bundles, bases)))
    moved = move({**guide, 'back_arm_bases': None} if aliased else guide)
    if aliased:
        moved['back_arm_bases'] = [None if b is None else b[0] for b in moved['bundles']]
    return moved


def initial_overlaps(guide, arms):
    """Overlap each sample arm with the guide's backbone coordinates."""
    if guide is None or guide['back_bundle'] is None:
        return None
    dtype = jax.tree.leaves(guide['back_bundle'])[0].real.dtype
    return [arm.bundle_overlap(basis, None if arms is None else arms[i], dtype=dtype)
            for i, basis in enumerate(guide['back_arm_bases'])]


def vacuum_frames(metrics, counts, adjoint):
    """Unit vacuum vectors and coordinate maps in the frame used by each pilot."""
    frames = []
    for metric, count in zip(metrics, counts):
        v = metric.dual_init_vec if adjoint else metric.init_vec
        transform, _ = normalized_maps(metric if count and not adjoint else None, count)
        if transform is not None:
            v = transform[..., :, 0] if v is None else (transform @ v[..., None])[..., 0]
        frames.append((v, transform))
    return frames


@jax.jit
def _arm_memory(chain, gram, frame):
    """Mass of one arm marginal outside its product vacuum.

    For the projected vacuum v and B = I − vvᴴ, B = B² + ||vacuum_perp||² vvᴴ.
    Contract both terms without subtracting nearly equal scalar weights.
    """
    v, residual2 = arm.project_product(chain, *frame)
    g = gram[:v.size, :v.size]
    gv = g @ v
    b = jnp.eye(v.size, dtype=g.dtype) - jnp.outer(v, v.conj())
    gb = g - jnp.outer(gv, v.conj())
    return jnp.vdot(b, gb).real + residual2 * jnp.vdot(v, gv).real


def memory_weight(arms, grams, frames):
    """Sum local memory weights, reusing each arm layout's compiled contraction."""
    mass = [_arm_memory(chain, gram, frame) for chain, gram, frame in zip(arms, grams, frames)
            if len(chain)]
    return jnp.sum(jnp.stack(mass)) if mass else 0.


@partial(jax.jit, static_argnames=('reverse',))
def _sector_overlap(env, root, reverse):
    following = {}
    for (l, r), tensor in root.items():
        src, dst = (r, l) if reverse else (l, r)
        if src in env:
            if reverse:
                tmp = bt.contract('aib,bd->aid', tensor, env[src])
                term = bt.contract('aid,cid->ac', tmp, tensor.conj())
            else:
                tmp = bt.contract('ac,cid->aid', env[src], tensor)
                term = bt.contract('aib,aid->bd', tensor.conj(), tmp)
            following[dst] = following[dst] + term if dst in following else term
    return following


@partial(jax.jit, static_argnames=('width', 'real'))
def _arm_marginal(root, left, right, width, real):
    gram = 0
    for (l, r), tensor in root.items():
        if l in left and r in right:
            tmp = bt.contract('ac,cjb->ajb', left[l], tensor)
            tmp = bt.contract('ajb,bd->ajd', tmp, right[r])
            term = bt.contract('aid,ajd->ij', tensor.conj(), tmp)
            gram = gram + (term.real if real else term)
    pad = width - gram.shape[0]
    return jnp.pad(gram, ((0, pad), (0, pad)))


def sector_marginals(roots, width, *, real):
    """Contract the physical system and sibling arms around each arm bond."""
    start = next(iter(roots[0]))[0]
    end = next(iter(roots[-1]))[1]
    value = next(iter(roots[0].values()))
    edge = jnp.ones((1, 1), dtype=value.real.dtype if real else value.dtype)
    left = [{start: edge}]
    for root in roots[:-1]:
        left.append(_sector_overlap(left[-1], root, False))
    right = {end: edge}
    grams = []
    for site in range(len(roots) - 1, -1, -1):
        grams.append(_arm_marginal(roots[site], left[site], right, width, real))
        if site:
            right = _sector_overlap(right, roots[site], True)
    return tuple(reversed(grams))


def compress_backbone(cores, left, right, advance_left, select_right):
    """Sweep sample factors to the right, then select a basis at each cut back to the root."""
    factors = [left]
    for core in cores[:-1]:
        factors.append(advance_left(factors[-1], core))
    tensors = [None] * len(cores)
    heads = [None] * len(cores)
    for s in range(len(cores) - 1, 0, -1):
        tensors[s], heads[s], right = select_right(cores[s], factors[s], right, s)
    return tuple(tensors), tuple(heads)


@partial(jax.jit, static_argnames=('left', 'right'))
def project_root(core, overlaps, index, left, right):
    """Project an unpadded root into the shared arm basis before packing the sample."""
    if overlaps is not None:
        transfer = overlaps[index, :core.shape[-2], :]
        core = bt.contract('...ib,ik->...kb', core, transfer)
    pad = [(0, 0)] * core.ndim
    pad[0] = (0, left - core.shape[0])
    pad[-1] = (0, right - core.shape[-1])
    return jnp.pad(core, pad)


@jax.jit
def _project_root_batch(cores, transfers):
    return bt.contract('taib,tik->takb', cores, transfers)


def project_sector_site(terms, overlap, *, width=None):
    """Express one site's sector-packed roots in the common learned arm basis."""
    keys = set().union(*(r.keys() for r in terms))
    left_dims, right_dims = {}, {}
    for root in terms:
        for (l, r), v in root.items():
            left_dims[l] = max(left_dims.get(l, 0), v.shape[0])
            right_dims[r] = max(right_dims.get(r, 0), v.shape[2])
    n_terms = len(terms)
    blocks = {}
    for key in sorted(keys):
        left, right = left_dims[key[0]], right_dims[key[1]]
        present = [(i, root[key]) for i, root in enumerate(terms) if key in root]
        max_p = max(v.shape[1] for _, v in present)
        target_p = max_p if overlap is not None else max(max_p, width or 0)
        src_dtype = jnp.result_type(*(v.dtype for _, v in present))
        if all(isinstance(v, np.ndarray) for _, v in present):
            if len(present) == n_terms and all(v.shape == (left, target_p, right) for _, v in present):
                buf = np.stack([v for _, v in present])
            else:
                buf = np.zeros((n_terms, left, target_p, right), dtype=src_dtype)
                for i, v in present:
                    l_i, p_i, r_i = v.shape
                    buf[i, :l_i, :p_i, :r_i] = v
            cores = jnp.asarray(buf)
        else:
            if len(present) == n_terms and all(v.shape == (left, target_p, right) for _, v in present):
                cores = jnp.stack([v for _, v in present])
            else:
                zero = jnp.zeros((left, target_p, right), dtype=src_dtype)
                items = [zero] * n_terms
                for i, v in present:
                    l_i, p_i, r_i = v.shape
                    v_cast = v.astype(src_dtype) if v.dtype != src_dtype else v
                    items[i] = (v_cast if (l_i, p_i, r_i) == (left, target_p, right)
                                else jnp.pad(v_cast, ((0, left - l_i), (0, target_p - p_i), (0, right - r_i))))
                cores = jnp.stack(items)
        blocks[key] = cores if overlap is None else _project_root_batch(cores, overlap[:, :target_p, :])
    return blocks


def project_sectors(roots, overlaps):
    """Express an ensemble of sector-packed roots in the common learned arm basis."""
    projected = []
    for site, terms in enumerate(roots):
        projected.append(project_sector_site(terms, overlaps[site]))
        roots[site] = None
    return projected


def compress_gaussian_arm(chains, grams, rank, **options):
    """Stack equal local dimensions to scan over modes. Only tip column zero is physical."""
    width = grams[0].shape[0]
    if isinstance(chains[0], np.ndarray):
        data = jnp.asarray(np.stack([bt.pad_chain(chain, width) for chain in chains], axis=1))
    else:
        data = jnp.stack([bt.pad_chain(chain, width) for chain in chains], axis=1)
    tensors, heads, overlap = bt.compress_chain(data, jnp.stack(grams), rank, **options)
    if isinstance(chains[0], (jax.Array, np.ndarray)):
        return tensors.at[-1, :, :, 1:].set(0), heads, overlap
    return (*tensors[:-1], tensors[-1][:, :, :1]), tuple(heads), overlap


def compress_coupled_arm(chains, grams, rank, **options):
    """Group equal mode positions across samples, retaining each mode's true dimension."""
    cores = []
    for site in zip(*chains):
        left, right = (max(v.shape[i] for v in site) for i in (0, 2))
        cores.append(jnp.stack([jnp.pad(v, ((0, left-v.shape[0]), (0, 0), (0, right-v.shape[2]))) for v in site]))
    width = cores[0].shape[1]
    left = jnp.stack([g[:width, :width] for g in grams])
    return bt.compress_chain(cores, left, rank, exact=True, **options)


@jax.jit
def _weight_sample(first, marginals, weight):
    # A single core carries the amplitude factor for the whole backbone.
    return (jax.tree.map(lambda x: x * jnp.sqrt(weight), first),
            jax.tree.map(lambda x: x * weight, marginals))


@partial(jax.jit, static_argnames=('cap', 'exact', 'adjoint_guide', 'has_metric'))
def _compress_gaussian_arm_group(data, grams, probes, to_ortho, cap, exact, adjoint_guide, has_metric):
    def one(chain, gram, probe, mat):
        metric = LocalMetric(to_ortho=mat) if has_metric else None
        if adjoint_guide and metric is not None:
            chain = bt._map_chain(chain, metric, 2, True, True)
        cores, heads, overlap = bt._fit_chain(chain, gram, probe, cap, exact, True)
        if not adjoint_guide and metric is not None:
            cores = bt._map_chain(cores, metric, 1, False, True)
        return cores.at[-1, :, :, 1:].set(0), heads, overlap

    in_axes = (0, 0, 0 if probes is not None else None, 0 if has_metric else None)
    return jax.vmap(one, in_axes=in_axes)(data, grams, probes, to_ortho)


def _fit_gaussian_arms_gpu(arms, grams, arm_rank, *, metrics, primal, seed):
    """Group sites with matching packed arm shapes and vmap _fit_chain across each group."""
    bundles = [None] * len(arms)
    overlaps = [None] * len(arms)
    groups = {}
    for i, chains in enumerate(arms):
        if not chains:
            continue
        first = chains[0]
        if not isinstance(first, (jax.Array, np.ndarray)):
            groups[('seq', i)] = [i]
            continue
        width = grams[i][0].shape[0]
        metric = metrics[i] if metrics else None
        mkey = None if (metric is None or metric.is_ortho) else (metric.to_ortho.shape, metric.to_ortho.dtype)
        gkey = (first.shape[0], width, first.shape[2], first.dtype, mkey)
        groups.setdefault(gkey, []).append(i)

    for gkey, site_ids in groups.items():
        if gkey[0] == 'seq' or len(site_ids) == 1:
            for i in site_ids:
                tensors, heads, overlap = compress_gaussian_arm(
                    arms[i], grams[i], arm_rank, seed=seed + i,
                    metric=metrics[i] if metrics else None, adjoint_guide=primal,
                )
                arms[i].clear()
                grams[i].clear()
                bundles[i] = (tensors, heads)
                overlaps[i] = overlap
            continue
        length, width, dim, _, mkey = gkey
        sample_0 = arms[site_ids[0]][0]
        dtype = jnp.result_type(sample_0, grams[site_ids[0]][0])
        terms = len(arms[site_ids[0]])
        per_site_bytes = length * terms * width * dim * width * np.dtype(dtype).itemsize
        default_budget = 8_000_000_000 if jax.default_backend() == 'gpu' else 2_000_000_000
        env_gb = os.environ.get('TNBT_GPU_FIT_BUDGET_GB')
        host_budget = int(float(env_gb) * 1e9) if (env_gb and jax.default_backend() == 'gpu') else default_budget
        budget = 600_000_000 if isinstance(sample_0, jax.core.Tracer) else max(1, host_budget)
        max_sites = max(1, int(budget // max(1, per_site_bytes)))
        sketch_w = bt._sketch_width(terms * width, dim * arm_rank, arm_rank, None)
        exact = not sketch_w
        has_metric = mkey is not None
        for start, stop in balanced_ranges(len(site_ids), max_sites):
            chunk = site_ids[start:stop]
            if len(chunk) == 1:
                i = chunk[0]
                tensors, heads, overlap = compress_gaussian_arm(
                    arms[i], grams[i], arm_rank, seed=seed + i,
                    metric=metrics[i] if metrics else None, adjoint_guide=primal,
                )
                arms[i].clear()
                grams[i].clear()
                bundles[i] = (tensors, heads)
                overlaps[i] = overlap
                continue
            if isinstance(arms[chunk[0]][0], np.ndarray):
                data = jnp.asarray(np.stack([
                    np.stack([bt.pad_chain(c, width) for c in arms[i]], axis=1) for i in chunk
                ]))
                gram_arr = jnp.stack([jnp.stack(grams[i]) for i in chunk])
            else:
                data = jnp.stack([
                    jnp.stack([bt.pad_chain(c, width) for c in arms[i]], axis=1) for i in chunk
                ])
                gram_arr = jnp.stack([jnp.stack(grams[i]) for i in chunk])
            probes = (jnp.stack([bt._normal_probe(jax.random.key(seed + i), (length, dim * arm_rank, sketch_w), dtype)
                                 for i in chunk]) if sketch_w else None)
            to_ortho = jnp.stack([metrics[i].to_ortho for i in chunk]) if has_metric else None
            b_tensors, b_heads, b_overlaps = _compress_gaussian_arm_group(
                data, gram_arr, probes, to_ortho, arm_rank, exact, primal, has_metric)
            for k, i in enumerate(chunk):
                arms[i].clear()
                grams[i].clear()
                bundles[i] = (b_tensors[k], b_heads[k])
                overlaps[i] = b_overlaps[k]
    return bundles, overlaps


def fit_samples(samples, n_sites, arm_rank, fit_backbone, *, arm_bt, backbone_bt,
                metrics=(), primal=False, seed=0, compress_arm=compress_gaussian_arm):
    """Fit a comb guide from a stream of (center tensors, isometric arms, arm Grams).

    Centers carry the sample amplitudes and the marginals carry their squares.
    The arm's projected trace scale belongs to readout. Every backbone sample
    uses its overlap with the common arm basis, including unweighted arm cuts.
    """
    roots = [[] for _ in range(n_sites)] if backbone_bt and n_sites > 1 else None
    arms = [[] for _ in range(n_sites)]
    grams = [[] for _ in range(n_sites)]
    count = 0
    for state, marginals, *weights in samples:
        centers, chains = state[:2]
        count += 1
        weight = weights[0] if weights else 1.
        if weight != 1.:
            first, marginals = _weight_sample(centers[0] if roots is not None else None, marginals, weight)
            if roots is not None:
                centers = (first, *centers[1:])
        if roots is not None:
            for terms, root in zip(roots, centers):
                terms.append(root)
        if chains is not None and (arm_bt or roots is not None):
            for i, chain in enumerate(chains):
                if len(chain):
                    arms[i].append(chain)
                    grams[i].append(marginals[i])

    if jax.default_backend() == 'gpu' and compress_arm is compress_gaussian_arm:
        bundles, overlaps = _fit_gaussian_arms_gpu(
            arms, grams, arm_rank, metrics=metrics, primal=primal, seed=seed)
    else:
        bundles, overlaps = [], []
        for i, chains in enumerate(arms):
            if not chains:
                bundles.append(None)
                overlaps.append(None)
                continue
            tensors, heads, overlap = compress_arm(
                chains, grams[i], arm_rank, seed=seed + i,
                metric=metrics[i] if metrics else None, adjoint_guide=primal,
            )
            chains.clear()
            grams[i].clear()
            bundles.append((tensors, heads))
            overlaps.append(overlap)
    backbone = fit_backbone(roots, overlaps) if roots and count else None
    bt.require_finite_weights((bundles, backbone))
    bases = [None if b is None else b[0] for b in bundles]
    return dict(bundles=bundles if arm_bt and any(b is not None for b in bundles) else None,
                back_arm_bases=bases if backbone is not None else None, back_bundle=backbone,
                sample_count=count,
                bundle_rank=max((b[0][0].shape[0] for b in bundles if b is not None), default=None) if arm_bt else None)
