"""Canonical comb geometry and physical sample marginals."""

from dataclasses import dataclass, field
from functools import partial
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np

from tnbt import bt
from tnbt.basis import normalized_maps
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


def sector_dimensions(arm_widths, total, cap):
    """Physical cut dimensions from local widths and excitation multiplicities.

    prefix[i] and suffix[i] have the same keys, the charge accumulated before
    site i. Dimensions larger than the budget saturate at cap+1.
    """
    charges = tuple(itertools.product(*(range(k + 1) for k in total)))
    limit = cap + 1

    def sides(widths):
        product = 1
        result = []
        for length, width in enumerate((1, *widths)):
            raw = product * width
            product = min(limit, raw) if isinstance(raw, int) else jnp.minimum(limit, raw)
            sizes = {}
            for q in charges:
                multiplicity = min(limit, math.prod(math.comb(length, k) for k in q))
                raw = multiplicity * product
                sizes[q] = min(limit, raw) if isinstance(raw, int) else jnp.minimum(limit, raw)
            result.append(sizes)
        return result

    prefix = sides(arm_widths)
    reverse = sides(tuple(reversed(arm_widths)))
    suffix = [{q: cut[tuple(m-k for m, k in zip(total, q))] for q in charges}
              for cut in reversed(reverse)]
    return prefix, suffix


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PhysicalSide:
    """Full physical side, conditional when a compiled arm has inactive slots."""
    count: object
    parents: object
    arm: object
    certain: bool = field(metadata={'static': True})
    static_size: int = field(default=0, metadata={'static': True})


@partial(jax.jit, static_argnames=('widths', 'total', 'cap', 'local_dim'))
def physical_sides(widths, masks, total, cap, local_dim=1):
    """Bind physical prefix and suffix frames which can fit the requested budget."""
    upper = tuple(local_dim * width for width in widths)
    lower = tuple(local_dim if masks is not None else val for val in upper)
    actual = (upper if masks is None else tuple(
        local_dim if width == 1 else local_dim * jnp.count_nonzero(mask)
        for width, mask in zip(widths, masks)))
    bounds = [sector_dimensions(ws, total, cap) for ws in (lower, upper, actual)]
    sites = []
    for i in range(len(widths)):
        orders = []
        for side, end, start in ((0, i+1, i), (1, i, i+1)):
            least, most, count = (bound[side][end] for bound in bounds)
            previous = bounds[2][side][start]
            groups = {}
            for q, size in least.items():
                if 0 < size <= cap:
                    groups[q] = PhysicalSide(
                        jnp.asarray(count[q]), jax.tree.map(jnp.asarray, previous),
                        None if masks is None else masks[i], most[q] <= cap,
                        most[q] if masks is None and most[q] <= cap else 0,
                    )
            orders.append(groups)
        sites.append(tuple(orders))
    return tuple(sites)


def physical_frame(matrix, mask, space, cap, factor):
    """Factor M into an isometry on the full physical side and its center.

    Columns of M are the outgoing coordinate frame. The alternate factorization
    is the prescribed state/trace/generator frame for a genuinely truncated cut.
    """
    if space is None:
        return factor()
    size = min(space.static_size or cap, matrix.shape[1])

    def complete():
        if space.static_size == matrix.shape[1]:
            return matrix, jnp.eye(matrix.shape[1], dtype=matrix.dtype)
        indices = jnp.nonzero(mask, size=size, fill_value=0)[0]
        live = jnp.arange(size) < jnp.count_nonzero(mask)
        return matrix[:, indices] * live, jax.nn.one_hot(indices, matrix.shape[1], dtype=matrix.dtype) * live[:, None]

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
    cutoff = rtol * np.linalg.norm(h)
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


def initial_overlaps(guide, arms):
    """Overlap each sample arm with the guide's backbone coordinates."""
    if guide is None or guide['back_bundle'] is None:
        return None
    return [arm.bundle_overlap(basis, None if arms is None else arms[i])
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


def memory_weight(arms, grams, frames):
    """Mass of the arm marginals outside the product vacuum.

    For vacuum overlap v and B = I − vvᴴ, B = B² + ||vacuum_perp||² vvᴴ.
    Contract the two residuals directly, using quadratic work in the arm width.
    """
    weight = 0.
    for chain, gram, (state, transform) in zip(arms, grams, frames):
        if len(chain):
            v, residual2 = arm.project_product(chain, state, transform)
            g = gram[:v.size, :v.size]
            gv = g @ v
            b = jnp.eye(v.size, dtype=g.dtype) - jnp.outer(v, v.conj())
            gb = g - jnp.outer(gv, v.conj())
            weight += jnp.vdot(b, gb).real + residual2 * jnp.vdot(v, gv).real
    return weight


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


def project_sectors(roots, overlaps):
    """Express an ensemble of sector-packed roots in the common learned arm basis."""
    projected = []
    for site, terms in enumerate(roots):
        keys = set().union(*(r.keys() for r in terms))
        left_dims, right_dims = {}, {}
        for root in terms:
            for (l, r), v in root.items():
                left_dims[l] = max(left_dims.get(l, 0), v.shape[0])
                right_dims[r] = max(right_dims.get(r, 0), v.shape[2])
        blocks = {}
        for key in sorted(keys):
            values = [r[key] for r in terms if key in r]
            left, right = left_dims[key[0]], right_dims[key[1]]
            overlap = overlaps[site]
            width = 1 if overlap is None else overlap.shape[-1]
            samples = []
            for i, root in enumerate(terms):
                if key in root:
                    v = project_root(root[key], overlap, i, left, right)
                else:
                    v = jnp.zeros((left, width, right), dtype=values[0].dtype)
                samples.append(v)
            blocks[key] = jnp.stack(samples)
        projected.append(blocks)
        roots[site] = None
    return projected


def compress_gaussian_arm(chains, grams, rank, **options):
    """Stack equal local dimensions to scan over modes. Only tip column zero is physical."""
    width = grams[0].shape[0]
    data = jnp.stack([bt.pad_chain(chain, width) for chain in chains], axis=1)
    tensors, heads, overlap = bt.compress_chain(data, jnp.stack(grams), rank, **options)
    if isinstance(chains[0], jax.Array):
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


def fit_samples(samples, n_sites, arm_rank, fit_backbone, *, arm_bt, backbone_bt,
                metrics=(), primal=False, seed=0, strip=None, compress_arm=compress_gaussian_arm):
    """Fit a comb guide from a stream of (center tensors, isometric arms, arm Grams).

    Every backbone sample uses the actual overlap with the common arm basis,
    including experiments which request unweighted forward arm compression.
    """
    roots = [[] for _ in range(n_sites)] if backbone_bt and n_sites > 1 else None
    arms = [[] for _ in range(n_sites)]
    grams = [[] for _ in range(n_sites)]
    count = 0
    for state, marginals in samples:
        centers, chains = state[:2]
        count += 1
        if roots is not None:
            sample = strip(centers, chains) if strip is not None else centers
            for terms, root in zip(roots, sample):
                terms.append(root)
        if chains is not None and (arm_bt or roots is not None):
            for i, chain in enumerate(chains):
                if len(chain):
                    arms[i].append(chain)
                    grams[i].append(marginals[i])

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
    bases = [None if b is None else b[0] for b in bundles]
    return dict(bundles=bundles if arm_bt and any(b is not None for b in bundles) else None,
                back_arm_bases=bases if backbone is not None else None, back_bundle=backbone,
                sample_count=count,
                bundle_rank=max((b[0][0].shape[0] for b in bundles if b is not None), default=None) if arm_bt else None)
