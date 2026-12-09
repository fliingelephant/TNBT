"""Shared Krylov exponentials, square-root CBE, and generic 1-site TDVP primitives.

Completely independent of TN topology and BT specifics:
  - `lanczos_expm`: real skew-symmetric (Hermitian-gauge Liouvillian) and complex Hermitian
    Lanczos exponentials on arbitrary JAX PyTrees.
  - `arnoldi_expm`: non-Hermitian real/complex Arnoldi exponential (Lindbladians / coupled arms).
  - `right_hop_factor`: exact square-root QR factor `F_R = qr(R^H).R^H` satisfying
    `F_R F_R^H == R R^H` to machine precision (eliminating the `sqrt(eps)` floor of `eigh(R R^H)`).
  - `orthogonal_expand`: randomized-sketch CBE tangent projection onto `Q_L^perp`.
"""
from functools import partial
from math import prod

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
from jax import lax

from tnbt import bt

_CBE_OVERSAMPLE = 4
_CBE_POWER_ITERS = 3


def _lanczos_expm(matvec, x0, dt, dim, *, skew, integrate=False):
    """Lanczos with full reorthogonalization in the real or complex inner product."""
    xs, tree = jax.tree.flatten(x0)
    v0, norm = bt.unit_factors(xs, return_norm=True)
    dt = jnp.asarray(dt, dtype=jnp.result_type(norm, 1j if jnp.iscomplexobj(dt) else 0.))
    tol = dim * jnp.finfo(norm.dtype).eps
    zero = jnp.zeros_like(norm)

    def apply(v):
        return jax.tree.leaves(matvec(jax.tree.unflatten(tree, v)))

    def diagonal(v, w):
        return sum(jnp.vdot(vj, wj).real for vj, wj in zip(v, w))

    def spectral(e):
        if integrate:
            # (exp(-i dt e) - 1) / e, with its continuous value at e = 0.
            return -1j * dt * jnp.exp(-.5j * dt * e) * jnp.sinc(dt * e / (2 * jnp.pi))
        return jnp.exp(-1j * dt * e)

    if dim == 1:
        if skew:
            return x0
        phase = spectral(diagonal(v0, apply(v0)))
        return jax.tree.unflatten(tree, [phase * x for x in xs])

    basis = [jnp.zeros((dim, *x.shape), dtype=x.dtype).at[0].set(v) for x, v in zip(xs, v0)]

    def advance(carry, j):
        v, prev, beta, op_scale, basis = carry
        w = apply(v)
        op_scale = jnp.maximum(op_scale, bt.unit_factors(w, return_norm=True)[1])
        coeff = beta if skew else -beta
        w = [a + coeff * b for a, b in zip(w, prev)]
        alpha = zero if skew else diagonal(v, w)
        if not skew:
            w = [a - alpha * b for a, b in zip(w, v)]
        overlaps = sum(jnp.tensordot(q.conj(), a, axes=a.ndim) for q, a in zip(basis, w))
        overlaps = (overlaps.real if skew else overlaps) * (jnp.arange(dim) <= j)
        w = [a - jnp.tensordot(overlaps, q, axes=1) for a, q in zip(w, basis)]
        unit, beta = bt.unit_factors(w, return_norm=True)
        active = beta > tol * op_scale
        next_v = [jnp.where(active, a, 0) for a in unit]
        beta = jnp.where(active, beta, 0)
        basis = [q.at[j + 1].set(a) for q, a in zip(basis, next_v)]
        return (next_v, v, beta, op_scale, basis), (alpha, beta)

    carry = (v0, [jnp.zeros_like(x) for x in xs], zero, zero, basis)
    (v, _, _, _, basis), (alphas, betas) = lax.scan(advance, carry, jnp.arange(dim - 1))
    band = jnp.diag(betas, -1)
    if skew:
        projected = 1j * (band - band.T)
    else:
        projected = band + band.T + jnp.diag(jnp.append(alphas, diagonal(v, apply(v))))
    energies, vectors = jnp.linalg.eigh(projected)
    coeffs = vectors @ (spectral(energies) * vectors[0].conj())
    coeffs = coeffs.real if skew else coeffs
    return jax.tree.unflatten(tree, [norm * jnp.tensordot(coeffs, q, axes=1) for q in basis])


def lanczos_skew_expm(matvec, x0, dt, krylov_dim):
    """Apply exp(dt L) in a real Hermitian-operator frame where L is skew."""
    return _lanczos_expm(matvec, x0, dt, krylov_dim, skew=True)


def lanczos_hermitian_expm(h_matvec, x0, dt, krylov_dim, *, integrate=False):
    """Apply exp(-i dt H), or (exp(-i dt H) - I)/H for a constant drive."""
    dtype = jnp.result_type(*jax.tree.leaves(x0), 0j)
    state = jax.tree.map(lambda x: jnp.asarray(x, dtype=dtype), x0)
    return _lanczos_expm(h_matvec, state, dt, krylov_dim, skew=False, integrate=integrate)


def arnoldi_expm(matvec, x0, dt, krylov_dim=10, *, conserve=False):
    """Apply exp(dt L). An increment in range(L) preserves every left invariant."""
    start = matvec(x0) if conserve else x0
    v0, norm0 = bt.unit_norm(start.ravel())
    v0 = v0.reshape(x0.shape)
    dt = jnp.asarray(dt, dtype=jnp.result_type(norm0, 1j if jnp.iscomplexobj(dt) else 0.))
    k_max = min(int(krylov_dim), int(x0.size))
    basis = jnp.zeros((k_max,) + x0.shape, dtype=x0.dtype).at[0].set(v0)
    hess = jnp.zeros((k_max, k_max), dtype=x0.dtype)
    tol = k_max * jnp.finfo(norm0.dtype).eps
    flat_axes = tuple(range(1, basis.ndim))
    vec_axes = tuple(range(x0.ndim))

    def step(carry, j):
        v_cur, op_scale, basis_buf, h_buf = carry
        w = matvec(v_cur)
        op_scale = jnp.maximum(op_scale, bt.unit_norm(w.ravel())[1])
        mask = jnp.arange(k_max) <= j
        h1 = jnp.tensordot(basis_buf.conj(), w, axes=(flat_axes, vec_axes)) * mask
        w = w - jnp.tensordot(h1, basis_buf, axes=1)
        h2 = jnp.tensordot(basis_buf.conj(), w, axes=(flat_axes, vec_axes)) * mask
        w = w - jnp.tensordot(h2, basis_buf, axes=1)
        h_buf = h_buf.at[:, j].set(h1 + h2)

        unit, beta = bt.unit_norm(w.ravel())
        active = (beta > tol * op_scale) & (j + 1 < k_max)
        v_next = jnp.where(active, unit.reshape(w.shape), 0.)
        next_idx = jnp.minimum(j + 1, k_max - 1)
        basis_buf = lax.cond(
            j + 1 < k_max, lambda b: b.at[next_idx].set(v_next), lambda b: b, basis_buf,
        )
        h_buf = lax.cond(
            j + 1 < k_max, lambda h: h.at[next_idx, j].set(jnp.where(active, beta, 0.0)), lambda h: h, h_buf,
        )
        return (v_next, op_scale, basis_buf, h_buf), None

    (_, _, basis, hess), _ = lax.scan(step, (v0, jnp.zeros_like(norm0), basis, hess), jnp.arange(k_max))
    if conserve:
        # exp([[dt H, dt e1], [0, 0]]) contains dt phi_1(dt H) e1, including singular H.
        augmented = jnp.pad(dt * hess, ((0, 1), (0, 1))).at[0, -1].set(dt)
        weights = jsp_linalg.expm(augmented)[:-1, -1]
        return x0 + norm0 * jnp.tensordot(weights, basis, axes=1)
    coeffs = jsp_linalg.expm(dt * hess)[:, 0]
    return norm0 * jnp.tensordot(coeffs, basis, axes=1)


def right_hop_factor(rmat):
    """Exact square-root factor `F_R` with `F_R F_R^H == rmat @ rmat^H` via QR."""
    return bt.qr_r(rmat.conj().T).conj().T


@partial(jax.jit, static_argnames=('columns', 'rank', 'dtype'))
def gaussian_probes(seeds, columns, rank, dtype):
    """Prepare one flat counter-based Gaussian test stream for each physical cut seed."""
    words = columns * min(columns, rank + _CBE_OVERSAMPLE)
    flat = jax.vmap(lambda seed: jax.random.normal(jax.random.key(seed), (words,), dtype))(seeds.ravel())
    return flat.reshape(*seeds.shape, words)


def sketch_from(stream, shape, dtype, rows=None):
    """Read a row-major sketch from its cut's Gaussian stream."""
    if rows is not None:
        return stream[rows[:, None] * shape[1] + jnp.arange(shape[1])].astype(dtype)
    return stream[:prod(shape)].reshape(shape).astype(dtype)


def orthogonal_expand(q_l, cand, k_add, sample, *, cand_r=None):
    """Leading supported generator directions orthogonal to the physical trial frame.

    With factored candidates A B, sketch and project the factors directly. The
    backward error of the projected product sets its numerical rank. Directions
    outside the supported residual have zero coefficients and zero projectors.
    """
    columns = cand.shape[1] if cand_r is None else cand_r.shape[1]
    if columns == 0 or k_add == 0:
        return jnp.zeros((q_l.shape[0], k_add), dtype=q_l.dtype)
    dtype = jnp.result_type(q_l, cand)
    extent = max(*q_l.shape, *cand.shape, columns)
    threshold = (extent * jnp.finfo(dtype).eps) * bt.unit_norm(cand.ravel())[1]
    if cand_r is not None:
        threshold *= bt.unit_norm(cand_r.ravel())[1]
    sketch_size = min(columns, k_add + _CBE_OVERSAMPLE)
    # For P = I - Q Qᴴ, P² C Ω and Uᴴ P² C can apply P on either
    # side. Project the two sketches when their combined width is cheaper.
    narrow = columns > sketch_size and 2 * sketch_size < cand.shape[1]
    frame, small = None, cand
    if not narrow:
        for _ in range(2):
            small -= q_l @ (q_l.conj().T @ small)
    if columns > sketch_size:
        probe = sample((columns, sketch_size), dtype)
        iters = _CBE_POWER_ITERS if sketch_size < cand.shape[0] else 0
        for step in range(iters + 1):
            sketch = small @ (probe if cand_r is None else cand_r @ probe)
            if narrow:
                for _ in range(2):
                    sketch -= q_l @ (q_l.conj().T @ sketch)
            frame, _ = bt.qr(sketch)
            dual = frame.conj().T
            if narrow:
                for _ in range(2):
                    dual -= (dual @ q_l) @ q_l.conj().T
            projected = dual @ small
            if step < iters:
                right_mat = projected if cand_r is None else projected @ cand_r
                probe, _ = bt.qr(right_mat.conj().T)
        small = projected
    if cand_r is not None:
        small = small @ cand_r
    count = min(k_add, *small.shape)
    vectors, singular = bt.leading_left(small, count)
    addition = vectors if frame is None else frame @ vectors
    addition -= q_l @ (q_l.conj().T @ addition)
    addition, _ = bt.qr(addition)
    addition *= singular > threshold
    return jnp.pad(addition, ((0, 0), (0, k_add - count)))


def fill_trial(padded, addition, active, capacity):
    """Keep supported columns in place and admit residual directions into free slots."""
    index = jnp.arange(padded.shape[1]) - active
    selected = addition[:, jnp.clip(index, 0, addition.shape[1] - 1)]
    valid = (index < addition.shape[1]) & (index < capacity - active)
    return jnp.where(index < 0, padded, jnp.where(valid, selected, 0))


@partial(jax.jit, static_argnames=('capacity', 'count', 'samples'))
def _grow_cbe(frame, direct, left, right, free, any_free, streams, capacity, count, samples, *, extent=None):
    """Select leading Q-orthogonal directions of C = [D, L₁R₁, ...] via left-probed Block-Krylov."""
    if count == 0 or (direct.shape[-1] == 0 and left.shape[1] * right.shape[-1] == 0):
        return frame

    def admit(q, d, ls, rs, stream):
        groups, rows, _ = ls.shape
        cols = rs.shape[-1]

        def apply_left(basis):
            dual = basis.conj().T
            for _ in range(2):
                dual -= (dual @ q) @ q.conj().T
            reduced = jnp.einsum('kgi,gin->kgn', jnp.einsum('km,gmi->kgi', dual, ls), rs)
            return jnp.concatenate((dual @ d, reduced.reshape(dual.shape[0], groups * cols)), axis=1)

        def apply_right(v_cols):
            hop = v_cols[d.shape[1]:].reshape(groups, cols, v_cols.shape[1])
            out = d @ v_cols[:d.shape[1]] + jnp.einsum('gmi,gik->mk', ls, rs @ hop)
            for _ in range(2):
                out -= q @ (q.conj().T @ out)
            return out

        active_rows = jnp.any(d != 0, axis=1) | jnp.any(ls != 0, axis=(0, 2)) | jnp.any(q != 0, axis=1)
        s_w = min(samples, rows)
        if rows <= _CBE_POWER_ITERS * s_w:
            basis_u = None
            small = apply_left(jnp.eye(rows, dtype=q.dtype))
        else:
            if extent is None:
                omega = sketch_from(stream, (rows, s_w), q.dtype)
            else:
                columns = jnp.arange(s_w)
                omega = jnp.where(columns < extent[1], stream[jnp.arange(rows)[:, None] * extent[1] + columns], 0).astype(q.dtype)
            u0 = jnp.where(active_rows[:, None], omega, 0)
            for _ in range(2):
                u0 -= q @ (q.conj().T @ u0)
            cur, _ = bt.qr(u0)
            if extent is not None:
                cur *= jnp.arange(s_w) < extent[1]
            blocks = []
            for _ in range(_CBE_POWER_ITERS):
                y = apply_left(cur)
                nxt = apply_right(y.conj().T)
                for _ in range(2):
                    for b_prev in blocks:
                        nxt -= b_prev @ (b_prev.conj().T @ nxt)
                cur, _ = bt.qr(nxt)
                if extent is not None:
                    cur *= jnp.arange(s_w) < extent[1]
                blocks.append(cur)
            raw = jnp.concatenate(blocks, axis=1)
            for _ in range(2):
                raw -= q @ (q.conj().T @ raw)
            basis_u, _ = bt.qr(raw)
            small = apply_left(basis_u)

        k_max = min(count + 1, *small.shape)
        v_all, s_all = bt.leading_left(small, k_max)
        vectors = v_all[:, :count]
        extra = vectors if basis_u is None else basis_u @ vectors
        for _ in range(2):
            extra -= q @ (q.conj().T @ extra)
        extra, _ = bt.qr(extra)

        live_cols = (jnp.count_nonzero(jnp.any(d != 0, axis=0))
                     + jnp.count_nonzero(jnp.any(rs != 0, axis=1) & jnp.any(ls != 0, axis=(1, 2))[:, None]))
        dimension = jnp.maximum(active_rows.sum(), live_cols)
        if groups:
            # A rounding perturbation in L R also accumulates over its shared
            # index. Rows/columns inserted solely for storage contribute no terms.
            inner = jnp.any(ls != 0, axis=1) & jnp.any(rs != 0, axis=2)
            dimension = jnp.maximum(dimension, jnp.max(inner.sum(axis=1)))
        eps = jnp.finfo(q.dtype).eps * dimension
        lnorm = jax.vmap(lambda a: bt.unit_norm(a.ravel())[1])(ls)
        rnorm = jax.vmap(lambda a: bt.unit_norm(a.ravel())[1])(rs)
        bounds = (eps * lnorm) * rnorm
        if d.shape[1]:
            bounds = jnp.append(bounds, eps * bt.unit_norm(d.ravel())[1])
        thresh = jnp.maximum(bt.unit_norm(bounds)[1], jnp.sqrt(jnp.finfo(q.dtype).eps) * s_all[0])
        rank = jnp.count_nonzero(jnp.any(q != 0, axis=0))
        k_slot = jnp.minimum(count, jnp.maximum(capacity - rank, 0))
        if extent is not None:
            k_slot = jnp.minimum(k_slot, extent[0])
        keep = bt.wedin_keep(s_all, k_slot, thresh, allow_empty=True)[:count]
        return fill_trial(q, extra * keep, rank, capacity)

    def enrich():
        filled = jax.vmap(admit)(frame, direct, left, right, streams)
        return jnp.where(free[:, None, None], filled, frame)
    return lax.cond(any_free, enrich, lambda: frame)


def expand_frame(q, bond, generator, capacity, sample, *, batch_needs=None):
    """Fill free trial directions from the projected generator, up to capacity.

    A saturated cut returns immediately. Its candidate contractions are traced
    for layout and run only if the cut can admit an additional direction.
    """
    old = q.shape[1]
    left_shape, right_shape = jax.eval_shape(generator)
    columns = (left_shape if right_shape is None else right_shape).shape[1]
    width = max(old, min(q.shape[0], capacity, old + columns))
    extra = width - old
    padded = jnp.pad(q, ((0, 0), (0, extra)))
    bond = jnp.pad(bond, ((0, extra), (0, 0)))
    if columns == 0:
        return padded, bond
    active = jnp.count_nonzero(jnp.any(q != 0, axis=0))

    def enrich(_):
        candidates, right = generator()
        count = min(width, columns)
        addition = orthogonal_expand(q, candidates, count, sample, cand_r=right)
        return fill_trial(padded, addition, active, capacity)

    free = active < min(capacity, q.shape[0])

    def select():
        return enrich(None) if extra else lax.cond(free, enrich, lambda _: padded, None)

    # A per-lane cond under vmap evaluates both branches. A collective scalar
    # predicate instead keeps the candidate contraction inside one batch-wide cond.
    frame = select() if batch_needs is None else lax.cond(batch_needs(free), select, lambda: padded)
    return frame, bond


def _signature(tree):
    leaves, structure = jax.tree.flatten(tree)
    return structure, tuple((a.shape, a.dtype) for a in leaves)


@partial(jax.jit, static_argnums=(0,))
def _scan_run(step, carry, sites):
    """Keep the pack, stationary recurrence, and unpack in one device dispatch."""
    data = jax.tree.map(lambda *xs: jnp.stack(xs), *sites)
    carry, batch = lax.scan(step, carry, data, length=len(sites))
    return carry, tuple(jax.tree.map(lambda x: x[i], batch) for i in range(len(sites)))


def sweep_sites(step, carry, sites, *, scan):
    """Fold a directed path. Compile stationary runs as a single scan.

    A run needs identical local data layouts *and* a stationary carry. A split
    at the boundary can change its rank even when successive sites look alike.
    Shapes are inferred while tracing. No numerical decomposition runs here.
    """
    sites = list(sites)
    frames = []
    start = 0
    while start < len(sites):
        end = start + 1
        if scan:
            signature = _signature(sites[start])
            while end < len(sites) and _signature(sites[end]) == signature:
                end += 1
        while start < end:
            count = end - start
            if count > 1:
                next_carry, _ = jax.eval_shape(step, carry, sites[start])
                if _signature(next_carry) == _signature(carry):
                    carry, batch = _scan_run(step, carry, tuple(sites[start:end]))
                    frames.extend(batch)
                    break
            carry, frame = step(carry, sites[start])
            frames.append(frame)
            start += 1
        start = end
    return carry, frames


def make_1site_sweep(
    *, shift_left_fn, update_left_env_fn, update_right_env_fn, evolve_site_fn,
    split_or_expand_right_fn, evolve_bond_fn, absorb_left_fn, return_cut_fn, absorb_right_fn,
    prep_weight_fn=None, carry_back_fn=None, shift_right_fn=None, pre_expand_left_fn=None,
    fuse_updates=True, environment=lambda site: site,
):
    """Bind the local projector-splitting operations once. Numerical data enter at each sweep."""
    def move_left(right, data):
        site, left = data
        return shift_left_fn(site, left, right)

    def right_environment(right, data):
        site, root = data
        right = update_right_env_fn(site, right, root)
        return right, right

    def prefix_env(left_env, data):
        site, iso = data
        return update_left_env_fn(site, left_env, iso), (iso, left_env)

    def move_right(carry, data):
        current, left_env = carry
        site, right = data
        iso, current = shift_right_fn(site, current, right)
        return (current, update_left_env_fn(environment(site), left_env, iso)), (iso, left_env)

    def enrich_right(carry, data):
        current, right_env = carry
        site, (left, left_env) = data
        bond, iso = pre_expand_left_fn(site, left, current, left_env, right_env)
        right_env = update_right_env_fn(environment(site), right_env, iso)
        return (absorb_right_fn(left, bond), right_env), (iso, right_env)

    def forward(carry, data):
        current, left = carry
        site, after, right, env, env_next, dt = data
        current = evolve_site_fn(site, current, left, env, dt)
        iso, bond = split_or_expand_right_fn(site, current, right, left, env_next)
        left = update_left_env_fn(environment(site), left, iso)
        bond = evolve_bond_fn(after, bond, left, env, -dt)
        return (absorb_left_fn(bond, right), left), (iso, left)

    def backward(carry, data):
        current, right, transfer = carry
        site, (prev, left), before, dt = data
        current = evolve_site_fn(site, current, left, right, dt)
        reading, weight = prep_weight_fn(site, transfer, current) if prep_weight_fn else (None, None)
        bond, iso = return_cut_fn(site, prev, current, weight, before, right)
        if reading is not None:
            transfer = carry_back_fn(reading, iso)
        right = update_right_env_fn(environment(site), right, iso)
        bond = evolve_bond_fn(site, bond, left, right, -dt)
        return (absorb_right_fn(prev, bond), right, transfer), (iso, right)

    def sweep(roots, duration, center, *, sites=None, n_substeps=1, edge, transfer=None):
        """Enter at the given center and return the center to the first site."""
        n = len(roots)
        scan_env = sites is not None
        scan = scan_env and fuse_updates
        sites = tuple(sites if sites is not None else range(n))
        env_sites = tuple(map(environment, sites))
        half_dt = jnp.asarray(duration) / (2 * n_substeps)
        if n == 1:
            def local(root, _):
                return evolve_site_fn(sites[0], root, edge, edge, 2 * half_dt), None
            root, _ = sweep_sites(local, roots[0], [None] * n_substeps, scan=scan)
            return [root]

        if pre_expand_left_fn is not None:
            # The incoming prefix is isometric. It needs only its MPO environments.
            env, prefix = sweep_sites(prefix_env, edge, zip(env_sites[:center], roots[:center]), scan=scan_env)
            data = zip(sites[center:-1], roots[center+1:])
            (last, _), suffix = sweep_sites(move_right, (roots[center], env), data, scan=scan)
            prefix.extend(suffix)
            data = zip(reversed(sites[1:]), reversed(prefix))
            (first, _), frames = sweep_sites(enrich_right, (last, edge), data, scan=scan)
            suffix, envs = zip(*reversed(frames))
            roots, right_envs = (first, *suffix), (None, *envs, edge)
        else:
            data = [(sites[s], roots[s - 1]) for s in range(center, 0, -1)]
            first, suffix = sweep_sites(move_left, roots[center], data, scan=scan)
            roots = (first, *reversed(suffix), *roots[center+1:])
            _, right = sweep_sites(right_environment, edge, zip(env_sites[:0:-1], roots[:0:-1]), scan=scan_env)
            right_envs = (None, *reversed(right), edge)

        durations = (half_dt,) * (n - 1)
        def substep(state, _):
            roots, right_envs = state
            data = zip(sites[:-1], sites[1:], roots[1:], right_envs[1:], right_envs[2:], durations)
            (current, left), frames = sweep_sites(forward, (roots[0], edge), data, scan=scan)
            current = evolve_site_fn(sites[-1], current, left, edge, half_dt)
            before = [edge, *(env for _, env in frames[:-1])]
            data = zip(reversed(sites[1:]), reversed(frames), reversed(before), durations)
            (current, right, _), frames = sweep_sites(backward, (current, edge, transfer), data, scan=scan)
            first = evolve_site_fn(sites[0], current, edge, right, half_dt)
            suffix, environments = zip(*reversed(frames))
            return ((first, *suffix), (None, *environments, edge)), None

        (roots, _), _ = sweep_sites(substep, (roots, right_envs), [None] * n_substeps, scan=scan)
        return list(roots)
    return sweep


def sweep_2site(
    cores,
    duration,
    *,
    init_left_env,
    init_right_env,
    update_left_env_fn,
    update_right_env_fn,
    merge_two_site_fn,
    evolve_two_site_fn,
    evolve_one_site_fn,
    split_lr_fn,
    split_rl_fn,
    init_lr_state=None,
    init_rl_state=None,
):
    """Topology-independent 2nd-order symmetric 2-site TDVP driver on a 1D chain."""
    m = len(cores)
    psi = list(cores)
    if m == 1:
        return [evolve_one_site_fn(0, psi[0], init_left_env, init_right_env, duration)]

    half_dt = 0.5 * duration
    neg_half_dt = -half_dt
    er = [None] * m
    er[m - 1] = init_right_env
    for j in range(m - 1, 0, -1):
        er[j - 1] = update_right_env_fn(j, er[j], psi[j])

    el = [None] * m
    el[0] = init_left_env
    lr_state = init_lr_state
    for j in range(m - 1):
        theta = merge_two_site_fn(psi[j], psi[j + 1])
        theta = evolve_two_site_fn(j, theta, el[j], er[j + 1], half_dt)
        psi[j], psi[j + 1], lr_state = split_lr_fn(j, theta, lr_state)
        el[j + 1] = update_left_env_fn(j, el[j], psi[j])
        if j < m - 2:
            psi[j + 1] = evolve_one_site_fn(j + 1, psi[j + 1], el[j + 1], er[j + 1], neg_half_dt)

    rl_state = init_rl_state
    for j in range(m - 2, -1, -1):
        theta = merge_two_site_fn(psi[j], psi[j + 1])
        theta = evolve_two_site_fn(j, theta, el[j], er[j + 1], half_dt)
        psi[j], psi[j + 1], rl_state = split_rl_fn(j, theta, rl_state)
        er[j] = update_right_env_fn(j + 1, er[j + 1], psi[j + 1])
        if j > 0:
            psi[j] = evolve_one_site_fn(j, psi[j], el[j], er[j], neg_half_dt)

    return psi
