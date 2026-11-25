"""Shared Krylov exponentials, square-root CBE, and generic 1-site TDVP primitives.

Completely independent of TN topology and BT specifics:
  - `lanczos_expm`: real skew-symmetric (Hermitian-gauge Liouvillian) and complex Hermitian
    Lanczos exponentials on arbitrary JAX PyTrees.
  - `arnoldi_expm`: non-Hermitian real/complex Arnoldi exponential (Lindbladians / coupled arms).
  - `right_hop_factor`: exact square-root QR factor `F_R = qr(R^H).R^H` satisfying
    `F_R F_R^H == R R^H` to machine precision (eliminating the `sqrt(eps)` floor of `eigh(R R^H)`).
  - `orthogonal_expand`: randomized-sketch CBE tangent projection onto `Q_L^perp`.
"""
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
from jax import lax

from tnbt import bt

jax.config.update('jax_enable_x64', True)

_CBE_OVERSAMPLE = 4


def lanczos_skew_expm(matvec, x0, dt, krylov_dim):
    """Skew-symmetric Lanczos `exp(dt * L) x0` on a Hermitian-gauge PyTree."""
    leaves0, treedef = jax.tree_util.tree_flatten(x0)

    def _dot(a, b):
        return sum(jnp.sum((u.conj() * v).real) for u, v in zip(a, b))

    norm0 = jnp.sqrt(jnp.maximum(_dot(leaves0, leaves0), 0.0))
    safe_norm0 = jnp.where(norm0 > 0.0, norm0, 1.0)
    v0 = [jnp.where(norm0 > 0.0, leaf / safe_norm0, jnp.zeros_like(leaf)) for leaf in leaves0]
    basis = [jnp.zeros((krylov_dim,) + leaf.shape, dtype=leaf.dtype).at[0].set(v)
             for leaf, v in zip(leaves0, v0)]
    betas = jnp.zeros((krylov_dim - 1,), dtype=jnp.float64)

    def step(carry, j):
        v_cur, v_prev, beta_prev, basis_buf, beta_buf = carry
        w = jax.tree_util.tree_leaves(matvec(jax.tree_util.tree_unflatten(treedef, v_cur)))
        w = [wi + beta_prev * pi for wi, pi in zip(w, v_prev)]
        mask = jnp.arange(krylov_dim) <= j
        overlaps = sum(
            jnp.tensordot(buf.conj(), wi, axes=wi.ndim).real
            for buf, wi in zip(basis_buf, w)
        ) * mask
        w = [wi - jnp.tensordot(overlaps, buf, axes=1) for wi, buf in zip(w, basis_buf)]
        beta = jnp.sqrt(jnp.maximum(_dot(w, w), 0.0))
        active = beta > 1e-14
        safe_beta = jnp.where(active, beta, 1.0)
        v_next = [jnp.where(active, wi / safe_beta, jnp.zeros_like(wi)) for wi in w]
        beta_eff = jnp.where(active, beta, 0.0)
        basis_buf = [buf.at[j + 1].set(vn) for buf, vn in zip(basis_buf, v_next)]
        beta_buf = beta_buf.at[j].set(beta_eff)
        return (v_next, v_cur, beta_eff, basis_buf, beta_buf), None

    zeros_v = [jnp.zeros_like(leaf) for leaf in leaves0]
    (_, _, _, basis, betas), _ = lax.scan(
        step, (v0, zeros_v, jnp.asarray(0.0), basis, betas), jnp.arange(krylov_dim - 1),
    )
    tridiag = jnp.diag(betas, -1) - jnp.diag(betas, 1)
    evals, evecs = jnp.linalg.eigh(1j * tridiag)
    coeffs = (evecs @ (jnp.exp(-1j * dt * evals) * evecs[0, :].conj())).real
    out_leaves = [norm0 * jnp.tensordot(coeffs, buf, axes=1) for buf in basis]
    return jax.tree_util.tree_unflatten(treedef, out_leaves)


def lanczos_hermitian_expm(h_matvec, x0, dt, krylov_dim):
    """Complex Hermitian Lanczos `exp(-i * dt * H) x0` on an arbitrary PyTree."""
    leaves0, treedef = jax.tree_util.tree_flatten(x0)

    def _dot(a, b):
        return sum(jnp.sum(u.conj() * v) for u, v in zip(a, b))

    norm0 = jnp.sqrt(jnp.maximum(_dot(leaves0, leaves0).real, 0.0))
    safe_n0 = jnp.where(norm0 > 0.0, norm0, 1.0)
    v0 = [jnp.where(norm0 > 0.0, l / safe_n0, jnp.zeros_like(l)) for l in leaves0]
    basis = [jnp.zeros((krylov_dim,) + l.shape, dtype=l.dtype).at[0].set(v) for l, v in zip(leaves0, v0)]
    alphas = jnp.zeros((krylov_dim,), dtype=jnp.float64)
    betas = jnp.zeros((krylov_dim - 1,), dtype=jnp.float64)

    def step(carry, j):
        v_cur, v_prev, beta_prev, b_buf, a_buf, bt_buf = carry
        w = jax.tree_util.tree_leaves(h_matvec(jax.tree_util.tree_unflatten(treedef, v_cur)))
        w = [wi - beta_prev * pi for wi, pi in zip(w, v_prev)]
        alpha = _dot(v_cur, w).real
        w = [wi - alpha * ci for wi, ci in zip(w, v_cur)]
        mask = (jnp.arange(krylov_dim) <= j).astype(jnp.float64)
        overlaps = sum(
            jnp.tensordot(buf.conj(), wi, axes=wi.ndim) for buf, wi in zip(b_buf, w)
        ) * mask
        w = [wi - jnp.tensordot(overlaps, buf, axes=1) for wi, buf in zip(w, b_buf)]
        beta = jnp.sqrt(jnp.maximum(_dot(w, w).real, 0.0))
        active = beta > 1e-14
        safe_b = jnp.where(active, beta, 1.0)
        v_next = [jnp.where(active, wi / safe_b, jnp.zeros_like(wi)) for wi in w]
        beta_eff = jnp.where(active, beta, 0.0)
        a_buf = a_buf.at[j].set(alpha)
        bt_buf = bt_buf.at[j].set(beta_eff)
        b_buf = [buf.at[j + 1].set(vn) for buf, vn in zip(b_buf, v_next)]
        return (v_next, v_cur, beta_eff, b_buf, a_buf, bt_buf), None

    zeros_v = [jnp.zeros_like(l) for l in leaves0]
    (v_last, v_prev, beta_last, basis, alphas, betas), _ = lax.scan(
        step, (v0, zeros_v, jnp.asarray(0.0), basis, alphas, betas), jnp.arange(krylov_dim - 1),
    )
    w_last = jax.tree_util.tree_leaves(h_matvec(jax.tree_util.tree_unflatten(treedef, v_last)))
    w_last = [wi - beta_last * pi for wi, pi in zip(w_last, v_prev)]
    alphas = alphas.at[-1].set(_dot(v_last, w_last).real)

    tridiag = jnp.diag(alphas) + jnp.diag(betas, 1) + jnp.diag(betas, -1)
    evals, evecs = jnp.linalg.eigh(tridiag)
    coeffs = evecs @ (jnp.exp(-1j * dt * evals) * evecs[0, :].conj())
    out_leaves = [norm0 * jnp.tensordot(coeffs, buf, axes=1) for buf in basis]
    return jax.tree_util.tree_unflatten(treedef, out_leaves)


def arnoldi_expm(matvec, x0, dt, krylov_dim=10):
    """Non-Hermitian real/complex Arnoldi `exp(dt * L) x0` on an array."""
    norm0 = jnp.linalg.norm(x0)
    safe_n0 = jnp.where(norm0 > 0.0, norm0, 1.0)
    v0 = jnp.where(norm0 > 0.0, x0 / safe_n0, jnp.zeros_like(x0))
    k_max = min(int(krylov_dim), int(x0.size))
    basis = jnp.zeros((k_max,) + x0.shape, dtype=x0.dtype).at[0].set(v0)
    hess = jnp.zeros((k_max, k_max), dtype=x0.dtype)
    flat_axes = tuple(range(1, basis.ndim))
    vec_axes = tuple(range(x0.ndim))

    def step(carry, j):
        v_cur, basis_buf, h_buf = carry
        w = matvec(v_cur)
        mask = jnp.arange(k_max) <= j
        h1 = jnp.tensordot(basis_buf.conj(), w, axes=(flat_axes, vec_axes)) * mask
        w = w - jnp.tensordot(h1, basis_buf, axes=1)
        h2 = jnp.tensordot(basis_buf.conj(), w, axes=(flat_axes, vec_axes)) * mask
        w = w - jnp.tensordot(h2, basis_buf, axes=1)
        h_buf = h_buf.at[:, j].set(h1 + h2)

        beta = jnp.linalg.norm(w)
        active = (beta > 1e-14) & (j + 1 < k_max)
        safe_b = jnp.where(active, beta, 1.0)
        v_next = jnp.where(active, w / safe_b, jnp.zeros_like(w))
        next_idx = jnp.minimum(j + 1, k_max - 1)
        basis_buf = lax.cond(
            j + 1 < k_max, lambda b: b.at[next_idx].set(v_next), lambda b: b, basis_buf,
        )
        h_buf = lax.cond(
            j + 1 < k_max, lambda h: h.at[next_idx, j].set(jnp.where(active, beta, 0.0)), lambda h: h, h_buf,
        )
        return (v_next, basis_buf, h_buf), None

    (_, basis, hess), _ = lax.scan(step, (v0, basis, hess), jnp.arange(k_max))
    coeffs = jsp_linalg.expm(dt * hess)[:, 0]
    return norm0 * jnp.tensordot(coeffs, basis, axes=1)


def right_hop_factor(rmat):
    """Exact square-root factor `F_R` with `F_R F_R^H == rmat @ rmat^H` via QR (zero squaring)."""
    _, r_tri = bt.qr(rmat.conj().T)
    return r_tri.conj().T


def orthogonal_expand(q_l, cand, k_add, key):
    """Select `k_add` orthonormal vectors in `Q_L^perp` maximizing projection of `cand`."""
    rows, _ = q_l.shape
    n_cand = cand.shape[1]
    p = cand - q_l @ (q_l.conj().T @ cand)
    p = p - q_l @ (q_l.conj().T @ p)

    k1, k2 = jax.random.split(key)
    if jnp.iscomplexobj(q_l):
        rb = jax.random.normal(k2, (2, rows, k_add), dtype=jnp.float64)
        backup = lax.complex(rb[0], rb[1])
    else:
        backup = jax.random.normal(k2, (rows, k_add), dtype=jnp.float64)
    backup = backup - q_l @ (q_l.conj().T @ backup)
    backup = backup - q_l @ (q_l.conj().T @ backup)
    backup, _ = bt.qr(backup)
    if n_cand == 0:
        return backup
    sketch_dim = min(n_cand, k_add + _CBE_OVERSAMPLE)
    if n_cand > sketch_dim:
        if jnp.iscomplexobj(q_l):
            rw = jax.random.normal(k1, (2, n_cand, sketch_dim), dtype=jnp.float64)
            omega = lax.complex(rw[0], rw[1])
        else:
            omega = jax.random.normal(k1, (n_cand, sketch_dim), dtype=jnp.float64)
        y = p @ omega
        y = y - q_l @ (q_l.conj().T @ y)
        scale = 1e-13 * jnp.maximum(jnp.linalg.norm(y), 1.0)
        frame = bt.svd_left_basis(jnp.concatenate((y, scale * backup), axis=1))
        frame = frame - q_l @ (q_l.conj().T @ frame)
        frame, _ = bt.qr(frame)
        proj = frame.conj().T @ jnp.concatenate((p, scale * backup), axis=1)
        u_exp = frame @ bt.svd_left_basis(proj, cap=k_add)
    else:
        scale = 1e-13 * jnp.maximum(jnp.linalg.norm(p), 1.0)
        u_exp = bt.svd_left_basis(jnp.concatenate((p, scale * backup), axis=1), cap=k_add)
    u_exp = u_exp - q_l @ (q_l.conj().T @ u_exp)
    u_exp = u_exp - q_l @ (q_l.conj().T @ u_exp)
    u_exp, _ = bt.qr(u_exp)
    return u_exp


def sweep_1site(
    roots,
    duration,
    center,
    *,
    n_substeps=1,
    empty_env=dict,
    shift_left_fn,
    update_left_env_fn,
    update_right_env_fn,
    evolve_site_fn,
    split_or_expand_right_fn,
    evolve_bond_fn,
    absorb_left_fn,
    split_left_fn,
    absorb_right_fn,
    init_back_carry_fn=None,
    prep_weight_fn=None,
    carry_back_fn=None,
):
    """Topology-independent 2nd-order symmetric 1-site TDVP (+ optional CBE & Backbone BT) driver."""
    n = len(roots)
    roots = list(roots)
    if n == 1:
        return roots

    while center > 0:
        roots[center - 1], roots[center] = shift_left_fn(center, roots[center - 1], roots[center])
        center -= 1

    right_envs = [None] * (n + 1)
    right_envs[n] = empty_env() if callable(empty_env) else empty_env
    for s in range(n - 1, 0, -1):
        right_envs[s] = update_right_env_fn(s, right_envs[s + 1], roots[s])

    half_dt = jnp.asarray(duration / (2.0 * n_substeps), dtype=jnp.float64)
    neg_half_dt = -half_dt
    left_envs = [None] * (n + 1)
    left_envs[0] = empty_env() if callable(empty_env) else empty_env

    for _ in range(n_substeps):
        for s in range(n):
            roots[s] = evolve_site_fn(s, roots[s], left_envs[s], right_envs[s + 1], half_dt)
            if s < n - 1:
                roots[s], bond = split_or_expand_right_fn(
                    s, roots[s], roots[s + 1], left_envs[s], right_envs[s + 2],
                )
                left_envs[s + 1] = update_left_env_fn(s, left_envs[s], roots[s])
                bond = evolve_bond_fn(s + 1, bond, left_envs[s + 1], right_envs[s + 1], neg_half_dt)
                roots[s + 1] = absorb_left_fn(bond, roots[s + 1])

        transfer_back = init_back_carry_fn() if init_back_carry_fn is not None else None
        for s in range(n - 1, -1, -1):
            roots[s] = evolve_site_fn(s, roots[s], left_envs[s], right_envs[s + 1], half_dt)
            if s > 0:
                if prep_weight_fn is not None:
                    reading, weights = prep_weight_fn(s, transfer_back)
                else:
                    reading, weights = None, None
                bond, roots[s] = split_left_fn(s, roots[s], weights)
                if carry_back_fn is not None and reading is not None:
                    transfer_back = carry_back_fn(reading, roots[s])
                right_envs[s] = update_right_env_fn(s, right_envs[s + 1], roots[s])
                bond = evolve_bond_fn(s, bond, left_envs[s], right_envs[s], neg_half_dt)
                roots[s - 1] = absorb_right_fn(roots[s - 1], bond)

    return roots
