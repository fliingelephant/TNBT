"""Test Jordan-Wielandt exact GPU svd_right (QR + eigh([[0,R^H],[R,0]]) + QR) vs cuSOLVER lax.linalg.svd."""
import time
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update('jax_enable_x64', True)
from tnbt import comb


def svd_right_jw(matrix, cap):
    """Exact rank-capped right-orthonormal SVD via Householder QR + Jordan-Wielandt Hermitian eigh.

    Zero cuSOLVER gesvd calls, zero condition-number squaring (exact to ~1e-15 down to sigma=1e-15*sigma_max),
    exact right-orthonormality even for rank-deficient/zero matrices!
    """
    rows, cols = matrix.shape
    rank = min(cap, rows, cols)
    if rank == cols:
        return matrix, jnp.eye(cols, dtype=matrix.dtype)
    if rank == rows:
        q, r = comb.qr(matrix.T.conj())
        return r.T.conj(), q.T.conj()

    # Reduce rectangular (m, n) to small square (k, k) via pure-XLA Householder QR
    tall = rows >= cols
    if tall:
        q_red, r_sq = comb.qr(matrix)  # q_red: (m, n), r_sq: (n, n)
    else:
        q_red, r_t = comb.qr(matrix.T.conj())  # q_red: (n, m), r_t: (m, m)
        r_sq = r_t.T.conj()  # r_sq: (m, m), matrix = r_sq @ q_red^H

    k = r_sq.shape[0]
    # Jordan-Wielandt Hermitian dilation: H = [[0, R^H], [R, 0]] of size (2k, 2k)
    # Eigenvalues are +/- sigma_i; top half of eigenvector for +sigma_i is v_i / sqrt(2) (right singular vec of R)
    z = jnp.zeros((k, k), dtype=r_sq.dtype)
    h_jw = jnp.block([[z, r_sq.T.conj()], [r_sq, z]])
    _, evecs = jnp.linalg.eigh(h_jw)
    # Leading `rank` eigenvalues are at the end (ascending order from eigh)
    v_top = evecs[:k, ::-1][:, :rank]  # (k, rank)
    # Re-orthonormalize v_top via pure-XLA QR (handles exact degeneracy / zero singular values to 1e-15!)
    v_orth, _ = comb.qr(v_top)  # (k, rank), V^H V = I_rank
    if tall:
        # matrix = q_red @ r_sq -> left = q_red @ (r_sq @ v_orth), right = v_orth^H
        return q_red @ (r_sq @ v_orth), v_orth.T.conj()
    # matrix = r_sq @ q_red^H -> right = v_orth^H @ q_red^H, left = r_sq @ v_orth
    return r_sq @ v_orth, v_orth.T.conj() @ q_red.T.conj()


def test_case(batch, m, n, cap, dtype, mode='random'):
    key = jax.random.PRNGKey(42)
    if mode == 'illcond':
        # Singular values spanning 1.0 down to 1e-14 (tests zero condition-number squaring!)
        k1, k2 = jax.random.split(key)
        u0, _ = jax.vmap(jnp.linalg.qr)(jax.random.normal(k1, (batch, m, min(m, n)), dtype=jnp.float64))
        v0, _ = jax.vmap(jnp.linalg.qr)(jax.random.normal(k2, (batch, n, min(m, n)), dtype=jnp.float64))
        s0 = jnp.geomspace(1.0, 1e-14, min(m, n))
        a = (u0 * s0[None, None, :]) @ jnp.swapaxes(v0, -1, -2)
        if dtype == jnp.complex128:
            a = a.astype(jnp.complex128) * jnp.exp(0.3j)
    elif mode == 'rankdef':
        # Rank-3 matrix with cap=8 (tests zero singular values!)
        k1, k2 = jax.random.split(key)
        a = jax.random.normal(k1, (batch, m, 3), dtype=jnp.float64) @ jax.random.normal(k2, (batch, 3, n), dtype=jnp.float64)
        a = a.astype(dtype)
    else:
        if dtype == jnp.complex128:
            k1, k2 = jax.random.split(key)
            a = jax.random.normal(k1, (batch, m, n), dtype=jnp.float64) + 1j * jax.random.normal(k2, (batch, m, n), dtype=jnp.float64)
        else:
            a = jax.random.normal(key, (batch, m, n), dtype=jnp.float64)

    fn_ref = jax.jit(jax.vmap(lambda x: comb.svd_right(x, cap=cap)))
    fn_jw = jax.jit(jax.vmap(lambda x: svd_right_jw(x, cap=cap)))

    t0 = time.perf_counter(); l1, r1 = fn_ref(a); l1.block_until_ready(); t_ref_jit = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(10):
        l1, r1 = fn_ref(a)
    l1.block_until_ready(); t_ref = (time.perf_counter() - t0) / 10.0

    t0 = time.perf_counter(); l2, r2 = fn_jw(a); l2.block_until_ready(); t_jw_jit = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(10):
        l2, r2 = fn_jw(a)
    l2.block_until_ready(); t_jw = (time.perf_counter() - t0) / 10.0

    # Check exact rank-k approximation equivalence ||L1 R1 - L2 R2|| / ||A|| AND right-orthonormality ||R2 R2^H - I||
    p1 = l1 @ r1
    p2 = l2 @ r2
    approx_diff = float(jnp.max(jnp.linalg.norm(p1 - p2, axis=(-2, -1)) / jnp.maximum(jnp.linalg.norm(a, axis=(-2, -1)), 1e-30)))
    err_ref = float(jnp.max(jnp.linalg.norm(a - p1, axis=(-2, -1)) / jnp.maximum(jnp.linalg.norm(a, axis=(-2, -1)), 1e-30)))
    err_jw = float(jnp.max(jnp.linalg.norm(a - p2, axis=(-2, -1)) / jnp.maximum(jnp.linalg.norm(a, axis=(-2, -1)), 1e-30)))
    ortho = float(jnp.max(jnp.abs(r2 @ jnp.swapaxes(r2.conj(), -1, -2) - jnp.eye(r2.shape[1]))))
    print(f"{mode:8s} {str(dtype):10s} ({batch:2d}x{m:3d}x{n:2d}, cap={cap:2d}): "
          f"cuSVD={t_ref*1e3:7.2f}ms | JW={t_jw*1e3:5.2f}ms | speedup={t_ref/t_jw:5.1f}x | "
          f"diff={approx_diff:.1e} | err(jw-ref)={err_jw-err_ref:+.1e} | ortho={ortho:.1e}", flush=True)


if __name__ == '__main__':
    print("Backend:", jax.default_backend(), jax.devices(), flush=True)
    for dt in (jnp.float64, jnp.complex128):
        for batch, m, n, cap in [(32, 48, 16, 8), (64, 96, 32, 12), (64, 192, 48, 16), (32, 16, 48, 8)]:
            test_case(batch, m, n, cap, dt, 'random')
    test_case(16, 48, 16, 12, jnp.float64, 'illcond')
    test_case(16, 48, 16, 12, jnp.complex128, 'illcond')
    test_case(16, 48, 16, 8, jnp.float64, 'rankdef')
    test_case(16, 48, 16, 8, jnp.complex128, 'rankdef')
