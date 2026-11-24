"""Micro-benchmark cuSOLVER vs pure-XLA batched Jacobi eigh/SVD on GPU (float64 & complex128)."""
import time
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update('jax_enable_x64', True)
from tnbt import comb


def _round_robin_pairs(n):
    """Exact parallel round-robin tournament pairings for n elements (n-1 or n rounds)."""
    m = n if n % 2 == 0 else n + 1
    ring = list(range(m))
    rounds = []
    for _ in range(m - 1):
        ps, qs = [], []
        for k in range(m // 2):
            a, b = ring[k], ring[m - 1 - k]
            if a < n and b < n:
                p, q = (a, b) if a < b else (b, a)
                ps.append(p)
                qs.append(q)
        rounds.append((ps, qs))
        ring = [ring[0], ring[-1]] + ring[1:-1]
    return jnp.asarray([r[0] for r in rounds], dtype=jnp.int32), jnp.asarray([r[1] for r in rounds], dtype=jnp.int32)


def jacobi_eigh(a, sweeps=8):
    """Pure-XLA parallel cyclic Jacobi eigensolver for Hermitian (n, n) matrices (vmap/GPU-native)."""
    n = a.shape[0]
    a = 0.5 * (a + a.conj().T)
    if n <= 1:
        return jnp.real(jnp.diag(a)), jnp.eye(n, dtype=a.dtype)
    ps_all, qs_all = _round_robin_pairs(n)
    is_cplx = jnp.iscomplexobj(a)

    def one_round(carry, pq):
        mat, vecs = carry
        p, q = pq
        app = mat[p, p].real
        aqq = mat[q, q].real
        apq = mat[p, q]
        abs_apq = jnp.abs(apq)
        active = abs_apq > 1e-16 * jnp.sqrt(jnp.maximum(jnp.abs(app * aqq), 1e-300))
        safe_abs = jnp.where(active, abs_apq, 1.0)
        # Phase e^{i phi} = apq / |apq| so e^{-i phi} apq = |apq| >= 0
        phase = jnp.where(active, apq / safe_abs, 1.0) if is_cplx else jnp.where(active, jnp.sign(apq), 1.0)
        phase = jnp.where(phase == 0.0, 1.0, phase)
        tau = (aqq - app) / (2.0 * safe_abs)
        t = jnp.where(tau >= 0.0, 1.0 / (tau + jnp.hypot(1.0, tau)), -1.0 / (-tau + jnp.hypot(1.0, tau)))
        t = jnp.where(active, t, 0.0)
        c = 1.0 / jnp.sqrt(1.0 + t * t)
        s = t * c
        # G_pq has: col p' = c * col_p - s * conj(phase) * col_q; col q' = s * phase * col_p + c * col_q
        # Wait: verify! (G^H A G)_pq = 0 when A_pq = phase * |A_pq|
        # Right multiply M <- M G:
        sp = s * phase           # (k,)
        sc = s * jnp.conj(phase) # (k,)
        mp, mq = mat[:, p], mat[:, q]
        mat = mat.at[:, p].set(c * mp - sp * mq).at[:, q].set(sc * mp + c * mq)
        # Left multiply M <- G^H M:
        rp, rq = mat[p, :], mat[q, :]
        mat = mat.at[p, :].set(c[:, None] * rp - sc[:, None] * rq).at[q, :].set(sp[:, None] * rp + c[:, None] * rq)
        # Accumulate eigenvectors V <- V G:
        vp, vq = vecs[:, p], vecs[:, q]
        vecs = vecs.at[:, p].set(c * vp - sp * vq).at[:, q].set(sc * vp + c * vq)
        return (mat, vecs), None

    def one_sweep(carry, _):
        return lax.scan(one_round, carry, (ps_all, qs_all))[0], None

    (d_mat, vecs), _ = lax.scan(one_sweep, (a, jnp.eye(n, dtype=a.dtype)), None, length=sweeps)
    evals = jnp.real(jnp.diag(d_mat))
    order = jnp.argsort(evals)
    return evals[order], vecs[:, order]


def bench_one(batch, n, dtype):
    key = jax.random.PRNGKey(0)
    if dtype == jnp.complex128:
        k1, k2 = jax.random.split(key)
        x = jax.random.normal(k1, (batch, n, n), dtype=jnp.float64) + 1j * jax.random.normal(k2, (batch, n, n), dtype=jnp.float64)
    else:
        x = jax.random.normal(key, (batch, n, n), dtype=jnp.float64)
    h = 0.5 * (x + jnp.swapaxes(x.conj(), -1, -2))

    fn_cu = jax.jit(jax.vmap(jnp.linalg.eigh))
    fn_jc = jax.jit(jax.vmap(lambda m: jacobi_eigh(m, sweeps=8)))

    t0 = time.perf_counter(); w1, v1 = fn_cu(h); w1.block_until_ready(); t_cu_jit = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(10):
        w1, v1 = fn_cu(h)
    w1.block_until_ready(); t_cu = (time.perf_counter() - t0) / 10.0

    t0 = time.perf_counter(); w2, v2 = fn_jc(h); w2.block_until_ready(); t_jc_jit = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(10):
        w2, v2 = fn_jc(h)
    w2.block_until_ready(); t_jc = (time.perf_counter() - t0) / 10.0

    ev_err = float(jnp.max(jnp.abs(w1 - w2)) / jnp.max(jnp.abs(w1)))
    res_err = float(jnp.max(jnp.abs(h @ v2 - v2 * w2[:, None, :])) / jnp.max(jnp.abs(h)))
    orth_err = float(jnp.max(jnp.abs(jnp.swapaxes(v2.conj(), -1, -2) @ v2 - jnp.eye(n))))
    print(f"eigh {str(dtype):10s} ({batch:2d}x{n:2d}x{n:2d}): cuSOLVER={t_cu*1e3:7.3f}ms (jit {t_cu_jit:.2f}s) | "
          f"Jacobi={t_jc*1e3:6.3f}ms (jit {t_jc_jit:.2f}s) | speedup={t_cu/t_jc:5.1f}x | "
          f"ev_err={ev_err:.1e} res={res_err:.1e} orth={orth_err:.1e}", flush=True)


if __name__ == '__main__':
    print("Backend:", jax.default_backend(), jax.devices(), flush=True)
    for dt in (jnp.float64, jnp.complex128):
        for batch, n in [(16, 12), (32, 16), (64, 32), (64, 48)]:
            bench_one(batch, n, dt)
