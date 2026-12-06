"""Numerical regressions for the physical cut in real, complex and mapped coordinates."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.jax_checks import finish_dispatch
from tnbt import bt
from tnbt.tn import comb


@pytest.mark.parametrize('key,cap', [('detector', 7), ('pump', 6)])
def test_scalar_and_batched_captured_rectangular_svd(key, cap):
    """Native 85-mode detector matrix and four-lane LH2 pump CBE input at bond 6.

    The H100 augmented Hermitian eigensolves for these rectangular operands
    returned NaNs in the 3c4afdb replay. Signs of singular vectors are arbitrary.
    """
    with np.load(Path(__file__).with_name('data') / 'lh2_gpu_svd_inputs.npz') as data:
        captured = data[key]
    matrices = captured[None] if captured.ndim == 2 else captured
    matrices = np.concatenate((matrices, np.zeros_like(matrices[:1])))
    direct = jax.jit(lambda x: bt._thin_right_svd(x, cap))
    grouped = jax.jit(jax.vmap(lambda x: bt._thin_right_svd(x, cap)))
    vectors, values = grouped(jnp.asarray(matrices))
    for mat, v, s in zip(matrices, vectors, values):
        scalar, scalar_s = direct(jnp.asarray(mat))
        scale = np.linalg.norm(mat)
        tol = max(mat.shape) * 4 * np.finfo(mat.dtype).eps
        expected = np.linalg.svd(mat, compute_uv=False)
        np.testing.assert_allclose(s, expected[:cap], atol=tol * scale, rtol=tol)
        np.testing.assert_allclose(scalar_s, s, atol=tol * scale, rtol=tol)
        for frame in (v, scalar):
            np.testing.assert_allclose(frame @ frame.conj().T, np.eye(cap), atol=tol, rtol=0)
            error = np.linalg.norm(mat - mat @ frame.conj().T @ frame)
            assert error <= np.linalg.norm(expected[cap:]) + tol * scale


@pytest.mark.parametrize('m,n', [(11, 7), (40, 24), (24, 40), (48, 8), (24, 192)])
def test_rectangular_svd_at_extreme_uniform_scales(m, n):
    rng = np.random.default_rng(195)
    u, _ = np.linalg.qr(rng.normal(size=(m, 3)) + 1j * rng.normal(size=(m, 3)))
    v, _ = np.linalg.qr(rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3)))
    singular = np.array([3., 1., 0.0625])
    base = (u * singular) @ v.conj().T
    scales = np.array([1.e-200, 1., 1.e200])
    matrices = jnp.asarray(scales[:, None, None] * base)

    def solve(m):
        return bt._thin_right_svd(m, 3)

    scalar = jax.jit(solve)
    batched = jax.jit(jax.vmap(solve))(matrices)
    for i, (matrix, scale) in enumerate(zip(matrices, scales)):
        for frame, values in (scalar(matrix), (batched[0][i], batched[1][i])):
            projector = np.asarray(frame).conj().T @ frame
            # The original 11 x 7 bound is retained. The new rectangles allow the
            # dimension-scaled backward error of an orthogonal factorization.
            tol = max(2.e-14, max(m, n) * np.finfo(float).eps * singular[0])
            np.testing.assert_allclose(np.asarray(values) / scale, singular, atol=tol, rtol=0)
            np.testing.assert_allclose(projector, v @ v.conj().T, atol=3.e-14, rtol=0)
            np.testing.assert_allclose(base @ projector, base, atol=2.e-14, rtol=0)


def test_rectangular_svd_completes_requested_null_directions():
    x = np.random.default_rng(113).standard_normal((8, 48))
    right, values = jax.jit(jax.vmap(lambda a: bt._thin_right_svd(a, 35)))(jnp.asarray([x, -x]))
    for v, s in zip(np.asarray(right), np.asarray(values)):
        np.testing.assert_allclose(v @ v.T, np.eye(35), atol=2e-14)
        np.testing.assert_allclose(x @ v.T @ v, x, atol=2e-14)
        np.testing.assert_allclose(s[8:], 0, atol=2e-14)


@pytest.mark.parametrize('dtype,exponent', [(np.float32, 22), (np.float64, 155),
                                           (np.complex64, 22), (np.complex128, 155)])
def test_householder_preserves_independently_scaled_columns(dtype, exponent):
    rng = np.random.default_rng(913)
    a = rng.normal(size=(7, 4))
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 1j * rng.normal(size=a.shape)
    a = a.astype(dtype)
    a[:, 2] = 0
    scales = np.array([10.**exponent, 10.**-exponent, 1., 1.], dtype=a.real.dtype)
    q, r = jax.jit(bt._householder_qr)(jnp.asarray(a * scales))
    q, r = np.asarray(q), np.asarray(r) / scales
    tol = max(a.shape) * 8 * np.finfo(dtype).eps
    np.testing.assert_allclose(q.conj().T @ q, np.eye(4), atol=tol, rtol=0)
    np.testing.assert_allclose(q @ r, a, atol=tol, rtol=0)
    np.testing.assert_array_equal(r[:, 2], 0.)


def test_householder_preserves_a_tiny_trailing_pivot_in_a_large_column():
    matrix = jnp.array([[1.e300, 1.e300], [0., 1.e-300]])
    q, r = jax.jit(bt._householder_qr)(matrix)
    np.testing.assert_allclose(q @ r, matrix, atol=0., rtol=1.e-14)
    np.testing.assert_allclose(abs(r[1, 1]), 1.e-300, atol=0., rtol=1.e-14)


def test_production_qr_preserves_representable_extreme_diagonal_pivots():
    diagonal = np.array([1.e308, np.nextafter(0., 1.)])
    _, r = jax.jit(bt.qr)(jnp.asarray(np.diag(diagonal)))
    np.testing.assert_array_equal(np.abs(np.asarray(r).diagonal()), diagonal)


def test_householder_preserves_subnormal_entries_in_a_near_overflow_column():
    tiny = np.nextafter(0., 1.)
    matrices = np.array([[[1.e308, 1.e308], [0., tiny]],
                         [[1., tiny], [0., 1.e308]]])
    q, r = jax.device_get(jax.jit(jax.vmap(bt._householder_qr))(jnp.asarray(matrices)))
    np.testing.assert_array_equal(q, np.broadcast_to(np.eye(2), q.shape))
    np.testing.assert_array_equal(r.view(np.uint64), matrices.view(np.uint64))


@pytest.mark.parametrize('phase', [1., 0.6 + 0.8j])
def test_householder_projection_with_unrepresentable_inner_product(phase):
    # The first reflector has |v|=(0.8,0.6). Its dot with the last column
    # has magnitude 1.15 * maxfloat, while both output entries fit.
    limit = np.finfo(float).max
    original = np.array([[-0.28, 0.92], [-0.96, 0.69]]) * phase
    scales = np.array([1., limit])
    q, r = jax.device_get(jax.jit(bt._householder_qr)(jnp.asarray(original * scales)))
    np.testing.assert_allclose(q @ (r / scales), original, atol=1.e-14, rtol=0)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(2), atol=1.e-14, rtol=0)


def test_householder_complex_pivot_with_unrepresentable_real_modulus():
    source = np.array([[1.3 + 1.3j], [0.12 + 0.12j]])
    q, r = jax.device_get(jax.jit(bt._householder_qr)(jnp.asarray(source * 1.e308)))
    np.testing.assert_allclose(q @ (r / 1.e308), source, atol=2.e-14, rtol=0)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(1), atol=2.e-14, rtol=0)


@pytest.mark.skipif(
    jax.default_backend() != 'gpu',
    reason='Complex-phase extreme-pivot QR dispatch runs via CUDA FFI on GPU; CPU LAPACK enforces real R diagonal.',
)
def test_production_qr_and_qr_r_preserve_extreme_complex128_pivots_on_gpu():
    single = np.array([[1.3 + 1.3j], [0.12 + 0.12j]], dtype=np.complex128)
    mixed = np.array([[1.3 + 1.3j, 0.7 - 0.5j, 0.4 + 0.2j],
                      [0.12 + 0.12j, -0.6 + 0.8j, 0.3 - 0.9j],
                      [0.0, 0.1 + 0.2j, -0.5 + 0.1j]], dtype=np.complex128)
    for source, scales in ((single, np.array([1.e308])),
                           (mixed, np.array([1.e308, 1.e308, 1.e-307]))):
        mat = jnp.asarray(source * scales)
        q, r = map(np.asarray, jax.jit(bt.qr)(mat))
        r_only = np.asarray(jax.jit(bt.qr_r)(mat))
        assert np.isfinite(q).all() and np.isfinite(r).all() and np.isfinite(r_only).all()
        np.testing.assert_allclose(q.conj().T @ q, np.eye(source.shape[1]), atol=2.e-14, rtol=0)
        np.testing.assert_allclose(q @ (r / scales), source, atol=2.e-14, rtol=0)
        np.testing.assert_allclose(r_only / scales, r / scales, atol=2.e-14, rtol=0)
        batch = jnp.stack((mat, -mat))
        qb, rb = map(np.asarray, jax.jit(jax.vmap(bt.qr))(batch))
        rb_only = np.asarray(jax.jit(jax.vmap(bt.qr_r))(batch))
        assert np.isfinite(qb).all() and np.isfinite(rb).all() and np.isfinite(rb_only).all()
        np.testing.assert_allclose(rb_only / scales, rb / scales, atol=2.e-14, rtol=0)


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='Multi-warp CUDA FFI QR test requires GPU.')
def test_gpu_ffi_qr_multi_warp_shapes():
    from tnbt import _gpu_ffi

    assert _gpu_ffi.available(), 'CUDA FFI backend must be active on GPU for multi-warp QR regression.'
    rng = np.random.default_rng(0)
    shapes = (
        (64, 6), (168, 6), (224, 8), (256, 8),
        (48, 16), (48, 32), (64, 32), (60, 40),
        (80, 16), (80, 32), (223, 15), (224, 16), (223, 31),
        (224, 32), (280, 40), (384, 16), (528, 32), (1560, 16),
    )
    for m, n in shapes:
        assert _gpu_ffi.hh_qr_supports(m, n, need_q=True)
        assert _gpu_ffi.hh_qr_supports(m, n, need_q=False)
        bsz = 4 if m >= 280 else 16
        a = rng.standard_normal((bsz, m, n)) + 1j * rng.standard_normal((bsz, m, n))
        aj = jnp.asarray(a)
        q, r = map(np.asarray, jax.jit(jax.vmap(bt.qr))(aj))
        r_only = np.asarray(jax.jit(jax.vmap(bt.qr_r))(aj))
        q_ref, r_ref = map(np.asarray, jax.jit(jax.vmap(bt._householder_qr))(aj))
        scale = np.linalg.norm(a, axis=(-2, -1)).max()
        np.testing.assert_allclose(q @ r, a, atol=1.e-12 * scale, rtol=0)
        eye = np.broadcast_to(np.eye(n), (bsz, n, n))
        np.testing.assert_allclose(np.matmul(q.conj().transpose(0, 2, 1), q), eye, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(r_only, r, atol=1.e-13 * scale, rtol=0)
        if m <= _gpu_ffi.hh_qr_max_smem_rows(n, need_q=True):
            np.testing.assert_allclose(q, q_ref, atol=1.e-12, rtol=0)
            np.testing.assert_allclose(r, r_ref, atol=1.e-12 * scale, rtol=0)
        else:
            # Multi-stage TSQR matches single-stage Householder QR up to column diagonal phases.
            d = np.diagonal(r, axis1=-2, axis2=-1)
            d_ref = np.diagonal(r_ref, axis1=-2, axis2=-1)
            p = np.where(np.abs(d) > 0, d / np.abs(d), 1.0)
            p_ref = np.where(np.abs(d_ref) > 0, d_ref / np.abs(d_ref), 1.0)
            np.testing.assert_allclose(q * p[:, None, :], q_ref * p_ref[:, None, :], atol=1.e-12, rtol=0)
            np.testing.assert_allclose(r * p.conj()[:, :, None], r_ref * p_ref.conj()[:, :, None],
                                       atol=1.e-12 * scale, rtol=0)
        # Strict lower triangle of R must be identically zero.
        tril = np.tril(np.ones((n, n), dtype=bool), k=-1)
        np.testing.assert_array_equal(r[:, tril], 0.0)
        np.testing.assert_array_equal(r_only[:, tril], 0.0)


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='Adversarial CUDA FFI QR test requires GPU.')
@pytest.mark.parametrize('m,n', [(48, 16), (48, 32), (64, 32), (60, 40), (80, 32), (223, 31), (528, 32)])
def test_gpu_ffi_qr_adversarial_wide_tiers(m, n):
    from tnbt import _gpu_ffi

    assert _gpu_ffi.hh_qr_supports(m, n, need_q=True)
    rng = np.random.default_rng(m * 100 + n)
    base = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    zeros = np.zeros((m, n), dtype=np.complex128)
    rank_def = base.copy()
    rank_def[:, 1::2] = 0.0
    rank_def[:, 2::4] = (0.3 - 0.7j) * rank_def[:, 0:1]
    upper_tri = np.triu(base)
    tiny = base * 1.e-305
    huge = base * (1.e+305 / np.max(np.abs(base)))
    mixed = base.copy()
    mixed[:, 0] *= 1.e+305 / np.max(np.abs(mixed[:, 0]))
    mixed[:, 1] *= 1.e-305
    mixed[:, 2] = 0.0
    batch = np.stack((base, zeros, rank_def, upper_tri, tiny, huge, mixed))
    bj = jnp.asarray(batch)
    q, r = map(np.asarray, jax.jit(jax.vmap(bt.qr))(bj))
    r_only = np.asarray(jax.jit(jax.vmap(bt.qr_r))(bj))
    q_ref, r_ref = map(np.asarray, jax.jit(jax.vmap(bt._householder_qr))(bj))
    assert np.isfinite(q).all() and np.isfinite(r).all() and np.isfinite(r_only).all()
    eye = np.eye(n, dtype=np.complex128)
    tril = np.tril(np.ones((n, n), dtype=bool), k=-1)
    for idx, mat in enumerate(batch):
        np.testing.assert_allclose(q[idx].conj().T @ q[idx], eye, atol=1.e-12, rtol=0)
        np.testing.assert_array_equal(r[idx][tril], 0.0)
        np.testing.assert_array_equal(r_only[idx][tril], 0.0)
        cmax = np.max(np.maximum(np.abs(mat.real), np.abs(mat.imag)), axis=0)
        col_scale = np.where(cmax > 0.0, cmax, 1.0)
        np.testing.assert_allclose(q[idx] @ (r[idx] / col_scale), mat / col_scale, atol=1.e-12, rtol=0)
        np.testing.assert_allclose(r_only[idx] / col_scale, r[idx] / col_scale, atol=1.e-13, rtol=0)
        if idx != 2:  # Rank-deficient trailing reflectors depend on O(eps) roundoff direction.
            if m <= _gpu_ffi.hh_qr_max_smem_rows(n, need_q=True) or idx == 1:
                np.testing.assert_allclose(r[idx] / col_scale, r_ref[idx] / col_scale, atol=1.e-12, rtol=0)
                if idx != 1:
                    np.testing.assert_allclose(q[idx], q_ref[idx], atol=1.e-12, rtol=0)
                else:
                    np.testing.assert_array_equal(q[idx], eye if m == n else np.eye(m, n))
            elif idx != 6:  # mixed has an exact zero column (col 2), so trailing Q/R gauge is non-unique under TSQR.
                d = np.diag(r[idx])
                d_ref = np.diag(r_ref[idx])
                p = np.where(np.abs(d) > 0, d / np.abs(d), 1.0)
                p_ref = np.where(np.abs(d_ref) > 0, d_ref / np.abs(d_ref), 1.0)
                np.testing.assert_allclose((r[idx] / col_scale) * p.conj()[:, None],
                                           (r_ref[idx] / col_scale) * p_ref.conj()[:, None], atol=1.e-12, rtol=0)
                np.testing.assert_allclose(q[idx] * p[None, :], q_ref[idx] * p_ref[None, :], atol=1.e-12, rtol=0)

    # Nonfinite inputs must return all-NaN cleanly without corrupting valid lanes.
    bad = np.stack((base, base.copy(), base.copy()))
    bad[1, m - 1, n - 1] = np.nan
    bad[2, 0, n // 2] = np.inf
    qb, rb = map(np.asarray, jax.jit(jax.vmap(bt.qr))(jnp.asarray(bad)))
    rb_only = np.asarray(jax.jit(jax.vmap(bt.qr_r))(jnp.asarray(bad)))
    assert np.isfinite(qb[0]).all() and np.isfinite(rb[0]).all() and np.isfinite(rb_only[0]).all()
    assert np.isnan(qb[1:]).all() and np.isnan(rb[1:]).all() and np.isnan(rb_only[1:]).all()


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='CUDA FFI svd_left regression test requires GPU.')
def test_gpu_ffi_svd_left_rectangular_graded_and_block_diagonal():
    from tnbt import _gpu_ffi

    assert _gpu_ffi.available(), 'CUDA FFI backend must be active on GPU for svd_left regression.'
    rng = np.random.default_rng(2026)

    # 1. Rectangular (M > N) and rank-deficient square matrices (nullspace early-exit path)
    for m, n, rank in ((31, 24, 24), (32, 8, 8), (31, 31, 8), (15, 24, 15)):
        if rank < min(m, n):
            a = ((rng.standard_normal((8, m, rank)) + 1j * rng.standard_normal((8, m, rank)))
                 @ (rng.standard_normal((8, rank, n)) + 1j * rng.standard_normal((8, rank, n))))
        else:
            a = rng.standard_normal((8, m, n)) + 1j * rng.standard_normal((8, m, n))
        u, s = map(np.asarray, jax.jit(jax.vmap(_gpu_ffi.svd_left))(jnp.asarray(a)))
        eye = np.broadcast_to(np.eye(m, dtype=np.complex128), (8, m, m))
        np.testing.assert_allclose(np.matmul(u.conj().transpose(0, 2, 1), u), eye, atol=1.e-12, rtol=0)
        for i in range(8):
            s_ref = np.linalg.svd(a[i], compute_uv=False)
            s_ref = np.pad(s_ref, (0, m - len(s_ref)))
            scale = s_ref[0]
            np.testing.assert_allclose(s[i], s_ref, atol=1.e-12 * scale, rtol=0)
            gram = u[i].conj().T @ a[i] @ a[i].conj().T @ u[i]
            np.testing.assert_allclose(gram, np.diag(s[i] ** 2), atol=1.e-12 * scale * scale, rtol=0)

    # 2. Graded spectrum logspace(0, -14, 24) in (31, 24)
    u0, _ = np.linalg.qr(rng.standard_normal((31, 24)) + 1j * rng.standard_normal((31, 24)))
    v0, _ = np.linalg.qr(rng.standard_normal((24, 24)) + 1j * rng.standard_normal((24, 24)))
    spec = np.logspace(0.0, -14.0, 24)
    graded = (u0 * spec) @ v0.conj().T
    ug, sg = map(np.asarray, jax.jit(_gpu_ffi.svd_left)(jnp.asarray(graded)))
    s_ref = np.pad(np.linalg.svd(graded, compute_uv=False), (0, 7))
    np.testing.assert_allclose(ug.conj().T @ ug, np.eye(31), atol=1.e-12, rtol=0)
    np.testing.assert_allclose(sg, s_ref, atol=1.e-12, rtol=0)
    np.testing.assert_allclose(sg[:20], spec[:20], rtol=1.e-2, atol=0)

    # 3. Unmixed block-diagonal extreme grading (1, 1e-100, 1e-100) must preserve full 1e-100 precision
    sub2 = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    blk = np.zeros((3, 3), dtype=np.complex128)
    blk[0, 0] = 1.0 + 0.5j
    blk[1:, 1:] = 1.e-100 * sub2
    ub, sb = map(np.asarray, jax.jit(_gpu_ffi.svd_left)(jnp.asarray(blk)))
    s_sub = np.linalg.svd(sub2, compute_uv=False) * 1.e-100
    expected = np.array([abs(blk[0, 0]), s_sub[0], s_sub[1]])
    np.testing.assert_allclose(ub.conj().T @ ub, np.eye(3), atol=1.e-14, rtol=0)
    np.testing.assert_allclose(sb, expected, rtol=1.e-13, atol=0)

    # 4. Extreme uniform scales (1e-305, 1e+305) and NaN/Inf isolation
    base = rng.standard_normal((16, 12)) + 1j * rng.standard_normal((16, 12))
    s_base = np.pad(np.linalg.svd(base, compute_uv=False), (0, 4))
    for sc in (1.e-305, 1.e+305):
        us, ss = map(np.asarray, jax.jit(_gpu_ffi.svd_left)(jnp.asarray(base * sc)))
        np.testing.assert_allclose(us.conj().T @ us, np.eye(16), atol=1.e-12, rtol=0)
        np.testing.assert_allclose(ss / sc, s_base, atol=1.e-12 * s_base[0], rtol=0)
    bad = np.stack((base, base.copy(), base.copy()))
    bad[1, 15, 11] = np.nan
    bad[2, 0, 6] = np.inf
    ubad, sbad = map(np.asarray, jax.jit(jax.vmap(_gpu_ffi.svd_left))(jnp.asarray(bad)))
    assert np.isfinite(ubad[0]).all() and np.isfinite(sbad[0]).all()
    assert np.isnan(ubad[1:]).all() and np.isnan(sbad[1:]).all()


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='CUDA FFI svd_left64 regression test requires GPU.')
def test_gpu_ffi_svd_left_extended_64_tier():
    from tnbt import _gpu_ffi

    assert _gpu_ffi.available(), 'CUDA FFI backend must be active on GPU for svd_left64 regression.'
    rng = np.random.default_rng(2064)

    # 1. Square, rectangular (M > N and M < N), and rank-deficient matrices across 33..64
    cases = (
        (33, 33, 33), (39, 39, 39), (40, 40, 40), (48, 48, 48), (64, 64, 64),
        (40, 24, 24), (24, 40, 24), (64, 16, 16), (1, 40, 1), (40, 1, 1),
        (40, 40, 12), (48, 48, 16), (64, 64, 16),
    )
    for m, n, rank in cases:
        if m <= 40 and n <= 40:
            assert _gpu_ffi.svd_left_supports(m, n)
        elif not _gpu_ffi.svd_left_supports(m, n):
            continue
        if rank < min(m, n):
            a = ((rng.standard_normal((4, m, rank)) + 1j * rng.standard_normal((4, m, rank)))
                 @ (rng.standard_normal((4, rank, n)) + 1j * rng.standard_normal((4, rank, n))))
        else:
            a = rng.standard_normal((4, m, n)) + 1j * rng.standard_normal((4, m, n))
        u, s = map(np.asarray, jax.jit(jax.vmap(_gpu_ffi.svd_left))(jnp.asarray(a)))
        eye = np.broadcast_to(np.eye(m, dtype=np.complex128), (4, m, m))
        np.testing.assert_allclose(np.matmul(u.conj().transpose(0, 2, 1), u), eye, atol=1.e-13, rtol=0)
        for i in range(4):
            s_ref = np.pad(np.linalg.svd(a[i], compute_uv=False), (0, m - min(m, n)))
            scale = s_ref[0]
            np.testing.assert_allclose(s[i], s_ref, atol=1.e-13 * scale, rtol=0)
            gram = u[i].conj().T @ a[i] @ a[i].conj().T @ u[i]
            np.testing.assert_allclose(gram, np.diag(s[i] ** 2), atol=1.e-12 * scale * scale, rtol=0)

    # 2. Repeated singular values, zero matrix, and unmixed 1e-100 block-diagonal grading
    for m in (33, 40, 48, 64):
        if not _gpu_ffi.svd_left_supports(m, m):
            continue
        u0, _ = np.linalg.qr(rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m)))
        v0, _ = np.linalg.qr(rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m)))
        rep_spec = np.array([5.0] * (m // 4) + [1.0] * (m // 4) + [0.1] * (m - 2 * (m // 4)))
        rep = (u0 * rep_spec) @ v0.conj().T
        ur, sr = map(np.asarray, jax.jit(_gpu_ffi.svd_left)(jnp.asarray(rep)))
        np.testing.assert_allclose(ur.conj().T @ ur, np.eye(m), atol=1.e-13, rtol=0)
        np.testing.assert_allclose(sr, np.sort(rep_spec)[::-1], atol=1.e-13 * 5.0, rtol=0)

        uz, sz = map(np.asarray, jax.jit(_gpu_ffi.svd_left)(jnp.zeros((m, m), dtype=np.complex128)))
        np.testing.assert_array_equal(uz, np.eye(m, dtype=np.complex128))
        np.testing.assert_array_equal(sz, np.zeros(m))

        half = m // 2
        b1 = rng.standard_normal((half, half)) + 1j * rng.standard_normal((half, half))
        b2 = rng.standard_normal((m - half, m - half)) + 1j * rng.standard_normal((m - half, m - half))
        blk = np.zeros((m, m), dtype=np.complex128)
        blk[:half, :half] = b1
        blk[half:, half:] = 1.e-100 * b2
        ub, sb = map(np.asarray, jax.jit(_gpu_ffi.svd_left)(jnp.asarray(blk)))
        expected = np.concatenate((np.linalg.svd(b1, compute_uv=False),
                                   np.linalg.svd(b2, compute_uv=False) * 1.e-100))
        np.testing.assert_allclose(ub.conj().T @ ub, np.eye(m), atol=1.e-13, rtol=0)
        np.testing.assert_allclose(sb, expected, rtol=1.e-13, atol=0)

    # 3. Extreme uniform scales (1e-200, 1e+200, 1e-305, 1e+305) and NaN/Inf isolation
    for m in (39, 48, 64):
        if not _gpu_ffi.svd_left_supports(m, m):
            continue
        base = rng.standard_normal((m, m)) + 1j * rng.standard_normal((m, m))
        s_base = np.linalg.svd(base, compute_uv=False)
        for sc in (1.e-200, 1.e+200, 1.e-305, 1.e+305):
            us, ss = map(np.asarray, jax.jit(_gpu_ffi.svd_left)(jnp.asarray(base * sc)))
            np.testing.assert_allclose(us.conj().T @ us, np.eye(m), atol=1.e-13, rtol=0)
            np.testing.assert_allclose(ss / sc, s_base, atol=1.e-13 * s_base[0], rtol=0)
        bad = np.stack((base, base.copy(), base.copy()))
        bad[1, m - 1, m - 1] = np.nan
        bad[2, 0, m // 2] = np.inf
        ubad, sbad = map(np.asarray, jax.jit(jax.vmap(_gpu_ffi.svd_left))(jnp.asarray(bad)))
        assert np.isfinite(ubad[0]).all() and np.isfinite(sbad[0]).all()
        assert np.isnan(ubad[1:]).all() and np.isnan(sbad[1:]).all()

    # 4. Wide LH2 shapes (40, 280) and (48, 336) via bt.leading_left stay exact in CUDA FFI
    for m, n, cap in ((40, 280, 10), (48, 336, 12)):
        wide = rng.standard_normal((4, m, n)) + 1j * rng.standard_normal((4, m, n))
        u_w, s_w = map(np.asarray, jax.jit(jax.vmap(lambda x: bt.leading_left(x, cap)))(jnp.asarray(wide)))
        eye = np.broadcast_to(np.eye(cap, dtype=np.complex128), (4, cap, cap))
        np.testing.assert_allclose(np.matmul(u_w.conj().transpose(0, 2, 1), u_w), eye, atol=1.e-13, rtol=0)
        for i in range(4):
            s_ref = np.linalg.svd(wide[i], compute_uv=False)[:cap]
            np.testing.assert_allclose(s_w[i], s_ref, atol=1.e-13 * s_ref[0], rtol=0)


def test_gpu_ffi_env_flag_and_fallback_warning(monkeypatch):
    from tnbt import _gpu_ffi

    for val, expected in (('', False), ('0', False), ('false', False), ('1', True), ('true', True)):
        monkeypatch.setenv('TNBT_DISABLE_GPU_FFI', val)
        assert _gpu_ffi._env_disabled() is expected
    monkeypatch.delenv('TNBT_DISABLE_GPU_FFI', raising=False)
    monkeypatch.setattr(_gpu_ffi, '_STATE', None)
    monkeypatch.setattr(_gpu_ffi.jax, 'default_backend', lambda: 'gpu')
    monkeypatch.setattr(_gpu_ffi, '_find_nvcc', lambda: None)
    with pytest.warns(RuntimeWarning, match='missing nvcc'):
        assert _gpu_ffi.available() is False


def test_leading_left_resolves_weak_subspace_direction():
    weak = 4.e-16
    mat = np.array([[1., 0., 0.], [0., weak, 0.], [0., weak, 0.]], dtype=np.complex128)
    weak_dir = np.array([0., 1., 1.], dtype=np.complex128) / np.sqrt(2.)
    expected = np.array([1., np.sqrt(2.) * weak])
    for u, s in (
        map(np.asarray, jax.jit(bt.leading_left, static_argnums=1)(jnp.asarray(mat), 2)),
        tuple(np.asarray(x)[0] for x in jax.jit(jax.vmap(lambda a: bt.leading_left(a, 2)))(jnp.stack((mat, mat)))),
    ):
        np.testing.assert_allclose(s, expected, rtol=1.e-13, atol=0.)
        loss = np.linalg.norm(weak_dir - u @ (u.conj().T @ weak_dir))
        assert loss < 1.e-13


@pytest.mark.parametrize('tiny', [1.e-307, pytest.param(
    np.nextafter(0., 1.), marks=pytest.mark.skipif(jax.default_backend() == 'cpu',
    reason='XLA CPU arithmetic flushes FP64 subnormals during the reflector update.'))])
def test_householder_transforms_a_tiny_column_in_raised_units(tiny):
    matrix = np.array([[0., tiny, 0.], [1., 0., 0.], [0., 0., 1.e308]])
    _, r = jax.device_get(jax.jit(bt._householder_qr)(jnp.asarray(matrix)))
    assert abs(r[0, 1] / tiny) <= 8 * np.finfo(float).eps
    np.testing.assert_allclose(abs(r[1, 1]), tiny, atol=0., rtol=1.e-14)


def test_left_cut_preserves_large_representable_right_action():
    m = jnp.diag(jnp.array([1., 2.e200, 1.e200]))
    trace, action = jnp.eye(3)[0], jnp.eye(3)[2]
    q, r = bt.cut_left(m, 2, include=trace, action=action)
    np.testing.assert_allclose((q @ r) @ action, m @ action, atol=0., rtol=1.e-14)


def test_guide_marginal_normalizes_large_finite_factors():
    chain = jnp.array([1.e200, 1.]).reshape(2, 1, 1, 1, 1)
    _, heads, _ = bt.compress_chain(chain, jnp.ones((1, 1, 1)), cap=1, exact=True)
    np.testing.assert_allclose(abs(heads[:, 0, 0]), [1.e200, 1.], atol=0., rtol=1.e-14)


def test_large_backbone_guide_factors_preserve_sector_weights():
    from tnbt.tn import comb_1ex, comb_multi, comb_pauli

    edge = jnp.ones((1, 1, 1))
    core = jnp.full((1, 1, 1, 1), 1.e200)
    dense = comb_pauli._backbone_left_factor_step(edge, core[..., None])
    np.testing.assert_allclose(abs(dense), 1., rtol=1.e-14)

    complex_sectors = comb_multi._backbone_left_factor_step_complex(
        {(0, 0): edge}, {((0, 0), (0, 0)): core, ((0, 0), (1, 0)): 1.j * core})
    hermitian_sectors = comb_1ex._backbone_left_factor_step({0: edge}, {(0, 0): core, (0, 1): 1.j * core})
    for factors in [complex_sectors, hermitian_sectors]:
        for factor in factors.values():
            np.testing.assert_allclose(abs(factor), 1 / np.sqrt(len(factors)), rtol=1.e-14)
    np.testing.assert_array_equal(hermitian_sectors[1].conj(), hermitian_sectors[2])


@pytest.mark.parametrize('cap', [2, 3])
@pytest.mark.parametrize('pinned', [False, 'vector', 'rows', 'anchor'])
def test_support_preserves_resolvable_weighted_actions(cap, pinned):
    m = jnp.diag(jnp.asarray([1., 1.e17, 1.j]))
    t = jnp.asarray([1., 0., 0.])
    w = jnp.asarray([[0., 0., -3.j]])
    if pinned == 'anchor':
        l, q, _ = bt.cut_anchored(m, t, cap, weight=w, active=True)
    else:
        exact = None if not pinned else t if pinned == 'vector' else t[None]
        l, q = bt.cut(m, cap, exact=exact, weight=w, active=True)
    np.testing.assert_allclose(l @ q @ w.conj().T, m @ w.conj().T, atol=1.e-14, rtol=1.e-14)
    if pinned:
        np.testing.assert_allclose(l @ q @ t, m @ t, atol=1.e-14, rtol=1.e-14)
    if cap == 3 and pinned:
        np.testing.assert_allclose(l @ q, m, atol=1.e-14, rtol=1.e-14)


def test_invalid_weights_raise_under_jit_and_vmap_including_lossless_cuts():
    mat = jnp.eye(3)
    sensors = jnp.stack((mat, mat))
    t = mat[0]
    for kernel in (lambda w: bt.cut(mat, cap=3, weight=w, active=True),
                   lambda w: bt.cut_anchored(mat, t, cap=2, weight=w, active=True),
                   lambda w: bt.cut_left(mat, 3, weight=w)):
        mapped = jax.jit(jax.vmap(kernel))
        jax.block_until_ready(mapped(sensors))
        with pytest.raises((FloatingPointError, jax.errors.JaxRuntimeError), match='Nonfinite observability'):
            finish_dispatch(mapped, sensors.at[1, 0, 0].set(jnp.nan))


def test_failing_fitted_guide_is_rejected_at_construction():
    def fit(weight):
        def make_arm(chains, grams, rank, **kw):
            core = jnp.ones((1, 1, 1, 1))
            return core, weight[None, None, None], jnp.ones((1, 1, 1))
        sample = (([jnp.ones(1)], [jnp.ones((1, 1, 1, 1))]), [jnp.eye(1)])
        return comb.fit_samples([sample], 1, 1, None, arm_bt=True,
                                backbone_bt=False, compress_arm=make_arm)['bundles']
    mapped = jax.jit(jax.vmap(fit))
    jax.block_until_ready(mapped(jnp.array([1., 0.])))
    with pytest.raises((FloatingPointError, jax.errors.JaxRuntimeError), match='Nonfinite observability'):
        finish_dispatch(mapped, jnp.array([1., jnp.inf]))


def test_full_weighted_cut_preserves_independent_columns_at_their_own_scales():
    unit, _ = np.linalg.qr(np.random.default_rng(21).normal(size=(5, 3)))
    matrix = np.column_stack((unit[:, 0], 1.e17 * (unit[:, 1] + 0.5 * unit[:, 0] + 0.3 * unit[:, 2]),
                              unit[:, 2]))
    weight = jnp.array([[0., 0., 1.]])
    left, rows = bt.cut(jnp.asarray(matrix), cap=3, weight=weight, active=True)
    np.testing.assert_allclose(left @ rows, matrix, rtol=1.e-14, atol=1.e-15)


def test_overflow_in_new_measured_action_cannot_become_a_valid_null_weight():
    matrix = jnp.diag(jnp.array([1., 1.e200, 1.]))
    weights = jnp.array([[[0., 0., 1.]], [[0., 1.e200, 0.]]])
    # The guide input is finite. One local matrix/guide product overflows.
    left, rows = jax.jit(jax.vmap(lambda w: bt._cut(matrix, 1, weight=w, active=True)))(weights)
    assert np.isfinite(left[0]).all() and np.isfinite(rows[0]).all()
    assert not (np.isfinite(left[1]).all() and np.isfinite(rows[1]).all())
    public = jax.jit(jax.vmap(lambda w: bt.cut(matrix, 1, weight=w, active=True)))
    with pytest.raises((FloatingPointError, jax.errors.JaxRuntimeError), match='Nonfinite weighted cut factor'):
        finish_dispatch(public, weights)


def test_prebuilt_guide_is_checked_on_evolution_entry():
    from tnbt.tn import comb_multi

    h = np.array([[0.]])
    prep = comb_multi.prepare_propagator(h, None, 4.)
    weights = dict(bundles=None, back_bundle=None, back_arm_bases=[jnp.array([jnp.nan])])
    with pytest.raises(FloatingPointError, match='Nonfinite observability'):
        comb_multi.evolve_state(comb_multi.vacuum_network(1), prep['boundaries'][0], h, None,
                                0, 4., fut=weights, prebuilt=prep)


def test_mapped_dependent_protected_rows_fit_one_available_slot():
    rows = jnp.array([[1., 0., 0.], [2., 0., 0.]])
    exact = jnp.stack((rows, 3.j * rows))
    cut = jax.jit(jax.vmap(lambda p: bt.cut(jnp.eye(3), 1, exact=p, weight=jnp.eye(3))))
    left, q = cut(exact)
    np.testing.assert_allclose((left @ q) @ exact.conj().mT, exact.conj().mT, atol=1.e-14, rtol=1.e-14)


@pytest.mark.skipif(jax.default_backend() != 'gpu', reason='CUDA FFI TSQR regression test requires GPU.')
def test_gpu_ffi_tsqr_tall_matrices_scales_and_nan_isolation():
    from tnbt import _gpu_ffi

    assert _gpu_ffi.available(), 'CUDA FFI backend must be active on GPU for TSQR regression.'
    rng = np.random.default_rng(2099)
    for m, n in ((330, 32), (427, 32), (480, 32), (1160, 26), (4698, 32)):
        a = rng.standard_normal((3, m, n)) + 1j * rng.standard_normal((3, m, n))
        # Include a rank-deficient lane and an extreme-scale lane.
        a[1] = (rng.standard_normal((m, 6)) + 1j * rng.standard_normal((m, 6))) @ (
            rng.standard_normal((6, n)) + 1j * rng.standard_normal((6, n))
        )
        a[2] = a[0] * 1.e-200
        q, r = map(np.asarray, jax.jit(jax.vmap(bt.qr))(jnp.asarray(a)))
        r_only = np.asarray(jax.jit(jax.vmap(bt.qr_r))(jnp.asarray(a)))
        eye = np.broadcast_to(np.eye(n, dtype=np.complex128), (3, n, n))
        np.testing.assert_allclose(np.matmul(q.conj().transpose(0, 2, 1), q), eye, atol=1.e-13, rtol=0)
        for i in range(3):
            scale = max(float(np.max(np.abs(a[i]))), 1.e-300)
            np.testing.assert_allclose((q[i] @ r[i]) / scale, a[i] / scale, atol=1.e-12, rtol=0)
            np.testing.assert_allclose(np.tril(r[i], k=-1), 0., atol=0, rtol=0)
            np.testing.assert_allclose(r_only[i] / scale, r[i] / scale, atol=1.e-13, rtol=0)
    bad = rng.standard_normal((2, 600, 26)) + 1j * rng.standard_normal((2, 600, 26))
    bad[1, 599, 25] = np.nan
    qb, rb = map(np.asarray, jax.jit(jax.vmap(bt.qr))(jnp.asarray(bad)))
    assert np.isfinite(qb[0]).all() and np.isfinite(rb[0]).all()
    assert np.isnan(qb[1]).all() and np.isnan(rb[1]).all()
