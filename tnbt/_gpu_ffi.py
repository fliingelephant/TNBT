"""Optional CUDA XLA FFI kernels for small-matrix complex128 QR and SVD on GPU.

Compiled lazily once per (source hash, GPU architecture, jaxlib version) and
cached on disk. Falls back transparently to pure-JAX kernels when nvcc or CUDA
headers are unavailable, or when TNBT_DISABLE_GPU_FFI=1 is set.
"""
import ctypes
from glob import glob
import hashlib
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import warnings

import jax
import jax.numpy as jnp

_STATE = None
_LIB = None
_MAX_QR_DYN_SMEM = ((0, 0), (0, 0))
_MAX_SVD64_DYN_SMEM = 0


def _find_nvcc():
    found = shutil.which('nvcc')
    if found:
        return found
    candidates = []
    for env in ('CUDA_HOME', 'CUDA_PATH'):
        root = os.environ.get(env)
        if root:
            candidates.append(Path(root) / 'bin/nvcc')
    candidates.append(Path('/usr/local/cuda/bin/nvcc'))
    candidates.extend(sorted((Path(p) for p in glob('/usr/local/cuda-*/bin/nvcc')), reverse=True))
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def _detect_arch():
    override = os.environ.get('TNBT_CUDA_ARCH')
    if override:
        return override
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip().splitlines()
        if out:
            major, minor = out[0].strip().split('.')
            return f'sm_{major}{minor}'
    except Exception:
        pass
    return 'native'


def _cache_dir():
    base = os.environ.get('TNBT_GPU_FFI_CACHE') or os.environ.get('XDG_CACHE_HOME')
    root = Path(base) / 'tnbt/gpu_ffi' if base else Path.home() / '.cache/tnbt/gpu_ffi'
    try:
        root.mkdir(parents=True, exist_ok=True)
        return root
    except OSError:
        fallback = Path(tempfile.gettempdir()) / 'tnbt_gpu_ffi'
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _env_disabled():
    return os.environ.get('TNBT_DISABLE_GPU_FFI', '').strip().lower() in ('1', 'true', 'yes', 'on')


def available():
    """Return True if CUDA FFI kernels are compiled and registered for this process."""
    global _STATE, _LIB, _MAX_QR_DYN_SMEM, _MAX_SVD64_DYN_SMEM
    if _STATE is not None:
        return _STATE
    if _env_disabled() or jax.default_backend() != 'gpu':
        _STATE = False
        return False
    source = Path(__file__).with_name('_gpu_ffi.cu')
    nvcc = _find_nvcc()
    if not source.is_file() or nvcc is None or not hasattr(jax, 'ffi'):
        missing = [name for name, ok in (('_gpu_ffi.cu', source.is_file()), ('nvcc', nvcc is not None),
                                         ('jax.ffi', hasattr(jax, 'ffi'))) if not ok]
        warnings.warn(f'CUDA FFI disabled on GPU (missing {", ".join(missing)}); falling back to pure-JAX kernels.',
                      RuntimeWarning, stacklevel=2)
        _STATE = False
        return False
    try:
        import jaxlib
        include_dir = jax.ffi.include_dir()
        arch = _detect_arch()
        cache_arch = f'native_{socket.gethostname()}' if arch == 'native' else arch
        key = hashlib.sha256(
            source.read_bytes() + f'|{cache_arch}|{jaxlib.__version__}|{nvcc}'.encode()
        ).hexdigest()[:16]
        target = _cache_dir() / f'libtnbt_ffi_{cache_arch}_{key}.so'
        if not target.is_file():
            fd, tmp_name = tempfile.mkstemp(prefix='.tmp_', suffix=f'_{target.name}', dir=target.parent)
            os.close(fd)
            tmp = Path(tmp_name)
            cmd = [
                nvcc, '-O3', '-std=c++17', '--prec-div=true', '--prec-sqrt=true',
                '--shared', '-Xcompiler', '-fPIC', f'-arch={arch}',
                f'-I{include_dir}', str(source), '-o', str(tmp),
            ]
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(target))
        lib.tnbt_hh_qr_max_dyn_smem.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.tnbt_hh_qr_max_dyn_smem.restype = ctypes.c_size_t
        lib.tnbt_svd_left64_max_dyn_smem.argtypes = []
        lib.tnbt_svd_left64_max_dyn_smem.restype = ctypes.c_size_t
        jax.ffi.register_ffi_target('tnbt_svd_left_z128', jax.ffi.pycapsule(lib.SvdLeftHandler), platform='CUDA')
        jax.ffi.register_ffi_target('tnbt_hh_qr_z128', jax.ffi.pycapsule(lib.HhQrHandler), platform='CUDA')
        jax.ffi.register_ffi_target('tnbt_hh_qr_r_z128', jax.ffi.pycapsule(lib.HhQrRHandler), platform='CUDA')
        jax.ffi.register_ffi_target('tnbt_hh_qr_large_z128', jax.ffi.pycapsule(lib.HhQrLargeHandler), platform='CUDA')
        jax.ffi.register_ffi_target('tnbt_hh_qr_r_large_z128', jax.ffi.pycapsule(lib.HhQrRLargeHandler), platform='CUDA')
        _MAX_QR_DYN_SMEM = (
            (int(lib.tnbt_hh_qr_max_dyn_smem(0, 0)), int(lib.tnbt_hh_qr_max_dyn_smem(0, 1))),
            (int(lib.tnbt_hh_qr_max_dyn_smem(1, 0)), int(lib.tnbt_hh_qr_max_dyn_smem(1, 1))),
        )
        _MAX_SVD64_DYN_SMEM = int(lib.tnbt_svd_left64_max_dyn_smem())
        _LIB = lib
        _STATE = True
    except Exception as exc:
        detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc)
        warnings.warn(f'CUDA FFI build/registration failed ({detail}); falling back to pure-JAX kernels.',
                      RuntimeWarning, stacklevel=2)
        _STATE = False
    return _STATE


def _hh_qr_smem_bytes(m, n, need_q, use_smem):
    elems = 2 * m + (n if need_q else 0)
    if use_smem:
        elems += 2 * m * (n | 1)
    return elems * 8


def _hh_qr_mode(m, n, need_q):
    if n < 1 or m < n or not available():
        return None
    q_idx = int(bool(need_q))
    if _hh_qr_smem_bytes(m, n, need_q, True) <= _MAX_QR_DYN_SMEM[q_idx][1]:
        return 'smem'
    if _hh_qr_smem_bytes(m, n, need_q, False) <= _MAX_QR_DYN_SMEM[q_idx][0]:
        return 'large'
    return None


def hh_qr_supports(m, n, *, need_q=True):
    """Return True if CUDA FFI Householder QR supports complex128 shape (m, n)."""
    return _hh_qr_mode(m, n, need_q) is not None


def hh_qr_max_smem_rows(n, *, need_q=True):
    """Largest row count m >= n fitting in shared-memory CUDA FFI QR, or 0 if unavailable."""
    if n < 1 or not available():
        return 0
    cap = _MAX_QR_DYN_SMEM[int(bool(need_q))][1]
    overhead = (n if need_q else 0) * 8
    per_row = (2 + 2 * (n | 1)) * 8
    if cap <= overhead:
        return 0
    rows = (cap - overhead) // per_row
    return int(rows) if rows >= n else 0


def _svd_left64_smem_bytes(m, n):
    return (2 * m * n + 2 * m * (m | 1)) * 8


def svd_left_supports(m, n):
    """Return True if CUDA FFI svd_left supports complex128 shape (m, n)."""
    if m < 1 or n < 1 or m > 64 or n > 64 or not available():
        return False
    if m <= 32 and n <= 32:
        return True
    return _svd_left64_smem_bytes(m, n) <= _MAX_SVD64_DYN_SMEM


def svd_left(matrix):
    """Exact left unitary U (m, m) and descending singular values S (m,) for complex128 m, n <= 64."""
    m = matrix.shape[-2]
    bs = matrix.shape[:-2]
    return jax.ffi.ffi_call(
        'tnbt_svd_left_z128',
        (jax.ShapeDtypeStruct((*bs, m, m), jnp.complex128),
         jax.ShapeDtypeStruct((*bs, m), jnp.float64)),
        vmap_method='broadcast_all',
    )(matrix)


def hh_qr(matrix):
    """Scale-safe reduced Householder QR for complex128 with m >= n >= 1 fitting device SMEM."""
    m, n = matrix.shape[-2], matrix.shape[-1]
    bs = matrix.shape[:-2]
    if _hh_qr_mode(m, n, True) == 'large':
        q, r, _ = jax.ffi.ffi_call(
            'tnbt_hh_qr_large_z128',
            (jax.ShapeDtypeStruct((*bs, m, n), jnp.complex128),
             jax.ShapeDtypeStruct((*bs, n, n), jnp.complex128),
             jax.ShapeDtypeStruct((*bs, n, m), jnp.complex128)),
            vmap_method='broadcast_all',
        )(matrix)
        return q, r
    return jax.ffi.ffi_call(
        'tnbt_hh_qr_z128',
        (jax.ShapeDtypeStruct((*bs, m, n), jnp.complex128),
         jax.ShapeDtypeStruct((*bs, n, n), jnp.complex128)),
        vmap_method='broadcast_all',
    )(matrix)


def hh_qr_r(matrix):
    """Scale-safe upper-triangular R factor for complex128 with m >= n >= 1 fitting device SMEM."""
    m, n = matrix.shape[-2], matrix.shape[-1]
    bs = matrix.shape[:-2]
    if _hh_qr_mode(m, n, False) == 'large':
        r, _ = jax.ffi.ffi_call(
            'tnbt_hh_qr_r_large_z128',
            (jax.ShapeDtypeStruct((*bs, n, n), jnp.complex128),
             jax.ShapeDtypeStruct((*bs, n, m), jnp.complex128)),
            vmap_method='broadcast_all',
        )(matrix)
        return r
    return jax.ffi.ffi_call(
        'tnbt_hh_qr_r_z128',
        jax.ShapeDtypeStruct((*bs, n, n), jnp.complex128),
        vmap_method='broadcast_all',
    )(matrix)
