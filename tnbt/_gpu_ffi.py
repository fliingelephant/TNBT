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
import subprocess
import tempfile

import jax
import jax.numpy as jnp

_STATE = None
_LIB = None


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


def available():
    """Return True if CUDA FFI kernels are compiled and registered for this process."""
    global _STATE, _LIB
    if _STATE is not None:
        return _STATE
    if os.environ.get('TNBT_DISABLE_GPU_FFI') or jax.default_backend() != 'gpu':
        _STATE = False
        return False
    source = Path(__file__).with_name('_gpu_ffi.cu')
    nvcc = _find_nvcc()
    if not source.is_file() or nvcc is None or not hasattr(jax, 'ffi'):
        _STATE = False
        return False
    try:
        import jaxlib
        include_dir = jax.ffi.include_dir()
        arch = _detect_arch()
        key = hashlib.sha256(
            source.read_bytes() + f'|{arch}|{jaxlib.__version__}|{nvcc}'.encode()
        ).hexdigest()[:16]
        target = _cache_dir() / f'libtnbt_ffi_{arch}_{key}.so'
        if not target.is_file():
            tmp = target.with_name(f'.tmp_{os.getpid()}_{target.name}')
            cmd = [
                nvcc, '-O3', '-std=c++17', '--prec-div=true', '--prec-sqrt=true',
                '--shared', '-Xcompiler', '-fPIC', f'-arch={arch}',
                f'-I{include_dir}', str(source), '-o', str(tmp),
            ]
            try:
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                os.replace(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(target))
        jax.ffi.register_ffi_target('tnbt_svd_left_z128', jax.ffi.pycapsule(lib.SvdLeftHandler), platform='CUDA')
        jax.ffi.register_ffi_target('tnbt_hh_qr_z128', jax.ffi.pycapsule(lib.HhQrHandler), platform='CUDA')
        jax.ffi.register_ffi_target('tnbt_hh_qr_r_z128', jax.ffi.pycapsule(lib.HhQrRHandler), platform='CUDA')
        _LIB = lib
        _STATE = True
    except Exception:
        _STATE = False
    return _STATE


def svd_left(matrix):
    """Exact left unitary U (m, m) and descending singular values S (m,) for complex128 m, n <= 32."""
    m = matrix.shape[-2]
    bs = matrix.shape[:-2]
    return jax.ffi.ffi_call(
        'tnbt_svd_left_z128',
        (jax.ShapeDtypeStruct((*bs, m, m), jnp.complex128),
         jax.ShapeDtypeStruct((*bs, m), jnp.float64)),
        vmap_method='broadcast_all',
    )(matrix)


def hh_qr(matrix):
    """Scale-safe reduced Householder QR for complex128 with 1 <= n <= 8 and n <= m <= 256."""
    m, n = matrix.shape[-2], matrix.shape[-1]
    bs = matrix.shape[:-2]
    return jax.ffi.ffi_call(
        'tnbt_hh_qr_z128',
        (jax.ShapeDtypeStruct((*bs, m, n), jnp.complex128),
         jax.ShapeDtypeStruct((*bs, n, n), jnp.complex128)),
        vmap_method='broadcast_all',
    )(matrix)


def hh_qr_r(matrix):
    """Scale-safe upper-triangular R factor for complex128 with 1 <= n <= 8 and n <= m <= 256."""
    n = matrix.shape[-1]
    bs = matrix.shape[:-2]
    return jax.ffi.ffi_call(
        'tnbt_hh_qr_r_z128',
        jax.ShapeDtypeStruct((*bs, n, n), jnp.complex128),
        vmap_method='broadcast_all',
    )(matrix)
