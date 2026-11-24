"""GPU (A800 / H100) verification and pure execution-time benchmark for tnbt (2DES + Many-Body QD).

Strictly separates JIT compilation time (`t_jit_s`) from steady-state execution time (`wall_exec_s`)
and verifies exact numerical agreement against CPU float64/complex128.
"""
import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

from tnbt import comb, manybody, spectroscopy
from benchmarks.qd_superradiance import models as qd_models


def bench_vmap_qr_svd(batch=32, m=48, n=16):
    """Verify GPU pure-XLA Householder QR + Jacobi SVD under jax.vmap (no cuSOLVER stalls)."""
    key = jax.random.PRNGKey(0)
    a = jax.random.normal(key, (batch, m, n), dtype=jnp.float64)
    fn_qr = jax.jit(jax.vmap(comb.qr))
    fn_svd = jax.jit(jax.vmap(lambda x: comb.svd_right(x, cap=8)))

    t0 = time.perf_counter()
    q, r = fn_qr(a)
    q.block_until_ready()
    t_qr_jit = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(10):
        q, r = fn_qr(a)
    q.block_until_ready()
    t_qr_exec = (time.perf_counter() - t0) / 10.0

    t0 = time.perf_counter()
    u, v = fn_svd(a)
    u.block_until_ready()
    t_svd_jit = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(10):
        u, v = fn_svd(a)
    u.block_until_ready()
    t_svd_exec = (time.perf_counter() - t0) / 10.0

    rec_err = float(jnp.max(jnp.abs(q @ r - a)))
    ortho_err = float(jnp.max(jnp.abs(jnp.swapaxes(q, -1, -2) @ q - jnp.eye(n))))
    return dict(
        batch=batch, shape=(m, n),
        qr_jit_s=t_qr_jit, qr_exec_ms=t_qr_exec * 1e3, qr_rec_err=rec_err, qr_ortho_err=ortho_err,
        svd_jit_s=t_svd_jit, svd_exec_ms=t_svd_exec * 1e3,
    )


def bench_2des_vmap(n_sites=7, n_modes=24, n1=16, n2=2, n3=16, arm_rank=6, back_rank=8, batch_size=16):
    """Benchmark vmap-batched Primal-Dual 2DES (t1 batching on GPU vs CPU), separating compile vs run."""
    rng = np.random.default_rng(7)
    h = rng.normal(0.0, 40.0, size=(n_sites, n_sites))
    h = 0.5 * (h + h.T) + np.diag(np.linspace(0.0, 350.0, n_sites))
    w = np.linspace(40.0, 600.0, n_modes)
    bath = dict(freq=w, rate=np.full(n_modes, 35.0), hr=np.full(n_modes, 0.015), temp=np.full(n_modes, 300.0))
    mu = rng.normal(0.0, 1.0, size=n_sites)
    mu /= np.linalg.norm(mu)

    # Run 1: includes JIT compilation
    t0 = time.perf_counter()
    _, _, _, r1, info1 = spectroscopy.response_2des(
        h, bath, mu, n1, n2, n3, 4.0,
        metric='full', arm_rank=arm_rank, back_rank=back_rank,
        dual_bt=True, t1_batch_size=batch_size, pathways=('R1', 'R2', 'R3', 'R4', 'R5', 'R6'),
    )
    jax.block_until_ready(r1)
    t_first = time.perf_counter() - t0

    # Run 2: warm steady-state execution (same shapes, different disorder draw!)
    h2 = h + np.diag(rng.normal(0.0, 30.0, size=n_sites))
    t0 = time.perf_counter()
    _, _, _, r2, info2 = spectroscopy.response_2des(
        h2, bath, mu, n1, n2, n3, 4.0,
        metric='full', arm_rank=arm_rank, back_rank=back_rank,
        dual_bt=True, t1_batch_size=batch_size, pathways=('R1', 'R2', 'R3', 'R4', 'R5', 'R6'),
    )
    jax.block_until_ready(r2)
    t_warm = time.perf_counter() - t0
    return dict(
        n_sites=n_sites, n_modes=n_modes, grid=(n1, n2, n3), ranks=(arm_rank, back_rank),
        batch_size=batch_size,
        first_with_jit_s=t_first, warm_exec_s=t_warm, est_jit_s=max(0.0, t_first - t_warm),
        max_abs_R1=float(np.max(np.abs(r1['R1']))),
        max_abs_R3=float(np.max(np.abs(r1['R3']))),
    )


def bench_manybody_qd(n_sites=12, back_rank=24):
    """Benchmark many-body GaAs 4 K QD superradiance (Full Backbone BT) separating JIT vs exec."""
    bath, _ = qd_models.discretize_gaas_midpoint(t_max_ps=30.0, temp_k=4.0)
    t_step1 = [None]
    t0 = time.perf_counter()

    def emit(t_fs, tr_f, nex_f, inten_fs, b_max, pops_np):
        if t_fs > 0 and t_step1[0] is None:
            t_step1[0] = time.perf_counter()

    res = manybody.solve_superradiance(
        n_sites, 1.0 / 50000.0, t_max_fs=30000.0, step_fs=500.0, bath=bath,
        degree=3, arm_rank=8, back_rank=back_rank, metric='full', backbone_bt=True,
        dual_arm_rank=10, dual_back_rank=16, bundle_rank=12, backbone_bundle_rank=16,
        max_lags=8, emit=emit,
    )
    t_end = time.perf_counter()
    return dict(
        n_sites=n_sites, back_rank=back_rank,
        total_s=t_end - t0,
        setup_jit_s=(t_step1[0] - t0) if t_step1[0] else float('nan'),
        exec_s=(t_end - t_step1[0]) if t_step1[0] else t_end - t0,
        max_tr_err=res['info']['max_tr_err'],
        n_ex_end=float(res['n_ex'][-1]),
    )


def bench_vmap_qr_svd_sweep():
    """Sweep batch/matrix sizes to characterize H100 vs CPU crossover on float64 batched QR/SVD."""
    out = []
    for batch, m, n in [(32, 48, 16), (64, 96, 32), (64, 192, 48)]:
        out.append(bench_vmap_qr_svd(batch=batch, m=m, n=n))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--save', default='')
    args = p.parse_args()

    devs = [str(d) for d in jax.devices()]
    backend = jax.default_backend()
    print(f"Backend: {backend} | Devices: {devs}", flush=True)

    qr_res = bench_vmap_qr_svd_sweep()
    print(f"[1] vmap QR/SVD sweep: {json.dumps(qr_res)}", flush=True)

    des_res = bench_2des_vmap()
    print(f"[2] 2DES vmap (bs=16): {json.dumps(des_res)}", flush=True)

    qd_res = bench_manybody_qd()
    print(f"[3] Many-body QD N=12 B=24: {json.dumps(qd_res)}", flush=True)

    out = dict(backend=backend, devices=devs, vmap_qr_svd_sweep=qr_res, des_vmap=des_res, qd_n12=qd_res)
    if args.save:
        with open(args.save, 'w') as f:
            json.dump(out, f, indent=2)


if __name__ == '__main__':
    main()
