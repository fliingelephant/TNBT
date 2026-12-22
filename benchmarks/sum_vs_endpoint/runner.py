"""Resumable, stop-anytime runner for the multi-lag summation vs single-endpoint TNBT ablation.

Installs `bench.flops` BEFORE importing `tnbt` so every JAX kernel is FLOP-counted identically
to the main paper (Figs. 2-3). Every run writes atomically to:
  benchmarks/sum_vs_endpoint/results/<case>/runs/<run_id>.json
so partial or interrupted sweeps never lose completed points and resume cleanly.
"""
import argparse
import gc
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

# Ensure both `tnbt` and `FMO/bench` are importable before calling `flops.install()`.
_REPO = Path(__file__).resolve().parents[2]
_FMO_ROOT = Path(os.environ.get('FMO_ROOT', _REPO.parent / 'FMO')).expanduser().resolve()
for _p in (str(_REPO), str(_FMO_ROOT)):
    if Path(_p).exists() and _p not in sys.path:
        sys.path.insert(0, _p)

from bench import flops  # noqa: E402
flops.install()

import tnbt  # noqa: E402
from tnbt.tn import comb_pauli  # noqa: E402
from benchmarks.sum_vs_endpoint.cases import (  # noqa: E402
    default_fmo_root,
    exact_ising_statevector,
    exact_xyz_dense,
    make_case,
)

RESULTS_ROOT = Path(__file__).resolve().parent / 'results'


def _max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def _atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def _atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '_tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# 1. Reference generation & loading
# ---------------------------------------------------------------------------

def ref_path(case_name: str) -> Path:
    return RESULTS_ROOT / case_name / 'ref.npz'


def load_reference(case_name: str):
    spec = make_case(case_name)
    if spec['kind'] == 'fmo':
        from bench.case import load_case
        fmo_root = default_fmo_root()
        case = load_case(str(fmo_root / f'cases/dev/fmo7_{spec["temp_k"]}K_1000fs.json'))
        ref_rho = np.load(fmo_root / f'refs/bench/fmo7_{spec["temp_k"]}K_1000fs.npz')['rho']
        # Subsample exact reference to coarse output grid `0, step, ..., t_max`
        idx = np.rint(np.arange(spec['n_steps'] + 1) * spec['step']).astype(int)
        times = np.arange(spec['n_steps'] + 1, dtype=float) * spec['step']
        target = np.real(ref_rho[idx, spec['target_site'], spec['target_site']])
        return dict(times=times, target=target, ref_rho=ref_rho[idx], case_obj=case, source='bench_ref')
    rp = ref_path(case_name)
    if not rp.exists():
        raise FileNotFoundError(f'Reference missing for {case_name}: run `--action ref --case {case_name}` first.')
    data = np.load(rp, allow_pickle=True)
    return {k: data[k] for k in data.files}


def build_reference(case_name: str, *, ref_chi=128, check_chi=256, n_substeps=20, force=False):
    rp = ref_path(case_name)
    if rp.exists() and not force:
        print(f'[ref] {case_name} already exists at {rp}', flush=True)
        return
    spec = make_case(case_name)
    if spec['kind'] == 'fmo':
        print('[ref] fmo7_77K uses frozen main-text reference in FMO/refs/bench/.', flush=True)
        return

    t0 = time.perf_counter()
    if case_name in ('ising_bch_L16', 'ising_bch_L24', 'ising_bch_L28'):
        L = spec['n_sites']
        out = exact_ising_statevector(
            L, spec['t_max'], spec['step'], **spec['params'],
            init_axis='y', init_sign=+1, n_substeps=n_substeps,
        )
        target = out['sz'][:, spec['target_index']]
        wall = time.perf_counter() - t0
        _atomic_npz(
            rp, times=out['times'], target=target, sz=out['sz'],
            source=f'exact_statevector_yoshida4_nsub{n_substeps}', wall_s=wall,
        )
        print(f'[ref] {case_name} exact 2^{L} Yoshida-4 done in {wall:.1f}s | target[0]={target[0]:.5f} target[-1]={target[-1]:.5f}', flush=True)
        return

    if case_name in ('xyz_jin_L12', 'xxz_prosen_L12', 'xxz_prosen_cur_L12'):
        L = spec['n_sites']
        out = exact_xyz_dense(
            L, spec['t_max'], spec['step'], **spec['params'],
            init_kind=spec['init_kind'], n_substeps=n_substeps,
        )
        target = out[spec['target_kind']][:, spec['target_index']]
        wall = time.perf_counter() - t0
        _atomic_npz(
            rp, times=out['times'], target=target, sz=out['sz'],
            xx_nn=out['xx_nn'], spin_current=out['spin_current'], tr=out['tr'],
            source=f'exact_dense_rk4_nsub{n_substeps}', wall_s=wall,
        )
        print(
            f'[ref] {case_name} exact 4^{L} RK4 done in {wall:.1f}s | '
            f'tr_err={np.max(np.abs(out["tr"] - 1.0)):.2e} | target[0]={target[0]:.5f} target[-1]={target[-1]:.5f}',
            flush=True,
        )
        return

    # Converged high-chi MPO reference for L=32 dissipative chains (two-chi self-convergence check).
    lo_path = rp.with_name(f'ref_chi{ref_chi}.npz')
    if lo_path.exists() and not force:
        d_lo = np.load(lo_path)
        times_lo, arr_lo = d_lo['times'], d_lo['target']
        print(f'[ref] {case_name} loaded cached chi={ref_chi} from {lo_path}', flush=True)
    else:
        times_lo, (_, _, _, sz_lo, xx_lo, cur_lo), info_lo = tnbt.solve_manybody(
            spec['mpo_fwd'], spec['mpo_adj'], spec['init_roots'], spec['t_max'], spec['step'],
            observe=comb_pauli.observe_xyz, back_rank=ref_chi, gamma=1.0,
            observability='trace_only', backbone_bt=False, n_substeps=spec['n_substeps'],
        )
        arr_lo = (sz_lo if spec['target_kind'] == 'sz' else cur_lo)[:, spec['target_index']]
        _atomic_npz(
            lo_path, times=times_lo, target=arr_lo, sz=sz_lo, xx_nn=xx_lo, spin_current=cur_lo,
            source=f'mpo_chi{ref_chi}', wall_s=info_lo['wall_total'],
        )
        print(f'[ref] {case_name} chi={ref_chi} saved in {info_lo["wall_total"]:.1f}s | tr_err={info_lo["max_tr_err"]:.2e} | end={arr_lo[-1]:.6f}', flush=True)

    times_hi, (_, _, _, sz_hi, xx_hi, cur_hi), info_hi = tnbt.solve_manybody(
        spec['mpo_fwd'], spec['mpo_adj'], spec['init_roots'], spec['t_max'], spec['step'],
        observe=comb_pauli.observe_xyz, back_rank=check_chi, gamma=1.0,
        observability='trace_only', backbone_bt=False, n_substeps=spec['n_substeps'],
    )
    arr_hi = (sz_hi if spec['target_kind'] == 'sz' else cur_hi)[:, spec['target_index']]
    diff_max = float(np.max(np.abs(arr_hi - arr_lo)))
    diff_end = float(abs(arr_hi[-1] - arr_lo[-1]))
    wall = time.perf_counter() - t0
    _atomic_npz(
        rp, times=times_hi, target=arr_hi, target_lo=arr_lo,
        sz=sz_hi, xx_nn=xx_hi, spin_current=cur_hi,
        source=f'mpo_converged_chi{check_chi}_vs_chi{ref_chi}',
        conv_max_diff=diff_max, conv_end_diff=diff_end, wall_s=wall,
    )
    print(
        f'[ref] {case_name} chi={check_chi} done in {info_hi["wall_total"]:.1f}s | '
        f'conv(chi{ref_chi} vs chi{check_chi}): max={diff_max:.3e}, end={diff_end:.3e}',
        flush=True,
    )


# ---------------------------------------------------------------------------
# 2. Single-run execution with exact FLOPs and telemetry
# ---------------------------------------------------------------------------

def _metrics(pred: np.ndarray, ref: np.ndarray):
    diff = np.asarray(pred, dtype=float) - np.asarray(ref, dtype=float)
    return dict(
        err_end=float(abs(diff[-1])),
        err_rmse=float(np.sqrt(np.mean(diff * diff))),
        err_max=float(np.max(np.abs(diff))),
        pred_end=float(pred[-1]),
        ref_end=float(ref[-1]),
    )


def run_id_for(method: str, chi_f: int, chi_b: int, win_lags: int = 0, bundle_rank: int = 0) -> str:
    if method == 'svd':
        return f'svd_cf{chi_f}'
    if method == 'direct_bwd':
        return f'direct_bwd_cb{chi_b}'
    if method == 'sum_win':
        return f'sum_win_m{win_lags}_cf{chi_f}_cb{chi_b}_br{bundle_rank}'
    return f'{method}_cf{chi_f}_cb{chi_b}_br{bundle_rank}'


def execute_run(case_name: str, method: str, *, chi_f: int = 8, chi_b: int = 8,
                win_lags: int = 0, bundle_rank: int = 0, force: bool = False):
    spec = make_case(case_name)
    br = bundle_rank if bundle_rank > 0 else max(chi_b, 16)
    rid = run_id_for(method, chi_f, chi_b, win_lags, br)
    out_path = RESULTS_ROOT / case_name / 'runs' / f'{rid}.json'
    if out_path.exists() and not force:
        rec = json.loads(out_path.read_text())
        print(f'[skip] {case_name}/{rid} | end={rec["err_end"]:.4e} rmse={rec["err_rmse"]:.4e} flops={rec["flops_total_T"]:.4f}T', flush=True)
        return rec

    ref = load_reference(case_name)
    ref_target = np.asarray(ref['target'], dtype=float)
    t0 = time.perf_counter()
    flops_bt = 0.0
    flops_fwd = 0.0
    extra = {}

    if spec['kind'] == 'fmo':
        case_obj = ref['case_obj']
        obs = np.zeros((7, 7), dtype=np.complex128)
        obs[spec['target_site'], spec['target_site']] = 1.0
        # Match coarse step_fs = 8.0 fs output grid for fair trajectory comparison
        import dataclasses
        case_coarse = dataclasses.replace(case_obj, dt_out=spec['step'])
        common_fmo = dict(step_fs=spec['step'], degree=spec['degree'])

        def _clear_pilot_maps_if_needed(t, _rho):
            if t == 0.0:
                jax.clear_caches()
                gc.collect()

        if method == 'svd':
            flops.TOTAL[0] = 0.0
            _, rhos, info = tnbt.solve(
                case_coarse, **common_fmo, arm_rank=chi_f, back_rank=chi_f,
                observability='trace_only', backbone_bt=False,
            )
            flops_fwd = float(flops.TOTAL[0] / 1e12)
            pred = np.real(rhos[:, spec['target_site'], spec['target_site']])
            max_tr_err = float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2).real - 1.0)))
        elif method == 'direct_bwd':
            flops.TOTAL[0] = 0.0
            adj = tnbt.solve_adjoint(
                case_coarse, obs, **common_fmo, dual_arm_rank=chi_b, dual_back_rank=chi_b,
                build_step_guides=False,
            )
            flops_bt = float(flops.TOTAL[0] / 1e12)
            pred = adj['values']
            max_tr_err = 0.0
            extra.update(
                id_fraction=adj['id_fraction'].tolist(),
                norm_dyn=adj['norm_dyn'].tolist(),
                id_frac_end=float(adj['id_fraction'][-1]),
            )
        elif method == 'dynamic_end':
            flops.TOTAL[0] = 0.0
            adj = tnbt.solve_adjoint(
                case_coarse, obs, **common_fmo, dual_arm_rank=chi_b, dual_back_rank=chi_b,
                bundle_rank=br, backbone_bundle_rank=br, backbone_bt=True, build_step_guides=True,
            )
            flops_bt = float(flops.TOTAL[0] / 1e12)
            jax.clear_caches()
            gc.collect()
            flops.TOTAL[0] = 0.0
            rhos_list = []
            def _emit_dyn(t, rho):
                _clear_pilot_maps_if_needed(t, rho)
                rhos_list.append(np.asarray(rho))
            info = tnbt.solve(
                case_coarse, emit=_emit_dyn, **common_fmo, arm_rank=chi_f, back_rank=chi_f,
                observability='full', backbone_bt=True,
                future_metric=list(reversed(adj['step_guides'])),
            )
            rhos = np.stack(rhos_list)
            flops_fwd = float(flops.TOTAL[0] / 1e12)
            pred = np.real(rhos[:, spec['target_site'], spec['target_site']])
            max_tr_err = float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2).real - 1.0)))
            extra['id_frac_end'] = float(adj['id_fraction'][-1])
        else:
            if method == 'static_end':
                gkw = dict(guide_times_fs=[spec['t_max']], stop_tol=0.0)
            elif method == 'sum_full':
                gkw = dict(max_lags=spec['n_steps'], stop_tol=0.0)
            elif method == 'sum_win':
                gkw = dict(max_lags=win_lags, stop_tol=0.0)
            else:
                raise ValueError(f'Unknown method: {method!r}')
            flops.TOTAL[0] = 0.0
            rhos_list = []
            def _emit_full(t, rho):
                _clear_pilot_maps_if_needed(t, rho)
                rhos_list.append(np.asarray(rho))
            info = tnbt.solve(
                case_coarse, emit=_emit_full, **common_fmo, arm_rank=chi_f, back_rank=chi_f,
                observability='full', observables=[obs], backbone_bt=True,
                dual_arm_rank=chi_b, dual_back_rank=chi_b,
                bundle_rank=br, backbone_bundle_rank=br, **gkw,
            )
            rhos = np.stack(rhos_list)
            flops_fwd = float(flops.TOTAL[0] / 1e12)
            pred = np.real(rhos[:, spec['target_site'], spec['target_site']])
            max_tr_err = float(np.max(np.abs(np.trace(rhos, axis1=1, axis2=2).real - 1.0)))
            extra['lags_used'] = info.get('lags_used')
    else:
        # Pauli many-body benchmark (Jin XYZ, Prosen XXZ, BCH Chaotic Ising) — strict gamma=1.0 HS baseline.
        def _extract(obs_tuple):
            _, _, _, sz, _, cur = obs_tuple
            return (sz if spec['target_kind'] == 'sz' else cur)[:, spec['target_index']]

        def _clear_pilot_maps_if_needed(t, _rho):
            if t == 0.0:
                jax.clear_caches()
                gc.collect()

        if method == 'svd':
            flops.TOTAL[0] = 0.0
            _, res, info = tnbt.solve_manybody(
                spec['mpo_fwd'], spec['mpo_adj'], spec['init_roots'], spec['t_max'], spec['step'],
                observe=comb_pauli.observe_xyz, back_rank=chi_f, gamma=1.0,
                observability='trace_only', backbone_bt=False, n_substeps=spec['n_substeps'],
            )
            flops_fwd = float(flops.TOTAL[0] / 1e12)
            pred = _extract(res)
            max_tr_err = float(info['max_tr_err'])
        elif method == 'direct_bwd':
            flops.TOTAL[0] = 0.0
            adj = comb_pauli.evolve_adjoint(
                spec['mpo_adj'], spec['observable_roots'], spec['step'], spec['n_steps'],
                init_roots=spec['init_roots'], back_rank=chi_b, n_substeps=spec['n_substeps'],
                gamma=1.0, build_step_guides=False,
            )
            flops_bt = float(flops.TOTAL[0] / 1e12)
            pred = adj['values']
            max_tr_err = 0.0
            extra.update(
                id_fraction=adj['id_fraction'].tolist(),
                norm_dyn=adj['norm_dyn'].tolist(),
                id_frac_end=float(adj['id_fraction'][-1]),
                max_bond_reached=int(adj['max_bond_reached']),
            )
        elif method == 'dynamic_end':
            flops.TOTAL[0] = 0.0
            adj = comb_pauli.evolve_adjoint(
                spec['mpo_adj'], spec['observable_roots'], spec['step'], spec['n_steps'],
                init_roots=spec['init_roots'], back_rank=chi_b, n_substeps=spec['n_substeps'],
                gamma=1.0, build_step_guides=True, backbone_bundle_rank=br,
            )
            flops_bt = float(flops.TOTAL[0] / 1e12)
            flops.TOTAL[0] = 0.0
            _, res, info = tnbt.solve_manybody(
                spec['mpo_fwd'], spec['mpo_adj'], spec['init_roots'], spec['t_max'], spec['step'],
                observe=comb_pauli.observe_xyz, back_rank=chi_f, gamma=1.0,
                observability='full', backbone_bt=True,
                future_metric=list(reversed(adj['step_guides'])), n_substeps=spec['n_substeps'],
            )
            flops_fwd = float(flops.TOTAL[0] / 1e12)
            pred = _extract(res)
            max_tr_err = float(info['max_tr_err'])
            extra['id_frac_end'] = float(adj['id_fraction'][-1])
        else:
            if method == 'static_end':
                gkw = dict(guide_times_fs=[spec['t_max']], stop_tol=0.0)
            elif method == 'sum_full':
                gkw = dict(max_lags=spec['n_steps'], stop_tol=0.0)
            elif method == 'sum_win':
                gkw = dict(max_lags=win_lags, stop_tol=0.0)
            else:
                raise ValueError(f'Unknown method: {method!r}')
            flops.TOTAL[0] = 0.0
            _, res, info = tnbt.solve_manybody(
                spec['mpo_fwd'], spec['mpo_adj'], spec['init_roots'], spec['t_max'], spec['step'],
                observe=comb_pauli.observe_xyz, back_rank=chi_f, gamma=1.0,
                observability='full', observables=[spec['observable_roots']], backbone_bt=True,
                dual_back_rank=chi_b, backbone_bundle_rank=br,
                n_substeps=spec['n_substeps'], **gkw,
            )
            flops_fwd = float(flops.TOTAL[0] / 1e12)
            pred = _extract(res)
            max_tr_err = float(info['max_tr_err'])
            extra.update(
                wall_bt=float(info['wall_bt']), wall_fwd=float(info['wall_fwd']),
                lags_used=info.get('lags_used'),
            )

    wall = time.perf_counter() - t0
    rec = dict(
        case=case_name, run_id=rid, method=method,
        chi_f=chi_f, chi_b=chi_b, win_lags=win_lags, bundle_rank=br,
        flops_bt_T=flops_bt, flops_fwd_T=flops_fwd, flops_total_T=flops_bt + flops_fwd,
        wall_s=wall, max_tr_err=max_tr_err, max_rss_mb=_max_rss_mb(),
        **_metrics(pred, ref_target),
        pred=np.asarray(pred, dtype=float).tolist(),
        **extra,
    )
    _atomic_json(out_path, rec)
    print(
        f'[{case_name}] {rid:34s} | end={rec["err_end"]:.3e} rmse={rec["err_rmse"]:.3e} '
        f'max={rec["err_max"]:.3e} | tr={max_tr_err:.1e} | {rec["flops_total_T"]:.4f}T | {wall:.1f}s',
        flush=True,
    )
    return rec


def build_grid(case_name: str, mode: str):
    """Return list of `(method, chi_f, chi_b, win_lags, bundle_rank)` runs for `mode`."""
    spec = make_case(case_name)
    n_steps = spec['n_steps']
    if mode == 'qualify':
        # Fast qualification slice: check direct backward imperfection, collapse, and method separation.
        if spec['kind'] == 'fmo':
            return [
                ('svd', 6, 0, 0, 0), ('svd', 8, 0, 0, 0), ('svd', 12, 0, 0, 0),
                ('direct_bwd', 0, 6, 0, 0), ('direct_bwd', 0, 8, 0, 0),
                ('static_end', 6, 6, 0, 12), ('static_end', 8, 6, 0, 12),
                ('dynamic_end', 6, 6, 0, 12), ('dynamic_end', 8, 6, 0, 12),
                ('sum_full', 6, 6, 0, 12), ('sum_full', 8, 6, 0, 12),
                ('sum_win', 6, 6, 30, 12), ('sum_win', 8, 6, 30, 12),
            ]
        w_short = max(8, n_steps // 3)
        return [
            ('svd', 8, 0, 0, 0), ('svd', 16, 0, 0, 0), ('svd', 32, 0, 0, 0),
            ('direct_bwd', 0, 8, 0, 0), ('direct_bwd', 0, 16, 0, 0),
            ('static_end', 8, 8, 0, 16), ('static_end', 16, 8, 0, 16),
            ('dynamic_end', 8, 8, 0, 16), ('dynamic_end', 16, 8, 0, 16),
            ('sum_full', 8, 8, 0, 16), ('sum_full', 16, 8, 0, 16),
            ('sum_win', 8, 8, w_short, 16), ('sum_win', 16, 8, w_short, 16),
        ]
    if mode == 'pareto':
        runs = []
        if spec['kind'] == 'fmo':
            cfs = (4, 6, 8, 10, 12, 16)
            cbs = (4, 6, 8, 12)
            wins = (25, 50)
            for cf in cfs:
                runs.append(('svd', cf, 0, 0, 0))
            for cb in (4, 6, 8, 10, 12, 16):
                runs.append(('direct_bwd', 0, cb, 0, 0))
            for cb in cbs:
                br = max(12, cb)
                for cf in cfs:
                    runs.append(('static_end', cf, cb, 0, br))
                    runs.append(('dynamic_end', cf, cb, 0, br))
                    runs.append(('sum_full', cf, cb, 0, br))
                    for w in wins:
                        runs.append(('sum_win', cf, cb, w, br))
            return runs
        cfs = (4, 8, 12, 16, 24, 32, 48, 64)
        cbs = (4, 8, 16, 24)
        wins = (max(8, n_steps // 4), max(12, n_steps // 2))
        for cf in cfs:
            runs.append(('svd', cf, 0, 0, 0))
        for cb in (4, 8, 12, 16, 24, 32, 48):
            runs.append(('direct_bwd', 0, cb, 0, 0))
        for cb in cbs:
            br = max(16, cb)
            for cf in (4, 8, 12, 16, 24, 32, 48):
                runs.append(('static_end', cf, cb, 0, br))
                runs.append(('dynamic_end', cf, cb, 0, br))
                runs.append(('sum_full', cf, cb, 0, br))
                for w in wins:
                    runs.append(('sum_win', cf, cb, w, br))
        return runs
    raise ValueError(f'Unknown mode: {mode!r}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--action', choices=('ref', 'run', 'sweep'), required=True)
    p.add_argument('--case', required=True)
    p.add_argument('--mode', choices=('qualify', 'pareto'), default='qualify')
    p.add_argument('--method', default='svd')
    p.add_argument('--chi-f', type=int, default=8)
    p.add_argument('--chi-b', type=int, default=8)
    p.add_argument('--win-lags', type=int, default=0)
    p.add_argument('--bundle-rank', type=int, default=0)
    p.add_argument('--ref-chi', type=int, default=128)
    p.add_argument('--check-chi', type=int, default=256)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--n-shards', type=int, default=1)
    p.add_argument('--force', action='store_true')
    args = p.parse_args()

    if args.action == 'ref':
        build_reference(args.case, ref_chi=args.ref_chi, check_chi=args.check_chi, force=args.force)
    elif args.action == 'run':
        execute_run(
            args.case, args.method, chi_f=args.chi_f, chi_b=args.chi_b,
            win_lags=args.win_lags, bundle_rank=args.bundle_rank, force=args.force,
        )
    elif args.action == 'sweep':
        grid = build_grid(args.case, args.mode)
        my_runs = [item for idx, item in enumerate(grid) if idx % args.n_shards == args.shard]
        print(f'[sweep] {args.case} mode={args.mode} shard={args.shard}/{args.n_shards}: {len(my_runs)}/{len(grid)} runs', flush=True)
        for method, cf, cb, w, br in my_runs:
            eff_br = br if br > 0 else max(cb, 16)
            rid = run_id_for(method, cf, cb, w, eff_br)
            out_path = RESULTS_ROOT / args.case / 'runs' / f'{rid}.json'
            if out_path.exists() and not args.force:
                rec = json.loads(out_path.read_text())
                print(f'[skip] {args.case}/{rid} | end={rec["err_end"]:.4e} rmse={rec["err_rmse"]:.4e} flops={rec["flops_total_T"]:.4f}T', flush=True)
                continue
            cmd = [
                sys.executable, '-u', str(Path(__file__).resolve()),
                '--action', 'run', '--case', args.case, '--method', method,
                '--chi-f', str(cf), '--chi-b', str(cb), '--win-lags', str(w), '--bundle-rank', str(eff_br),
            ]
            if args.force:
                cmd.append('--force')
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                print(f'[FAIL rc={rc}] {args.case}/{rid}', flush=True)


if __name__ == '__main__':
    main()
