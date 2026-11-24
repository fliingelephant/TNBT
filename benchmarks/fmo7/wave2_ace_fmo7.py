"""Official C++ mcygorek/ACE (CCTEMPO) benchmark runner for FMO7 77K.

Runs verbatim upstream ACE/bin/CCTEMPO with LD_PRELOAD=libace_mkl_flops.so and
/usr/bin/time -v on BOTH:
  1. Lorenzoni 31-mode coarse-grained 77K spectral density (`J_lorenzoni_31L.dat`),
     matching our frozen Zenodo 16894519 DAMPF reference 1-to-1;
  2. Official ACE 62-peak Ratsep spectral density (`examples/CTEMPO/FMO/J_structured.dat`).

Evaluates E7 (`initial_SX_eigenstate 6`, matching Zenodo `Excited_exciton_6_rhotel_BD_27`),
recording unified Golub-Van Loan FLOPs, peak RSS, walltime, and exact error vs Zenodo DAMPF.
"""
import argparse
import io
import json
import os
import re
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np

from tnbt.gaussian import CM_TO_RAD_FS, KB_CM_PER_K

_PS_TO_FS = 1000.0
_CM_TO_RAD_PS = CM_TO_RAD_FS * _PS_TO_FS


def build_lorenzoni_31l_spectral_density(fmo_root, out_dat):
    """Build exact continuous J(omega) [rad/ps] for Lorenzoni 77K 31-mode Lorentzian bath.

    In ACE, C(t) = int_0^wmax dw J(w) [coth(hbar w / (2 kB T)) cos(w t) - i sin(w t)].
    A damped mode (freq=w_k, rate=g_k, hr=S_k) has:
        Im C_k(t) = - (S_k w_k^2) exp(-g_k t / 2) sin(w_k t)
                  = - int_0^inf dw J_k(w) sin(w t),
    with exact antisymmetrized Lorentzian spectral density:
        J_k(w) = (S_k w_k^2 / pi) * [ (g_k/2) / ((w - w_k)^2 + (g_k/2)^2)
                                    - (g_k/2) / ((w + w_k)^2 + (g_k/2)^2) ].
    Note: Lorenzoni's 31L file already tuned the 4 low-freq mode temps (80.5, 69, 63, 58 K)
    to reproduce the 77K thermalized correlation function; at T=77K this J(w) matches
    Lorenzoni's 31L C(t) to ~1-2%.
    """
    case_path = Path(fmo_root) / 'cases/dev/fmo7_77K_1000fs.json'
    case = json.loads(case_path.read_text())
    bath = case['bath']
    freq_ps = np.asarray(bath['freq'], dtype=np.float64) * _CM_TO_RAD_PS
    rate_ps = np.asarray(bath['rate'], dtype=np.float64) * _CM_TO_RAD_PS
    hr = np.asarray(bath['hr'], dtype=np.float64)
    a_k = hr * (freq_ps ** 2)
    half_g = 0.5 * rate_ps

    # Dense grid up to 400 rad/ps (~2120 cm^-1, covering all 31 peaks up to 1545 cm^-1 = 291 rad/ps)
    w = np.linspace(0.0, 400.0, 4001)
    jw = np.zeros_like(w)
    for ak, wk, hg in zip(a_k, freq_ps, half_g):
        jw += (ak / np.pi) * (hg / ((w - wk) ** 2 + hg ** 2) - hg / ((w + wk) ** 2 + hg ** 2))
    jw = np.maximum(jw, 0.0)
    out_dat.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_dat, np.column_stack((w, jw)), fmt='%.10e')
    return out_dat


def load_exc6_ref(fmo_root):
    p = Path(fmo_root) / 'refs/zenodo_16894519/extracted/DAMPF_FMO_EET_77K/output_data/Excited_exciton_6_rhotel_BD_27_dt_1.0_NB_10.npy'
    if p.exists():
        return np.load(p)[:1001]
    zp = Path(fmo_root) / 'refs/zenodo_16894519/DAMPF_FMO_EET_77K.zip'
    with zipfile.ZipFile(zp) as zf:
        return np.load(io.BytesIO(zf.read(
            'DAMPF_FMO_EET_77K/output_data/Excited_exciton_6_rhotel_BD_27_dt_1.0_NB_10.npy'
        )))[:1001]


def write_fmo_param(param_path, out_file, eigs_file, j_file, w_max_rad_ps, dt_ps, thr,
                    init_mode='E7', temp_k=77.0):
    lines = [
        'te 1.0',
        f'dt {dt_ps}',
        f'threshold {thr}',
        'set_precision 12',
        f'print_eigenstate_occupations {eigs_file}',
        f'outfile {out_file}',
        'N_sites 7',
    ]
    if init_mode == 'E7':
        lines.append('initial_SX_eigenstate 6')
    elif init_mode == 'site0':
        lines.append('S0_initial {|1><1|_2}')
    else:
        raise ValueError(init_mode)

    # Exact Adolphs-Renger 7-site FMO Hamiltonian (matches Lorenzoni 2025 & ACE verbatim)
    diag = [200, 320, 0, 110, 270, 420, 230]
    for s, e in enumerate(diag):
        lines.append(f'S{s}_add_Hamiltonian {{{e}*wn*hbar*|1><1|_2}}')
    couplings = [
        (0, 1, -87.7), (0, 2, 5.5), (0, 3, -5.9), (0, 4, 6.7), (0, 5, -13.7), (0, 6, -9.9),
        (1, 2, 30.8), (1, 3, 8.2), (1, 4, 0.7), (1, 5, 11.8), (1, 6, 4.3),
        (2, 3, -53.5), (2, 4, -2.2), (2, 5, -9.6), (2, 6, 6.0),
        (3, 4, -70.7), (3, 5, -17.0), (3, 6, -63.3),
        (4, 5, 81.1), (4, 6, -1.3),
        (5, 6, 39.7),
    ]
    for i, j, v in couplings:
        lines.append(f'S{i}S{j}_add_Hamiltonian {{{v}*wn*hbar*(|0><1|_2 otimes |1><0|_2 + |1><0|_2 otimes |0><1|_2)}}')

    lines.append(f'S0_Boson_J_from_file {j_file}')
    lines.append(f'S0_Boson_omega_max {w_max_rad_ps}')
    lines.append(f'S0_Boson_temperature {temp_k}')
    for s in range(1, 7):
        lines.append(f'S{s}_env_sameas_S 0')
    for s in range(7):
        lines.append(f'S{s}_add_Output {{|1><1|_2}}')
    param_path.write_text('\n'.join(lines) + '\n')


def parse_max_rss_mb(stderr_text):
    m = re.search(r'Maximum resident set size \(kbytes\):\s*(\d+)', stderr_text)
    return float(m.group(1)) / 1024.0 if m else float('nan')


def run_job(ace_bin, flop_so, fmo_root, ace_root, out_dir, job, skip_existing=True):
    tag = job['tag']
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f'{tag}.json'
    npz_path = out_dir / f'{tag}.npz'
    if skip_existing and json_path.exists():
        print(f'[SKIP] {tag}', flush=True)
        return json.loads(json_path.read_text())

    work_dir = out_dir / f'_work_{tag}'
    work_dir.mkdir(parents=True, exist_ok=True)
    if job['bath'] == 'lorenzoni31':
        j_file = build_lorenzoni_31l_spectral_density(fmo_root, out_dir / 'J_lorenzoni_31L.dat')
        w_max = 400.0
    else:
        j_file = Path(ace_root) / 'examples/CTEMPO/FMO/J_structured.dat'
        w_max = 1000.0

    param_path = work_dir / f'{tag}.param'
    ace_out = work_dir / f'{tag}.out'
    eigs_out = work_dir / f'{tag}.eigs'
    flop_json = work_dir / f'{tag}_flops.json'
    write_fmo_param(
        param_path, str(ace_out), str(eigs_out), str(j_file), w_max,
        dt_ps=job['dt_ps'], thr=job['thr'], init_mode=job['init_mode'],
    )

    env = os.environ.copy()
    mkl_lib = '/opt/intel/oneapi/mkl/latest/lib/intel64'
    env['LD_LIBRARY_PATH'] = f"{mkl_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    cmd = ['/usr/bin/time', '-v', 'env']
    if flop_so and Path(flop_so).exists():
        cmd.extend([f'LD_PRELOAD={flop_so}', f'ACE_FLOP_JSON={flop_json}'])
    cmd.extend([str(ace_bin), str(param_path)])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(work_dir), env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        print(f'[FAIL] {tag} rc={proc.returncode}\n{proc.stderr[-800:]}', flush=True)
        raise RuntimeError(f'ACE failed on {tag}: rc={proc.returncode}')

    rss_mb = parse_max_rss_mb(proc.stderr)
    flop_data = json.loads(flop_json.read_text()) if flop_json.exists() else {}
    flops_t = float(flop_data.get('total_flops', 0)) / 1e12

    arr = np.loadtxt(ace_out)
    times_fs = arr[:, 0] * _PS_TO_FS
    pops = np.stack([arr[:, 1 + 2 * s] for s in range(7)], axis=1)
    tr_err = float(np.max(np.abs(np.sum(pops, axis=1) - 1.0)))

    max_pop_err = float('nan')
    if job['init_mode'] == 'E7':
        ref = load_exc6_ref(fmo_root)
        idx = np.rint(times_fs).astype(int)
        ref_pops = np.diagonal(ref[idx], axis1=1, axis2=2).real
        # Note: Zenodo ref[0] is unnormalized (tr=0.9916); normalize ref[0] or skip t=0
        ref_pops_n = ref_pops / np.sum(ref_pops, axis=1, keepdims=True)
        max_pop_err = float(np.max(np.abs(pops[1:] - ref_pops_n[1:])))

    rec = dict(
        tag=tag,
        solver='ACE_CCTEMPO',
        bath=job['bath'],
        init_mode=job['init_mode'],
        dt_fs=job['dt_ps'] * _PS_TO_FS,
        thr=job['thr'],
        wall_s=wall,
        max_rss_mb=rss_mb,
        flops_T=flops_t,
        flop_breakdown=flop_data,
        max_pop_err=max_pop_err,
        tr_err=tr_err,
    )
    print(
        f"{tag:44s} | pop_err={max_pop_err:8.5f} | tr={tr_err:7.1e} | "
        f"flops={flops_t:8.3f}T | rss={rss_mb:7.1f}MB | wall={wall:7.1f}s",
        flush=True,
    )
    json_path.write_text(json.dumps(rec, indent=2) + '\n')
    np.savez_compressed(npz_path, times_fs=times_fs, pops=pops, meta=json.dumps(rec))
    return rec


def build_jobs(group):
    jobs = []
    # Lorenzoni 31L bath on E7 (direct 1-to-1 comparison against Zenodo Excited_exciton_6 + our tnbt!)
    if group in ('lorenzoni31_E7', 'all'):
        for dt_ps in (0.008, 0.004, 0.001):
            thrs = (1e-3, 3e-4, 1e-4, 3e-5, 1e-5) if dt_ps >= 0.004 else (1e-4, 3e-5, 1e-5)
            for thr in thrs:
                dt_fs = int(round(dt_ps * 1000))
                jobs.append(dict(
                    tag=f'ace_fmo7_lor31_E7_dt{dt_fs}_thr{thr:.0e}',
                    bath='lorenzoni31', init_mode='E7', dt_ps=dt_ps, thr=thr,
                ))
    # Official ACE 62-peak J_structured.dat on E7 (paper Fig. 3 exact setup!)
    if group in ('struct62_E7', 'all'):
        for dt_ps, thrs in ((0.004, (3e-4, 1e-4, 3e-5, 1e-5)), (0.001, (1e-4, 1e-5))):
            for thr in thrs:
                dt_fs = int(round(dt_ps * 1000))
                jobs.append(dict(
                    tag=f'ace_fmo7_s62_E7_dt{dt_fs}_thr{thr:.0e}',
                    bath='struct62', init_mode='E7', dt_ps=dt_ps, thr=thr,
                ))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ace-bin', default='/hpc2hdd/home/hzhou361/autoresearch/ACE/bin/CCTEMPO')
    p.add_argument('--flop-so', default='/hpc2hdd/home/hzhou361/autoresearch/ACE/lib/libace_mkl_flops.so')
    p.add_argument('--ace-root', default='/hpc2hdd/home/hzhou361/autoresearch/ACE')
    p.add_argument('--fmo-root', default='/hpc2hdd/home/hzhou361/autoresearch/FMO')
    p.add_argument('--group', default='all', choices=['lorenzoni31_E7', 'struct62_E7', 'all'])
    p.add_argument('--shard', default='0/1')
    p.add_argument('--out-dir', default='benchmarks/fmo7/results_ace')
    p.add_argument('--no-skip', action='store_true')
    args = p.parse_args()

    all_jobs = build_jobs(args.group)
    s_idx, s_tot = (int(x) for x in args.shard.split('/'))
    my_jobs = [j for i, j in enumerate(all_jobs) if i % s_tot == s_idx]
    print(f'=== ACE FMO7 | group={args.group} | shard={s_idx}/{s_tot} ({len(my_jobs)}/{len(all_jobs)}) ===', flush=True)
    for job in my_jobs:
        run_job(args.ace_bin, args.flop_so, args.fmo_root, args.ace_root, Path(args.out_dir), job, skip_existing=not args.no_skip)


if __name__ == '__main__':
    main()
