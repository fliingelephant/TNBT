"""14-site LHCII monomer @ 300 K benchmark (Runeson 2025 / Müh-Madjet-Renger).

Uses the exact 14x14 excitonic Hamiltonian (LHCII-HS.dat), 10 intramolecular
vibrational modes (LHCII-specden.dat, lambda_intra = 178.5 cm^-1, T = 300 K),
and the Renger-Marcus B777 low-frequency continuum (S0 = 0.5, w1 = 0.56 cm^-1,
w2 = 1.94 cm^-1, s1 = 0.8, s2 = 0.5, lambda_low = 39.27 cm^-1) represented by
recurrence-free non-uniform sinh-grid NNLS damped pseudomodes.

Chl a sites (energies 0..160 cm^-1): [1, 2, 3, 9, 10, 11, 12, 13]
Chl b sites (energies 425..685 cm^-1): [0, 4, 5, 6, 7, 8]
Initial state: localized excitation on site 8 (Chl b609, 685 cm^-1), matching
Runeson et al. lhc2.in (-init 8). Note that Runeson's published LHC2-Pa-*.dat
curves average over Gaussian static disorder (sigma = 120 cm^-1); by default
this script simulates the disorder-free canonical Hamiltonian (pass
--disorder-seed >= 0 to sample a single static-disorder realization).
"""
import argparse
import json
import math
import resource
import sys
import time
import zipfile
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import nnls

jax.config.update('jax_enable_x64', True)

try:
    from bench import flops
    flops.install()
except ImportError:
    flops = None

import tnbt

CM_TO_RAD_FS = 1.8836515661233488e-4
KB_CM_PER_K = 0.6950348
CHLA_IDX = np.array([1, 2, 3, 9, 10, 11, 12, 13], dtype=int)
CHLB_IDX = np.array([0, 4, 5, 6, 7, 8], dtype=int)
DEFAULT_ZIP = str(Path(__file__).resolve().parent.parent / 'lh2_24' / 'data' / 'runeson_code.zip')


def max_rss_mb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == 'darwin' else rss / 1024.0


def _b777_jw(w):
    s0, w1, w2, s1, s2 = 0.5, 0.56, 1.94, 0.8, 0.5
    f7 = 2.0 * math.factorial(7)
    t1 = s1 / (f7 * w1**4) * (w**3) * np.exp(-np.sqrt(w / w1))
    t2 = s2 / (f7 * w2**4) * (w**3) * np.exp(-np.sqrt(w / w2))
    return s0 / (s1 + s2) * (t1 + t2)


def fit_b777_thermal(temp_k=300.0, t_max=2000.0, alpha_cap=1.0):
    """Strictly CPTP positive-frequency thermal NNLS fit of B777 BCF (T = temp_k)."""
    ws = np.linspace(-2000.0, 2000.0, 40001)
    kT = KB_CM_PER_K * temp_k
    x = ws / kT
    sw = np.where(
        np.abs(x) < 1e-6,
        0.0,
        (ws**2) * _b777_jw(np.abs(ws)) * np.sign(ws) / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
    )
    t_fit = max(float(t_max), 4000.0)
    ts = np.unique(np.concatenate([
        np.linspace(0.0, 200.0, 101),
        np.linspace(200.0, 1000.0, 161),
        np.linspace(1000.0, t_fit, 201),
    ]))
    t_rad = ts * CM_TO_RAD_FS
    c_ex = np.trapezoid(sw[:, None] * np.exp(-1j * ws[:, None] * t_rad[None, :]), ws, axis=0)

    u = np.linspace(0.05, 4.0, 60)
    wg = 25.0 * np.sinh(u)
    gg = np.maximum(8.0, 1.3 * np.gradient(wg))
    coth = 1.0 / np.tanh(wg / (2.0 * kT))
    phi = np.exp(-0.5 * gg[None, :] * t_rad[:, None]) * (
        coth[None, :] * np.cos(wg[None, :] * t_rad[:, None]) - 1j * np.sin(wg[None, :] * t_rad[:, None])
    )
    wt = 1.0 + 0.5 * (ts / t_fit)
    a_fit, _ = nnls(
        np.vstack([phi.real * wt[:, None], phi.imag * wt[:, None]]) / abs(c_ex[0]),
        np.concatenate([c_ex.real * wt, c_ex.imag * wt]) / abs(c_ex[0]),
    )
    nz = a_fit > 0.5
    wf, gf, af = wg[nz], gg[nz], a_fit[nz]

    w_s, g_s, hr_s = [], [], []
    for wk, gk, ak in zip(wf, gf, af):
        hrk = ak / (wk * wk)
        nth = 1.0 / np.expm1(wk / kT)
        pa = np.sqrt(2.0 * hrk * (nth + 1.0)) * wk / np.hypot(wk, 0.5 * gk)
        k = max(1, int(np.ceil((pa / alpha_cap) ** 2)))
        for _ in range(k):
            w_s.append(wk)
            g_s.append(gk)
            hr_s.append(hrk / k)
    w_s, g_s, hr_s = np.asarray(w_s), np.asarray(g_s), np.asarray(hr_s)

    c_fit = np.sum(
        (w_s[:, None] ** 2 * hr_s[:, None])
        * np.exp(-0.5 * g_s[:, None] * t_rad[None, :])
        * ((1.0 / np.tanh(w_s[:, None] / (2.0 * kT))) * np.cos(w_s[:, None] * t_rad[None, :])
           - 1j * np.sin(w_s[:, None] * t_rad[None, :])),
        axis=0,
    )
    diag = dict(
        n_b777=int(len(w_s)),
        max_err_rel=float(np.max(np.abs(c_fit - c_ex)) / abs(c_ex[0])),
        rel_l2=float(np.linalg.norm(c_fit - c_ex) / np.linalg.norm(c_ex)),
        lam_fit=float(-np.trapezoid(c_fit.imag, t_rad)),
        lam_exact=float(-np.trapezoid(c_ex.imag, t_rad)),
    )
    return w_s, g_s, hr_s, np.full_like(w_s, temp_k), diag


def load_lhc2_case(zip_path=DEFAULT_ZIP, t_max=2000.0, dt_out=4.0, temp_k=300.0,
                   include_high=True, intra_gamma=0.0, disorder_seed=-1, init_site=8):
    with zipfile.ZipFile(zip_path) as zf:
        h = np.loadtxt(zf.open('code/input/LHCII-HS.dat'), dtype=np.float64)
        sd = np.loadtxt(zf.open('code/input/LHCII-specden.dat'), dtype=np.float64)
    if disorder_seed >= 0:
        rng = np.random.default_rng(disorder_seed)
        h = h.copy()
        h[np.diag_indices_from(h)] += rng.normal(0.0, 120.0, size=h.shape[0])

    w_low, g_low, hr_low, t_low, fit_diag = fit_b777_thermal(temp_k=temp_k, t_max=t_max)
    if include_high:
        w_in, hr_in = [], []
        for wk, hrk in zip(sd[:, 0], sd[:, 1]):
            nth = 1.0 / np.expm1(wk / (KB_CM_PER_K * temp_k))
            peak_a = 2.0 * np.sqrt(hrk * (nth + 1.0))
            k = max(1, int(np.ceil((peak_a / 1.0) ** 2)))
            for _ in range(k):
                w_in.append(wk)
                hr_in.append(hrk / k)
        w_intra = np.asarray(w_in, dtype=np.float64)
        hr_intra = np.asarray(hr_in, dtype=np.float64)
        freq = np.concatenate([w_low, w_intra])
        rate = np.concatenate([g_low, np.full_like(w_intra, intra_gamma)])
        hr = np.concatenate([hr_low, hr_intra])
        temp = np.concatenate([t_low, np.full_like(w_intra, temp_k)])
    else:
        freq, rate, hr, temp = w_low, g_low, hr_low, t_low

    bath = dict(freq=freq, rate=rate, hr=hr, temp=temp)
    rho0 = np.zeros((14, 14), dtype=np.complex128)
    rho0[init_site, init_site] = 1.0
    case = dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=dt_out, t_max=t_max)

    evals, evecs = np.linalg.eigh(h)
    boltz = np.exp(-(evals - evals[0]) / (KB_CM_PER_K * temp_k))
    boltz /= boltz.sum()
    p_bare = (evecs ** 2) @ boltz
    fit_diag['pa_bare_eq'] = float(p_bare[CHLA_IDX].sum())
    fit_diag['n_total'] = int(len(freq))
    return case, fit_diag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', default=DEFAULT_ZIP)
    parser.add_argument('--t-max', type=float, default=2000.0)
    parser.add_argument('--dt-out', type=float, default=4.0)
    parser.add_argument('--step-fs', type=float, default=4.0)
    parser.add_argument('--degree', type=int, default=6)
    parser.add_argument('--arm-rank', type=int, default=8)
    parser.add_argument('--back-rank', type=int, default=12)
    parser.add_argument('--metric', default='full', choices=['plain', 'local', 'full'])
    parser.add_argument('--backbone-bt', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--dual-guide', action='store_true')
    parser.add_argument('--max-lags', type=int, default=50)
    parser.add_argument('--no-high', action='store_true')
    parser.add_argument('--intra-gamma', type=float, default=0.0)
    parser.add_argument('--disorder-seed', type=int, default=-1)
    parser.add_argument('--init-site', type=int, default=8)
    parser.add_argument('--save', default='')
    args = parser.parse_args()

    case, diag = load_lhc2_case(
        args.zip, t_max=args.t_max, dt_out=args.dt_out,
        include_high=(not args.no_high), intra_gamma=args.intra_gamma,
        disorder_seed=args.disorder_seed, init_site=args.init_site,
    )
    print(
        f'LHCII 14-site @ 300 K ({diag["n_total"]} modes/site = {diag["n_b777"]} B777 '
        f'[max_err={diag["max_err_rel"]:.3%}, lam={diag["lam_fit"]:.2f}/{diag["lam_exact"]:.2f}] '
        f'+ {diag["n_total"] - diag["n_b777"]} intra | Pa_bare_eq={diag["pa_bare_eq"]:.4f} | '
        f'disorder={args.disorder_seed} | t_max={args.t_max:.0f} fs, dt={args.step_fs}, '
        f'arm={args.arm_rank}, back={args.back_rank}, metric={args.metric}, backbone_bt={args.backbone_bt})',
        flush=True,
    )

    if flops is not None:
        flops.TOTAL[0] = 0.0
    t0 = time.perf_counter()
    times_list, rhos_list = [], []
    out_path = Path(args.save) if args.save else None
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(t_fs, rho):
        rho_np = np.asarray(rho)
        times_list.append(float(t_fs))
        rhos_list.append(rho_np)
        if t_fs > 0.0 and abs(t_fs % 500.0) < 1e-6:
            pops_t = np.diagonal(rho_np).real
            elapsed = time.perf_counter() - t0
            print(
                f'  [progress] t={t_fs:6.1f} fs ({elapsed/60:.1f}m): '
                f'Pa={pops_t[CHLA_IDX].sum():.4f}, Pb={pops_t[CHLB_IDX].sum():.4f}, '
                f'tr_err={abs(pops_t.sum()-1.0):.2e}',
                flush=True,
            )
            if out_path is not None and abs(t_fs % 1000.0) < 1e-6 and t_fs < args.t_max:
                r_arr = np.stack(rhos_list)
                p_arr = np.diagonal(r_arr, axis1=1, axis2=2).real
                np.savez(
                    out_path,
                    times=np.asarray(times_list, dtype=np.float64),
                    rhos=r_arr,
                    pops=p_arr,
                    pa=p_arr[:, CHLA_IDX].sum(axis=1),
                    pb=p_arr[:, CHLB_IDX].sum(axis=1),
                    flops_T=(flops.TOTAL[0] / 1e12) if flops is not None else float('nan'),
                    wall=elapsed,
                    info=json.dumps({'checkpoint_fs': float(t_fs), 'fit_diag': diag}),
                )

    info = tnbt.solve(
        case,
        emit=emit,
        step_fs=args.step_fs,
        degree=args.degree,
        arm_rank=args.arm_rank,
        back_rank=args.back_rank,
        metric=args.metric,
        backbone_bt=args.backbone_bt,
        max_lags=args.max_lags,
        dual_guide=args.dual_guide,
    )
    times = np.asarray(times_list, dtype=np.float64)
    rhos = np.stack(rhos_list)
    wall = time.perf_counter() - t0
    flops_t = (flops.TOTAL[0] / 1e12) if flops is not None else float('nan')
    rss_mb = max_rss_mb()

    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    pa = pops[:, CHLA_IDX].sum(axis=1)
    pb = pops[:, CHLB_IDX].sum(axis=1)
    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    herm_err = float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2))))
    print(
        f'Done in {wall:.1f} s | flops={flops_t:.3f} T | rss={rss_mb:.0f} MB | '
        f'tr_err={tr_err:.2e} | herm_err={herm_err:.2e} | lags={info.get("lags_used")}',
        flush=True,
    )
    marks = {}
    for t_mark in (0, 250, 500, 1000, 1500, 2000, 3000, 4000):
        idx = int(round(t_mark / case['dt_out']))
        if idx < len(times):
            marks[str(t_mark)] = float(pa[idx])
            print(f'  t={times[idx]:6.1f} fs: Pa={pa[idx]:.4f}, Pb={pb[idx]:.4f}', flush=True)
    if out_path is not None:
        meta = dict(
            args=vars(args),
            fit_diag=diag,
            flops_T=flops_t,
            wall=wall,
            max_rss_mb=rss_mb,
            tr_err=tr_err,
            herm_err=herm_err,
            pa_marks=marks,
            info=info,
        )
        np.savez(
            out_path,
            times=times,
            rhos=rhos,
            pops=pops,
            pa=pa,
            pb=pb,
            flops_T=flops_t,
            wall=wall,
            max_rss_mb=rss_mb,
            info=json.dumps(meta),
        )
        out_path.with_suffix('.json').write_text(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
