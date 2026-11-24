"""24-site LH2 (B850 + B800 rings) @ 300 K benchmark (Runeson 2025 / Kundu-Makri 2022).

Uses the exact 24x24 excitonic Hamiltonian (LH2-HS.dat), 50 intramolecular
vibrational modes (LH2-specden.dat), and the Ohmic low-frequency continuum
(xi=0.4, omega_c=200 cm^-1, lambda=160 cm^-1) represented by T=0 positive/negative
frequency damped pseudomodes (split so every mode has bounded displacement).
"""
import argparse
import json
import time
import zipfile
from pathlib import Path

import jax
import numpy as np
from scipy.optimize import least_squares, nnls

jax.config.update('jax_enable_x64', True)

try:
    from bench import flops
    flops.install()
except ImportError:
    flops = None

import tnbt

CM_TO_RAD_FS = 1.8836515661233488e-4
KB_CM_PER_K = 0.6950348
DEFAULT_ZIP = str(Path(__file__).resolve().parent / 'data' / 'runeson_code.zip')


def fit_ohmic_pseudomodes(xi=0.4, wc=200.0, temp_k=300.0, n_modes=14, alpha_cap=1.3):
    """Fit Ohmic J(w) = 2*pi*xi*w*exp(-w/wc) BCF on [0, 1000] fs with T=0 damped modes."""
    ws = np.linspace(-2500.0, 4000.0, 32501)
    x = ws / (KB_CM_PER_K * temp_k)
    sw = np.where(
        np.abs(x) < 1e-6,
        2.0 * xi * KB_CM_PER_K * temp_k,
        2.0 * xi * ws * np.exp(-np.abs(ws) / wc) / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
    )
    ts = np.linspace(0.0, 1000.0, 501)
    c_ex = np.trapezoid(sw[:, None] * np.exp(-1j * ws[:, None] * CM_TO_RAD_FS * ts[None, :]), ws, axis=0)

    def resid(p):
        w, g, c2 = p[:n_modes], np.exp(p[n_modes:2 * n_modes]), np.exp(2.0 * p[2 * n_modes:])
        c_fit = np.sum(c2[:, None] * np.exp((-0.5 * g[:, None] - 1j * w[:, None]) * CM_TO_RAD_FS * ts[None, :]), axis=0)
        return np.concatenate([(c_fit.real - c_ex.real) / abs(c_ex[0]), (c_fit.imag - c_ex.imag) / abs(c_ex[0])])

    w0 = np.linspace(-400.0, 1000.0, n_modes)
    g0 = np.full(n_modes, 100.0)
    c0 = np.full(n_modes, 60.0)
    lb = np.concatenate([np.full(n_modes, -1200.0), np.log(np.full(n_modes, 20.0)), np.log(np.full(n_modes, 0.1))])
    ub = np.concatenate([np.full(n_modes, 2000.0), np.log(np.full(n_modes, 800.0)), np.log(np.full(n_modes, 1000.0))])
    res = least_squares(resid, np.concatenate([w0, np.log(g0), np.log(c0)]), bounds=(lb, ub), max_nfev=3000)

    w_fit, g_fit, c_fit = res.x[:n_modes], np.exp(res.x[n_modes:2 * n_modes]), np.exp(res.x[2 * n_modes:])
    w_s, g_s, c_s = [], [], []
    for wk, gk, ck in zip(w_fit, g_fit, c_fit):
        alpha = np.sqrt(2.0) * ck / np.hypot(wk, 0.5 * gk)
        k = max(1, int(np.ceil((alpha / alpha_cap) ** 2)))
        w_safe = wk if abs(wk) >= 1.0 else (1.0 if wk >= 0.0 else -1.0)
        for _ in range(k):
            w_s.append(w_safe)
            g_s.append(gk)
            c_s.append(ck / np.sqrt(k))
    w_s, g_s, c_s = np.asarray(w_s), np.asarray(g_s), np.asarray(c_s)
    return w_s, g_s, (c_s / w_s) ** 2, np.zeros_like(w_s)


def fit_ohmic_nnls(xi=0.4, wc=200.0, temp_k=300.0, t_max=1000.0, alpha_cap=1.8):
    """Recurrence-free non-uniform sinh-grid NNLS Ohmic fit (accurate out to 4+ ps)."""
    ws = np.linspace(-3000.0, 5000.0, 40001)
    kT = KB_CM_PER_K * temp_k
    x = ws / kT
    sw = np.where(
        np.abs(x) < 1e-6,
        2.0 * xi * kT,
        2.0 * xi * ws * np.exp(-np.abs(ws) / wc) / np.where(np.abs(x) < 1e-6, 1.0, 1.0 - np.exp(-x)),
    )
    t_fit = max(float(t_max), 2500.0)
    ts = np.unique(np.concatenate([
        np.linspace(0.0, 200.0, 101),
        np.linspace(200.0, 1000.0, 161),
        np.linspace(1000.0, t_fit, 151),
    ]))
    c_ex = np.trapezoid(sw[:, None] * np.exp(-1j * ws[:, None] * CM_TO_RAD_FS * ts[None, :]), ws, axis=0)

    u = np.linspace(-1.7, 3.0, 68)
    w_grid = 180.0 * np.sinh(u)
    w_grid[np.argmin(np.abs(w_grid))] = 0.0
    g_grid = np.maximum(35.0, 1.1 * np.gradient(w_grid))
    w_grid = np.concatenate([[0.0], w_grid])
    g_grid = np.concatenate([[12.0], g_grid])

    phi = np.exp((-0.5 * g_grid[None, :] - 1j * w_grid[None, :]) * CM_TO_RAD_FS * ts[:, None])
    wt = 1.0 + 3.0 * (ts / t_fit)
    c2, _ = nnls(
        np.vstack([phi.real * wt[:, None], phi.imag * wt[:, None]]) / abs(c_ex[0]),
        np.concatenate([c_ex.real * wt, c_ex.imag * wt]) / abs(c_ex[0]),
    )
    nz = c2 > 5.0
    w_f, g_f, c2_f = w_grid[nz], g_grid[nz], c2[nz]

    t_chk = np.linspace(0.0, max(float(t_max), 4000.0) * CM_TO_RAD_FS, 100)[None, :]
    w_s, g_s, c_s = [], [], []
    for wk, gk, ck2 in zip(w_f, g_f, c2_f):
        if abs(wk) < 1.0:
            for sign in (+1.0, -1.0):
                ws_ = 0.1 * sign
                pole = -0.5 * gk + 1j * ws_
                im = np.max(np.abs(np.expm1(pole * t_chk) / pole))
                k = max(1, int(np.ceil((np.sqrt(2.0 * 0.5 * ck2) * im / alpha_cap) ** 2)))
                for _ in range(k):
                    w_s.append(ws_)
                    g_s.append(gk)
                    c_s.append(np.sqrt(0.5 * ck2 / k))
        else:
            pole = -0.5 * gk + 1j * wk
            im = np.max(np.abs(np.expm1(pole * t_chk) / pole))
            k = max(1, int(np.ceil((np.sqrt(2.0 * ck2) * im / alpha_cap) ** 2)))
            for _ in range(k):
                w_s.append(wk)
                g_s.append(gk)
                c_s.append(np.sqrt(ck2 / k))
    w_s, g_s, c_s = np.asarray(w_s), np.asarray(g_s), np.asarray(c_s)
    return w_s, g_s, (c_s / w_s) ** 2, np.zeros_like(w_s)


def load_lh2_case(zip_path=DEFAULT_ZIP, t_max=1000.0, dt_out=4.0, temp_k=300.0,
                  n_ohmic=14, ohmic_fit='lsq', intra_gamma=0.0):
    with zipfile.ZipFile(zip_path) as zf:
        h = np.loadtxt(zf.open('code/input/LH2-HS.dat'), dtype=np.float64)
        sd = np.loadtxt(zf.open('code/input/LH2-specden.dat'), dtype=np.float64)
    w_intra = sd[:, 0]
    hr_intra = sd[:, 1] / 1000.0
    if ohmic_fit == 'nnls':
        w_ohm, g_ohm, hr_ohm, t_ohm = fit_ohmic_nnls(temp_k=temp_k, t_max=t_max)
    else:
        w_ohm, g_ohm, hr_ohm, t_ohm = fit_ohmic_pseudomodes(temp_k=temp_k, n_modes=n_ohmic)

    freq = np.concatenate([w_ohm, w_intra])
    rate = np.concatenate([g_ohm, np.full_like(w_intra, intra_gamma)])
    hr = np.concatenate([hr_ohm, hr_intra])
    temp = np.concatenate([t_ohm, np.full_like(w_intra, temp_k)])
    bath = dict(freq=freq, rate=rate, hr=hr, temp=temp)

    rho0 = np.zeros((24, 24), dtype=np.complex128)
    rho0[16, 16] = 1.0  # First B800 chromophore (matches Runeson lh2.in -init 16)
    return dict(hamiltonian=h, rho0=rho0, bath=bath, dt_out=dt_out, t_max=t_max)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', default=DEFAULT_ZIP)
    parser.add_argument('--t-max', type=float, default=1000.0)
    parser.add_argument('--step-fs', type=float, default=4.0)
    parser.add_argument('--arm-rank', type=int, default=8)
    parser.add_argument('--back-rank', type=int, default=12)
    parser.add_argument('--metric', default='full', choices=['plain', 'local', 'full'])
    parser.add_argument('--backbone-bt', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--max-lags', type=int, default=40)
    parser.add_argument('--ohmic-fit', default='lsq', choices=['lsq', 'nnls'])
    parser.add_argument('--intra-gamma', type=float, default=0.0)
    parser.add_argument('--save', default='')
    args = parser.parse_args()

    case = load_lh2_case(args.zip, t_max=args.t_max, ohmic_fit=args.ohmic_fit, intra_gamma=args.intra_gamma)
    print(f'LH2 24-site @ 300 K ({len(case["bath"]["freq"])} modes/site, ohmic={args.ohmic_fit}, '
          f'intra_g={args.intra_gamma}, t_max={args.t_max:.0f} fs, dt={args.step_fs}, '
          f'arm={args.arm_rank}, back={args.back_rank}, metric={args.metric}, backbone_bt={args.backbone_bt})',
          flush=True)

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
            print(f'  [progress] t={t_fs:6.1f} fs ({elapsed/60:.1f}m): '
                  f'P(B850)={pops_t[:16].sum():.4f}, P(B800)={pops_t[16:].sum():.4f}, '
                  f'tr_err={abs(pops_t.sum()-1.0):.2e}', flush=True)
            if out_path is not None and abs(t_fs % 1000.0) < 1e-6 and t_fs < args.t_max:
                r_arr = np.stack(rhos_list)
                p_arr = np.diagonal(r_arr, axis1=1, axis2=2).real
                np.savez(out_path, times=np.asarray(times_list, dtype=np.float64), rhos=r_arr,
                         b850=p_arr[:, :16].sum(axis=1), b800=p_arr[:, 16:].sum(axis=1),
                         flops_T=(flops.TOTAL[0] / 1e12) if flops is not None else float('nan'),
                         wall=elapsed, info=json.dumps({'checkpoint_fs': float(t_fs)}))

    info = tnbt.solve(
        case,
        emit=emit,
        step_fs=args.step_fs,
        arm_rank=args.arm_rank,
        back_rank=args.back_rank,
        metric=args.metric,
        backbone_bt=args.backbone_bt,
        max_lags=args.max_lags,
    )
    times = np.asarray(times_list, dtype=np.float64)
    rhos = np.stack(rhos_list)
    wall = time.perf_counter() - t0
    flops_t = (flops.TOTAL[0] / 1e12) if flops is not None else float('nan')

    pops = np.diagonal(rhos, axis1=1, axis2=2).real
    b850 = pops[:, :16].sum(axis=1)
    b800 = pops[:, 16:].sum(axis=1)
    tr_err = float(np.max(np.abs(pops.sum(axis=1) - 1.0)))
    herm_err = float(np.max(np.abs(rhos - np.swapaxes(rhos.conj(), 1, 2))))
    print(f'Done in {wall:.1f} s | flops={flops_t:.3f} T | tr_err={tr_err:.2e} | '
          f'herm_err={herm_err:.2e} | lags={info.get("lags_used")}', flush=True)
    for t_mark in (0, 500, 1000, 1500, 2000, 2500, 3000, 3500, int(args.t_max)):
        idx = int(round(t_mark / case['dt_out']))
        if idx < len(times):
            print(f'  t={times[idx]:6.1f} fs: P(B850)={b850[idx]:.4f}, P(B800)={b800[idx]:.4f}', flush=True)
    if out_path is not None:
        np.savez(out_path, times=times, rhos=rhos, b850=b850, b800=b800,
                 flops_T=flops_t, wall=wall, info=json.dumps(info))


if __name__ == '__main__':
    main()
