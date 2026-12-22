"""Analyze and plot matched-FLOPs Pareto frontiers for time-summed vs terminal-time TNBT (Fig. 6).

Accepts ``--data-dir`` pointing to the unpacked Zenodo archive (``tnbt_paper_data/`` or its
``cumulative_vs_terminal/`` subdirectory) or defaults to ``benchmarks/sum_vs_endpoint/results``.
"""
import argparse
import json
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = REPO_ROOT / 'benchmarks' / 'sum_vs_endpoint' / 'results'
DAMPF_REF = REPO_ROOT / 'benchmarks' / 'fmo7' / 'reference_data' / 'dampf_site_density_77K.npz'

INK = '#20252b'
AXIS = '#272d36'
GRID = '#e0e6ec'

STYLE = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'font.size': 8.0,
    'axes.linewidth': 0.75,
    'axes.edgecolor': AXIS,
    'axes.labelcolor': INK,
    'text.color': INK,
    'axes.labelsize': 8.5,
    'xtick.color': AXIS,
    'ytick.color': AXIS,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'xtick.major.width': 0.72,
    'ytick.major.width': 0.72,
    'xtick.minor.width': 0.5,
    'ytick.minor.width': 0.5,
    'xtick.top': True,
    'ytick.right': True,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'legend.fontsize': 7.4,
}

CASE_TITLES = {
    'fmo7_77K': r'FMO-7 ($77\ \mathrm{K}$, Site 3)',
    'xyz_jin_L32': r'Driven–dissipative XYZ ($L = 32$, $\sigma_{16}^z$)',
    'xxz_prosen_L32': r'Boundary-driven XXZ ($L = 32$, $\sigma_1^z$)',
    'xxz_prosen_cur_L32': r'Boundary-driven XXZ ($L = 32$, $J_{1,2}$)',
    'ising_bch_L24': r'Unitary chaotic Ising ($L = 24$, $\sigma_{12}^z$)',
}

STYLES = {
    'sum': dict(
        label='Time-summed TNBT', color='#1d4e89', marker='o', ls='-', lw=1.55, ms=4.5,
        mfc='#1d4e89', mec='white', mew=0.45, zorder=5,
    ),
    'dynamic_end': dict(
        label='Terminal-time TNBT (per-step)', color='#b81424', marker='v', ls='-.', lw=1.3, ms=4.3,
        mfc='#b81424', mec='white', mew=0.4, zorder=4,
    ),
    'static_end': dict(
        label='Terminal-time TNBT (static)', color='#c97a16', marker='^', ls='-.', lw=1.25, ms=4.3,
        mfc='white', mec='#c97a16', mew=1.0, zorder=3,
    ),
    'svd': dict(
        label='Unweighted SVD', color='#548bd2', marker='o', ls='--', lw=1.35, ms=4.3,
        mfc='white', mec='#548bd2', mew=1.05, zorder=2,
    ),
    'direct_bwd': dict(
        label='Direct backward evolution', color='#6e7681', marker='D', ls=':', lw=1.2, ms=3.7,
        mfc='white', mec='#6e7681', mew=0.95, zorder=1,
    ),
}


def resolve_data_dir(data_dir: Path | None, cases: list[str]) -> Path:
    candidates = []
    if data_dir is not None:
        candidates.extend([data_dir, data_dir / 'cumulative_vs_terminal'])
    candidates.extend([
        DEFAULT_RESULTS,
        REPO_ROOT / 'output' / 'tnbt_paper_data' / 'cumulative_vs_terminal',
    ])
    for cand in candidates:
        if all((cand / c / 'runs').is_dir() for c in cases):
            return cand
    searched = ', '.join(str(c) for c in candidates)
    raise FileNotFoundError(
        f'Could not find case runs for {cases} in [{searched}]. '
        'Pass --data-dir pointing to the unpacked Zenodo archive (or cumulative_vs_terminal/).'
    )


def load_reference(data_root: Path, case_name: str) -> np.ndarray | None:
    local_ref = data_root / case_name / 'ref.npz'
    if local_ref.is_file():
        with np.load(local_ref) as data:
            if 'target' in data:
                return np.real(data['target'])
            if 'rho' in data:
                return np.real(data['rho'][:, 2, 2])
    if case_name == 'fmo7_77K' and DAMPF_REF.is_file():
        with np.load(DAMPF_REF) as data:
            rho = data['rhotel_BD_35_dt_0.5_NB_10']
            y = np.real(rho[:, 2, 2]).copy()
            tr0 = float(np.trace(rho[0]).real)
            if abs(tr0 - 1.0) > 1e-3:
                y[0] /= tr0
            return y
    return None


def load_runs(data_root: Path, case_name: str):
    case_dir = data_root / case_name
    y_ref = load_reference(data_root, case_name)
    runs = []
    best_id_cb = -1
    id_end = None
    for p in sorted((case_dir / 'runs').glob('*.json')):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        fl = float(d.get('flops_total_T', np.nan))
        pred = d.get('pred')
        if pred is not None and y_ref is not None:
            pred = np.asarray(pred, dtype=float)
            if len(pred) == len(y_ref):
                diff = np.abs(pred - y_ref)
                err_end = float(diff[-1])
                err_rmse = float(np.sqrt(np.mean(diff ** 2)))
            elif len(pred) > 1 and (len(y_ref) - 1) % (len(pred) - 1) == 0:
                stride = (len(y_ref) - 1) // (len(pred) - 1)
                diff = np.abs(pred - y_ref[::stride])
                err_end = float(diff[-1])
                err_rmse = float(np.sqrt(np.mean(diff ** 2)))
            else:
                err_end = float(d.get('err_end', np.nan))
                err_rmse = float(d.get('err_rmse', np.nan))
        else:
            err_end = float(d.get('err_end', np.nan))
            err_rmse = float(d.get('err_rmse', np.nan))
        if not (np.isfinite(fl) and np.isfinite(err_end) and np.isfinite(err_rmse)):
            continue
        raw_m = d['method']
        m = 'sum' if raw_m in ('sum_full', 'sum_win') else raw_m
        rec = dict(d, group=m, err_end=err_end, err_rmse=err_rmse, flops_total_T=fl)
        runs.append(rec)
        # Select identity collapse from the highest computed backward rank (not ASCII filename order).
        if raw_m == 'direct_bwd' and 'id_frac_end' in d:
            cb = int(d.get('chi_b', 0))
            if cb >= best_id_cb:
                best_id_cb = cb
                id_end = float(d['id_frac_end'])
    return runs, id_end


def pareto_frontier(points):
    """Return lower Pareto frontier of `(flops, err, rec)` sorted by ascending flops."""
    pts = sorted(points, key=lambda x: (x[0], x[1]))
    front = []
    best = float('inf')
    for fl, err, rec in pts:
        if err < best:
            front.append((fl, err, rec))
            best = err
    return front


@mpl.rc_context(STYLE)
def plot_combined(cases, data_root: Path, out_pdf: Path, out_png: Path):
    nrows = len(cases)
    fig, axes = plt.subplots(nrows, 2, figsize=(7.17, 2.15 * nrows + 0.45))
    if nrows == 1:
        axes = np.asarray([axes])

    letters = 'abcdefghijkl'
    handles_all, labels_all = [], []

    for row_idx, case_name in enumerate(cases):
        runs, id_end = load_runs(data_root, case_name)
        by_m = {}
        for r in runs:
            by_m.setdefault(r['group'], []).append(r)

        if id_end is None:
            id_str = ''
        elif id_end < 1e-6:
            id_str = 'Identity collapse: 0%'
        elif id_end >= 0.9999:
            id_str = f'Identity collapse: {100.0 * id_end:.3f}%'
        elif id_end >= 0.999:
            id_str = f'Identity collapse: {100.0 * id_end:.2f}%'
        else:
            id_str = f'Identity collapse: {100.0 * id_end:.1f}%'

        for col_idx, (metric, ylabel) in enumerate((
            ('err_end', r'Final-time error $|E(t_f)|$'),
            ('err_rmse', r'Trajectory RMSE'),
        )):
            ax = axes[row_idx, col_idx]
            ax.set_axisbelow(True)
            ax.grid(which='major', color=GRID, lw=0.46)
            for m in ('sum', 'dynamic_end', 'static_end', 'svd', 'direct_bwd'):
                rs = by_m.get(m, [])
                if not rs:
                    continue
                st = STYLES[m]
                front = pareto_frontier([(r['flops_total_T'], max(r[metric], 1e-8), r) for r in rs])
                xs = [p[0] for p in front]
                ys = [p[1] for p in front]
                line, = ax.loglog(
                    xs, ys, label=st['label'], color=st['color'], marker=st['marker'],
                    linestyle=st['ls'], markersize=st['ms'], lw=st['lw'],
                    mfc=st['mfc'], mec=st['mec'], mew=st['mew'], zorder=st['zorder'],
                )
                if row_idx == 0 and col_idx == 0:
                    handles_all.append(line)
                    labels_all.append(st['label'])

            ax.set_ylabel(ylabel)
            if row_idx == nrows - 1:
                ax.set_xlabel('Total compute (TFLOPs)')

            lbl = letters[2 * row_idx + col_idx]
            ax.text(0.03, 0.07, f'({lbl})', transform=ax.transAxes, fontsize=8.5, color=INK)
            if col_idx == 0:
                ax.set_title(CASE_TITLES[case_name], fontsize=8.8, loc='left', pad=5.0, color=INK)
            else:
                ax.set_title(id_str, fontsize=7.8, loc='right', pad=5.0, color='#4b5563')

    fig.legend(
        handles_all, labels_all, loc='upper center', ncol=3, frameon=False,
        bbox_to_anchor=(0.5, 0.995), columnspacing=1.25, handlelength=2.2,
    )
    top_rect = 0.885 if nrows <= 2 else 0.945
    fig.tight_layout(rect=(0.0, 0.0, 1.0, top_rect), h_pad=0.95, w_pad=0.9)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, metadata={'CreationDate': None})
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f'[plot_sum_vs_endpoint] Saved {out_pdf} and {out_png}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=None,
                   help='Path to unpacked Zenodo tnbt_paper_data/ or cumulative_vs_terminal/.')
    p.add_argument('--cases', nargs='+', default=['fmo7_77K', 'xyz_jin_L32'])
    p.add_argument('--out-pdf', type=Path, default=REPO_ROOT / 'output' / 'figures' / 'fig_cumulative_vs_terminal.pdf')
    p.add_argument('--out-png', type=Path, default=REPO_ROOT / 'output' / 'figures' / 'fig_cumulative_vs_terminal.png')
    args = p.parse_args()
    data_root = resolve_data_dir(args.data_dir, args.cases)
    plot_combined(args.cases, data_root, args.out_pdf, args.out_png)


if __name__ == '__main__':
    main()
