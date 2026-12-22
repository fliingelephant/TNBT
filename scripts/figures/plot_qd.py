"""Plot QD cost and peak scaling together, with C++ convergence in the appendix (Fig. 3, Fig. 7)."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np

from plot_qd_physics_v2 import BLUE, DATA, FIG_DIR, GREEN, RED, STYLE, draw_peaks


def resolve_qd_dir(data_dir: Path | None) -> Path:
    candidates = []
    if data_dir is not None:
        candidates.extend([data_dir, data_dir / "qd_superradiance"])
    candidates.append(DATA)
    for cand in candidates:
        if (cand / "qd12_cost.tsv").is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not find qd12_cost.tsv in [{searched}].")


@mpl.rc_context(STYLE)
def plot_qd(data_dir: Path | None = None, out_dir: Path = FIG_DIR):
    qd_dir = resolve_qd_dir(data_dir)
    with (qd_dir / "qd12_cost.tsv").open() as f:
        costs = list(csv.DictReader(f, delimiter="\t"))
    t, comb, published, reference, tight = np.genfromtxt(
        qd_dir / "qd12_waveform.tsv", delimiter="\t", skip_header=1, unpack=True
    )
    # All four signals already use the same ideal Dicke peak as their scale.
    residuals = 100 * (np.array([published, reference, tight]) - comb)
    uncertainty = np.max(np.abs(residuals[1]))

    fig, (cost, peaks) = plt.subplots(1, 2, figsize=(7.17, 2.85))
    fig.subplots_adjust(left=.072, right=.986, top=.88, bottom=.165, wspace=.25)
    cost.set_title(r"(a)  Waveform accuracy at $N=12$", fontsize=9.1, loc="left", pad=6.2)
    peaks.set_title("(b)  Peak emission", fontsize=9.1, loc="left", pad=6.2)
    cost.grid(which="major", color="#e0e6ec", lw=.46)
    cost.set_axisbelow(True)
    legend = dict(frameon=True, edgecolor="none", facecolor="white", framealpha=.92,
                  handlelength=2.25, handletextpad=.5, labelspacing=.25, borderpad=.42)

    cost.set(xscale="log", yscale="log", xlim=(.12, 8100), ylim=(.075, 900),
             xlabel="Total compute (TFLOPs)", ylabel="Max. waveform error (%)")
    cost.set_xticks([1, 10, 100, 1000])
    cost.set_yticks([.1, 1, 10, 100])
    cost.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    cost.yaxis.set_minor_formatter(NullFormatter())
    cost.axhspan(.01, uncertainty, fc="#eef0f3", lw=0, zorder=.5)
    cost.axhline(1., ls=(0, (3, 2)), lw=.82, color="#727c89")
    crossings = {}
    for name, label, color, marker, style in [
        ("Official C++", "Official C++ CCTEMPO", GREEN, "D", "-."),
        ("Comb (SVD)", "Comb (SVD)", "#548bd2", "o", "--"),
        ("Comb (TNBT)", "Comb (TNBT)", BLUE, "o", "-"),
    ]:
        points = sorted((float(r["tf"]), 100 * float(r["error"])) for r in costs if r["method"] == name)
        x, y = np.array(points).T
        keep = y < np.r_[np.inf, np.minimum.accumulate(y[:-1])]
        hollow = style == "--"
        cost.plot(x[keep], y[keep], color=color, ls=style, lw=1.4, marker=marker, ms=4.35,
                  mfc="white" if hollow else color, mec=color if hollow else "white",
                  mew=1.05 if hollow else .44, label=label)
        if np.any(y <= 1):
            crossings[name] = x[y <= 1][0]
    cost.legend(loc="upper right", **legend)
    low, high = crossings["Comb (TNBT)"], crossings["Official C++"]
    cost.annotate("", xy=(high, .785), xytext=(low, .785),
                  arrowprops=dict(arrowstyle="<->", lw=.95, color=BLUE, mutation_scale=8))
    cost.text(np.sqrt(low*high), .57, f"{high/low:.0f}×", color=BLUE, ha="center", va="top", fontsize=8.5)
    draw_peaks(peaks, qd_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_qd_pareto.pdf", metadata={"CreationDate": None})
    fig.savefig(out_dir / "fig_qd_pareto.png", dpi=300)
    plt.close(fig)

    fig, diff = plt.subplots(figsize=(3.5, 2.32))
    fig.subplots_adjust(left=.163, right=.972, top=.973, bottom=.192)
    diff.set_axisbelow(True)
    diff.grid(which="major", color="#e0e6ec", lw=.46)
    diff.set(xlim=(0, 28), ylim=(-.65, 1.96), xlabel="Time (ps)",
             ylabel=r"$(I_{\mathrm{C++}}-I_{\mathrm{Comb}})/I_D$ (%)")
    diff.set_xticks(np.arange(0, 29, 4))
    diff.set_yticks([-.5, 0, .5, 1, 1.5])
    diff.axhline(0, color="#838d9d", lw=.7)
    diff.plot(t, residuals[0], color=RED, lw=1.55, label=r"$0.01$ ps, $10^{-7}$ (SI)")
    diff.plot(t, residuals[1], color=GREEN, lw=1.55, label=r"$0.025$ ps, $10^{-8}$")
    diff.plot(t, residuals[2], color=BLUE, lw=1.1, ls="--", marker=".", ms=3.1,
              markevery=2, label=r"$0.01$ ps, $10^{-9}$")
    diff.legend(loc="upper left", title=r"$\Delta t$, threshold", title_fontsize=7.2,
                alignment="left", **legend)
    peak = np.argmax(residuals[0])
    diff.scatter(t[peak], residuals[0, peak], s=14, color=RED, zorder=4, ec="white", lw=.4)
    diff.text(t[peak] + .8, 1.712, f"{residuals[0, peak]:+.2f}%", ha="right", color=RED, fontsize=8)
    diff.text(26.5, .242, f"{residuals[1].max():+.2f}%", color=GREEN, ha="right", fontsize=8)
    fig.savefig(out_dir / "fig_qd_convergence.pdf", metadata={"CreationDate": None})
    fig.savefig(out_dir / "fig_qd_convergence.png", dpi=300)
    plt.close(fig)
    print(f"[plot_qd] Saved {out_dir / 'fig_qd_pareto.pdf'} and {out_dir / 'fig_qd_convergence.pdf'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=None,
                   help="Path to unpacked Zenodo tnbt_paper_data/ or its qd_superradiance/ subdirectory.")
    p.add_argument("--out-dir", type=Path, default=FIG_DIR)
    args = p.parse_args()
    plot_qd(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
