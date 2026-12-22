"""Peak emission versus array size for the right panel of the QD figure."""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "benchmarks/qd_superradiance/data"
FIG_DIR = REPO / "output/figures"

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "pdf.fonttype": 42, "font.size": 8,
    "axes.linewidth": .65, "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.labelsize": 7.4, "ytick.labelsize": 7.4, "axes.labelsize": 8.5, "legend.fontsize": 7,
    "axes.labelcolor": "#20252b", "text.color": "#20252b", "axes.edgecolor": "#272d36",
    "xtick.color": "#262d35", "ytick.color": "#262d35",
}
GREEN, RED, BLUE = "#287d70", "#b81126", "#174d89"


def draw_peaks(ax, data_dir: Path = DATA):
    data = np.genfromtxt(data_dir / "qd_peak_ratios.tsv", delimiter="\t", skip_header=1,
                         usecols=(0, 1, 4, 5, 6))
    ax.set(xlim=(2, 42), ylim=(.842, 1.015), xlabel=r"Number of emitters  $N$",
           ylabel=r"Peak intensity  $I^*/I_D$")
    ax.set_xticks([4, 8, 12, 16, 20, 24, 32, 40])
    ax.set_yticks([.85, .88, .91, .94, .97, 1.])
    ax.set_axisbelow(True)
    ax.grid(lw=.44, color="#e3e8ee")
    ax.axhline(1., ls="--", color="#737d88", lw=.8)
    ax.axvline(20, ls=(0, (2, 2)), color="#828c96", lw=.8)
    ax.text(20.8, .988, "Previous limit", color="#374151", fontsize=6.65)
    ax.text(3.4, 1.003, "Dicke limit", fontsize=6.65, color="#374151")

    zoom = ax.inset_axes([.55, .40, .35, .257])
    zoom.set(xlim=(10.8, 21.2), ylim=(.879, .901))
    zoom.set_xticks([12, 16, 20])
    zoom.set_yticks([.88, .89, .90])
    zoom.tick_params(labelsize=6, length=2, pad=1.7)
    zoom.tick_params(axis="y", labelleft=False, labelright=True)
    zoom.grid(lw=.38, color="#e6eaf0")
    zoom.set_axisbelow(True)
    for spine in zoom.spines.values():
        spine.set_color("#657080")

    lifetimes = []
    for life, color in [(5, GREEN), (50, RED), (500, BLUE)]:
        n, _, peak, published, ace = data[data[:, 1] == life].T
        for panel in ((ax, zoom) if life == 50 else (ax,)):
            panel.plot(n, peak, color=color, lw=1.32, marker="o", ms=4, mec="white", mew=.38)
            panel.plot(n, published, color=color, ls="none", marker="s", ms=5.5, mfc="none", mew=.95)
            if life == 50:
                panel.plot(n, ace, color=color, ls="none", marker="*", ms=9.2,
                           mec="white", mew=.52, zorder=4)
        lifetimes.append(Line2D([], [], color=color, lw=1.55, label=f"{life} ps"))
    ax.add_patch(Rectangle((10.8, .879), 10.4, .022, fill=False, ec="#667080", lw=.68, ls=":"))
    ax.annotate("", xy=(24., .914), xytext=(21.2, .901),
                arrowprops=dict(arrowstyle="->", color="#485463", lw=.78, shrinkA=1, shrinkB=1))
    zoom.text(20.35, .898, "50 ps", ha="right", va="top", color=RED, fontsize=6.4)

    ax.add_artist(ax.legend(handles=lifetimes, loc="lower right", bbox_to_anchor=(1., 1.026),
                            ncol=3, columnspacing=.8, handlelength=1.36, handletextpad=.36,
                            frameon=False, borderaxespad=0, borderpad=0))
    keys = [Line2D([], [], color="#293440", marker=m, ms=sz, ls="none",
                   mfc=fill, mew=.9, label=txt) for m, sz, fill, txt in
            [("o", 3.5, "#293440", "Comb (TNBT)"), ("s", 4.6, "none", "Published CCTEMPO"),
             ("*", 6.1, "#293440", "ACE check")]]
    ax.legend(handles=keys, ncol=3, loc="lower center", bbox_to_anchor=(.5, .012), frameon=True,
              facecolor="white", edgecolor="none", framealpha=.95, handlelength=.85,
              columnspacing=.85, handletextpad=.28, fontsize=6.45, borderpad=.3)


@mpl.rc_context(STYLE)
def plot_peaks():
    fig, ax = plt.subplots(figsize=(3.55, 2.85))
    fig.subplots_adjust(left=.158, right=.975, top=.888, bottom=.157)
    draw_peaks(ax)
    ax.set_title(r"Lifetime $1/\gamma$", fontsize=8, loc="left", pad=5)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig_qd_physics.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / "fig_qd_physics.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_peaks()
