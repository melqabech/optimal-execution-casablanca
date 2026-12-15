"""Style graphique commun."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
        "xtick.color": "#666666", "ytick.color": "#666666",
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "lines.linewidth": 2.0, "legend.frameon": False,
    })


def save(fig, name):
    path = C.FIG_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def shade_regimes(ax, regimes, alpha=1.0):
    """Fond coloré selon le régime (barres en abscisse)."""
    start = 0
    for t in range(1, len(regimes) + 1):
        if t == len(regimes) or regimes[t] != regimes[start]:
            ax.axvspan(start - 0.5, t - 0.5, color=C.REGIME_SHADES[regimes[start]], alpha=alpha, lw=0, zorder=0)
            start = t
