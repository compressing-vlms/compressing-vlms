"""Figure style: serif type (STIX, a Times), no grid, no
minor ticks, a palette that color-blind readers can tell apart (Okabe and Ito), vector PDF."""
import sys
from pathlib import Path

import matplotlib as mpl

sys.path.insert(0, str(Path(__file__).resolve().parent))

BLUE, ORANGE, PURPLE, SKY, BLACK, GOLD = "#0072B2", "#D55E00", "#6A3D9A", "#56B4E9", "#000000", "#E69F00"
WIDTH = 6.0        # text width of the paper, inches
from paths import FIGURES, TABLES  # noqa: E402,F401

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.8, "lines.linewidth": 1.6, "lines.markersize": 6,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02, metadata={"CreationDate": None})
