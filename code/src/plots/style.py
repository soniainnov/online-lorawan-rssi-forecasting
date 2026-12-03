"""IEEE-ready matplotlib style. Import before plotting: `from plots.style import use_ieee, COL, FULL`."""
import matplotlib as mpl

COL = 3.5    # IEEE single-column width (inches)
FULL = 7.16  # IEEE double-column width (inches)

# Colour-blind-safe palette (Okabe-Ito); fixed method -> colour mapping across all figures.
METHOD_COLORS = {
    "Drift-aware MoE (ours)": "#0072B2",
    "Static MoE": "#D55E00",
    "Persistence": "#000000",
    "Seasonal naive": "#999999",
    "Periodic retrain": "#009E73",
    "Sliding window": "#CC79A7",
    "HAT (river)": "#E69F00",
    "ARF (river)": "#56B4E9",
    "LightGBM (batch)": "#F0E442",
    "No weather (ablation)": "#7F7F7F",
    # EXP01 static learners (Paul Tol palette, distinct from Okabe-Ito above)
    "Static ridge": "#882255",
    "Static GBRT": "#999933",
    "Node mean": "#DDCC77",
    # EXP03 additions
    "MoE + reset on alarm": "#44AA99",
    "Periodic retrain (ridge)": "#332288",
}
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]


def use_ieee():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType fonts (IEEE PDF eXpress)
    })


def color(method):
    return METHOD_COLORS.get(method, "#333333")
