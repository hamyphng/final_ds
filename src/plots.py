"""Shared figure helpers; figures are saved to figures/.

Colors follow the dataviz reference palette: one series = slot 1 blue, text in
text inks (never the series color), recessive grid, no top/right spines.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from src import config

SERIES_1 = "#257de0"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
MUTED = "#bdbdbd"  # de-emphasised marks (e.g. outside the study window, thin cells)


# Categorical slots in fixed order (never cycled). Scatter / small multiples: at most 3 hues at once.
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS = "#ec4647", "#efefef", "#257de0"


def seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)


def diverging_cmap():
    """Red <-> gray midpoint <-> blue, equal arms."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("div_red_blue", [DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS])


def dollars(x: float, _=None) -> str:
    """Axis formatter for dollar values: $10k, $5M, $1.2B."""
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= div:
            v = x / div
            return f"${v:,.0f}{suffix}" if v >= 10 or v == int(v) else f"${v:,.1f}{suffix}"
    return f"${x:,.0f}"


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT_PRIMARY, "font.size": 10,
        "savefig.dpi": 150, "savefig.bbox": "tight",
        "text.parse_math": False,  # "$" in money labels is literal, not mathtext; use Unicode (ρ, ≥) instead
    })


def save(fig: plt.Figure, name: str) -> None:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / f"{name}.png")
