"""Shared plotting style for every figure (slides and report). 

Usage:
    from src.plotting import set_style, save_fig, TRAIT_COLORS, TRAIT_NAMES
    set_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    ...
    save_fig(fig, "fig_example")        # writes figures/fig_example.png and .pdf

Rules: labelled axes, a title, colour-blind-safe colours (Okabe-Ito), PNG for the
slides and PDF (vector) for the report.
"""
from pathlib import Path

import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

# Okabe-Ito colour-blind-safe palette
BLUE, ORANGE, GREEN, VERMILLION = "#0072B2", "#E69F00", "#009E73", "#D55E00"
PURPLE, SKY, GREY = "#CC79A7", "#56B4E9", "#7F7F7F"

TRAIT_COLORS = {"diet": BLUE, "forag": ORANGE, "habitat": GREEN, "nesting": VERMILLION}
TRAIT_NAMES = {"diet": "Diet", "forag": "Foraging", "habitat": "Habitat", "nesting": "Nesting"}


def set_style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
        "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 10, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 120, "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def save_fig(fig, name):
    """Save figures/<name>.png"""
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    return FIG_DIR / f"{name}.png"
