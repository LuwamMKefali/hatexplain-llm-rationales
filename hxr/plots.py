"""Figure helpers with a fixed visual style for the report.

Colours are assigned by role and kept constant across figures: one colour
per system family, and a fixed colour per class label. The first three
categorical colours of a colour-vision-deficiency-validated palette are used
for the three classes; systems are distinguished by both colour and hatch.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASS_COLORS = {"hatespeech": "#257de0", "offensive": "#f47230", "normal": "#00b894"}
SYSTEM_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17", "#666666"]
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": QUIET, "axes.labelcolor": INK, "xtick.color": QUIET, "ytick.color": QUIET,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False,
    })


def bar_with_ci(ax, names, means, lows, highs, color=None, ylabel="", title=""):
    import numpy as np
    x = np.arange(len(names))
    err = [np.array(means) - np.array(lows), np.array(highs) - np.array(means)]
    cols = color or [SYSTEM_COLORS[i % len(SYSTEM_COLORS)] for i in range(len(names))]
    ax.bar(x, means, width=0.6, color=cols, edgecolor="white", linewidth=1.5)
    ax.errorbar(x, means, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", visible=False)
    return ax


def confusion_heatmap(ax, matrix, row_labels, col_labels, title=""):
    import numpy as np
    m = np.array(matrix, dtype=float)
    norm = m / m.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{int(m[i, j])}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=20, ha="right")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.grid(False)
    return ax
