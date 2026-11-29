"""Detection performance along the stream (Figure 5 of the paper)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np


def plot_metrics(rows: List[Dict[str, float]], path: Path, title: str = "",
                 group_starts: Optional[Sequence[int]] = None, metrics: Sequence[str] = ("auc", "bacc", "ap")) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.array([r["edges"] for r in rows], dtype=float) / 1e6
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for g in (group_starts or [])[1:]:
        ax.axvline(g / 1e6, color="0.85", lw=0.8, zorder=0)
    for m in metrics:
        ax.plot(x, [r[m] for r in rows], lw=1.2, label=m.upper())
    ax.set_xlabel("Seen events (millions)")
    ax.set_ylabel("Metric")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, x.max() if x.size else 1)
    ax.legend(loc="lower right", frameon=False)
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
