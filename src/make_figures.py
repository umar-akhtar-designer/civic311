"""Regenerate the figures used in the report and the video."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "figures").mkdir(exist_ok=True)
m = json.loads((ROOT / "metrics" / "metrics.json").read_text())

# --- model comparison ------------------------------------------------------
names = list(m["candidates_val"])
scores = [m["candidates_val"][n]["val_macro_f1"] for n in names]
fig, ax = plt.subplots(figsize=(7, 3.6))
bars = ax.bar(names, scores, color=["#1d5b8c" if n == m["deployed"] else "#94a3b8" for n in names])
ax.set_ylim(0.6, 1.0)
ax.set_ylabel("Validation macro-F1")
ax.set_title("Model comparison (tuned on validation split)")
for b, s in zip(bars, scores):
    ax.text(b.get_x() + b.get_width() / 2, s + 0.008, f"{s:.3f}", ha="center", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "model_comparison.png", dpi=200)
plt.close(fig)

# --- abstention curve ------------------------------------------------------
curve = m.get("abstention_curve", [])
if curve:
    xs = [c["coverage"] * 100 for c in curve]
    ys = [(c["accuracy_when_answered"] or 0) * 100 for c in curve]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(xs, ys, marker="o", color="#1d5b8c", linewidth=2)
    for x, y, c in zip(xs, ys, curve):
        ax.annotate(f"conf≥{c['threshold']:.1f}", (x, y), textcoords="offset points",
                    xytext=(6, -12), fontsize=7.5, color="#475569")
    ax.set_xlabel("Share of reports auto-routed (%)")
    ax.set_ylabel("Accuracy on auto-routed (%)")
    ax.set_title("Abstention trade-off: fewer auto-routes, fewer mistakes")
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "abstention_curve.png", dpi=200)
    plt.close(fig)

print("wrote figures/model_comparison.png and figures/abstention_curve.png")
