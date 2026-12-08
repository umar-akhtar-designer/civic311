"""Generate the 1200x800 Devpost thumbnail."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
(ROOT / "submission").mkdir(exist_ok=True)

fig, ax = plt.subplots(figsize=(12, 8), dpi=100)
ax.set_xlim(0, 12)
ax.set_ylim(0, 8)
ax.axis("off")

# background bands
ax.add_patch(plt.Rectangle((0, 0), 12, 8, color="#0b2545"))
ax.add_patch(plt.Rectangle((0, 0), 12, 0.55, color="#134074"))
for i, c in enumerate(["#2a9d8f", "#43aa8b", "#90be6d"]):
    ax.add_patch(plt.Rectangle((0.9 + i * 0.55, 1.05), 0.35, 0.12, color=c))

ax.text(0.9, 6.55, "Civic311", fontsize=64, fontweight="bold", color="white")
ax.text(0.92, 5.72, "Plain-language 311 reports → the right city department",
        fontsize=20, color="#c9d6e3")
ax.text(0.92, 5.22, "in 3 ms, with the reasoning shown.", fontsize=20, color="#c9d6e3")

# stat pills
pills = [("84.4%", "accuracy on unseen phrasing"),
         ("91.4%", "accuracy on auto-routed"),
         ("87%", "auto-routed at 80% confidence")]
for i, (big, small) in enumerate(pills):
    x = 0.9 + i * 3.55
    ax.add_patch(FancyBboxPatch((x, 2.35), 3.25, 1.55, boxstyle="round,pad=0.08,rounding_size=0.18",
                                facecolor="#13315c", edgecolor="#2f5f8f", linewidth=1.4))
    ax.text(x + 0.22, 3.28, big, fontsize=30, fontweight="bold", color="#7fe3d0")
    ax.text(x + 0.22, 2.72, small, fontsize=11.5, color="#b9c8d8")

ax.text(0.92, 1.55, "Two models trained from scratch  ·  offline  ·  1 MB  ·  abstains when unsure",
        fontsize=13, color="#93a9c0")
ax.text(9.4, 7.25, "Artificiathon 2026", fontsize=13, color="#8fb3d9", ha="right")

fig.tight_layout(pad=0)
fig.savefig(ROOT / "submission" / "thumbnail.png", facecolor="#0b2545")
print("wrote submission/thumbnail.png")
