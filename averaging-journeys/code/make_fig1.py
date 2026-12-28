"""Draw Fig. 1 (Surplus, the path taken against the direct path). Needs matplotlib and numpy."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
EAGLE, MOLE, INK = "#1F4E8C", "#C8471C", "0.15"
plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Liberation Sans","Arial","DejaVu Sans"],"font.size":8.5,"pdf.fonttype":42})
import numpy as np
fig, (a0, ax) = plt.subplots(2, 1, figsize=(6.4, 4.9), gridspec_kw=dict(height_ratios=[1, 1.55], hspace=0.12))
a0.set_xlim(-0.9, 10.9); a0.set_ylim(-2.15, 1.75); a0.axis("off")
xs = np.linspace(0, 10, 400); u = xs/10
ys = 0.95*np.sin(np.pi*u)**0.9*np.sin(2*np.pi*1.5*u + 0.2) + 0.35*np.sin(np.pi*u)*np.sin(2*np.pi*4*u)
ys = ys - (ys[0] + (ys[-1]-ys[0])*u)
a0.plot([0, 10], [0, 0], color="0.3", lw=1.1, ls="--")
a0.plot(xs, ys, color=MOLE, lw=1.8)
a0.plot([0, 10], [0, 0], "o", color=INK, ms=6)
a0.text(-0.3, 0, "A", ha="right", va="center", fontweight="bold", color=INK, fontsize=10); a0.text(10.3, 0, "B", ha="left", va="center", fontweight="bold", color=INK, fontsize=10)
a0.text(1.9, 1.05, "the walk (travel $C$)", color=MOLE, ha="center", va="bottom")
a0.text(7.75, -0.16, "the direct line (direct distance $C^{*}$)", color="0.25", ha="center", va="top", fontsize=7.8)
a0.text(5, -2.1, "Surplus $S = C - C^{*}$, the wandering", color=INK, ha="center", va="bottom", fontsize=9)
a0.text(-0.9, 1.7, "a", fontweight="bold", fontsize=10, va="top"); 
ax.set_xlim(-1.75, 4.9); ax.set_ylim(-0.9, 4.3); ax.axis("off"); ax.text(4.9, 4.25, "b", fontweight="bold", fontsize=10, va="top")
def axis(y, lo, hi):
    ax.plot([hi+0.25, lo-0.25], [y, y], color="0.55", lw=0.8)
    for v in range(lo, hi+1):
        ax.plot([v, v], [y-0.06, y+0.06], color="0.55", lw=0.8); ax.text(v, y-0.33, str(v), ha="center", va="center", color="0.35")
def arrow(x0, x1, y, c, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=9, lw=1.6, color=c, connectionstyle=f"arc3,rad={rad}", shrinkA=3, shrinkB=3))
ax.invert_xaxis()
# Mole
y = 2.75; axis(y, 0, 3)
ax.plot([1, 2], [y+0.42, y+0.42], color=MOLE, lw=1.6); arrow(1.0, 2.0, y+0.42, MOLE)
ax.plot([2, 2], [y+0.42, y+0.78], color=MOLE, lw=1.6)
arrow(2.0, 1.0, y+0.78, MOLE); arrow(1.0, 0.0, y+0.78, MOLE)
ax.plot([1, 1], [y, y+0.42], color=MOLE, lw=1.0, ls=":"); ax.plot([0, 0], [y, y+0.78], color=MOLE, lw=1.0, ls=":")
ax.plot([1], [y], "o", color=INK, ms=5); ax.plot([0], [y], "o", color=INK, ms=5)
ax.text(1.12, y+0.2, "A", ha="right", va="center", fontweight="bold", color=INK); ax.text(-0.14, y+0.2, "B", ha="left", va="center", fontweight="bold", color=INK)
ax.text(1.5, y+1.0, "one step out, one step back", ha="center", va="bottom", color=MOLE, fontsize=7.5)
ax.annotate("", xy=(0, y-0.62), xytext=(1, y-0.62), arrowprops=dict(arrowstyle="<->", lw=0.8, color="0.35"))
ax.text(0.5, y-0.84, "direct distance 1", ha="center", va="top", color="0.25", fontsize=7.5)
ax.text(4.75, y+0.25, "The Mole’s count", ha="left", va="center", color=MOLE, fontweight="bold")
ax.text(4.75, y-0.08, "neighbours out of order", ha="left", va="center", color="0.3", fontsize=7.5)
ax.text(-0.55, y+0.28, "travel 3\n= direct 1 + Surplus 2", ha="left", va="center", color=INK, fontsize=7.8)
# Eagle
y = 0.35; axis(y, 0, 3)
for a in (3, 2, 1): arrow(a, a-1, y+0.42, EAGLE)
ax.plot([3, 3], [y, y+0.42], color=EAGLE, lw=1.0, ls=":"); ax.plot([0, 0], [y, y+0.42], color=EAGLE, lw=1.0, ls=":")
ax.plot([3], [y], "o", color=INK, ms=5); ax.plot([0], [y], "o", color=INK, ms=5)
ax.text(3.12, y+0.2, "A", ha="right", va="center", fontweight="bold", color=INK); ax.text(-0.14, y+0.2, "B", ha="left", va="center", fontweight="bold", color=INK)
ax.annotate("", xy=(0, y-0.62), xytext=(3, y-0.62), arrowprops=dict(arrowstyle="<->", lw=0.8, color="0.35"))
ax.text(1.5, y-0.84, "direct distance 3", ha="center", va="top", color="0.25", fontsize=7.5)
ax.text(4.75, y+0.25, "The Eagle’s count", ha="left", va="center", color=EAGLE, fontweight="bold")
ax.text(4.75, y-0.08, "all pairs out of order", ha="left", va="center", color="0.3", fontsize=7.5)
ax.text(-0.55, y+0.28, "travel 3\n= direct 3 + Surplus 0", ha="left", va="center", color=INK, fontsize=7.8)
from pathlib import Path
fig.savefig(Path(__file__).resolve().parent.parent/"figs"/"fig0_ab.pdf", bbox_inches="tight", pad_inches=0.03)
