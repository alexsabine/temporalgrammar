"""Draw Figs. 1-5 of "A Path No One Walks: Does the Eagle Know What Is in the Pit?".

    python3 code/make_figs.py       # needs matplotlib; run after code/reproduce.py

Reads results.json (written by reproduce.py) from the folder above code/ and
recomputes the route distributions it needs with surplus_lab.py. Writes
figs/fig1_surplus.pdf, figs/fig2_averaged.pdf, figs/fig3_every_start.pdf and
figs/fig4_same_start.pdf and figs/fig5_ab.pdf (with PNG copies) in the folder above code/.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import surplus_lab as lab  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EAGLE, MOLE, AVG, SHADE = "#1F4E8C", "#C8471C", "#000000", "#F2C9BE"
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})
R = json.loads((ROOT / "results.json").read_text())
OUT = ROOT / "figs"
OUT.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def spaced(p):
    return " ".join(str(v) for v in p)


# ---------------------------------------------------------------- Fig. 1
def fig1():
    line = [(2, 4, 1, 3)]
    while lab.des(line[-1]):
        line.append(lab.children(line[-1])[0])     # one move is open at each step here
    eagle = [lab.inv(q) for q in line]
    mole = [lab.des(q) for q in line]
    xs = list(range(len(line)))
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    ax.fill_between(xs[:3], [mole[0]] * 3, mole[:3], color=SHADE, alpha=0.8, lw=0)
    ax.plot(xs, eagle, color=EAGLE, ls="--", marker="s", ms=4, lw=1.2, label="Eagle (inversions)")
    ax.plot(xs, mole, color=MOLE, marker="o", ms=4, lw=1.2, label="Mole (descents)")
    ax.annotate("one rise, so Surplus $S = 2U = 2$", xy=(1.2, 1.5), xytext=(1.55, 2.3),
                arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"))
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{k}\n{spaced(q)}" for k, q in zip(xs, line)])
    ax.set_yticks(range(0, max(eagle) + 1))
    ax.set_xlabel("move and line")
    ax.set_ylabel("count (pairs out of order)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.12), fontsize=7.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig1_surplus")


# ---------------------------------------------------------------- Fig. 2
def fig2():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[1, 2.1]))
    mole, _, _ = lab.enumerate_routes((2, 4, 3, 1))
    total = sum(mole.values())
    xs = list(range(5))
    for t, c in sorted(mole.items(), key=lambda kv: kv[1]):
        a.plot(xs, t, color=MOLE, ls=":", marker="o", mfc="white", ms=4, lw=1.1,
               label=f"Mole route ({c} of {total})")
    a.plot(xs, [4 - k for k in xs], color=EAGLE, ls="--", marker="s", ms=3.5, lw=1.1, label="Eagle (all routes)")
    a.plot(xs, R["exemplars"]["2431"]["averaged_journey"], color=AVG, marker="D", ms=4, lw=1.4,
           label="averaged Mole journey")
    a.set_xticks(xs); a.set_yticks(range(5)); a.set_xlabel("move"); a.set_ylabel("count (pairs out of order)")
    a.legend(loc="upper right", fontsize=6.5)
    a.set_title("a", loc="left", fontweight="bold", fontsize=9)

    mole, _, _ = lab.enumerate_routes((6, 5, 4, 3, 2, 1))
    total = sum(mole.values())
    cells = {}
    for t, c in mole.items():
        for k, v in enumerate(t):
            cells[(k, v)] = cells.get((k, v), 0) + c
    ks = [k for k, _ in cells]; vs = [v for _, v in cells]; sh = [c / total for c in cells.values()]
    b.scatter(ks, vs, s=[220 * x for x in sh], color=MOLE, alpha=0.45, edgecolors=MOLE, linewidths=0.5,
              label="Mole, share of routes at each count", zorder=2)
    L = 15; xs = list(range(L + 1))
    b.plot(xs, [L - k for k in xs], color=EAGLE, ls="--", marker="s", ms=3, lw=1.1,
           label="Eagle, every route on one line", zorder=3)
    b.plot(xs, R["exemplars"]["654321"]["averaged_journey"], color=AVG, marker="D", ms=3.5, lw=1.4,
           label="averaged Mole journey (walked by no route)", zorder=4)
    b.set_xticks(xs); b.set_yticks([0, 3, 6, 9, 12, 15]); b.set_xlabel("move")
    b.legend(loc="upper right", fontsize=6.5, markerscale=0.8)
    b.set_title("b", loc="left", fontweight="bold", fontsize=9)
    for ax in (a, b):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, "fig2_averaged")


# ---------------------------------------------------------------- Fig. 3
def fig3():
    E = R["every_start"]; ns = [4, 5, 6, 7]
    kept = [100 * E[str(n)]["mean_share_kept"] for n in ns]
    smooth = [100 * E[str(n)]["average_smoother_than_every_route"] / E[str(n)]["every_route_steps_back"] for n in ns]
    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    ax.plot(ns, kept, color=AVG, marker="o", ms=4, lw=1.1, label="mean share of route Surplus kept by the average")
    ax.plot(ns, smooth, color=MOLE, ls="--", marker="^", ms=5, lw=1.1,
            label="starts forcing a step back where the\naverage is smoother than every route")
    for x, y in zip(ns, kept):
        ax.annotate(f"{y:.0f}%", (x, y), xytext=(0, -11), textcoords="offset points", ha="center", fontsize=6.5)
    for x, y in zip(ns, smooth):
        ax.annotate(f"{y:.0f}%", (x, y), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.5)
    ax.set_xticks(ns); ax.set_xlabel("number of elements $n$ (every start counted)")
    ax.set_ylim(-3, 105); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=6.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig3_every_start")


# ---------------------------------------------------------------- Fig. 4
def fig4():
    sp = R["same_start"]["spread"]; shr = R["same_start"]["share"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.4))
    ns = sorted(int(n) for n in sp); cv = [100 * sp[str(n)]["cv_within_start"] for n in ns]
    a.plot(ns, cv, color=MOLE, marker="o", ms=4, lw=1.2, label="observed spread (CV)", zorder=3)
    a.plot(ns, [cv[0] * ns[0] / n for n in ns], color="0.35", ls="--", lw=0.9, label=r"slope $1/n$ ($=1/\sqrt{\mathrm{moves}}$)")
    for n, y in zip(ns, cv):
        a.annotate(f"{y:.1f}%", (n, y), xytext=(4, 4), textcoords="offset points", fontsize=6.5)
    a.set_xscale("log"); a.set_yscale("log"); a.minorticks_off()
    a.set_xticks(ns); a.set_xticklabels(ns); a.set_yticks([1, 3, 10, 30]); a.set_yticklabels(["1%", "3%", "10%", "30%"])
    a.set_xlabel("number of elements $n$"); a.set_ylabel("Surplus spread within a start (CV)")
    a.legend(loc="lower left", fontsize=6.5)
    a.set_title("a", loc="left", fontweight="bold", fontsize=9)
    n2 = sorted(int(n) for n in shr); y = [100 * shr[str(n)]["share_from_order"] for n in n2]
    lo = [v - 100 * shr[str(n)]["ci95"][0] for n, v in zip(n2, y)]
    hi = [100 * shr[str(n)]["ci95"][1] - v for n, v in zip(n2, y)]
    b.errorbar(n2, y, yerr=[lo, hi], color=AVG, marker="s", ms=4, lw=1.1, capsize=3)
    for n, v in zip(n2, y):
        b.annotate(f"{v:.0f}%", (n, v), xytext=(6, 3), textcoords="offset points", fontsize=6.5)
    b.set_xscale("log"); b.minorticks_off(); b.set_xticks(n2); b.set_xticklabels(n2)
    b.set_ylim(0, 50); b.set_yticks(range(0, 51, 10)); b.set_yticklabels([f"{v}%" for v in range(0, 51, 10)])
    b.set_xlabel("number of elements $n$"); b.set_ylabel("share of run-to-run variance due to order")
    b.set_title("b", loc="left", fontweight="bold", fontsize=9)
    for ax in (a, b):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    save(fig, "fig4_same_start")

# ---------------------------------------------------------------- Fig. 5
def fig5():
    import numpy as np
    from matplotlib.patches import FancyArrowPatch
    INK = "0.15"
    with plt.rc_context({"font.size": 8.5}):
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
        fig.savefig(OUT / "fig5_ab.pdf", bbox_inches="tight", pad_inches=0.03)
        fig.savefig(OUT / "fig5_ab.png", dpi=200, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.pdf"))))
