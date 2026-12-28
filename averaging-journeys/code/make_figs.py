"""Draw the figures of the companion paper from data/companion_results.json. Needs matplotlib."""
import json, math, itertools
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT/"figs"; OUT.mkdir(exist_ok=True)
D = json.loads((ROOT/"data"/"companion_results.json").read_text())
BLUE, RED, INK, GREY, GREEN = "#1F4E8C", "#C8471C", "#111111", "#9A9A9A", "#2E7D5B"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.savefig(OUT/f"{name}.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig)
def des(p): return sum(p[i] > p[i+1] for i in range(len(p)-1))
def inv(p): return sum(p[i] > p[j] for i in range(len(p)) for j in range(i+1, len(p)))
def moves(p):
    for i in range(len(p)-1):
        if p[i] > p[i+1]:
            q = list(p); q[i], q[i+1] = q[i+1], q[i]; yield tuple(q)

# Fig 1: the route graph of 4321, and one start's traces
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
perms = list(itertools.permutations(range(1, 5))); by = {}
for p in perms: by.setdefault(inv(p), []).append(p)
pos = {}
for k, ps in by.items():
    ps.sort()
    for i, p in enumerate(ps): pos[p] = ((i-(len(ps)-1)/2)*1.0, k)
cols = {0: "#FFFFFF", 1: "#F6D5C8", 2: "#E58E6C", 3: RED}
for p in perms:
    for q in moves(p):
        up = des(q) > des(p)
        a.plot([pos[p][0], pos[q][0]], [pos[p][1], pos[q][1]], color=RED if up else GREY, lw=1.5 if up else 0.6, zorder=1)
for p in perms:
    a.scatter(*pos[p], s=250, color=cols[des(p)], edgecolor=INK, linewidth=0.6, zorder=2)
    a.text(*pos[p], "".join(map(str, p)), ha="center", va="center", fontsize=5.6, zorder=3,
           color="white" if des(p) == 3 else INK)
a.set_ylabel("pairs out of order (Eagle's ruler)"); a.set_xticks([]); a.spines["bottom"].set_visible(False)
a.set_yticks(range(7)); a.set_title("a  every line of four and every legal move", loc="left", fontsize=8.5)
for d, c in cols.items(): a.scatter([], [], s=45, color=c, edgecolor=INK, linewidth=0.6, label=f"{d}")
a.legend(title="neighbours out of order", ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=7, title_fontsize=7, columnspacing=0.8, handletextpad=0.2)
E = D["361542"]; L = len(E["mean"])
for t, c in E["distinct_traces"]:
    b.plot(range(L), t, color=RED, lw=0.5+0.02*c, alpha=0.35)
b.plot(range(L), E["mean"], color=INK, lw=2.0, label="equal-weight mean of all 432 routes")
b.plot([], [], color=RED, lw=1, alpha=0.6, label="individual routes (every one rises)")
b.set_xlabel("moves made"); b.set_ylabel("neighbours out of order (Mole's ruler)"); b.set_ylim(-0.1, 4.6)
b.legend(loc="upper right", fontsize=7); b.set_title("b  start 361542", loc="left", fontsize=8.5)
fig.tight_layout(); save(fig, "fig1_model")

# Fig 2: the reversed line
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7))
cm = plt.cm.viridis
for n in range(4, 10):
    m = D["reversed_line"][str(n)]["mean"]; x = [k/(len(m)-1) for k in range(len(m))]
    a.plot(x, [v/(n-1) for v in m], color=cm((n-4)/5.5), lw=1.2, label=f"n = {n}")
a.set_xlabel("fraction of moves made"); a.set_ylabel("mean Mole count / (n − 1)"); a.legend(fontsize=7, ncol=2)
a.set_title("a  the mean never rises", loc="left", fontsize=8.5)
ns = list(range(4, 10)); ms = [D["reversed_line"][str(n)]["mean_route_surplus"] for n in ns]
b.bar([n-0.18 for n in ns], ms, width=0.36, color=RED, label="mean Surplus of a route")
b.bar([n+0.18 for n in ns], [0]*len(ns), width=0.36, color=INK, label="Surplus of the mean route (0)")
for n in ns: b.plot([n+0.0, n+0.36], [0, 0], color=INK, lw=2)
b.set_xlabel("elements n"); b.set_ylabel("Surplus"); b.legend(fontsize=7, loc="upper left"); b.set_xticks(ns)
b.set_title("b  what the mean leaves out", loc="left", fontsize=8.5)
fig.tight_layout(); save(fig, "fig2_reversed")

# Fig 3: census
C = {4: (2, 0, 0, 0, 2), 5: (26, 13, 4, 0, 10), 6: (265, 213, 76, 6, 37), 7: (2603, 2410, 1055, 180, 168), 8: (26112, 25505, 14374, 3277, 898)}
U = {4: 23, 5: 119, 6: 719, 7: 5039, 8: 40319}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.8))
ns = sorted(C)
a.plot(ns, [100*C[n][0]/U[n] for n in ns], "o-", color=INK, label="starts that force a rise")
a.plot(ns, [100*C[n][4]/U[n] for n in ns], "s-", color=GREY, label="starts that force a higher peak")
a.set_xlabel("elements n"); a.set_ylabel("% of unsorted starts"); a.set_xticks(ns); a.set_ylim(0, 100); a.legend(fontsize=7)
a.set_title("a  setbacks are common, overload is rare", loc="left", fontsize=8.5)
b.plot(ns, [100*C[n][1]/C[n][0] for n in ns], "o-", color=RED, label="mean smoother than every route")
b.plot(ns, [100*C[n][2]/C[n][0] for n in ns], "^-", color=BLUE, label="snapshots smoother than every route")
b.plot(ns, [100*C[n][3]/C[n][0] for n in ns], "s-", color=INK, label="mean never rises at all")
b.set_xlabel("elements n"); b.set_ylabel("% of starts that force a rise"); b.set_xticks(ns); b.set_ylim(0, 100); b.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, 0.8))
b.set_title("b  what pooled records hide", loc="left", fontsize=8.5)
fig.tight_layout(); save(fig, "fig3_census")

# Fig 4: snapshot hierarchy for 361542
fig, ax = plt.subplots(figsize=(5.2, 2.6))
act = {int(k): v for k, v in E["surplus_distribution"].items()}; q = {int(k): v for k, v in E["quantile_distribution"].items()}
xs = [0, 2, 4, 6]
ax.bar([x-0.5 for x in xs], [432 if x == 0 else 0 for x in xs], width=0.5, color=INK, label="mean trace (Surplus 0)")
ax.bar([x for x in xs], [q.get(x, 0) for x in xs], width=0.5, color=BLUE, label="best reconstruction from snapshots (mean 1.90)")
ax.bar([x+0.5 for x in xs], [act.get(x, 0) for x in xs], width=0.5, color=RED, label="the 432 routes themselves (mean 3.49)")
ax.set_xticks(xs); ax.set_xlabel("Surplus"); ax.set_ylabel("number of walks (of 432)"); ax.legend(fontsize=7)
fig.tight_layout(); save(fig, "fig4_snapshot")

# Fig 5: two blocks and mixing
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7))
ns = list(range(1, 9)); T = D["two_blocks"]
a.fill_between(ns, [T[str(n)]["min_S"] for n in ns], [T[str(n)]["max_S"] for n in ns], color="#F2C9BE", label="range over routes")
a.plot(ns, [T[str(n)]["mean_S"] for n in ns], "o-", color=RED, label="mean over routes")
a.plot(ns, [T[str(n)]["min_S"] for n in ns], "s-", color=INK, label="least possible, 2(n − 1)")
a.plot(ns, [T[str(n)]["min_peak"] for n in ns], "^--", color=BLUE, label="least possible peak count")
a.set_xlabel("size of each group n"); a.set_ylabel("Surplus (or count)"); a.legend(fontsize=7)
a.set_title("a  two ordered groups that must cross", loc="left", fontsize=8.5)
xs = list(range(1, 201)); f = [(n+1)/2-math.exp(n*math.log(4)-math.lgamma(2*n+1)+2*math.lgamma(n+1))/2 for n in xs]
b.plot(xs, [n/2 for n in xs], color=GREY, lw=1, label="mean starting count, n/2")
b.plot(xs, f, color=RED, lw=1.4, label="mean of the least number of rises")
b.set_xlabel("size of each group n"); b.set_ylabel("count"); b.legend(fontsize=7)
b.set_title("b  two groups mixed at random", loc="left", fontsize=8.5)
fig.tight_layout(); save(fig, "fig5_groups")

# Fig 6: committees and echo
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))
a.bar([0], [1.0], color=RED, width=0.55); a.bar([1], [0.2], color=RED, width=0.55, label="erased by averaging")
a.bar([1], [0.8], bottom=[0.2], color=GREEN, width=0.55, label="kept as a difference between groups")
a.set_xticks([0, 1]); a.set_xticklabels(["one pool\n(50% for X)", "two committees\n(90% and 10% for X)"]); a.set_ylabel("disagreement, 2 min(p, 1 − p)")
a.legend(fontsize=7, loc="upper right"); a.set_ylim(0, 1.45); a.set_title("a  within and between groups, worked case", loc="left", fontsize=8.5)
rho = [10**(x/50) for x in range(-100, 151)]; thr = [1-2/(1+math.sqrt(1+4/r)) for r in rho]
b.semilogx(rho, [100*t for t in thr], color=INK, lw=1.4)
for r in (1, 10, 100):
    t = 100*(1-2/(1+math.sqrt(1+4/r))); b.plot([r], [t], "o", color=RED); b.annotate(f"{t:.0f}%", (r, t), textcoords="offset points", xytext=(6, 5), fontsize=7.5)
b.fill_between(rho, [100*t for t in thr], 100, color="#F2C9BE", alpha=0.6); b.text(30, 60, "optimum out of reach", fontsize=7.5, color=RED)
b.set_xlabel("drift per reading / noise per reading (ρ)"); b.set_ylabel("largest tolerable share of echo (%)"); b.set_ylim(0, 100)
b.set_title("b  the echo limit", loc="left", fontsize=8.5)
fig.tight_layout(); save(fig, "fig6_groups_echo")
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))

# Fig 7: two ordered groups meeting, element by element
from functools import lru_cache
import matplotlib.patches as mp
def bmoves(w):
    for i in range(len(w)-1):
        if w[i][0] == "H" and w[i+1][0] == "L": yield i
def bdes(w): return sum(w[i][0] == "H" and w[i+1][0] == "L" for i in range(len(w)-1))
def route_extreme(n, best):
    start = tuple(f"H{i}" for i in range(n)) + tuple(f"L{i}" for i in range(n))
    @lru_cache(None)
    def val(w):
        ms = list(bmoves(w))
        if not ms: return 0
        opts = []
        for i in ms:
            q = w[:i] + (w[i+1], w[i]) + w[i+2:]; opts.append(max(0, bdes(q)-bdes(w)) + val(q))
        return min(opts) if best else max(opts)
    w = start; out = [w]
    while list(bmoves(w)):
        cands = []
        for i in bmoves(w):
            q = w[:i] + (w[i+1], w[i]) + w[i+2:]; cands.append((max(0, bdes(q)-bdes(w)) + val(q), i, q))
        w = (min(cands) if best else max(cands))[2]; out.append(w)
    return out
n = 4; fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
traces = []
for ax, best, ttl in ((axs[0], True, "a  fewest setbacks (3)"), (axs[1], False, "b  most setbacks (6)")):
    R = route_extreme(n, best); traces.append([bdes(w) for w in R])
    for e in R[0]:
        ys = [w.index(e)+1 for w in R]
        ax.plot(range(len(R)), ys, color=RED if e[0] == "H" else BLUE, lw=1.3, solid_capstyle="round")
    for k in range(len(R)-1):
        if traces[-1][k+1] > traces[-1][k]: ax.axvspan(k, k+1, color="#F2E3B3", lw=0, zorder=0)
    ax.set_xlabel("moves made"); ax.set_ylim(8.5, 0.5); ax.set_yticks(range(1, 9)); ax.set_title(ttl, loc="left", fontsize=8.5)
axs[0].set_ylabel("position in the line")
axs[0].plot([], [], color=RED, lw=1.3, label="group A"); axs[0].plot([], [], color=BLUE, lw=1.3, label="group B")
axs[0].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
axs[2].step(range(len(traces[0])), traces[0], where="post", color=INK, lw=1.5, label="fewest setbacks")
axs[2].step(range(len(traces[1])), traces[1], where="post", color=GREY, lw=1.5, label="most setbacks")
axs[2].set_xlabel("moves made"); axs[2].set_ylabel("meeting points (local count)"); axs[2].set_ylim(0, 4.6); axs[2].legend(fontsize=7)
axs[2].set_title("c  the local count on each route", loc="left", fontsize=8.5)
fig.tight_layout(); save(fig, "fig7_encounter"); print("fig7 rises", [sum(max(0, t[k+1]-t[k]) for k in range(len(t)-1)) for t in traces], [max(t) for t in traces])

# Fig 8: what each kind of record determines
fig, ax = plt.subplots(figsize=(7.0, 2.5)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 40)
cols5 = ["#F4F4F4", "#E3EAF4", "#C7D5EA", "#9DB5D8", "#1F4E8C"]
items = [("Mean at\neach time", "Surplus seen\n0", "hides every\nopposed step"),
         ("Distribution at\neach time", "Surplus seen\n1.90", "hides who was\nwhere next"),
         ("Consecutive\npairs", "mean Surplus\n3.49, exact", "hides who bore\nthe setbacks"),
         ("Any r times\njointly", "the same, and\nr-point statistics", "hides the rest of\neach history"),
         ("Whole routes\nkept", "every route's\nSurplus", "nothing, for\nthis measure")]
for i, (a, b, c) in enumerate(items):
    x = 1 + i*20; h = 14 + i*4
    ax.add_patch(mp.FancyBboxPatch((x, 2), 17.5, h, boxstyle="round,pad=0.3", fc=cols5[i], ec=INK, lw=0.6))
    tc = "white" if i == 4 else INK
    ax.text(x+8.75, 2+h-1.2, a, ha="center", va="top", fontsize=8, fontweight="bold", color=tc)
    ax.text(x+8.75, 2+h-8.2, b, ha="center", va="top", fontsize=7.3, color=tc)
    ax.text(x+8.75, 2+h+2.2, c, ha="center", va="bottom", fontsize=7.3, color=RED)
    if i < 4: ax.annotate("", xy=(x+20.2, 9), xytext=(x+18.3, 9), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
ax.text(1, 38.5, "what the record still hides", fontsize=7.3, color=RED, va="top")
fig.tight_layout(); save(fig, "fig8_records")
