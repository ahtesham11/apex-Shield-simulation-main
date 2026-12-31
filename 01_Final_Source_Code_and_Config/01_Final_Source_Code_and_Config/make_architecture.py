"""System architecture diagrams (paper Fig. 1 style) for APEX-NAV and APEX-Shield.

Run: python make_architecture.py -> figures_paper/paperfig1_architecture.png, paperfig1b_apex_shield.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

plt.rcParams.update({"font.family": "serif", "font.size": 9})
BLUE, GREEN, ORANGE, PURPLE, GREY, RED = "#dbeafe", "#dcfce7", "#ffedd5", "#ede9fe", "#f3f4f6", "#fee2e2"


def box(ax, x, y, w, h, text, fc, fs=8.5, ec="#374151", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, p, q, kind="state", rad=0.0):
    sty = {"state": dict(color="#1d4ed8", ls="-", lw=1.6), "action": dict(color="#dc2626", ls="-", lw=1.6),
           "learn": dict(color="#6b7280", ls="--", lw=1.2), "phys": dict(color="#059669", ls="-", lw=1.6),
           "traj": dict(color="#9333ea", ls=":", lw=1.6)}[kind]
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color=sty["color"], ls=sty["ls"], lw=sty["lw"],
                                                       connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def frame(ax, x, y, w, h, title):
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ls="--", ec="#6b7280", lw=1.4))
    ax.text(x + 0.15, y + h - 0.2, title, fontsize=10, fontweight="bold", va="top", color="#111827")


def legend(ax, x, y):
    ax.add_patch(Rectangle((x, y), 4.1, 2.35, fc="white", ec="#9ca3af"))
    ax.text(x + 0.1, y + 2.22, "Legend", fontsize=8.5, fontweight="bold", va="top")
    items = [("state", "state / observation flow"), ("action", "action / control loop"), ("phys", "physics-prior guidance"),
             ("learn", "learning / info updates"), ("traj", "UAV trajectory")]
    for i, (k, lab) in enumerate(items):
        yy = y + 1.7 - i * 0.37
        arrow(ax, (x + 0.15, yy), (x + 0.9, yy), k)
        ax.text(x + 1.05, yy, lab, fontsize=7.5, va="center")


def environment(ax):
    frame(ax, 0.2, 9.6, 15.6, 4.3, "Physical Environment")
    ax.plot([1, 15], [10.2, 10.2], c="#92400e", lw=2); ax.text(14.9, 10.4, "ground plane", ha="right", fontsize=7)
    ax.add_patch(Circle((7.2, 11.5), 0.8, fc="#9ca3af", ec="k", alpha=0.8)); ax.text(7.2, 11.5, "obstacle", ha="center", va="center", fontsize=7)
    ax.add_patch(Circle((10.3, 11.5), 0.65, fc=RED, ec="#b91c1c", alpha=0.8)); ax.text(10.3, 11.5, "moving\nobstacle", ha="center", va="center", fontsize=7)
    ax.scatter([13.8], [11.8], marker="*", s=260, c="#16a34a", ec="k", zorder=5); ax.text(13.8, 12.35, "goal g", ha="center", fontsize=8)
    ax.scatter([2.0], [11.0], marker="^", s=170, c="#2563eb", ec="k", zorder=5); ax.text(2.0, 10.45, "UAV", ha="center", fontsize=8)
    ax.text(2.0, 12.6, r"state $(p_t,v_t,\phi,\theta,\psi)$", ha="center", fontsize=7.5)
    ax.annotate("", xy=(13.5, 11.75), xytext=(2.2, 11.1), arrowprops=dict(arrowstyle="-|>", color="#9333ea", ls=":", lw=1.8,
                                                                         connectionstyle="arc3,rad=-0.35"))
    ax.text(7.6, 13.65, "executed trajectory", color="#9333ea", fontsize=7.5, ha="center")
    ax.text(2.3, 9.85, "altitude H", fontsize=7)


def poly(ax, pts, kind):
    for a, b in zip(pts[:-2], pts[1:-1]):
        pass
    col = {"state": "#1d4ed8", "action": "#dc2626", "learn": "#6b7280", "phys": "#059669"}[kind]
    ls = "--" if kind == "learn" else "-"
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, c=col, ls=ls, lw=1.5)
    arrow(ax, pts[-2], pts[-1], kind)


def legend_row(ax, y):
    ax.add_patch(Rectangle((0.2, y - 0.5), 15.6, 1.0, fill=False, ec="#9ca3af"))
    items = [("state", "state / observation flow"), ("action", "action / control loop"), ("phys", "physics-prior guidance"),
             ("learn", "learning / info updates"), ("traj", "UAV trajectory")]
    for i, (k, lab) in enumerate(items):
        x = 0.5 + i * 3.1
        arrow(ax, (x, y), (x + 0.7, y), k)
        ax.text(x + 0.8, y, lab, fontsize=7.5, va="center")


def build_core(ax, shield=False):
    frame(ax, 0.2, 0.3, 15.6, 9.0, "APEX-NAV DRL Framework" + (" + APEX-Shield" if shield else ""))
    box(ax, 0.6, 3.5, 3.0, 3.5, "Observation / Features\n\nUAV kinematics\nLiDAR (24 beams)\ngoal-relative and\nproximity features", BLUE)
    box(ax, 5.0, 6.6, 3.4, 1.6, "Deterministic Actor\n" + r"$a_\pi$, 2x128 ReLU, tanh", GREEN)
    box(ax, 5.0, 4.4, 3.4, 1.6, "Twin Critics\n" + r"$\min(Q_{\phi_1},Q_{\phi_2})$", GREEN)
    box(ax, 5.0, 2.2, 3.4, 1.6, "Gating Network\n" + r"$\beta_\omega(s_t)\in[0.1,0.9]$", ORANGE)
    ax.add_patch(Rectangle((9.6, 4.8), 2.9, 3.8, fc="#faf5ff", ec="#7c3aed", ls="--"))
    ax.text(11.05, 8.4, "Physics Prior", ha="center", va="top", fontsize=8.5, fontweight="bold", color="#6d28d9")
    box(ax, 9.8, 6.5, 2.5, 1.3, "APF Force\n$F_{total}$", PURPLE, fs=8)
    box(ax, 9.8, 5.0, 2.5, 1.2, "Velocity tracking\nfrom APF force", PURPLE, fs=8)
    fusion = r"$a=\beta_{eff}a_\pi+(1-\beta_{eff})a_{phy}$" if shield else r"$a=\beta a_\pi+(1-\beta)a_{phy}$"
    box(ax, 9.6, 2.2, 2.9, 1.7, "Action Fusion\n" + fusion, ORANGE, bold=True, fs=8)
    box(ax, 13.2, 2.2, 2.2, 1.7, "Selected\nAction $a_t$", ORANGE, bold=True)
    box(ax, 5.0, 0.6, 7.5, 1.0, "Replay Buffer (uniform sampling; training only)", BLUE, fs=8)
    # observation in, state fan-out
    arrow(ax, (2.0, 10.7), (2.0, 7.0), "state")
    for y in (7.4, 5.2, 3.0):
        arrow(ax, (3.6, 5.25), (5.0, y), "state")
    poly(ax, [(3.0, 7.0), (3.0, 8.85), (11.05, 8.85), (11.05, 8.6)], "state")
    arrow(ax, (9.6, 8.1), (8.4, 7.8), "phys")
    # actor / gate / physics into fusion
    poly(ax, [(8.4, 7.4), (9.0, 7.4), (9.0, 3.5), (9.6, 3.5)], "action")
    arrow(ax, (8.4, 3.0), (9.6, 3.0), "action")
    arrow(ax, (11.05, 4.8), (11.05, 3.9), "phys")
    arrow(ax, (12.5, 3.05), (13.2, 3.05), "action")
    arrow(ax, (14.6, 3.9), (14.6, 9.7), "action")
    ax.text(14.75, 6.0, "$a_t$ applied\nto UAV", color="#dc2626", fontsize=7.5)
    arrow(ax, (6.7, 4.4), (6.7, 3.8), "learn") if False else None
    arrow(ax, (6.7, 6.0), (6.7, 6.6), "learn")
    ax.text(6.8, 6.3, "TD / Q gradient", fontsize=6.5, color="#4b5563")
    # learning loop
    poly(ax, [(14.3, 2.2), (14.3, 1.1), (12.5, 1.1)], "learn")
    poly(ax, [(5.0, 1.1), (4.4, 1.1), (4.4, 5.0), (5.0, 5.0)], "learn")
    ax.text(4.3, 2.6, "minibatch\nupdates", fontsize=7, color="#4b5563", ha="right")
    if shield:
        box(ax, 12.75, 4.9, 1.65, 3.6, "APEX-\nShield\n\nLiDAR\nproximity w\n+ stall\nrecovery\n\n" + r"$\beta_{eff}=\beta(1-w)$", RED, fs=7, bold=True)
        poly(ax, [(3.0, 7.0), (3.0, 9.05), (13.55, 9.05), (13.55, 8.5)], "state")
        arrow(ax, (13.4, 4.9), (12.3, 3.85), "phys")


def make(path, shield):
    fig, ax = plt.subplots(figsize=(11.5, 11.2))
    ax.set_xlim(0, 16); ax.set_ylim(-1.0, 14.1); ax.axis("off")
    environment(ax); build_core(ax, shield); legend_row(ax, -0.4)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


make("figures_paper/paperfig1_architecture.png", False)
make("figures_paper/paperfig1b_apex_shield.png", True)
print("done")


