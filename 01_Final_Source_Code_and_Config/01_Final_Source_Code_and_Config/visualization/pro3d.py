"""Publication-quality 3D scene helpers (shaded obstacles, arena box, floor shadows, markers) for matplotlib."""
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

THEMES = {
    "light": dict(bg="#ffffff", floor="#eef1f6", grid="#c9d1de", text="#1f2937", box="#94a3b8",
                  static="#8b97a8", dynamic="#e5484d", shadow="#0f172a"),
    "dark": dict(bg="#0b1220", floor="#121b2e", grid="#27344f", text="#e5e7eb", box="#475569",
                 static="#7c8aa5", dynamic="#ff5a5f", shadow="#000000"),
}
LIGHT_DIR = np.array([-0.5, -0.4, 0.8]) / np.linalg.norm([-0.5, -0.4, 0.8])


def apply_rc(theme="light"):
    import matplotlib.pyplot as plt
    t = THEMES[theme]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "figure.dpi": 150, "savefig.dpi": 300, "figure.facecolor": t["bg"],
        "savefig.facecolor": t["bg"], "text.color": t["text"], "axes.labelcolor": t["text"],
        "xtick.color": t["text"], "ytick.color": t["text"],
    })


def style_axes3d(ax, world, theme="light", labels=("x (m)", "y (m)", "z (m)"), view=(24, -58)):
    """Clean axes: transparent panes, faint grid, tidy ticks, arena wireframe and a shaded floor."""
    t = THEMES[theme]
    wx, wy, wz = world
    ax.set_facecolor(t["bg"])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(to_rgb(t["bg"]) + (0.0,))
        axis._axinfo["grid"].update(color=t["grid"], linewidth=0.5, linestyle="-")
        axis.line.set_color(t["box"])
        axis.label.set_color(t["text"])
    ax.tick_params(labelsize=7, pad=-2, colors=t["text"])
    ax.set(xlim=(0, wx), ylim=(0, wy), zlim=(0, wz))
    ax.set_xlabel(labels[0], labelpad=-6); ax.set_ylabel(labels[1], labelpad=-6); ax.set_zlabel(labels[2], labelpad=-8)
    ax.computed_zorder = False
    ax.set_box_aspect((wx, wy, wz), zoom=1.0)
    ax.set_xticks(np.arange(0, wx + 1, 5)); ax.set_yticks(np.arange(0, wy + 1, 5)); ax.set_zticks(np.arange(0, wz + 1, 2.5))
    ax.view_init(elev=view[0], azim=view[1])
    x = np.array([0, wx]); y = np.array([0, wy])
    X, Y = np.meshgrid(x, y)
    ax.plot_surface(X, Y, np.zeros_like(X), color=t["floor"], alpha=0.9, shade=False, zorder=0, linewidth=0)
    for a in range(0, int(wx) + 1, 2):
        ax.plot([a, a], [0, wy], [0, 0], c=t["grid"], lw=0.5, zorder=0.5)
    for b in range(0, int(wy) + 1, 2):
        ax.plot([0, wx], [b, b], [0, 0], c=t["grid"], lw=0.5, zorder=0.5)
    corners = [(a, b, c) for a in (0, wx) for b in (0, wy) for c in (0, wz)]
    for p in corners:
        for q in corners:
            if sum(pi != qi for pi, qi in zip(p, q)) == 1 and p < q:
                ax.plot(*zip(p, q), c=t["box"], lw=0.7, alpha=0.7)


def shaded_sphere(ax, c, r, color, alpha=0.92, n=48):
    """Lambert-shaded sphere with a soft specular highlight."""
    u, v = np.mgrid[0:2 * np.pi:complex(n), 0:np.pi:complex(n // 2 + 1)]
    nx, ny, nz = np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)
    lam = np.clip(nx * LIGHT_DIR[0] + ny * LIGHT_DIR[1] + nz * LIGHT_DIR[2], 0, 1)
    spec = lam ** 24
    base = np.array(to_rgb(color))
    rgb = base[None, None, :] * (0.40 + 0.60 * lam[..., None]) + 0.35 * spec[..., None]
    rgba = np.concatenate([np.clip(rgb, 0, 1), np.full(lam.shape + (1,), alpha)], axis=-1)
    ax.plot_surface(c[0] + r * nx, c[1] + r * ny, c[2] + r * nz, facecolors=rgba, shade=False,
                    linewidth=0, antialiased=True, rstride=1, cstride=1, zorder=3)


def floor_shadow(ax, c, r, theme="light", alpha=0.16):
    th = np.linspace(0, 2 * np.pi, 48)
    rr = np.linspace(0, r * 1.05, 2)[:, None]
    ax.plot_surface(c[0] + rr * np.cos(th), c[1] + rr * np.sin(th), np.full((2, th.size), 0.01),
                    color=THEMES[theme]["shadow"], alpha=alpha, shade=False, linewidth=0, zorder=1)


def draw_obstacles(ax, obstacles, theme="light", shadows=True, trails=True, horizon=25.0, dt_samples=6):
    t = THEMES[theme]
    for o in obstacles:
        col = t["dynamic"] if o.is_dynamic else t["static"]
        c = np.asarray(o.center0, dtype=float)
        if shadows:
            floor_shadow(ax, c, o.radius, theme)
        if o.is_dynamic and trails:
            ts = np.linspace(0, horizon, dt_samples * 4)
            P = np.array([o.position_at(s) for s in ts])
            ax.plot(P[:, 0], P[:, 1], P[:, 2], c=col, lw=1.0, ls=(0, (3, 2)), alpha=0.8, zorder=2)
        shaded_sphere(ax, c, o.radius, col)


def draw_path(ax, P, color, label=None, lw=2.0, shadow=True, theme="light"):
    P = np.asarray(P)
    if shadow:
        ax.plot(P[:, 0], P[:, 1], np.zeros(len(P)) + 0.02, c=THEMES[theme]["shadow"], lw=lw * 0.7, alpha=0.18, zorder=1)
    ax.plot(P[:, 0], P[:, 1], P[:, 2], c=color, lw=lw, label=label, solid_capstyle="round", zorder=5)


def draw_markers(ax, start, goal, theme="light"):
    t = THEMES[theme]
    for p, mk, col, s in ((start, "o", "#f59e0b", 70), (goal, "*", "#16a34a", 260)):
        ax.plot([p[0], p[0]], [p[1], p[1]], [0, p[2]], c=col, lw=0.8, ls=":", alpha=0.8)
        ax.scatter(*p, marker=mk, c=col, s=s, edgecolor=t["text"], linewidth=0.8, depthshade=False, zorder=10)
    return [Line2D([], [], marker="o", ls="", mfc="#f59e0b", mec=t["text"], ms=7, label="Start"),
            Line2D([], [], marker="*", ls="", mfc="#16a34a", mec=t["text"], ms=11, label="Goal")]


def style_chart3d(ax, theme="light", view=(26, -58)):
    """Clean 3D chart axes (surfaces, bars, ribbons): transparent panes, faint grid, tidy ticks."""
    t = THEMES[theme]
    ax.set_facecolor(t["bg"])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(to_rgb(t["floor"]) + (0.55,))
        axis._axinfo["grid"].update(color=t["grid"], linewidth=0.5, linestyle="-")
        axis.line.set_color(t["box"])
    ax.tick_params(labelsize=7, pad=-1, colors=t["text"])
    ax.set_box_aspect(None, zoom=0.85)
    ax.xaxis.labelpad = -4; ax.yaxis.labelpad = -4; ax.zaxis.labelpad = -4
    ax.view_init(elev=view[0], azim=view[1])


def chart_title(fig, title, subtitle=None, theme="light"):
    t = THEMES[theme]
    fig.suptitle(title, x=0.04, y=0.97, ha="left", fontsize=12.5, fontweight="bold", color=t["text"])
    if subtitle:
        fig.text(0.04, 0.915, subtitle, ha="left", fontsize=8.5, color=t["box"])
    fig.subplots_adjust(left=0.0, right=0.86, bottom=0.02, top=0.9)


def finish(fig, ax, title, subtitle=None, handles=None, theme="light", legend_cols=4):
    t = THEMES[theme]
    fig.suptitle(title, x=0.04, y=0.975, ha="left", fontsize=13, fontweight="bold", color=t["text"])
    if subtitle:
        fig.text(0.04, 0.925, subtitle, ha="left", fontsize=8.5, color=t["box"])
    h, l = ax.get_legend_handles_labels()
    handles = (h + (handles or []))
    if handles:
        leg = fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=legend_cols, fontsize=7.5,
                        frameon=True, fancybox=False, framealpha=0.9, edgecolor=t["grid"], facecolor=t["bg"])
        for tx in leg.get_texts():
            tx.set_color(t["text"])
    fig.subplots_adjust(left=-0.08, right=1.08, bottom=0.08, top=1.02)
