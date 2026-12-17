"""
make_schematic_figure.py -- Fig. 1 of the paper (schematic of quantum Legendre readout).

  (a) a function with wall layers, amplitude-encoded on the uniform grid of N = 2^5 points
      (bars, amplitudes sqrt(h) f(x_j) with the normalization h sum_j |f(x_j)|^2 = 1), and the
      Legendre polynomials P_0, P_2, P_5 (lines) with the trapezoidal-weighted values
      w_j P_m(x_j) (dots), halved at the two endpoints;
  (b) the circuit that reads one coefficient: a Hadamard test on V_m^{w dagger}(1_a (x) U_psi),
      read by amplitude estimation and a median of R runs, and the construction of V_m^w;
  (c) the classical and quantum steps of Algorithm 1.

Needs numpy, scipy, matplotlib and a LaTeX installation (text.usetex, packages amsmath and
dsfont).  No data.  Output: figures/fig_schematic.pdf
Run:  python3 make_schematic_figure.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Arc
from scipy.special import eval_legendre

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures", "fig_schematic.pdf")

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{dsfont}",
    "font.family": "serif", "font.size": 8,
    "axes.linewidth": 0.8, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})

INK = "#222222"
GRAYBOX, GRAYEDGE = "#f1f1f1", "#3a3a3a"
BLUEBOX, BLUEEDGE = "#e4eef9", "#2a5fa8"
BLUES = {0: "#8db8e6", 2: "#4f8fd1", 5: "#1f5aa0"}   # light to dark
BARC, BARE = "#d9d9d9", "#7a7a7a"


# ------------------------------------------------------------------ panel (a)
def panel_a(ax):
    n = 5
    N = 2 ** n
    x = np.linspace(-1.0, 1.0, N)              # closed uniform grid, Eq. (2)
    h = 2.0 / (N - 1)
    # a function with thin wall layers at both ends, slightly asymmetric
    f = (1 - np.exp(-(1 + x) / 0.10)) * (1 - np.exp(-(1 - x) / 0.06)) * (1 + 0.25 * x)
    f /= np.sqrt(h * np.sum(np.abs(f) ** 2))   # normalization h sum |f|^2 = 1
    amp = np.sqrt(h) * f                       # amplitudes of |psi>
    w = np.ones(N); w[0] = w[-1] = 0.5         # trapezoidal weights

    ax.bar(x, amp, width=0.85 * h, color=BARC, edgecolor=BARE, linewidth=0.4, zorder=1)
    ax.axhline(0, color=INK, lw=0.5, zorder=0)
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-0.33, 0.33)
    ax.set_xlabel(r"grid point $x_j$")
    ax.set_ylabel(r"amplitude $\sqrt{h}\,f(x_j)$")
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])

    ax2 = ax.twinx()
    ax2.set_ylim(-1.33, 1.33)
    xs = np.linspace(-1, 1, 400)
    for m in (0, 2, 5):
        c = BLUES[m]
        ax2.plot(xs, eval_legendre(m, xs), color=c, lw=1.2, zorder=3)
        ax2.plot(x, w * eval_legendre(m, x), "o", color=c, ms=3.2, zorder=4)
    ax2.set_ylabel(r"$P_m(x)$ (lines), $w_jP_m(x_j)$ (dots)", color=BLUES[5])
    ax2.tick_params(axis="y", colors=BLUES[5])
    ax2.spines["right"].set_color(BLUES[5])
    ax2.set_yticks([-1, -0.5, 0, 0.5, 1])
    # endpoint halving
    for xe in (-1.0, 1.0):
        ax2.annotate("", xy=(xe, 0.58), xytext=(xe, 0.97),
                     arrowprops=dict(arrowstyle="->", color=INK, lw=0.7))
    ax2.text(0.0, 1.19, r"endpoint weights $w_0=w_{N-1}=\tfrac12$", ha="center",
             va="center", fontsize=7.5, color=INK)
    ax2.text(-0.62, 0.84, r"$m=0$", color=BLUES[0], fontsize=7.5)
    ax2.text(-0.45, -0.78, r"$m=2$", color=BLUES[2], fontsize=7.5)
    ax2.text(0.38, -0.78, r"$m=5$", color=BLUES[5], fontsize=7.5)
    ax.set_title(r"(a) state and Legendre states, $N=2^5$", loc="left", fontsize=8.5, pad=4)


# ------------------------------------------------------------------ helpers
def box(ax, x, y, w, h, text, blue=False, fs=7.5, dashed=False, lw=0.9):
    fc, ec = (BLUEBOX, BLUEEDGE) if blue else (GRAYBOX, GRAYEDGE)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=fc, ec=ec, lw=lw, ls="--" if dashed else "-", zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=4,
            color=INK)


def gate(ax, x, y, w, h, text, fc="white", ec=INK, dashed=False, fs=8):
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc=fc, ec=ec, lw=0.9,
                           ls="--" if dashed else "-", zorder=4))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=5, color=INK)


def text_width(ax, text, fs):
    """Width of a (usetex) text in data units of ax."""
    from matplotlib.backend_bases import _get_renderer
    t = ax.text(0, 0, text, fontsize=fs, ha="center", va="center")
    bb = t.get_window_extent(_get_renderer(ax.figure))
    t.remove()
    xs = ax.transData.inverted().transform(bb)[:, 0]
    return xs[1] - xs[0]


def row(ax, specs, y, h, x0, x1, fs, gap, color=INK):
    """Boxes sized to their text, spread over [x0, x1] and joined by arrows.
    specs: list of (text, blue)."""
    nat = [text_width(ax, t, fs) for t, _ in specs]
    free = (x1 - x0) - sum(nat) - gap * (len(specs) - 1)
    pad = free / len(specs)
    assert pad > 1.0, "boxes do not fit"
    x = x0
    for i, ((t, blue), w) in enumerate(zip(specs, nat)):
        box(ax, x, y, w + pad, h, t, blue=blue, fs=fs)
        if i < len(specs) - 1:
            arrow(ax, x + w + pad + 0.3, y + h / 2, x + w + pad + gap - 0.3, y + h / 2,
                  color=color)
        x += w + pad + gap


def arrow(ax, x0, y0, x1, y1, color=INK, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=0.8, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=7), zorder=2)


# ------------------------------------------------------------------ panel (b)
def panel_b(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")
    ax.text(0, 66, r"(b) one coefficient: Hadamard test and amplitude estimation",
            fontsize=8.5, va="top")
    yc, ys, ya = 47.0, 38.0, 30.5          # control, system, ancilla wires
    x0, x1 = 10.0, 95.0
    ax.text(x0 - 1.5, yc, r"$|0\rangle$", ha="right", va="center", fontsize=8)
    ax.text(x0 - 1.5, ys, r"$|0^n\rangle$", ha="right", va="center", fontsize=8)
    ax.text(x0 - 1.5, ya, r"$|0\rangle_a$", ha="right", va="center", fontsize=8)
    for y in (yc, ys, ya):
        ax.plot([x0, x1], [y, y], color=INK, lw=0.8, zorder=1)
    # register slash
    ax.plot([x0 + 2.2, x0 + 3.8], [ys - 1.3, ys + 1.3], color=INK, lw=0.8)
    ax.text(x0 + 4.4, ys + 2.0, r"$n$", fontsize=7)
    # amplitude-estimation frame
    ax.add_patch(FancyBboxPatch((x0 + 5.5, ya - 5.0), 79.0, yc - ya + 12.5,
                                boxstyle="round,pad=0,rounding_size=1.5", fc="none",
                                ec="#777777", lw=1.0, ls="--", zorder=0))
    ax.text(x0 + 45, yc + 9.6, r"amplitude estimation, $Q_m$ rounds; median of $R$ runs "
            r"$\to\hat\mu^{\rm re},\ \hat\mu^{\rm im}$", ha="center", va="center", fontsize=7.5)
    # gates
    gate(ax, 20, yc, 5, 4.5, r"$H$")
    xu = 31
    ax.plot([xu, xu], [yc, ys + 2.6], color=INK, lw=0.8, zorder=2)
    ax.plot(xu, yc, "o", color=INK, ms=4, zorder=5)
    gate(ax, xu, ys, 8, 5.2, r"$U_\psi$", fc=GRAYBOX)
    xv = 46
    ax.plot([xv, xv], [yc, ys + 3.0], color=INK, lw=0.8, zorder=2)
    ax.plot(xv, yc, "o", color=INK, ms=4, zorder=5)
    ax.add_patch(Rectangle((xv - 5.5, ya - 3.0), 11, ys - ya + 6.0, fc=BLUEBOX, ec=BLUEEDGE,
                           lw=0.9, zorder=4))
    ax.text(xv, (ys + ya) / 2, r"$V_m^{w\,\dagger}$", ha="center", va="center", fontsize=8.5,
            zorder=5)
    gate(ax, 66, yc, 5.5, 4.5, r"$S^\dagger$", dashed=True)
    ax.text(66, yc - 4.6, r"(for Im)", ha="center", va="center", fontsize=6.5)
    gate(ax, 75, yc, 5, 4.5, r"$H$")
    # measurement
    gate(ax, 85, yc, 6, 4.5, "")
    ax.add_patch(Arc((85, yc - 1.2), 4.0, 3.6, theta1=0, theta2=180, color=INK, lw=0.8,
                     zorder=6))
    ax.plot([85, 86.8], [yc - 1.2, yc + 1.5], color=INK, lw=0.8, zorder=6)
    # construction of V_m^w
    arrow(ax, xv, ya - 3.0, xv, 18.5, color=BLUEEDGE, ls=":")
    ax.text(1, 16.0, r"$V_m^w$ prepares $|P_m^w\rangle$ exactly ($U_m$ flags $|P_m\rangle$ "
            r"with amplitude $\alpha_m$):", fontsize=7.2, color=BLUEEDGE, va="center")
    row(ax, [(r"$H^{\otimes n}$", True),
             (r"$P_m$ of the ramp $2L_N-\mathds{1}$" "\n" r"via signal processing", True),
             (r"$U_W$" "\n" r"(weights $w_j$)", True),
             (r"exact amplification" "\n" r"$\mathcal{O}\big((m+1)^{1/2}\big)$ rounds", True)],
        y=2.0, h=10.5, x0=0.3, x1=99.7, fs=6.6, gap=2.4, color=BLUEEDGE)


# ------------------------------------------------------------------ panel (c)
def panel_c(ax):
    ax.set_xlim(0, 100); ax.set_ylim(0, 22); ax.axis("off")
    ax.text(0.5, 21.5, r"(c) classical preprocessing, quantum loop, classical postprocessing "
            r"(Algorithm 1)", fontsize=8.5, va="top")
    row(ax, [(r"$k,\ \mathcal{V}_k,\ C_f,$" "\n" r"$\varepsilon,\ \gamma,\ p$", False),
             (r"degree $M$ and share $\theta$;" "\n"
              r"$\varepsilon''_m,\ \Lambda_m,\ \alpha_m^w,\ \delta_m$ in closed form", False),
             (r"quantum loop $m=0,\dots,M$:" "\n"
              r"panel (b), $Q_m=\lceil\pi/\delta_m+\pi\rceil$", True),
             (r"$\hat a_m=\Lambda_m(2\hat\mu^{\rm re}-1)$" "\n"
              r"$\quad+\,i\Lambda_m(2\hat\mu^{\rm im}-1)$", False),
             (r"$\tilde f=\hat a_0P_0+\dots+\hat a_MP_M$," "\n"
              r"evaluated anywhere" "\n" r"by Clenshaw recurrence", False)],
        y=1.0, h=14.0, x0=0.5, x1=99.5, fs=7.0, gap=2.2)


def main():
    fig = plt.figure(figsize=(7.03, 3.62))
    ax_a = fig.add_axes([0.075, 0.415, 0.305, 0.53])
    ax_b = fig.add_axes([0.468, 0.33, 0.532, 0.67])
    ax_c = fig.add_axes([0.0, 0.0, 1.0, 0.27])
    panel_a(ax_a)
    panel_b(ax_b)
    panel_c(ax_c)
    fig.savefig(OUT)
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
