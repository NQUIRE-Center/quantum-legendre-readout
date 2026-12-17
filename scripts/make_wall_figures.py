"""
make_wall_figures.py -- Figs. 2, 3 and 4 of the paper (Sec. VI, wall-bounded
turbulence).

Inputs (data/):
  dns/LM_*_mean_prof.*     Lee & Moser mean profiles (channel 2015, Couette 2018)
  profiles_dns.json        counts on the channel and Couette profiles (profiles_dns.py)
  profiles_cdf.json        comparison with CDF--Chebyshev extraction (profiles_cdf.py)
  ducts.json               counts on the duct sections (ducts_dns.py, ducts_cosine_exact.py)
  ducts_U_AR_*_360.npy     U(s,t) of two ducts on a 201 x 201 grid of [-1,1]^2 (ducts_dns.py)
  fair_comparison.json     guaranteed, measured and oracle counts (fair_comparison.py)
Outputs (figures/):
  fig_ex_profiles.pdf      Fig. 2, profiles (Sec. VI B)
  fig_ex_duct.pdf          Fig. 3, ducts (Sec. VI C)
  fig_ex_guaranteed.pdf    Fig. 4, guaranteed counts (Sec. VI D)
Run:    python3 make_wall_figures.py      (a few seconds)
"""
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap

# readers of the Lee & Moser files and the profile reconstruction of profiles_dns.py
from profiles_dns import read, full_profile

HERE = os.path.dirname(os.path.abspath(__file__))
D, OUT = os.path.join(HERE, "..", "data") + "/", os.path.join(HERE, "..", "figures") + "/"
# colour palette and plot style shared by the three figures
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK2, GRID = "#52514e", "#d9d8d4"
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 4,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.4,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
EPS = np.array([1e-2, 1e-3, 1e-4]); E = [str(e) for e in EPS]
ECOL = {"0.01": YELLOW, "0.001": AQUA, "0.0001": INK2}
ELAB = {"0.01": r"$\varepsilon=10^{-2}$", "0.001": r"$\varepsilon=10^{-3}$", "0.0001": r"$\varepsilon=10^{-4}$"}


def title(ax, s):
    """Panel title, left-aligned."""
    ax.set_title(s, loc="left", pad=4, fontsize=7.5)


# colours and labels of the four ducts in Fig. 3
SEQ = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#dbe8f8", "#9cc0ea", "#2a78d6"])
STY = {"AR_1_180": ("-", "o", r"square, $Re_\tau\approx165$"),
       "AR_1_360": ("-", "s", r"square, $Re_\tau\approx342$"),
       "AR_3_180": ("--", "o", r"AR 3, $Re_\tau\approx164$"),
       "AR_3_360": ("--", "s", r"AR 3, $Re_\tau\approx336$")}


def fig_profiles(PROF, CDF):
    """Fig. 2: channel and Couette profiles (Sec. VI B)."""
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.5))
    ax = axs[0, 0]
    xs = np.linspace(-1, 1, 2001)
    shades_b = ["#9cc0ea", "#6fa3e2", "#4a8edc", "#2a78d6", "#1a4f91"]
    shades_o = ["#f5b394", "#f08c60", "#c9501f"]
    for path, col in zip(sorted(glob.glob(D + "dns/LM_Channel_*_mean_prof.dat")), shades_b):
        m, Re = read(path); f = full_profile(m, Re, "channel"); u = f(xs)
        ax.plot(xs, u / u.max(), color=col, lw=1.0, label=rf"channel {Re:.0f}")
    for path, col in zip(sorted(glob.glob(D + "dns/LM_Couette_*_mean_prof.txt")), shades_o):
        m, Re = read(path); f = full_profile(m, Re, "couette"); u = f(xs)
        ax.plot(xs, u / u.max(), color=col, lw=1.0, label=rf"Couette {Re:.0f}")
    ax.set_xlabel(r"$s=y/h-1$"); ax.set_ylabel(r"$U/\max U$")
    ax.set_xlim(-1, 1); ax.set_ylim(-1.05, 1.05)
    ax.legend(frameon=False, fontsize=5.4, ncol=2, loc="lower right", title=r"$Re_\tau$",
              title_fontsize=5.6, handlelength=1.4, columnspacing=0.8)
    title(ax, "(a) mean velocity, DNS")

    ax = axs[0, 1]
    for flow, mk, ls in (("channel", "o", "-"), ("couette", "s", "--")):
        Re = [r["Re_tau"] for r in PROF[flow]]
        for e, mfc in (("0.001", None), ("0.0001", "white")):
            ax.loglog(Re, [r[e]["legendre"]["K"] for r in PROF[flow]], color=BLUE, ls=ls, marker=mk,
                      mfc=BLUE if mfc is None else mfc)
            ax.loglog(Re, [r[e]["cos_lowpass"]["K"] for r in PROF[flow]], color=ORANGE, ls=ls, marker=mk,
                      mfc=ORANGE if mfc is None else mfc)
    ax.text(110, 75, r"Legendre, $M+1$", color=BLUE, fontsize=6.5)
    ax.text(110, 5.5e3, r"cosine, $K$", color=ORANGE, fontsize=6.5)
    ax.plot([], [], color=INK2, marker="o", label="channel"); ax.plot([], [], color=INK2, ls="--", marker="s", mfc="white", label="Couette")
    ax.plot([], [], color=INK2, ls="none", marker="o", label=r"filled: $\varepsilon=10^{-3}$")
    ax.plot([], [], color=INK2, ls="none", marker="o", mfc="white", label=r"open: $\varepsilon=10^{-4}$")
    ax.legend(frameon=False, fontsize=5.4, loc="center right")
    ax.set_xlabel(r"$Re_\tau$"); ax.set_ylabel("coefficients needed"); ax.set_ylim(10, 4e4)
    title(ax, r"(b) index-set sizes for $U(y)$, truncation $\theta\varepsilon$")

    ax = axs[1, 0]
    for flow, mk, ls in (("channel", "o", "-"), ("couette", "s", "--")):
        Re = [r["Re_tau"] for r in PROF[flow]]
        for e in E:
            ax.loglog(Re, [r[e]["ratio_lowpass"] for r in PROF[flow]], color=ECOL[e], ls=ls, marker=mk,
                      mfc=ECOL[e] if flow == "channel" else "white", label=ELAB[e] if flow == "channel" else None)
    ax.set_xlabel(r"$Re_\tau$ (channel: filled, Couette: open)"); ax.set_ylabel(r"$Q_{\rm cos}/Q_{\rm QLR}$")
    ax.legend(frameon=False, fontsize=5.6, loc="lower right"); ax.set_ylim(8, 6e3)
    title(ax, "(c) advantage over cosine readout")

    ax = axs[1, 1]
    for flow, mk, ls in (("channel", "o", "-"), ("couette", "s", "--")):
        Re = [r["Re_tau"] for r in CDF[flow]]
        for e in E:
            ax.loglog(Re, [r[e]["ratio"] for r in CDF[flow]], color=ECOL[e], ls=ls, marker=mk,
                      mfc=ECOL[e] if flow == "channel" else "white")
    ax.set_xlabel(r"$Re_\tau$"); ax.set_ylabel(r"$Q_{\rm CDF}/Q_{\rm QLR}$"); ax.set_ylim(3e3, 3e6)
    title(ax, "(d) advantage over CDF–Chebyshev extraction")
    fig.tight_layout(h_pad=1.0, w_pad=1.5)
    fig.savefig(OUT + "fig_ex_profiles.pdf")
    plt.close(fig)


def fig_duct(PROF, DUCT):
    """Fig. 3: ducts (Sec. VI C)."""
    fig = plt.figure(figsize=(7.0, 4.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[0.85, 1.15], hspace=0.45, wspace=0.6)
    g = np.linspace(-1, 1, 201)
    for k, (case, AR, ttl) in enumerate([("AR_1_360", 1, r"(a) square, $Re_\tau\approx342$"),
                                          ("AR_3_360", 3, r"(b) aspect ratio 3, $Re_\tau\approx336$")]):
        ax = fig.add_subplot(gs[0, 0] if k == 0 else gs[0, 1:])
        U = np.load(D + f"ducts_U_{case}.npy")
        im = ax.pcolormesh(AR * g, g, U, cmap=SEQ, shading="auto", rasterized=True, vmin=0, vmax=1.3)
        ax.contour(AR * g, g, U, levels=np.arange(0.2, 1.31, 0.1), colors=INK2, linewidths=0.35)
        ax.set_aspect("equal"); ax.grid(False); ax.set_xlabel("$z/h$"); ax.set_ylabel("$y/h$")
        title(ax, ttl)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02); cb.set_label(r"$U/U_b$", labelpad=1)
    ax = fig.add_subplot(gs[1, :2])
    for case, (ls, mk, lab) in STY.items():
        r = DUCT[case]
        ax.loglog(1 / EPS, [r[e]["best"]["simplex"]["K"] for e in E], color=BLUE, ls=ls, marker=mk,
                  mfc=BLUE if ls == "-" else "white")
        ax.loglog(1 / EPS, [r[e]["best"]["cosine_exact_cross"]["K"] for e in E], color=ORANGE, ls=ls, marker=mk,
                  mfc=ORANGE if ls == "-" else "white")
    ax.text(2e3, 1.6e2, r"Legendre, simplex $\mathcal{T}_T$", color=BLUE, fontsize=6.5)
    ax.text(1.1e2, 6e4, "cosine, hyperbolic cross", color=ORANGE, fontsize=6.5)
    ax.set_xlabel(r"$1/\varepsilon$"); ax.set_ylabel("coefficients needed")
    title(ax, "(c) index-set sizes for $U(y,z)$")
    ax = fig.add_subplot(gs[1, 2:])
    for case, (ls, mk, lab) in STY.items():
        ax.loglog(1 / EPS, [DUCT[case][e]["ratio_cos_qlr"] for e in E], color=BLUE, ls=ls,
                  marker=mk, mfc=BLUE if ls == "-" else "white", label="2D " + lab)
    for rr, mk in zip(PROF["channel"][:2], ("o", "s")):
        ax.loglog(1 / EPS, [rr[e]["ratio_lowpass"] for e in E], color=INK2, ls=":", marker=mk, mfc="white",
                  label=rf"1D channel, $Re_\tau={rr['Re_tau']:.0f}$")
    ax.set_xlabel(r"$1/\varepsilon$"); ax.set_ylabel(r"$Q_{\rm cos}/Q_{\rm QLR}$")
    ax.legend(frameon=False, fontsize=5.6, loc="upper left"); ax.set_ylim(20, 2e4)
    title(ax, "(d) advantage over cosine readout")
    fig.savefig(OUT + "fig_ex_duct.pdf")
    plt.close(fig)


def fig_guaranteed(TV):
    """Fig. 4: guaranteed, measured and oracle counts (Sec. VI D)."""
    rows = lambda ex: [r for r in TV if r["example"] == ex]
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.6), gridspec_kw={"height_ratios": [1.15, 1]})
    ch = [r for r in rows("profiles") if r["case"].startswith("channel") and r["eps"] == 1e-3]
    Re = [float(r["case"].split("=")[1]) for r in ch]
    du = [r for r in rows("ducts") if r["eps"] == 1e-3]
    X2 = np.arange(len(du)); lab2 = ["AR 1, 165", "AR 1, 342", "AR 3, 164", "AR 3, 336"]
    for ax, X, rr in ((axs[0, 0], Re, ch), (axs[0, 1], X2, du)):
        plot = ax.loglog if ax is axs[0, 0] else ax.semilogy
        for side, col in (("QLR", BLUE), ("cos", ORANGE)):
            plot(X, [r[f"Q_{side}_guaranteed_exact"] for r in rr], color=col, ls="--", marker="^", mfc="white")
            plot(X, [r[f"Q_{side}_measured"] for r in rr], color=col, ls="-", marker="o")
            plot(X, [r[f"Q_{side}_oracle"] for r in rr], color=col, ls=":", marker="D", mfc="white")
        ax.set_ylabel("queries")
    axs[0, 0].set_xlabel(r"$Re_\tau$ (channel)")
    axs[0, 0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0, 0].set_xticks([200, 500, 1000, 2000, 5000]); axs[0, 0].set_xticklabels(["200", "500", "1000", "2000", "5000"])
    title(axs[0, 0], r"(a) Profiles: queries at $\varepsilon=10^{-3}$")
    title(axs[0, 1], r"(b) Ducts: queries at $\varepsilon=10^{-3}$")
    axs[0, 1].set_xticks(X2); axs[0, 1].set_xticklabels(lab2, fontsize=6.5)
    h = [plt.Line2D([], [], color=BLUE, ls="--", marker="^", mfc="white"),
         plt.Line2D([], [], color=BLUE, marker="o"),
         plt.Line2D([], [], color=BLUE, ls=":", marker="D", mfc="white"),
         plt.Line2D([], [], color=ORANGE, ls="--", marker="^", mfc="white"),
         plt.Line2D([], [], color=ORANGE, marker="o"),
         plt.Line2D([], [], color=ORANGE, ls=":", marker="D", mfc="white")]
    fig.legend(h, ["QLR, guaranteed", "QLR, measured", "QLR, oracle",
                   "cosine, guaranteed", "cosine, measured", "cosine, oracle"],
               loc="upper center", ncol=6, frameon=False, fontsize=6.2, bbox_to_anchor=(0.5, 1.035))
    ax = axs[1, 0]
    for flow, mk, ls in (("channel", "o", "-"), ("couette", "s", "--")):
        for e in EPS:
            rr = [r for r in rows("profiles") if r["case"].startswith(flow) and r["eps"] == e]
            X = [float(r["case"].split("=")[1]) for r in rr]
            ax.loglog(X, [r["ratio_guaranteed_exact"] for r in rr], color=ECOL[str(e)], ls=ls, marker=mk,
                      mfc=ECOL[str(e)] if flow == "channel" else "white",
                      label=ELAB[str(e)] if flow == "channel" else None)
    ax.set_xlabel(r"$Re_\tau$ (channel: filled, Couette: open)")
    ax.set_ylabel(r"$Q_{\rm cos}/Q_{\rm QLR}$, guaranteed")
    ax.legend(frameon=False, fontsize=5.6, loc="lower right")
    title(ax, "(c) Profiles: guaranteed advantage")
    ax = axs[1, 1]
    for e in EPS:
        rr = [r for r in rows("ducts") if r["eps"] == e]
        ax.semilogy(X2, [r["ratio_guaranteed_exact"] for r in rr], color=ECOL[str(e)], marker="^", label=ELAB[str(e)])
        ax.semilogy(X2, [r["ratio_measured"] for r in rr], color=ECOL[str(e)], ls=":", marker="o", mfc="white")
    ax.plot([], [], color=INK2, marker="^", label="guaranteed"); ax.plot([], [], color=INK2, ls=":", marker="o", mfc="white", label="measured")
    ax.set_xticks(X2); ax.set_xticklabels(lab2, fontsize=6.5)
    ax.set_ylabel(r"$Q_{\rm cos}/Q_{\rm QLR}$"); ax.legend(frameon=False, fontsize=5.6, loc="lower right", ncol=3)
    ax.set_ylim(15, 1e4)
    title(ax, "(d) Ducts: guaranteed and measured advantage")
    for a in axs[1]:
        a.set_ylim(top=a.get_ylim()[1])
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    fig.savefig(OUT + "fig_ex_guaranteed.pdf")


def main():
    PROF = json.load(open(D + "profiles_dns.json"))
    CDF = json.load(open(D + "profiles_cdf.json"))
    DUCT = json.load(open(D + "ducts.json"))
    TV = json.load(open(D + "fair_comparison.json"))
    os.makedirs(OUT, exist_ok=True)
    fig_profiles(PROF, CDF)
    fig_duct(PROF, DUCT)
    fig_guaranteed(TV)
    print("wrote fig_ex_profiles.pdf, fig_ex_duct.pdf, fig_ex_guaranteed.pdf in", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
