"""
make_endtoend_figure.py -- Fig. 5 of the paper (end-to-end classical simulation
of QLR, Sec. VI E).

Input:  data/endtoend.json, written by endtoend.py.
Output: figures/fig_endtoend.pdf

  (a) empirical distribution (CDF) of the reconstruction error ||f - f~||_2 / eps
      over the 40 random instances x 250 readouts of each family and accuracy;
      the dotted line is the guarantee ||f - f~||_2 <= eps;
  (b) residue |Delta_m| of the channel model at Re_tau = 182 and eps = 1e-3 on
      12 and 18 qubits, the target eps''_m / 16 and the sufficient bound of
      Eq. (20) for 18 qubits (odd m, whose residue vanishes by parity, are not shown).

Needs numpy and matplotlib; LaTeX is used for the fonts if it is installed.
"""
import json
import os
import shutil

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "endtoend.json")
OUT = os.path.join(HERE, "..", "figures", "fig_endtoend.pdf")

BLUE, PURPLE, INK = "#2a6fb8", "#7b3fa0", "#222222"
# LaTeX fonts, as in Fig. 1 (make_schematic_figure.py); without LaTeX the
# figure falls back to matplotlib's Computer Modern math fonts
USETEX = shutil.which("latex") is not None
plt.rcParams.update({"text.usetex": USETEX, "font.family": "serif", "mathtext.fontset": "cm",
                     "font.size": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def main():
    d = json.load(open(DATA))
    # only the random instances enter panel (a); the fixed ones are summarised in the text
    rand = [r for r in d["runs"] if not r.get("fixed")]

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.1, 3.9),
                                 gridspec_kw={"height_ratios": [1, 1], "hspace": 0.55})

    # ---------------------------------------------------------- (a) error CDF
    for kind, col in (("channel", BLUE), ("complex", PURPLE)):
        for eps, ls in (("0.001", "-"), ("0.01", "--")):
            e = np.sort(np.concatenate([r[eps]["err_over_eps"] for r in rand
                                        if r["kind"] == kind]))
            ax.step(e, np.arange(1, e.size + 1) / e.size, where="post",
                    color=col, ls=ls)
    ax.axvline(1.0, color=INK, ls=":", lw=1.0)
    ax.text(0.975, 0.5, r"guarantee $\varepsilon$", rotation=90, ha="right", va="center",
            fontsize=7)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel(r"$\|f-\tilde f\|_2/\varepsilon$")
    ax.set_ylabel("fraction of runs")
    ax.set_title("(a) reconstruction error", loc="left", fontsize=8)
    # legend: colour = family, line style = accuracy
    h = [plt.Line2D([], [], color=BLUE), plt.Line2D([], [], color=PURPLE),
         plt.Line2D([], [], color=INK), plt.Line2D([], [], color=INK, ls="--")]
    ax.legend(h, ["channel model", "complex test", r"$\varepsilon=10^{-3}$",
                  r"$\varepsilon=10^{-2}$"], loc="center right", fontsize=7, frameon=False,
              bbox_to_anchor=(0.93, 0.36))

    # ---------------------------------------------------- (b) residue of the dictionary
    res = d["residue"]
    M = res["M"]
    m = np.arange(M + 1)
    even = m % 2 == 0                          # odd residues vanish by parity
    bx.semilogy(m, res["target"], color=INK, lw=1.4, label=r"target $\varepsilon''_m/16$")
    bx.semilogy(m, res["bound_n18"], color="#555555", ls="--", label=r"bound, $n=18$")
    bx.semilogy(m[even], np.array(res["Delta_n12"])[:M + 1][even], "o", mfc="none",
                mec=BLUE, ms=4, label=r"$|\Delta_m|$, $n=12$")
    bx.semilogy(m[even], np.array(res["Delta_n18"])[:M + 1][even], "o", color=BLUE, ms=4,
                label=r"$|\Delta_m|$, $n=18$")
    bx.set_ylim(1e-11, 1e-1)
    bx.set_xlabel(r"Legendre degree $m$")
    bx.set_ylabel("residue")
    bx.set_title("(b) residue of the dictionary", loc="left", fontsize=8)
    bx.legend(fontsize=7, frameon=False, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.8)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT)
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
