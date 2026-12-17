"""
plugin_ducts.py -- a "plug-in" estimate of the analytic bound for the ducts, and
the clean degree T_clean of their Legendre expansions.  A diagnostic: its counts
are NOT among the guaranteed counts of the paper (Table IV uses only the
a-priori Korobov bound for the ducts, see guaranteed_cosine_ducts.py), but
T_clean is used by guaranteed_cosine_ducts.py and check_duct_seminorms.py.

WHY A PLUG-IN.  The bound of Lemma 14 (simplex, analytic functions) needs rho
and max |U| on the polyellipse E_rho x E_rho.  For DNS data neither is known,
since the data live on the real square only, and there is no analytic model of
the duct.  The closest thing to the a-priori number is to read the two
ingredients off the coefficients:
  * rho_fit: geometric decay rate of the shell energies e_T = sum_{i+j=T} E_ij,
    fitted on the upper half of the clean range [T_clean/2, T_clean], where
    T_clean is the first shell below the noise floor 1e-11 (beyond it the
    shells reflect the interpolation of the tabulated DNS, not the flow);
  * max |U| on E_rho^2 for rho < rho_fit: the Legendre series truncated at
    T_clean, evaluated on the boundary torus.
  The bound is then minimised over rho in (1, rho_fit), as in the rigorous cases.
This is not a priori, since it uses the coefficients.

PHYSICS CAP.  For the analytic channel and Couette models (guaranteed_profiles.py)
the nearest singularity of U is a branch point at a universal position,
zeta+ = 3.84 + 4.2i wall units from the wall, for every Re_tau.  The near-wall
layer of the duct is the same physics, so in each direction the duct profile
cannot be analytic beyond rho_phys = rho_of(-1 + zeta+/(L Re_tau)), L the
half-length of that side in the mapped variable (1 for y, AR for z) and Re_tau
the centre-plane value.  The "capped" estimate restricts rho to
(1, min(rho_fit, rho_phys)).

CALIBRATION.  To see how good the estimate is, the same plug-in is applied to the
one-variable DNS profiles, where the rigorous bound on the analytic model is
available (data/guaranteed_profiles.json).

Inputs: data/dns/, data/guaranteed_profiles.json, data/ducts.json and
        data/ducts_legendre_<case>.npy (from ducts_cosine_exact.py).
Output: data/plugin_ducts.json
Run:    python3 plugin_ducts.py      (a few seconds)
"""
import json, math, glob
import numpy as np
from numpy.polynomial import legendre as L
import qlr_constants as lc
import bernstein as B

EPS = [1e-2, 1e-3, 1e-4]
FLOOR = 1e-11            # noise floor of the shell energies (see the header)


def fit_rho(shell):
    """rho from e_T ~ C rho^{-2T} on [T_clean/2, T_clean]."""
    below = np.nonzero(shell < FLOOR)[0]
    Tc = int(below[0]) if below.size else shell.size - 1
    T = np.arange(Tc // 2, Tc + 1)
    T = T[shell[T] > 0]
    slope = np.polyfit(T, np.log(shell[T]), 1)[0]
    return math.exp(-slope / 2), Tc


# universal position of the branch point of the wall-model profile, in wall units
ZETA = 3.84 + 4.2j


def rho_phys(Re, L=1):
    """Bernstein parameter of the ellipse through the branch point of a wall
    layer at Re_tau = Re, on a side of half-length L."""
    return float(B.rho_of(-1 + ZETA / (L * Re)))


def plugin_1d(a, n=2000, cap=None):
    """Plug-in ingredients for one variable.  a: Legendre coefficients of the
    normalised profile.  Returns (rho_fit, clean degree, rhos, max |f| on each E_rho)."""
    e = a**2 * 2 / (2 * np.arange(a.size) + 1)
    # even/odd profiles: pair degrees so that the zero ones do not break the fit
    shell = e[:-1:2] + e[1::2]                                       # degrees (2k, 2k+1)
    rho2, kc = fit_rho(shell)
    rho_fit, Mc = math.sqrt(rho2), 2 * kc + 1                       # shell index k <-> degree 2k
    top = min(rho_fit, cap) if cap else rho_fit
    rhos = 1 + (top - 1) * np.linspace(0.05, 0.98, 30)
    fm = [np.abs(L.legval(B.ellipse_points(r, n), a[:Mc + 1])).max() for r in rhos]
    return rho_fit, Mc, rhos, np.array(fm)


def plugin_2d(a, n=500, cap=None):
    """The same for two variables; a[i, j]: normalised Legendre coefficients."""
    Ms, Mt = a.shape[0] - 1, a.shape[1] - 1
    E = a**2 * np.outer(2 / (2 * np.arange(Ms + 1) + 1), 2 / (2 * np.arange(Mt + 1) + 1))
    I, J = np.meshgrid(np.arange(Ms + 1), np.arange(Mt + 1), indexing="ij")
    shell = np.bincount((I + J).ravel(), weights=E.ravel())
    shell2 = shell[:-1:2] + shell[1::2]                              # even-even field: pair shells
    rho2, kc = fit_rho(shell2)
    rho_fit, Tc = math.sqrt(rho2), 2 * kc + 1
    at = np.where(I + J <= Tc, a, 0.0)[: Tc + 1, : Tc + 1]
    top = min(rho_fit, cap) if cap else rho_fit
    rhos = 1 + (top - 1) * np.linspace(0.05, 0.98, 30)
    fm = []
    for r in rhos:
        z = B.ellipse_points(r, n)
        P = L.legvander(z, Tc)                                       # (n, Tc+1)
        fm.append(float(np.abs(P @ at @ P.T).max()))
    return rho_fit, Tc, rhos, np.array(fm)


def main():
    out = {"calibration_1d": [], "duct": {}}
    TH = lc.THETAS
    # ---- calibration on the channel and Couette DNS profiles (against the rigorous model bound) ----
    GP = json.load(open(lc.data("guaranteed_profiles.json")))
    from profiles_dns import DNS, read, full_profile, legendre_coeffs
    for path in sorted(glob.glob(DNS + "/*mean_prof*")):
        flow = "couette" if "Couette" in path else "channel"
        mean, Re = read(path)
        a = legendre_coeffs(full_profile(mean, Re, flow))
        a = a / math.sqrt((a**2 * 2 / (2 * np.arange(a.size) + 1)).sum())
        rho_fit, Mc, rhos, fm = plugin_1d(a)
        _, _, rhos_c, fm_c = plugin_1d(a, cap=rho_phys(Re))
        rig = next(r for r in GP[flow] if abs(r["Re_tau"] - Re) < 1e-6)
        rec = {"flow": flow, "Re_tau": Re, "rho_fit": rho_fit, "rho_max_model": rig["rho_max"], "M_clean": Mc}
        for eps in EPS:
            ts = [th * eps for th in TH]
            rec[str(eps)] = {"plugin": [B.best_over_rho(rhos, fm, t, 1)["count"] for t in ts],
                             "plugin_capped": [B.best_over_rho(rhos_c, fm_c, t, 1)["count"] for t in ts],
                             "rigorous_model": rig[str(eps)]["K_theory"], "simplex_dns": rig[str(eps)]["K_simplex_dns"]}
        out["calibration_1d"].append(rec)
        print(f"[1D {flow} {Re:.0f}] rho_fit {rho_fit:.4f} vs model rho_max {rig['rho_max']:.4f}", flush=True)
    # ---- the ducts ----
    R2 = json.load(open(lc.data("ducts.json")))
    # centre-plane Re_tau of each duct (Vinuesa et al.)
    RE_C = {"AR_1_180": 177.86, "AR_1_360": 356.26, "AR_3_180": 178.52, "AR_3_360": 362.78}
    for case in ("AR_1_180", "AR_1_360", "AR_3_180", "AR_3_360"):
        a = np.load(lc.data(f"ducts_legendre_{case}.npy"))                         # normalised Legendre coefficients
        AR = int(case[3])
        cap = min(rho_phys(RE_C[case], 1), rho_phys(RE_C[case], AR))
        rho_fit, Tc, rhos_f, fm_f = plugin_2d(a)
        _, _, rhos, fm = plugin_2d(a, cap=cap)
        rec = {"rho_fit": rho_fit, "rho_phys": cap, "T_clean": Tc}
        for eps in EPS:
            ts = [th * eps for th in TH]
            b = [B.best_over_rho(rhos, fm, t, 2) for t in ts]
            rec[str(eps)] = {"theory_plugin": b, "K_theory": [x["count"] for x in b],
                             "K_theory_fit_only": [B.best_over_rho(rhos_f, fm_f, t, 2)["count"] for t in ts],
                             "K_simplex": R2[case][str(eps)]["legendre"]["simplex"],
                             "K_oracle": R2[case][str(eps)]["legendre"]["oracle"]}
        out["duct"][case] = rec
        print(f"[{case}] rho_fit {rho_fit:.4f}, rho_phys {cap:.4f}, T_clean {Tc}", flush=True)
    json.dump(out, open(lc.data("plugin_ducts.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
