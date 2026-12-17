"""
check_duct_seminorms.py -- robustness of the derivative functionals used by the
guaranteed counts of the ducts (Sec. VI D and Appendix F 4, "Sensitivity to the
implementation"): the cosine constants W and W_s, and the Korobov seminorms
V_1, V_2 of Eq. (54).

They are recomputed from
  (a) the quintic spline built on every second mesh point, and
  (b) the clean Legendre polynomial of the duct (total degree <= T_clean, from
      plugin_ducts.py), which carries no interpolation noise,
and compared with the values from the spline on the full mesh.  The cosine bound
of guaranteed_cosine_ducts.py uses the smaller of the spline and polynomial
values of W, in favour of the cosine readout.

Inputs: data/duct/, data/plugin_ducts.json, data/ducts_legendre_<case>.npy.
Output: data/check_duct_seminorms.json (read by guaranteed_cosine_ducts.py).
Run:    python3 check_duct_seminorms.py      (about 30 minutes)
"""
import json
import math

import numpy as np
from numpy.polynomial import legendre as Lg
from scipy.special import roots_legendre

import ducts_dns as A
import guaranteed_cosine_ducts as C
import qlr_constants as lc

# tensor Gauss rule on [-1,1]^2, the same as in guaranteed_cosine_ducts.py
x, w = roots_legendre(C.NQ)
G = np.outer(w, w)
S, T = np.meshgrid(x, x, indexing="ij")
one = np.ones_like(x)


def functionals(d):
    """W, W_s, V_1, V_2 of a function given through its derivatives
    d(s, t, ds, dt) = d^{ds+dt} f / ds^ds dt^dt (normalised function)."""
    # mixed variation W (see guaranteed_cosine_ducts.py)
    W = 0.0
    for tb in (-1.0, 1.0):
        W += abs(d(np.array([1.0]), np.array([tb]), 1, 1)[0]) + abs(d(np.array([-1.0]), np.array([tb]), 1, 1)[0]) \
             + (w * np.abs(d(x, tb * one, 2, 1))).sum()
    W += (w * (np.abs(d(one, x, 1, 2)) + np.abs(d(-one, x, 1, 2)))).sum() + (G * np.abs(d(S, T, 2, 2))).sum()
    # one-direction variation W_s
    Ws = ((w * (np.abs(d(one, x, 1, 0)) + np.abs(d(-one, x, 1, 0)))).sum() + (G * np.abs(d(S, T, 2, 0))).sum()) / math.sqrt(2)
    # Korobov seminorms: derivatives of order k in at least one variable, with the weights (1-s^2)^a (1-t^2)^b
    V = {}
    for k in (1, 2):
        idx = [(k, j) for j in range(k + 1)] + [(j, k) for j in range(k)]
        V[k] = math.sqrt(sum((G * d(S, T, a, b) ** 2 * (1 - S**2) ** a * (1 - T**2) ** b).sum() for a, b in idx))
    return {"W": float(W), "Ws": float(Ws), "V1": V[1], "V2": V[2]}


def main():
    T2 = json.load(open(lc.data("plugin_ducts.json")))["duct"]
    out = {}
    for case in ("AR_1_180", "AR_1_360", "AR_3_180", "AR_3_360"):
        AR, y, z, U, uu = A.load(case)
        res = {}
        # (a) spline from every mesh point (stride 1) and from every second one (stride 2)
        for stride in (1, 2):
            f = A.mirror_spline(y, z / AR, U, stride=stride)
            nrm = math.sqrt((G * f(x, x) ** 2).sum())
            res[f"spline_stride{stride}"] = functionals(
                lambda a_, b_, ds=0, dt=0: f.ev(a_, b_, dx=ds, dy=dt) / nrm)
        # (b) the Legendre polynomial truncated at the clean total degree
        a = np.load(lc.data(f"ducts_legendre_{case}.npy"))
        Tc = T2[case]["T_clean"]
        I, J = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[1]), indexing="ij")
        ac = np.where(I + J <= Tc, a, 0.0)[: Tc + 1, : Tc + 1]

        def dpoly(a_, b_, ds=0, dt=0):
            c = Lg.legder(Lg.legder(ac, ds, axis=0), dt, axis=1) if (ds or dt) else ac
            return Lg.legval2d(a_, b_, c)

        res["clean_polynomial"] = functionals(dpoly)
        out[case] = res
        print(case, {k: {q: round(v, 3) for q, v in r.items()} for k, r in res.items()}, flush=True)
    json.dump(out, open(lc.data("check_duct_seminorms.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
