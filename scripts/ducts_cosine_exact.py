"""
ducts_cosine_exact.py -- grid-free cosine counts for the ducts (Sec. VI C,
Table III, and Appendix F 1 of the paper).  Run after ducts_dns.py.

WHY.  The cosine counts of ducts_dns.py come from the DCT of the field sampled on
a uniform grid.  At eps = 1e-3 and 1e-4 they keep growing with the grid: the
even extension of U has a kink at every wall, so the cosine coefficients decay
only like k^-2 and the tail sits at very large k.  Here we compute the
continuous cosine coefficients exactly, without any grid, from the converged
Legendre expansion (Appendix F 1).

HOW.  On [-1,1] the orthonormal cosine basis is phi_0 = 1/sqrt2,
phi_k(x) = cos(k pi (x+1)/2), k >= 1.  Using
    int_{-1}^{1} P_n(x) e^{i a x} dx = 2 i^n j_n(a)      (j_n: spherical Bessel function)
the matrix T[k, n] = int P_n phi_k is
    T[k, n] = 2 j_n(k pi/2) cos((k + n) pi/2)     (k >= 1),     T[0, n] = sqrt2 delta_{n0},
so the cosine coefficients of U are  c_ij = sum_{n,m} T_s[i,n] a_nm T_t[j,m],
with a_nm its Legendre coefficients.  Because the Legendre series has
converged (energy tail ~1e-16), Parseval gives the cosine tail of any index set
S exactly,  tail(S) = 1 - sum_{(i,j) in S} c_ij^2 / ||U||^2,  and only the
coefficients inside S are needed, so very large wavenumbers are cheap.

The best cosine set in ducts_dns.py is always the hyperbolic cross
max(i,1) max(j,1) <= K, so we compute exact counts for it, and the oracle
restricted to a large cross (stable when the cross is enlarged, checked below).

Input:   data/duct/ and data/ducts.json (from ducts_dns.py).
Outputs: adds the grid-free cosine counts and the ratios of Table III to
         data/ducts.json; writes data/ducts_legendre_<case>.npy, the normalised
         Legendre coefficients used by plugin_ducts.py and check_duct_seminorms.py.
Run:     python3 ducts_cosine_exact.py          (about 15 minutes)
"""
import json, math, sys, time
import numpy as np
from numpy.polynomial import legendre as L
from scipy.special import spherical_jn
import ducts_dns as A
import qlr_constants as lc


def legendre_coeffs(f, Ms, Mt, Ns, Nt):
    """Legendre coefficients a_ij, i <= Ms, j <= Mt, of f on [-1,1]^2 by a
    tensor Gauss rule of Ns x Nt nodes, and ||f||_2^2 from Parseval."""
    xs, ws = L.leggauss(Ns); xt, wt = L.leggauss(Nt)
    V = f(xs, xt)
    proj = lambda M, x, w: (np.arange(M + 1) + 0.5)[:, None] * L.legvander(x, M).T * w[None, :]
    a = proj(Ms, xs, ws) @ V @ proj(Mt, xt, wt).T
    norm2 = float((a**2 * np.outer(2 / (2 * np.arange(Ms + 1) + 1), 2 / (2 * np.arange(Mt + 1) + 1))).sum())
    return a, norm2


def cos_legendre_matrix(K, M):
    """T[k, n] = int P_n phi_k for k = 0..K, n = 0..M (see the header)."""
    k = np.arange(1, K + 1, dtype=float)[:, None]
    n = np.arange(M + 1)[None, :]
    T = np.zeros((K + 1, M + 1))
    T[1:] = 2 * spherical_jn(n, k * np.pi / 2) * np.cos((k + n) * np.pi / 2)
    T[1:][np.abs(np.cos((k + n) * np.pi / 2)) < 0.5] = 0.0          # exact parity zeros
    T[0, 0] = math.sqrt(2)
    return T


def cross_energies(a, norm2, Kc):
    """Exact cosine energies on the cross {max(i,1) max(j,1) <= Kc}.
    Returns arrays (level, energy) over the points of the cross."""
    Ms, Mt = a.shape[0] - 1, a.shape[1] - 1
    Ts = cos_legendre_matrix(Kc, Ms)
    Tt = cos_legendre_matrix(Kc, Mt)
    B = Ts @ a                                                       # (Kc+1, Mt+1)
    lev, en = [], []
    for i in range(Kc + 1):
        jmax = Kc // max(i, 1)
        c = Tt[: jmax + 1] @ B[i]
        j = np.arange(jmax + 1)
        lev.append(max(i, 1) * np.maximum(j, 1)); en.append(c**2 / norm2)
    return np.concatenate(lev), np.concatenate(en)


def counts_from_cross(lev, en, t2s, Kc):
    """For each squared tail target t2: size of the smallest cross with tail
    <= t2, its level, and the oracle count among the points of the cross."""
    out = []
    o = np.argsort(lev, kind="stable"); lv, ce = lev[o], np.cumsum(en[o])
    last = np.r_[np.nonzero(np.diff(lv))[0], lv.size - 1]
    tails = 1.0 - ce[last]
    es = np.cumsum(np.sort(en)[::-1])
    for t2 in t2s:
        k = int(np.argmax(tails <= t2))
        cross = int(last[k] + 1) if tails[k] <= t2 else None
        orc = int(np.argmax(1.0 - es <= t2) + 1) if (1.0 - es[-1]) <= t2 else None
        out.append({"cross": cross, "cross_level": int(lv[last[k]]) if cross else None, "oracle_in_cross": orc})
    return out


if __name__ == "__main__":
    OUTF = lc.data("ducts.json")
    res = json.load(open(OUTF))
    cases = sys.argv[1:] or list(res)
    TH = lc.THETAS
    t2s = [(th * e) ** 2 for e in A.EPS for th in TH]      # all (eps, theta) pairs
    for case in cases:
        t0 = time.time()
        AR, y, z, U, uu = A.load(case)
        f = A.mirror_spline(y, z / AR, U)
        a, norm2 = legendre_coeffs(f, 200, 200 * AR, 800, 800 * AR)
        np.save(lc.data(f"ducts_legendre_{case}.npy"), a / math.sqrt(norm2))         # normalised Legendre coefficients
        # enlarge the cross until every count is reached and the oracle is stable
        prev = None
        for Kc in (20000, 40000, 80000, 160000):
            lev, en = cross_energies(a, norm2, Kc)
            cnt = counts_from_cross(lev, en, t2s, Kc)
            done = all(c["cross"] and c["oracle_in_cross"] for c in cnt)
            print(f"[{case}] Kc={Kc}: all counts reached: {done}  ({time.time()-t0:.0f}s)", flush=True)
            if done and prev and all(abs(c["oracle_in_cross"] - p["oracle_in_cross"]) <= 0.005 * c["oracle_in_cross"]
                                     for c, p in zip(cnt, prev)):
                break
            prev = cnt if done else None
        for k, e in enumerate(A.EPS):
            r = res[case][str(e)]
            eff = e * math.sqrt(res[case]["norm_fraction"])
            part = cnt[k * TH.size:(k + 1) * TH.size]
            r["cosine_exact"] = {"cross": [c["cross"] for c in part], "oracle_in_cross": [c["oracle_in_cross"] for c in part], "Kc": Kc}
            r["best"]["cosine_exact_cross"] = lc.best_theta(r["cosine_exact"]["cross"], eff)
            r["best"]["cosine_exact_oracle"] = lc.best_theta(r["cosine_exact"]["oracle_in_cross"], eff)
            # advantages of QLR reported in Table III (cosine / QLR, queries)
            r["ratio_cos_qlr"] = r["best"]["cosine_exact_cross"]["Q"] / r["best"]["simplex"]["Q"]
            r["ratio_cos_qlr_oracle"] = r["best"]["cosine_exact_oracle"]["Q"] / r["best"]["oracle"]["Q"]
            r["ratio_fourier_cos_oracle_modes"] = r["best"]["fourier_grid_oracle"]["K"] / r["best"]["cosine_exact_oracle"]["K"]
            r["ratio_cdf_qlr"] = r["best"]["cdf_2Dstate"]["Q"] / r["best"]["qlr_simplex_2Dstate"]["Q"]
            print(f"   eps={e:g}: cos cross {r['best']['cosine_exact_cross']}, oracle {r['best']['cosine_exact_oracle']}, "
                  f"ratio {r['ratio_cos_qlr']:.0f} (oracle/oracle {r['ratio_cos_qlr_oracle']:.0f})", flush=True)
        json.dump(res, open(OUTF, "w"), indent=1, default=float)
