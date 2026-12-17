"""
guaranteed_cosine_ducts.py -- a-priori ("guaranteed") counts for the cosine
readout in two variables and for the Korobov bound of QLR (Lemma 12), on the
duct sections (Sec. VI D, Table IV, Fig. 4; Appendix F 4).

The function is the quintic tensor spline of the DNS mean velocity on the unit
square (s = y, t = z/AR; ducts_dns.py), normalised to ||U||_2 = 1.  Its
derivatives are taken from the spline; their robustness is checked by
check_duct_seminorms.py.

COSINE BOUND (two variables).  Applying the one-variable identity
    int f phi_i = [f'(1)(-1)^i - f'(-1)]/w_i^2 - (1/w_i^2) int f'' phi_i
first in s and then in t gives, rigorously, for i, j >= 1
    |c_ij| <= W / (w_i^2 w_j^2),
    W = sum_{t=+-1} [ |f_st(1,t)| + |f_st(-1,t)| + int |f_sst(s,t)| ds ]
      + int [ |f_stt(1,t)| + |f_stt(-1,t)| + int |f_sstt| ds ] dt ,
and also |c_ij| <= sqrt2 W_s / w_i^2 and |c_ij| <= sqrt2 W_t / w_j^2 (one direction only),
W_s = (1/sqrt2) int [ |f_s(1,t)| + |f_s(-1,t)| + int |f_ss| ds ] dt, and W_t likewise.
On the axes, c_i0 is the one-variable cosine coefficient of the t-average
F(s) = (1/sqrt2) int f dt, so the sharper two-term bound of
guaranteed_cosine_profiles.py is used there (and the same for c_0j).  The
competitor gets the minimum of all bounds and the set ordered by the bound (the
best a-priori set for this bound); the tails over all indices are summed in
closed form (Hurwitz zeta).  This "mixed" bound is both the standard and the
exact cosine count of Table IV: no sharper one is available.

QLR, KOROBOV BOUND AS STATED ("standard" in Table IV).  Lemma 12 puts the level
set I_tau inside the cross A_M with M = max{k^d (V_{k,2}/t)^{1/k}, max(1,k-1)^d}
(Eq. (60)); the count is |A_M|, minimised over k = 1..4, with the seminorm
of Eq. (54),
    V_{k,2}^2 = sum_{|k|_inf = k} int |d^k f|^2 w^k,   w^k = (1-s^2)^{k_1} (1-t^2)^{k_2}.

QLR, EXACT ("exact" in Table IV): the level set the algorithm uses (Lemma 12):
    sum_m |a_m|^2 ||P_m||^2 kappa_m = V_{k,2}^2,
    kappa_m = sum_{max(a,b)=k} lam_a(m_1) lam_b(m_2),   lam_a(m) = (m+a)!/(m-a)! (0 if m < a),
so keeping I_tau = {m : kappa_m < tau}, tau = V_{k,2}^2 / t^2, guarantees a tail
<= t (Eq. (57)); k = 1..4, the smallest set is kept.

SYMMETRY ("parity" in Table IV): U is even in s and t, so only even-even
indices are non-zero.

Inputs: data/duct/, data/ducts.json, data/plugin_ducts.json and
        data/check_duct_seminorms.json.
Output: data/guaranteed_cosine_ducts.json (read by fair_comparison.py).
Run:    python3 guaranteed_cosine_ducts.py      (about 1 hour)
"""
import json, math
import numpy as np
from numpy.polynomial import legendre as Lg
from scipy.special import zeta, roots_legendre
import qlr_constants as lc
import ducts_dns as A

EPS = [1e-2, 1e-3, 1e-4]
NQ = 800                 # Gauss nodes per direction for the integrals of the derivatives


def axis_bounds(F_d, imax, step):
    """1D two-term bounds b_i (i = 1..imax, multiples of step) for a profile with
    wall derivatives F_d = {'d1p','d1m','d3p','d3m','I2','I4'} (normalised)."""
    i = np.arange(step, imax + 1, step, dtype=float)
    w = i * np.pi / 2
    sg = (-1.0) ** i
    B1 = np.abs(F_d["d1p"] * sg - F_d["d1m"]); B3 = np.abs(F_d["d3p"] * sg - F_d["d3m"])
    V1 = abs(F_d["d1p"]) + abs(F_d["d1m"]) + F_d["I2"]
    b = np.minimum.reduce([np.ones_like(i), V1 / w**2, B1 / w**2 + (B3 + F_d["I4"]) / w**4])
    tail = V1**2 * (2 / (np.pi * step)) ** 4 * zeta(4, imax // step + 1)   # beyond imax, first-order bound
    return b, tail


def mixed_rows(W, P, Q, step, imax):
    """Row-by-row closed form of the mixed bound g_ij = min(a_i, beta_i / w_j^2)
    (a_i: one-direction bound, beta_i: mixed bound), summed over j."""
    """Per-row data of b_ij = min(1, P/w_i^2, Q/w_j^2, W/(w_i w_j)^2), i, j >= 1 (multiples of step)."""
    c = np.pi / 2 * step                                              # w = c * index
    ii = np.arange(1, imax // step + 1, dtype=float)
    wi = c * ii
    a = np.minimum(1.0, P / wi**2)
    beta = np.minimum(Q, W / wi**2)
    J1 = np.floor(np.sqrt(beta / a) / c)                              # j <= J1: g = a
    row_total = J1 * a**2 + beta**2 / c**4 * zeta(4, J1 + 1)
    return a, beta, J1, row_total, c


def mixed_inside(tau, a, beta, J1, c):
    """Number of indices with bound >= tau, and their bound energy, in closed form."""
    ok = a >= tau
    J2 = np.where(ok, np.floor(np.sqrt(beta / tau) / c), 0)
    cnt = J2.sum()
    Jm = np.minimum(J1, J2)
    ins = Jm * a**2 + np.where(J2 > J1, beta**2 / c**4 * (zeta(4, J1 + 1) - zeta(4, J2 + 1)), 0.0)
    return float(cnt), float(np.where(ok, ins, 0.0).sum())


def cosine_theory_2d(D, t2, sym):
    """Size of the smallest set ordered by the cosine bound whose bounded tail is
    <= t2 (bisection on the threshold tau); sym keeps only even-even indices."""
    step = 2 if sym else 1
    imax = 4_000_000
    bs, tail_s = axis_bounds(D["Fs"], imax, step)
    bt, tail_t = axis_bounds(D["Ft"], imax, step)
    ax = np.sort(np.r_[bs, bt])[::-1]
    ax2 = np.cumsum(ax**2)
    a, beta, J1, rows, c = mixed_rows(D["W"], D["P"], D["Q"], step, 200_000)
    total = 1.0 + ax2[-1] + tail_s + tail_t + rows.sum()
    def state(tau):
        na = int(np.searchsorted(-ax, -tau, side="right"))
        ia = ax2[na - 1] if na else 0.0
        nm, im = mixed_inside(tau, a, beta, J1, c)
        return 1 + na + nm, 1.0 + ia + im
    lo, hi = 1e-30, 1.0                                              # tail(tau) increases with tau
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        n, ins = state(mid)
        if total - ins <= t2:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-7:
            break
    n, ins = state(lo)
    if total - ins > t2:                                             # not reachable within the arrays
        return None, {"total_bound_energy": total, "tail": total - ins}
    return int(n), {"total_bound_energy": total, "tail": total - ins}


def sharp_korobov_count(Vk, k, t, sym=False, cap=None):
    """|I_tau| of Lemma 12 for d = 2, tau = (V_k / t)^2:  the number of
    m = (i, j) with kappa_m < tau, kappa_m = sum_{|k|_inf = k} lam(i) lam(j).
    Returns None when the set is certainly larger than `cap` (it contains the
    axis points (i, 0) with lam_k(i) < tau)."""
    from scipy.special import gammaln
    L = Vk**2 / t**2
    mmax = int(math.ceil(L ** (1 / (2 * k)))) + 2 * k + 2
    if cap is not None and mmax - 2 * k - 2 > cap:
        return None
    m = np.arange(0, mmax + 1, dtype=float)
    lam = lambda a: np.where(m >= a, np.exp(gammaln(m + a + 1) - gammaln(np.maximum(m - a + 1, 1))), 0.0) if a > 0 else np.ones_like(m)
    la = [lam(a) for a in range(k + 1)]
    lk = la[k]
    # kappa(i, j) = lk(j) sum_{a<=k} la(i) + lk(i) sum_{b<k} la(j)
    Sa, Sb = sum(la), sum(la[:k])
    cnt = 0
    for i0 in range(0, mmax + 1, 2048):                              # blocks of rows
        i = slice(i0, min(mmax + 1, i0 + 2048))
        kap = Sa[i, None] * lk[None, :] + lk[i, None] * Sb[None, :]
        keep = kap < L
        if sym:
            keep &= (m[i, None] % 2 == 0) & (m[None, :] % 2 == 0)
        cnt += int(keep.sum())
    return cnt


def cross_count(M, sym=False):
    """Number of points of the hyperbolic cross max(i,1) max(j,1) <= M in two
    variables (even-even points only if sym)."""
    i = np.arange(0, M + 1)
    jm = M // np.maximum(i, 1)
    if not sym:
        return int((jm + 1).sum())
    ie = i[i % 2 == 0]
    return int((jm[ie] // 2 + 1).sum())


def quantities(case):
    """Derivative functionals of the normalised duct profile: the cosine
    constants W, W_s, W_t, the one-variable averages F(s), F(t), and the Korobov
    seminorms V_{k,2}, k = 1..4."""
    AR, y, z, U, uu = A.load(case)
    f = A.mirror_spline(y, z / AR, U)
    x, w = roots_legendre(NQ)
    G = np.outer(w, w)
    nrm = math.sqrt((G * f(x, x) ** 2).sum())
    d = lambda a_, b_, ds=0, dt=0: f.ev(a_, b_, dx=ds, dy=dt) / nrm
    S, T = np.meshgrid(x, x, indexing="ij")
    one = np.ones_like(x)
    # mixed variation W, one-direction W_s, W_t
    W = 0.0
    for tb in (-1.0, 1.0):
        W += abs(d(1.0, tb, 1, 1)) + abs(d(-1.0, tb, 1, 1)) + (w * np.abs(d(x, tb * one, 2, 1))).sum()
    W += (w * (np.abs(d(one, x, 1, 2)) + np.abs(d(-one, x, 1, 2)))).sum() + (G * np.abs(d(S, T, 2, 2))).sum()
    Ws = ((w * (np.abs(d(one, x, 1, 0)) + np.abs(d(-one, x, 1, 0)))).sum() + (G * np.abs(d(S, T, 2, 0))).sum()) / math.sqrt(2)
    Wt = ((w * (np.abs(d(x, one, 0, 1)) + np.abs(d(x, -one, 0, 1)))).sum() + (G * np.abs(d(S, T, 0, 2))).sum()) / math.sqrt(2)
    # t-average F(s) and s-average (axis coefficients)
    def avg_profile(axis):
        if axis == "s":     # F(s) = (1/sqrt2) int f(s,t) dt
            g = lambda xs, k: (w[None, :] * d(xs[:, None] * np.ones((1, NQ)), np.ones((xs.size, 1)) * x[None, :], k, 0)).sum(1) / math.sqrt(2)
        else:
            g = lambda xs, k: (w[None, :] * d(np.ones((xs.size, 1)) * x[None, :], xs[:, None] * np.ones((1, NQ)), 0, k)).sum(1) / math.sqrt(2)
        e = np.array([-1.0, 1.0])
        return {"d1p": g(e, 1)[1], "d1m": g(e, 1)[0], "d3p": g(e, 3)[1], "d3m": g(e, 3)[0],
                "I2": float((w * np.abs(g(x, 2))).sum()), "I4": float((w * np.abs(g(x, 4))).sum())}
    Fs, Ft = avg_profile("s"), avg_profile("t")
    # Korobov seminorms V_{k,2}, k = 1..3
    V = {}
    for k in (1, 2, 3, 4):
        acc = 0.0
        idx = [(k, j) for j in range(k + 1)] + [(j, k) for j in range(k)]
        for k1, k2 in idx:
            acc += (G * d(S, T, k1, k2) ** 2 * (1 - S**2) ** k1 * (1 - T**2) ** k2).sum()
        V[k] = math.sqrt(acc)
    return {"AR": AR, "W": float(W), "P": math.sqrt(2) * Ws, "Q": math.sqrt(2) * Wt, "Ws": Ws, "Wt": Wt,
            "Fs": Fs, "Ft": Ft, "V_korobov": V}


def printed_cross(Vk, k, t, d=2):
    """Degree M of the cross A_M of Eq. (60): M = max{k^d (V/t)^{1/k}, max(1,k-1)^d}."""
    M = math.ceil(max(k**d * (Vk / t) ** (1 / k), max(1, k - 1) ** d))
    return M


def main():
    T2 = json.load(open(lc.data("plugin_ducts.json")))["duct"]; R2 = json.load(open(lc.data("ducts.json")))
    CHK = json.load(open(lc.data("check_duct_seminorms.json")))
    out = {}
    for case in ("AR_1_180", "AR_1_360", "AR_3_180", "AR_3_360"):
        D = quantities(case)
        # the cosine bound is evaluated with the smaller of the spline W and the W of the
        # noise-free Legendre polynomial (in favour of the cosine readout)
        D["W_spline"] = D["W"]
        D["W"] = min(D["W"], CHK[case]["clean_polynomial"]["W"])
        rec = {"quantities": {k: v for k, v in D.items()}}
        for eps in EPS:
            ts = [th * eps for th in lc.THETAS]
            nc = [cosine_theory_2d(D, t**2, sym=False)[0] for t in ts]
            ncs = [cosine_theory_2d(D, t**2, sym=True)[0] for t in ts]
            kor, kor_s, kor_k, sharp, sharp_s, sharp_k = [], [], [], [], [], []
            for t in ts:
                c = [(cross_count(printed_cross(Vk, k, t)), cross_count(printed_cross(Vk, k, t), sym=True), k)
                     for k, Vk in D["V_korobov"].items()]
                kor.append(min(c)[0]); kor_s.append(min(x[1] for x in c)); kor_k.append(min(c)[2])
                best, best_s, bk = None, None, None
                for k in sorted(D["V_korobov"], reverse=True):
                    n = sharp_korobov_count(D["V_korobov"][k], k, t, cap=best)
                    if n is not None and (best is None or n < best):
                        best, bk = n, k
                    ns = sharp_korobov_count(D["V_korobov"][k], k, t, sym=True, cap=best_s)
                    if ns is not None and (best_s is None or ns < best_s):
                        best_s = ns
                sharp.append(best); sharp_s.append(best_s); sharp_k.append(bk)
            rec[str(eps)] = {"cos_theory": nc, "cos_theory_sym": ncs,
                             "qlr_theory_analytic": T2[case][str(eps)]["K_theory"],
                             "qlr_theory_korobov": kor, "qlr_theory_korobov_sym": kor_s, "korobov_k": kor_k,
                             "qlr_theory_sharp": sharp, "qlr_theory_sharp_sym": sharp_s, "sharp_k": sharp_k}
            i3 = int(np.argmin(np.abs(lc.THETAS - 1 / 3)))
            print(f"[{case}] eps={eps:g} theta=1/3: cos theory {nc[i3]} (sym {ncs[i3]}) | QLR analytic {rec[str(eps)]['qlr_theory_analytic'][i3]}, "
                  f"cross {kor[i3]} (k={kor_k[i3]}) | I_tau {sharp[i3]} (k={sharp_k[i3]}, sym {sharp_s[i3]})", flush=True)
        print(f"   W={D['W']:.3g} Ws={D['Ws']:.3g} Wt={D['Wt']:.3g} V_kor={ {k: round(v, 3) for k, v in D['V_korobov'].items()} }", flush=True)
        out[case] = rec
    json.dump(out, open(lc.data("guaranteed_cosine_ducts.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
