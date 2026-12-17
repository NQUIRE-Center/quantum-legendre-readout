"""
guaranteed_cosine_profiles.py -- a-priori ("guaranteed") counts for the cosine
readout and for the one-variable QLR bounds of Theorem 7 and Eq. (59), on the
channel and Couette profiles (Sec. VI D, Table IV, Fig. 4; Appendix F 4).

Everything is computed on the analytic eddy-viscosity model at the DNS Re_tau
(wall_model.py, the same function as in guaranteed_profiles.py), normalised to
||U||_2 = 1.  The derivatives of the profile are obtained symbolically from its
slope (sympy) and checked against Cauchy integrals.

COSINE BOUND (Eq. (F2) of Appendix F 4).  Basis phi_0 = 1/sqrt2,
phi_k(x) = cos(w_k (x+1)), w_k = k pi/2.  Integrating by parts (sin(w_k(x+1))
vanishes at both ends) gives the exact identity
    c_k = B1_k / w^2 - B3_k / w^4 + B5_k / w^6 - (1/w^6) int f^(6) phi_k ,
    B_j,k = f^(j)(1) (-1)^k - f^(j)(-1)        (j odd: the wall derivatives),
so for every k (all rigorous; the competitor gets the smallest):
    b1_k = (|f'(1)| + |f'(-1)| + int|f''|) / w^2         (f' of bounded variation;
                                                           the "standard" bound)
    b2_k = |B1_k|/w^2 + (|B3_k| + int|f''''|) / w^4
    b3_k = |B1_k|/w^2 + |B3_k|/w^4 + (|B5_k| + int|f^(6)|) / w^6
    b_k  = min(1, b1_k, b2_k, b3_k)                       (the "exact" bound).
The a-priori best set is the one ordered by b_k; its size is the smallest n with
sum of b_k^2 outside <= (theta eps)^2.  The tail beyond k = KMAX uses b1 (Hurwitz
zeta).  This is the cosine analogue of Theorem 7, sharpened by two more
integrations by parts, which is generous to the cosine readout.

QLR, THEOREM 7, Eq. (32):
    ||f - f_M||_2 <= V_k / ( sqrt(pi (k+1/2)) (M-k)^{k+1/2} ),   V_k = int |f^(k+1)|,
for k = 1..5.  The "standard" QLR count of Table IV is the best of this and the
analytic bound of Theorem 9 (guaranteed_profiles.py).

QLR, WEIGHTED TAIL, Eq. (59) (Lemma 12 in one variable):
    int (1-x^2)^k |f^(k)|^2 dx = sum_m |a_m|^2 (2/(2m+1)) (m+k)!/(m-k)!
(the derivatives of P_m are orthogonal for the weight (1-x^2)^k), hence
    ||f - f_M||_2^2 <= S_k (M+1-k)!/(M+1+k)!,   S_k = int (1-x^2)^k |f^(k)|^2 ,
for every k <= M+1.  The weight vanishes at the walls, where the derivatives are
large.  This gives the "exact" QLR count of Table IV, the same level of
sharpening (an exact identity) as the cosine bound gets.

SYMMETRY ("parity" in Table IV): the even (channel) or odd (Couette) profile has
exactly zero coefficients of the other parity, in both bases, which is known a priori.

Input:  data/guaranteed_profiles.json (run guaranteed_profiles.py first).
Output: data/guaranteed_cosine_profiles.json (read by fair_comparison.py).
Run:    python3 guaranteed_cosine_profiles.py      (about 3 minutes)
"""
import json, math, time
import numpy as np
import sympy as sp
from scipy.special import roots_legendre, zeta
import qlr_constants as lc
from wall_model import KAPPA, A_PLUS
import guaranteed_profiles as T1

EPS = [1e-2, 1e-3, 1e-4]
KMAX = 2_000_000          # cosine modes bounded one by one; the rest by a closed-form tail


def derivative_functions(flow, nder=7):
    """f^(j) of the unnormalised profile U for j = 1..nder (from the slope, symbolically)."""
    x, Re = sp.symbols("x Re", real=True)
    K, A = sp.Rational(str(KAPPA)), sp.Rational(str(A_PLUS))
    if flow == "channel":
        D = (1 - sp.exp(-(1 + x) * Re / A)) * (1 - sp.exp(-(1 - x) * Re / A))
        nut = sp.sqrt(1 + (K**2 * Re**2 / 9) * (1 - x**2) ** 2 * (1 + 2 * x**2) ** 2 * D**2) / 2 - sp.Rational(1, 2)
        s = Re * (-x) / (1 + nut)
    else:
        yd = Re * (1 - x**2) / 2
        l = K * yd * (1 - sp.exp(-(1 + x) * Re / A)) * (1 - sp.exp(-(1 - x) * Re / A))
        s = 2 * Re / (1 + sp.sqrt(1 + 4 * l**2))
    ds = [s]
    for _ in range(nder - 1):
        ds.append(sp.diff(ds[-1], x))
    return [sp.lambdify((x, Re), d, modules="numpy", cse=True) for d in ds]   # index j-1 -> U^(j)


def cauchy_check(fun_list, Re, xs, j, flow):
    """Check U^(j) (j >= 2) against the Cauchy integral of the slope on a small circle."""
    th = 2 * np.pi * np.arange(256) / 256
    num = T1.num_of
    out = []
    for x0 in xs:
        # radius: well inside the distance to the near-wall branch points (~5.7/Re
        # from the wall), and at most 0.05 in the core (roundoff grows like r^-k)
        r = min(0.05, 0.4 * max(1 - abs(x0) - 0.0, 1.0 / Re))
        z = x0 + r * np.exp(1j * th)
        h = np.sqrt(1 + T1.w_of(z, Re, flow) ** 2)                  # principal branch: fine on a small circle
        g = num(z, Re, flow) / (1 + h)
        k = j - 1
        val = (math.factorial(k) / r**k * np.mean(g * np.exp(-1j * k * th))).real
        out.append((val, float(fun_list[j - 1](np.array([x0]), Re)[0])))
    return out


def cosine_theory(dv, ts, parity, sym=False, first_order_only=False):
    """dv: dict of wall derivatives and integrals of the normalised f.
    Returns the a-priori cosine count for every truncation error in ts."""
    k = np.arange(1, KMAX + 1, dtype=float)
    w = k * np.pi / 2
    sgn = (-1.0) ** k
    B = {j: np.abs(dv[f"d{j}_p"] * sgn - dv[f"d{j}_m"]) for j in (1, 3, 5)}
    V1 = abs(dv["d1_p"]) + abs(dv["d1_m"]) + dv["I2"]
    b1 = V1 / w**2
    b2 = B[1] / w**2 + (B[3] + dv["I4"]) / w**4
    b3 = B[1] / w**2 + B[3] / w**4 + (B[5] + dv["I6"]) / w**6
    b = np.minimum(1.0, b1) if first_order_only else np.minimum.reduce([np.ones_like(k), b1, b2, b3])
    if sym:
        keep = (k % 2 == 0) if parity == "even" else (k % 2 == 1)
        b = np.where(keep, b, 0.0)
    b = np.r_[1.0 if (not sym or parity == "even") else 0.0, b]      # k = 0
    tail_beyond = V1**2 * (2 / np.pi) ** 4 * zeta(4, KMAX + 1)
    if sym:
        tail_beyond /= 2
    e = np.sort(b**2)[::-1]
    tails = e.sum() + tail_beyond - np.cumsum(e)
    # None when the bounded tail never reaches t^2 within KMAX modes
    return [lc.first_below(tails, t**2) + 1 if lc.first_below(tails, t**2) is not None else None for t in ts]


def qlr_weighted_theory(S, t, parity=None):
    """Smallest M with S_k / lambda_k(M+1) <= t^2, minimised over k; returns (count, k, M)."""
    from scipy.special import gammaln
    m = np.arange(0, 200000, dtype=float)
    best = None
    for kk, Sk in S.items():
        lam = np.where(m >= kk, np.exp(gammaln(m + kk + 1) - gammaln(np.maximum(m - kk + 1, 1))), 0.0)
        ok = np.nonzero(lam * t**2 >= Sk)[0]
        if ok.size == 0:                                             # degree beyond the table
            continue
        M = int(ok[0]) - 1                                           # lambda_k(M+1) >= S_k / t^2
        cnt = M + 1 if parity is None else (M // 2 + 1 if parity == "even" else (M + 1) // 2)
        if best is None or cnt < best[0]:
            best = (cnt, kk, M)
    return best


def qlr_bv_theory(dv, t):
    """Smallest M + 1 from Theorem 7, Eq. (32), minimised over k = 1..5;
    returns (count, k, V_k)."""
    best = None
    for kk in range(1, 6):
        V = dv[f"V{kk}"]
        M = kk + math.ceil((V / (t * math.sqrt(math.pi * (kk + 0.5)))) ** (1 / (kk + 0.5)))
        if best is None or M + 1 < best[0]:
            best = (M + 1, kk, V)
    return best


def main():
    GP = json.load(open(lc.data("guaranteed_profiles.json")))
    xq, wq = roots_legendre(40000)        # Gauss rule for the integrals of the derivatives
    out = {"channel": [], "couette": []}
    for flow, par in (("channel", "even"), ("couette", "odd")):
        t0 = time.time()
        F = derivative_functions(flow)
        print(f"[{flow}] symbolic derivatives ready ({time.time()-t0:.0f}s)", flush=True)
        for r in GP[flow]:
            Re = r["Re_tau"]
            _, nrm, _ = T1.model_real(Re, flow)
            # wall derivatives f^(j)(+-1) and integrals of |f^(j)| of the normalised profile
            dv = {}
            for j in (1, 3, 5):
                dv[f"d{j}_p"] = float(F[j - 1](np.array([1.0]), Re)[0]) / nrm
                dv[f"d{j}_m"] = float(F[j - 1](np.array([-1.0]), Re)[0]) / nrm
            absint = {j: float((wq * np.abs(F[j - 1](xq, Re))).sum()) / nrm for j in range(2, 8)}
            dv["I2"], dv["I4"], dv["I6"] = absint[2], absint[4], absint[6]
            for kk in range(1, 6):
                dv[f"V{kk}"] = absint[kk + 1]                         # V_k = int |f^(k+1)|
            # check of the symbolic derivatives against Cauchy integrals of the slope
            chk = cauchy_check(F, Re, [-1.0 + 3.0 / Re, -0.5, 0.0 + 0.1], 7, flow)
            # weighted seminorms S_k = int (1-x^2)^k |f^(k)|^2 of Eq. (59)
            S = {kk: float((wq * (1 - xq**2) ** kk * F[kk - 1](xq, Re) ** 2).sum()) / nrm**2 for kk in range(1, 8)}
            dv["S_weighted"] = S
            rec = {"Re_tau": Re, "derivatives": dv, "cauchy_check_U7": chk}
            for eps in EPS:
                ts = [th * eps for th in lc.THETAS]
                nc = cosine_theory(dv, ts, par)
                ncs = cosine_theory(dv, ts, par, sym=True)
                nc1 = cosine_theory(dv, ts, par, first_order_only=True)
                bv = [qlr_bv_theory(dv, t) for t in ts]
                wt = [qlr_weighted_theory(S, t) for t in ts]
                wts = [qlr_weighted_theory(S, t, parity=par) for t in ts]
                rec[str(eps)] = {"cos_theory": nc, "cos_theory_sym": ncs, "cos_theory_first_order": nc1,
                                 "qlr_theory_analytic": r[str(eps)]["K_theory"],
                                 "qlr_theory_bv": [x[0] for x in bv], "qlr_theory_bv_k": [x[1] for x in bv],
                                 "qlr_theory_weighted": [x[0] for x in wt], "qlr_theory_weighted_sym": [x[0] for x in wts],
                                 "qlr_weighted_k": [x[1] for x in wt]}
            out[flow].append(rec)
            i3 = int(np.argmin(np.abs(lc.THETAS - 1 / 3)))
            print(f"  Re={Re:.0f} V1={abs(dv['d1_p'])+abs(dv['d1_m'])+dv['I2']:.1f} check {[(round(a,3), round(b,3)) for a,b in chk]} | theta=1/3: " + "  ".join(
                f"eps={e:g}: cos th {rec[str(e)]['cos_theory'][i3]} (sym {rec[str(e)]['cos_theory_sym'][i3]}, 1st-order {rec[str(e)]['cos_theory_first_order'][i3]}) | QLR an {rec[str(e)]['qlr_theory_analytic'][i3]} BV {rec[str(e)]['qlr_theory_bv'][i3]} weighted {rec[str(e)]['qlr_theory_weighted'][i3]} (k={rec[str(e)]['qlr_weighted_k'][i3]}, sym {rec[str(e)]['qlr_theory_weighted_sym'][i3]})"
                for e in EPS), flush=True)
    json.dump(out, open(lc.data("guaranteed_cosine_profiles.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
