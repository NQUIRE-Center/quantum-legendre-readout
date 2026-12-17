"""
profiles_cdf.py -- QLR against CDF--Chebyshev extraction on the channel and
Couette profiles (Sec. VI B and Appendix F 2 of the paper; panel of Fig. 2).

THE COMPETITOR (G. Rendon, Phys. Rev. Res. 8, 023095 (2026);
G. Rendon and S. Smid, arXiv:2601.05077 (2026)), for a function psi of one variable:
  0. Preconditioning (Rendon & Smid, Sec. II): interfere |psi> with the uniform
     state, which encodes  psi~ = a (psi + c),  a = 1/||psi + c||_2, so that
     min psi~ > 0 even if psi touches zero (channel: U = 0 at the walls) or
     changes sign (Couette).  psi = psi~/a - c is recovered at the end.
  1. Estimate the cumulative distribution  Psi(x) = int_{-1}^x psi~^2  at the M
     Chebyshev nodes x_k = cos((2k-1) pi / 2M), one amplitude estimation per
     node (the probability that the index register is <= x_k).
  2. Interpolate Psi by a Chebyshev polynomial and differentiate it:
     psi~^2 ~ (p_{M-1})'.
  3. Take the square root and undo the shift.
  Error propagation (their Lemma 3 and Eqs. (3.44)-(3.46), with D = 1):
     ||psi~^2 - est||_inf <= sqrt(2) M^3 eps_Psi      (eps_Psi: error per node)
     ||psi~ - est||_inf   <= ||psi~^2 - est||_inf / (2 min psi~)
     ||psi  - est||_inf   <= ||psi~ - est||_inf / a.

HOW THE COMPARISON IS MADE FAIR (generous to the competitor)
  * Same accuracy target: 2-norm error eps on the normalised profile.  The CDF
    method controls the uniform norm; on [-1,1], ||.||_2 <= sqrt(2) ||.||_inf,
    so we ask it for uniform accuracy (1 - theta) eps / sqrt(2) in its
    estimation part, and measure its truncation part directly in the 2-norm
    (<= theta eps), with exact samples, as we do for QLR.  Each method gets
    the share theta that minimises its own count (qlr_constants.THETAS).
  * Number of nodes M: the smallest M for which the whole pipeline with exact
    samples reaches the 2-norm error theta eps (measured, not an a-priori bound).
  * Every O(.) constant in the error propagation is set to 1, ||V^-1|| = 1,
    the comparator circuit is free, the nodes are exactly the Chebyshev nodes,
    and the preconditioning shift c is chosen optimally.
  * Amplitude estimation gets the very constants of QLR: Q = ceil(pi/eps_Psi + pi)
    Grover rounds, 2Q+1 queries per run, median of R runs with the exact
    binomial tail at failure probability gamma/M.
  * Both methods read the same one-variable state (the normalised profile).  On
    the three-dimensional state the CDF method must first project the other two
    registers onto the uniform state, a cost QLR does not pay; we ignore it.

Input:  data/dns/ (Lee & Moser profiles).
Output: data/profiles_cdf.json (read by make_wall_figures.py).
Run:    python3 profiles_cdf.py       (about 1.5 minutes)
"""
import json, math, glob
import numpy as np
from numpy.polynomial import chebyshev as C
from numpy.polynomial import legendre as L
import qlr_constants as lc
# readers of the Lee & Moser files and the profile reconstruction of profiles_dns.py
from profiles_dns import read, full_profile

DNS = lc.data("dns")
EPS = [1e-2, 1e-3, 1e-4]
XQ, WQ = L.leggauss(8000)           # quadrature for 2-norm errors (resolves the wall layer)


def proj(vals, deg):
    """Legendre coefficients (L2 projection) of a function given at the Gauss
    nodes, streamed over the degree to keep memory small."""
    a = np.empty(deg + 1)
    P0, P1 = np.ones_like(XQ), XQ.copy()
    for k in range(deg + 1):
        P = P0 if k == 0 else P1
        a[k] = (k + 0.5) * (WQ * vals * P).sum()
        if k >= 1:
            P0, P1 = P1, ((2 * k + 1) * XQ * P1 - k * P0) / (k + 1)
    return a


# ---- the CDF--Chebyshev pipeline ------------------------------------------
def best_shift(psi_q):
    """Shift c > -min psi minimising the noise amplification of steps 2-3:
         ||psi - est||_inf <= ||psi~^2 - est||_inf * ||psi + c||^2 / (2 (min psi + c))."""
    mn, I1, I2 = psi_q.min(), (WQ * psi_q).sum(), (WQ * psi_q**2).sum()
    g = lambda c: (I2 + 2 * c * I1 + 2 * c**2) / (2 * (mn + c))
    cs = -mn + np.geomspace(1e-3, 1e2, 4000)
    k = int(np.argmin([g(c) for c in cs]))
    return cs[k], g(cs[k])


def make_cdf(psi, c):
    """Exact cumulative Psi(x) = int_{-1}^x a^2 (psi + c)^2 as a Legendre series,
    and the shift normalisation a."""
    v = psi(XQ)
    a = 1 / math.sqrt((WQ * (v + c) ** 2).sum())
    coef = proj(a**2 * (v + c) ** 2, 1500)
    return L.Legendre(L.legint(coef, lbnd=-1)), a, v


def cdf_truncation_error(cdf, c, M):
    """L2 error of the CDF pipeline with EXACT samples at M Chebyshev nodes."""
    Psi, a, v = cdf
    cheb = C.Chebyshev(C.chebinterpolate(Psi, M - 1))       # M nodes, degree M-1
    sq = np.sqrt(np.maximum(cheb.deriv()(XQ), 0.0))          # psi~ estimate
    rec = sq / a - c                                         # undo the shift
    return math.sqrt((WQ * (rec - v) ** 2).sum())


def cdf_queries(M, eps, amp, theta, gamma=0.05):
    """Queries for the noise part: sup-norm error on psi <= (1 - theta) eps / sqrt(2)."""
    eps_sup = (1 - theta) * eps / math.sqrt(2)
    eps_psi2 = eps_sup / amp                  # allowed sup error on psi~^2
    eps_node = eps_psi2 / (math.sqrt(2) * M**3)
    Q = math.ceil(math.pi / eps_node + math.pi)
    R = lc.R_median(gamma / M)
    return M * R * (2 * Q + 1), eps_node


def cdf_queries_markov(M, eps, amp, theta, gamma=0.05):
    """As cdf_queries, with the Markov factor M^2 in place of sqrt2 M^3."""
    eps_node = (1 - theta) * eps / math.sqrt(2) / amp / M**2
    Q = math.ceil(math.pi / eps_node + math.pi)
    return M * lc.R_median(gamma / M) * (2 * Q + 1)


def main():
    out = {"channel": [], "couette": []}
    for path in sorted(glob.glob(DNS + "/*mean_prof*")):
        flow = "couette" if "Couette" in path else "channel"
        mean, Re = read(path)
        f = full_profile(mean, Re, flow)
        nrm = math.sqrt((WQ * f(XQ) ** 2).sum())
        psi = lambda x, f=f, nrm=nrm: f(x) / nrm                  # ||psi||_2 = 1
        c, amp = best_shift(psi(XQ))      # optimal shift and its noise amplification
        # QLR on the same 1D state: Legendre degree from the exact coefficients
        aL = proj(psi(XQ), 1200)
        cdf = make_cdf(psi, c)
        e = aL**2 * 2 / (2 * np.arange(aL.size) + 1)
        tail = np.sqrt(np.maximum(1 - np.cumsum(e), 0))
        # CDF truncation error as a function of M, on a geometric sweep then refined
        Ms = sorted(set(np.unique(np.geomspace(4, 1200, 60).astype(int))))
        errs = {M: cdf_truncation_error(cdf, c, M) for M in Ms}
        row = {"Re_tau": Re, "shift_c": c, "amplification": amp}
        memo = dict(errs)
        def err(M):
            if M not in memo:
                memo[M] = cdf_truncation_error(cdf, c, M)
            return memo[M]
        def M_cdf(t):
            """Smallest M whose truncation error, and that of every larger M of the
            sweep, is at most t (the error is not monotone in M)."""
            Mcoarse = next((M for M in Ms if errs[M] <= t and all(errs[m] <= t for m in Ms if m >= M)), None)
            if Mcoarse is None:
                return None
            lo = max(m for m in Ms if m < Mcoarse) if Mcoarse > Ms[0] else 4
            return next(M for M in range(lo, Mcoarse + 1) if err(M) <= t)
        # for each accuracy: the best share theta of each method, separately
        for eps in EPS:
            best_c, best_l = None, None
            for th in lc.THETAS:
                t = th * eps
                Mc = M_cdf(t)
                if Mc is not None:
                    Qc, eps_node = cdf_queries(Mc, eps, amp, th)
                    if best_c is None or Qc < best_c[0]:
                        best_c = (Qc, float(th), Mc, eps_node)
                Ml = lc.first_below(tail, t)
                if Ml is not None:
                    Ql = lc.qlr_queries([(k,) for k in range(Ml + 1)], eps, th)[0]
                    if best_l is None or Ql < best_l[0]:
                        best_l = (Ql, float(th), Ml + 1)
            if best_c is None:
                row[str(eps)] = None
                continue
            row[str(eps)] = {"M_cdf": best_c[2], "theta_cdf": best_c[1], "eps_node": best_c[3], "Q_cdf": best_c[0],
                             "M+1_qlr": best_l[2], "theta_qlr": best_l[1], "Q_qlr": best_l[0],
                             "ratio": best_c[0] / best_l[0],
                             # same comparison with the Markov-optimal amplification M^2 instead of sqrt2 M^3
                             "ratio_markov": cdf_queries_markov(best_c[2], eps, amp, best_c[1]) / best_l[0]}
        out[flow].append(row)
        print(flow, round(Re), f"c={c:.3f} amp={amp:.2f}",
              {e: (r["M_cdf"], r["M+1_qlr"], f'{r["Q_cdf"]:.1e}', f'{r["Q_qlr"]:.1e}', f'x{r["ratio"]:.0f}')
               for e, r in row.items() if isinstance(r, dict) and "M_cdf" in r})
    json.dump(out, open(lc.data("profiles_cdf.json"), "w"), indent=1, default=float)
    print("saved profiles_cdf.json")


if __name__ == "__main__":
    main()
