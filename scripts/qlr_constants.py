"""
qlr_constants.py -- the explicit constants of quantum Legendre readout (QLR),
in one place.  Every script of Sec. VI imports this module, so that a constant
has to be changed only once.

Notation follows the paper (proof of Theorem 6 in Appendix B and of Theorem 13
in Appendix D):

  * nu        : number of Hadamard-test variants (1 for real f, 2 for complex f)
  * theta     : share of eps left to the truncation (Theorems 10 and 13); the
                estimation of the coefficients gets (1 - theta) eps
  * eps''_m   : accuracy assigned to coefficient m (Eqs. (C2) and (D5)),
                eps''_m = (1 - theta) eps (|I| ||P_m||^2)^(-1/2)
  * delta_m   : accuracy asked of amplitude estimation (Eq. (B16)),
                delta_m = 15 eps''_m / (32 sqrt(nu) Lambda_m)
  * Q_m       : Grover rounds of one amplitude-estimation run (Eq. (B17)),
                Q_m = ceil(pi / delta_m + pi)
  * R         : number of runs whose median is taken (Eq. (B18)): the smallest
                odd R whose binomial tail is <= gamma' / nu, gamma' = gamma / |I|
                (union bound over the |I| coefficients)
  * queries   : nu R (2 Q_m + 1) controlled applications of U_psi per
                coefficient (Eq. (B22))

For an index set I the total is close to 13.4 nu^{3/2} R |I|^{3/2} / ((1 - theta) eps),
since 2 Q_m ~ 2 (32 pi / 15) sqrt(|I|) / ((1 - theta) eps) = 13.40 sqrt(|I|) / ((1 - theta) eps).

THE SHARE theta.  Every method in Sec. VI, competitors included, is given the
share that minimises its own count (best_theta): the number K(t) of
coefficients it needs for a truncation error t is evaluated at t = theta eps on
the grid THETAS, and the total query count, queries(K(theta eps), (1 - theta) eps),
is minimised over theta.
"""
import math
import os

import numpy as np
from scipy.stats import binom

# Success probability of one run of amplitude estimation [Brassard et al. 2002, Thm. 12]
Q0 = 8 / math.pi**2

# Inputs (DNS files) and outputs (json, npy) of Sec. VI live in data/, one
# level above the folder of this file.
DATA = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))


def data(*parts):
    """Path of a file in data/."""
    return os.path.join(DATA, *parts)


def first_below(tail, t):
    """Smallest index i with tail[i] <= t (tail non-increasing), or None."""
    ok = np.nonzero(np.asarray(tail) <= t)[0]
    return int(ok[0]) if ok.size else None


# Grid of truncation shares theta: 0.02, 0.04, ..., 0.98 (each method uses its best one)
THETAS = np.round(np.arange(0.02, 0.981, 0.02), 2)


# ---------------------------------------------------------------------------
# Median trick
# ---------------------------------------------------------------------------
def R_median(fail):
    """Smallest odd R such that P[at most (R-1)/2 of R runs succeed] <= fail.

    binom.cdf((R-1)/2, R, Q0) is exactly the sum F_R of Eq. (B18)."""
    R = 1
    while binom.cdf((R - 1) // 2, R, Q0) > fail:
        R += 2
    return R


# ---------------------------------------------------------------------------
# Grid of the encoding (Eq. (2)) and trapezoidal weights (Eq. (16))
# ---------------------------------------------------------------------------
def uniform_grid(N):
    """Closed uniform grid x_j = 2j/(N-1) - 1, j = 0..N-1."""
    return np.linspace(-1.0, 1.0, N)


def trapezoid_weights(N):
    """w_j = 1/2 at the two endpoints, 1 elsewhere."""
    w = np.ones(N)
    w[0] = w[-1] = 0.5
    return w


# ---------------------------------------------------------------------------
# Query count of the whole readout
# ---------------------------------------------------------------------------
def qlr_queries(index_set, eps, theta, Lam_1d=None, nu=1, gamma=0.05):
    """Total controlled queries to U_psi for reading the coefficients in
    `index_set` (list of d-tuples) to 2-norm accuracy eps, the share theta of
    eps being left to the truncation, with the constants of the paper.

    If Lam_1d (array of the one-variable factors Lambda_m of Eq. (18)) is given,
    Lambda_m is the exact product prod_l Lambda_{m_l}; otherwise we use the
    asymptotic identity Lambda_m ||P_m||_2 = 1, valid up to O(d M^{3/2} h),
    that is, for fine grids.

    Returns (total_queries, R, list_of_Q_m)."""
    I = len(index_set)
    R = R_median(gamma / (I * nu))         # median over R runs, union bound
    total, Qs = 0, []
    for mvec in index_set:
        mvec = np.atleast_1d(mvec)
        w_m = np.prod(2.0 / (2 * mvec + 1))    # ||P_m||_2^2
        if Lam_1d is None:
            Lam = 1.0 / math.sqrt(w_m)
        else:
            Lam = float(np.prod(Lam_1d[mvec]))
        eps2 = (1 - theta) * eps / math.sqrt(I * w_m)        # eps''_m
        delta = 15 * eps2 / (32 * math.sqrt(nu) * Lam)       # delta_m
        Q = math.ceil(math.pi / delta + math.pi)             # Grover rounds
        Qs.append(Q)
        total += nu * R * (2 * Q + 1)
    return total, R, Qs


def overlap_queries_uniform(K, eps, theta, nu=1, gamma=0.05):
    """The same count for K overlaps with an orthonormal basis, each getting
    the same share (1 - theta) eps / sqrt(K) of the budget.

    This is qlr_queries with Lambda_m ||P_m||_2 = 1, and it is how the
    competitors (cosine and Fourier readout) are counted: they are granted the
    very same Hadamard test, amplitude estimation and constants as QLR, so
    that only their number of modes K differs."""
    delta = 15 * (1 - theta) * eps / (32 * math.sqrt(nu * K))
    Q = math.ceil(math.pi / delta + math.pi)
    R = R_median(gamma / (K * nu))
    return K * nu * R * (2 * Q + 1)


def best_theta(K_of_theta, eff, thetas=None, nu=1, gamma=0.05):
    """Minimise the query count over the truncation share.

    K_of_theta : list of coefficient counts, K_of_theta[i] = number needed for a
                 truncation error thetas[i] * eps (None if not reachable)
    eff        : the accuracy eps in the units of the state (eps sqrt(phi),
                 phi the energy fraction of Eq. (73))
    Returns dict(Q, theta, K) at the minimum."""
    thetas = THETAS if thetas is None else thetas
    best = None
    for th, K in zip(thetas, K_of_theta):
        if K is None:
            continue
        q = overlap_queries_uniform(int(K), eff, float(th), nu=nu, gamma=gamma)
        if best is None or q < best["Q"]:
            best = {"Q": q, "theta": float(th), "K": int(K)}
    return best


if __name__ == "__main__":
    # self-test: R grows like log(|I|/gamma), and the prefactor of the count is ~13.4
    print("R for |I| = 1, 100, 1e4:", [R_median(0.05 / I) for I in (1, 100, 10**4)])
    K, e = 100, 1e-3
    print("prefactor Q / (R K^1.5 / ((1-theta) eps)) at theta = 1/3:",
          overlap_queries_uniform(K, e, 1 / 3) / (R_median(0.05 / K) * K**1.5 / ((2 / 3) * e)))
