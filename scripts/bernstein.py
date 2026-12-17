"""
bernstein.py -- the a-priori truncation bounds of the paper for analytic
functions, turned into a computable ("guaranteed") number of coefficients.
Used by guaranteed_profiles.py and plugin_ducts.py (Sec. VI D, Appendix F 4).

THE BOUNDS
  Bernstein ellipse E_rho: foci +-1, semi-axes a = (rho + 1/rho)/2, b = (rho - 1/rho)/2,
  boundary points z(theta) = (rho e^{i theta} + rho^{-1} e^{-i theta}) / 2.

  * One variable, Theorem 9, Eq. (38), with D_rho of Eq. (36):
        ||f - f_M||_2 <= D_rho / sqrt(rho^2 - 1) * rho^{-M},
        D_rho = 2 L(E_rho) / (pi sqrt(rho^2 - 1)) * max_{E_rho} |f| .
    Number of coefficients = M + 1.

  * d variables, Lemma 14, Eq. (66), on the simplex T_T of Eq. (64):
        ||f - f_{T_T}||_2 <= D_{rho,d} / (1 - rho^{-2})^{d/2}
                              * (T + 2)^{(d-1)/2} * rho^{-(T+1)},
    which at d = 1 is exactly the 1D bound above.
        D_{rho,d} = (2 L(E_rho) / (pi sqrt(rho^2 - 1)))^d * max_{E_rho^{x d}} |f| .
    Number of coefficients = binom(T + d, d).

  Every bound holds for every admissible rho (f analytic inside and on E_rho),
  so the guaranteed count is the minimum over rho of the count each rho gives.
  This is exactly what a user who knows where f is analytic, and how large it
  is there, can compute before reading a single coefficient.

  By the maximum-modulus principle (one variable at a time) the maximum over the
  filled polyellipse is attained on the product of the boundary curves, so
  max |f| is found by sampling z(theta_1) x ... x z(theta_d).
"""
import math
import numpy as np
from scipy.special import ellipe


def ellipse_points(rho, n):
    """n equally spaced points z(theta) on the boundary of E_rho."""
    th = 2 * np.pi * np.arange(n) / n
    return 0.5 * (rho * np.exp(1j * th) + np.exp(-1j * th) / rho)


def perimeter(rho):
    """L(E_rho) = 4 a E(e^2), e^2 = 1 - b^2/a^2 (complete elliptic integral)."""
    a, b = (rho + 1 / rho) / 2, (rho - 1 / rho) / 2
    return 4 * a * ellipe(1 - (b / a) ** 2)


def rho_of(z):
    """Bernstein parameter of the ellipse through z: |z + sqrt(z^2 - 1)| (>= 1)."""
    z = np.asarray(z, dtype=complex)
    w = z + np.sqrt(z - 1) * np.sqrt(z + 1)
    return np.maximum(np.abs(w), 1 / np.abs(w))


def count_1d(rho, fmax, target):
    """Smallest M with the 1D bound <= target, for one rho; returns M + 1."""
    D = 2 * perimeter(rho) / (math.pi * math.sqrt(rho**2 - 1)) * fmax
    pref = D / math.sqrt(rho**2 - 1)
    M = max(0, math.ceil(math.log(pref / target) / math.log(rho)))
    return M + 1, M


def count_simplex(rho, fmax, target, d):
    """Smallest T with the d-variate simplex bound <= target; returns (|T_T|, T)."""
    D = (2 * perimeter(rho) / (math.pi * math.sqrt(rho**2 - 1))) ** d * fmax
    pref = D / (1 - rho**-2) ** (d / 2)
    lp = math.log(pref / target)
    T = 0
    # log bound(T) = lp + (d-1)/2 log(T+2) - (T+1) log rho  is decreasing for large T
    while lp + (d - 1) / 2 * math.log(T + 2) - (T + 1) * math.log(rho) > 0:
        T += 1
        if T > 10**7:
            return None, None
    return math.comb(T + d, d), T


def best_over_rho(rhos, fmaxs, target, d):
    """Minimise the guaranteed count over the candidate parameters rhos, with
    fmaxs[i] = max |f| on E_rhos[i].  d = 1 uses Theorem 9, d >= 2 Lemma 14.
    Returns a dict with the smallest count, its degree, rho and max |f|."""
    best = None
    for rho, fm in zip(rhos, fmaxs):
        if not np.isfinite(fm):
            continue
        n, deg = count_1d(rho, fm, target) if d == 1 else count_simplex(rho, fm, target, d)
        if n is not None and (best is None or n < best["count"]):
            best = {"count": n, "degree": deg, "rho": float(rho), "fmax": float(fm)}
    return best
