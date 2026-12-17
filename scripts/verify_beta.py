#!/usr/bin/env python3
"""
verify_beta.py -- numerical check of Appendix E: the scaling factor of the
Legendre polynomials is optimal, beta(P_m) = 1.

    beta(v) = max_{|z|=1} |Upsilon(z)| / max_{x in [-1,1]} |v(x)|,
    v = sum_k a_k T_k  (Chebyshev expansion),   Upsilon(z) = sum_k a_k z^k.

Checks
  1. the closed form  a_k = eps_k b_{(m-k)/2} b_{(m+k)/2},  b_j = C(2j,j)/4^j,
     eps_0 = 1 and eps_k = 2 for k >= 1, against numpy's conversion
     Legendre -> power -> Chebyshev (small m only: the power basis is
     exponentially ill-conditioned);
  2. exact rational arithmetic: all a_k >= 0 and sum_k a_k = 1, so that
     max_{|z|=1} |Upsilon| = Upsilon(1) = P_m(1) = 1;
  3. max_{|z|=1} |Upsilon| = 1 numerically, by FFT, up to m = 1e5;
  4. the Gegenbauer generalisation, beta(C_m^lambda) = 1 for lambda > 0.

Needs numpy and scipy; no data.
Run:  python3 verify_beta.py      (a few seconds)
"""
import numpy as np
from fractions import Fraction
from math import comb
from scipy.special import gammaln, eval_gegenbauer
from numpy.polynomial import legendre as L, chebyshev as C


def cheb_coeffs_legendre(m):
    """Chebyshev coefficients of P_m, closed form (float)."""
    j = np.arange(m + 1)
    b = np.exp(gammaln(2 * j + 1) - 2 * gammaln(j + 1) - 2 * j * np.log(2.0))
    a = np.zeros(m + 1)
    for k in range(m % 2, m + 1, 2):
        a[k] = (1 if k == 0 else 2) * b[(m - k) // 2] * b[(m + k) // 2]
    return a


def cheb_coeffs_legendre_exact(m):
    """The same closed form in exact rational arithmetic."""
    b = lambda j: Fraction(comb(2 * j, j), 4 ** j)
    a = [Fraction(0)] * (m + 1)
    for k in range(m % 2, m + 1, 2):
        a[k] = (1 if k == 0 else 2) * b((m - k) // 2) * b((m + k) // 2)
    return a


def sup_on_circle(a):
    """max_{|z|=1} |sum_k a_k z^k| via FFT on a fine root-of-unity grid."""
    M = 1 << int(np.ceil(np.log2(8 * len(a))))
    return np.abs(np.fft.fft(a, M)).max()


def cheb_coeffs_gegenbauer(n, lam):
    """Chebyshev coefficients of the Gegenbauer polynomial C_n^lam, up to a
    positive factor (closed form with b_j = (lam)_j / j!)."""
    j = np.arange(n + 1)
    b = np.exp(gammaln(lam + j) - gammaln(lam) - gammaln(j + 1))
    a = np.zeros(n + 1)
    for k in range(n % 2, n + 1, 2):
        a[k] = (1 if k == 0 else 2) * b[(n - k) // 2] * b[(n + k) // 2]
    return a


if __name__ == "__main__":
    print("1) closed form vs numpy conversion")
    for m in [0, 1, 2, 3, 5, 8, 12, 20]:
        c = np.zeros(m + 1); c[m] = 1.0
        err = np.abs(C.poly2cheb(L.leg2poly(c)) - cheb_coeffs_legendre(m)).max()
        print(f"   m={m:3d}   max|diff| = {err:.2e}")

    print("\n2) exact rational: a_k >= 0 and sum_k a_k = 1")
    for m in range(0, 41):
        a = cheb_coeffs_legendre_exact(m)
        assert all(x >= 0 for x in a), f"negative coefficient at m={m}"
        assert sum(a) == 1, f"sum != 1 at m={m}"
    print("   verified exactly for m = 0..40")

    print("\n3) beta(P_m) = max_{|z|=1}|Upsilon_m|  (||P_m||_inf = 1)")
    print("      m |        beta        | O(log m) bound")
    for m in [1, 10, 100, 1000, 10000, 100000]:
        a = cheb_coeffs_legendre(m)
        print(f"   {m:6d} | {sup_on_circle(a):.12f} | {1 + 2/np.pi*np.log(m):.3f}")

    print("\n4) Gegenbauer C_m^lambda, lambda > 0")
    x = np.linspace(-1, 1, 200001)
    print("    lambda    m |  beta")
    for lam in [0.25, 0.5, 1.0, 2.0]:
        for n in [3, 8, 25, 60]:
            a = cheb_coeffs_gegenbauer(n, lam)
            beta = sup_on_circle(a) / np.abs(eval_gegenbauer(n, lam, x)).max()
            print(f"    {lam:6.2f} {n:4d} | {beta:.10f}")
