"""
wall_model.py -- the analytic eddy-viscosity models of the channel and plane
Couette mean velocity profiles (Appendix F 4 of the paper, "The models").

A DNS profile is known only on the real interval, so the a-priori ("guaranteed")
bounds of Sec. VI D, which need the function off the interval, are evaluated on
these models at the same Re_tau (guaranteed_profiles.py,
guaranteed_cosine_profiles.py).  The channel model is also the first test
family of the end-to-end simulation of Sec. VI E (endtoend.py).

THE TWO FLOWS (coordinate s in [-1,1], walls at s = -1, +1; velocity in units of u_tau)
  * Pressure-driven channel.  The total stress is linear, tau / tau_w = -s, so
        dU+/ds = Re_tau (-s) / (1 + nu_t/nu),          U = 0 on both walls,
    with the eddy viscosity of Cess in the form of Reynolds & Tiederman (1967),
        nu_t/nu = 1/2 sqrt(1 + (kappa^2 Re^2/9) (1-s^2)^2 (1+2s^2)^2 D^2) - 1/2,
    the damping factor (Eq. (F3))
        D(s) = (1 - exp(-(1+s) Re_tau / A)) (1 - exp(-(1-s) Re_tau / A)),
    and kappa = 0.426, A = 25.4 (del Alamo & Jimenez 2006).  D is the product
    of the van Driest factors of the two walls: it differs from the factor of
    the nearer wall by at most exp(-Re_tau/A), and it is analytic and exactly
    symmetric about the centre.  The profile is positive.
  * Plane Couette flow (walls moving at -U_w and +U_w).  The total stress is
    constant, so
        dU+/ds = 2 Re_tau / (1 + sqrt(1 + 4 l+^2)),
        l+ = kappa y_d+ D,  y_d+ = Re_tau (1 - s^2)/2    (mixing length, same D).
    U is odd in s: the profile changes sign.

The profiles reproduce the DNS mean profiles to a few per cent from the wall to
the centre and keep the feature that matters for readout: a viscous wall layer
of thickness ~ 1/Re_tau in outer units.

Used as a module; it has no output of its own.
"""
import numpy as np
from numpy.polynomial import legendre as L
from scipy.special import roots_legendre

KAPPA, A_PLUS = 0.426, 25.4      # von Karman constant and damping length (wall units)

# Gauss-Legendre rule for the coefficients of the slope.  Its nodes cluster at
# the walls like 1/NQ^2 ~ 1e-8, far below the viscous length 1/Re_tau.
NQ = 12000
XQ, WQ = roots_legendre(NQ)
MDEG = 3000                      # degree to which the slope dU/ds is expanded


def slope_channel(s, Re):
    """dU+/ds of the channel model at Re_tau = Re."""
    D = (1 - np.exp(-(1 + s) * Re / A_PLUS)) * (1 - np.exp(-(1 - s) * Re / A_PLUS))
    nut = 0.5 * np.sqrt(1 + (KAPPA**2 * Re**2 / 9) * (1 - s**2)**2 * (1 + 2 * s**2)**2 * D**2) - 0.5
    return Re * (-s) / (1 + nut)


def slope_couette(s, Re):
    """dU+/ds of the plane Couette model at Re_tau = Re."""
    yd = Re * (1 - s**2) / 2                       # ~ distance to the nearer wall, wall units
    lp = KAPPA * yd * (1 - np.exp(-(1 + s) * Re / A_PLUS)) * (1 - np.exp(-(1 - s) * Re / A_PLUS))
    return Re * 2 / (1 + np.sqrt(1 + 4 * lp**2))


def legendre_coeffs_of_U(slope, Re):
    """Legendre coefficients of U(s) = int_{-1}^s slope, with U(-1) = 0.

    First the coefficients of the slope by Gauss quadrature (streamed over the
    degree with the three-term recurrence, to keep memory small), then exact
    termwise integration of the Legendre series (legint).  Returns (aU, aslope).
    For the Reynolds numbers of the paper (Re_tau <= 5200) the last
    coefficients are below 1e-9 of the largest (checked by the self-test below),
    far below every accuracy used."""
    g = slope(XQ, Re)
    ag = np.empty(MDEG + 1)
    P0, P1 = np.ones_like(XQ), XQ.copy()           # P_{k-1}, P_k at the nodes
    for k in range(MDEG + 1):
        P = P0 if k == 0 else P1
        ag[k] = (k + 0.5) * (WQ * g * P).sum()     # a_k = (k + 1/2) int g P_k
        if k >= 1:
            P0, P1 = P1, ((2 * k + 1) * XQ * P1 - k * P0) / (k + 1)
    aU = L.legint(ag, lbnd=-1)
    return aU, ag


if __name__ == "__main__":
    # self-test: the expansion of the channel profile at Re_tau = 5200 has converged
    aU, _ = legendre_coeffs_of_U(slope_channel, 5200.0)
    print("max |a_m| over the last 100 degrees / max |a_m|:",
          f"{np.abs(aU[-100:]).max() / np.abs(aU).max():.1e}")
