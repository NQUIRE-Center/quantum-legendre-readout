"""
profiles_dns.py -- coefficient and query counts for the mean velocity profiles of
turbulent channel and plane Couette flow (Sec. VI B, Table II, Fig. 2 of the paper).

DATA (data/dns/, fetched by data/download_data.sh)
  Channel: Lee & Moser, J. Fluid Mech. 774, 395 (2015), Re_tau = 182, 543, 1001,
           1995, 5186.
  Couette: Lee & Moser, J. Fluid Mech. 842, 128 (2018), Re_tau = 93, 219, 501.

WHAT IS COMPUTED, for each profile U(s) and each accuracy eps = 1e-2, 1e-3, 1e-4
  * the Legendre degree M that QLR needs for a relative 2-norm truncation error
    theta * eps, and the number of modes the competitors need for the same
    error: cosine readout (low-pass and oracle sets) and Fourier readout
    (low-pass), all read with the same machinery and constants;
  * the resulting numbers of controlled queries (qlr_constants.py), each method
    with the share theta that minimises its own count (qlr_constants.best_theta).
    These are the "measured" counts of Sec. VI A and Table II;
  * the energy fraction phi = ||U (x) 1||^2 / ||u||^2 of the profile inside the
    three-dimensional state (Eq. (73)), from the measured Reynolds stress u'u'.
    Every count is made in the units of the state, eps_state = eps sqrt(phi);
  * the cost of the bulk coefficient b_0, the route to the skin friction
    (Appendix F 3);
  * a robustness check: every count again, from the profile rebuilt from every
    second DNS point (the entry marked with a dagger in Table II).

FILE FORMAT (both databases): comment lines start with '%'; columns
  mean_prof:      y/delta, y+, U+, dU+/dy+, W+, P+
  vel_fluc_prof:  y/delta, y+, u'u'+, v'v'+, w'w'+, u'v'+, u'w'+, v'w'+, k+
The data cover the lower half 0 <= y/delta < 1 (the centre y/delta = 1 is not
stored).  The full gap y in [0, 2 delta] is mapped to s = y/delta - 1 in [-1, 1].

RECONSTRUCTING THE FULL PROFILE (Appendix F 5, "DNS data and interpolation")
  * Channel: U is even about the centre, so the lower half is mirrored.
  * Couette: in the frame where the walls move at -U_w and +U_w, U is odd
    about the centre, so we subtract the centre velocity U_c and mirror with
    a sign change.  U_c is not stored; it is extrapolated from the last two
    points using U'' = 0 at the centre (an exact property of the odd profile),
    with an error of order U'''(1 - y_last)^3, negligible here.
  * Between the DNS points we use the piecewise-cubic Hermite interpolant built
    from U and from the DNS slope dU/dy (both are in the files), which is
    fourth-order accurate.

Output: data/profiles_dns.json (read by profiles_grid.py, profiles_cdf.py,
        guaranteed_profiles.py, fair_comparison.py and make_wall_figures.py).
Run:    python3 profiles_dns.py        (about 15 s)
"""
import glob, json, math, re
import numpy as np
from numpy.polynomial import legendre as L
from scipy.interpolate import CubicHermiteSpline
from scipy.fft import dct, rfft
import qlr_constants as lc

from scipy.special import roots_legendre

DNS = lc.data("dns")                 # folder with the Lee & Moser files
EPS = [1e-2, 1e-3, 1e-4]             # accuracies of Table II
# Gauss-Legendre rule for the Legendre coefficients.  Its nodes cluster at the
# walls like 1/NQ^2 ~ 1e-8, far below the viscous length 1/Re_tau; degree MDEG
# is far beyond the largest degree needed.
NQ, MDEG = 12000, 2500
XQ, WQ = roots_legendre(NQ)


def read(path):
    """Numeric rows and Re_tau from a Lee & Moser file."""
    txt = open(path).read()
    # the header line reads "% Re_tau Re_tau = 1000.512"; other lines mention
    # "up to Re_tau = 5200", so we match the doubled label explicitly
    Re = float(re.search(r"Re_tau\s+Re_tau\s*=\s*([0-9.]+)", txt).group(1))
    rows = np.array([[float(v) for v in l.split()] for l in txt.splitlines()
                     if l.strip() and not l.lstrip().startswith("%")])
    return rows, Re


def full_profile(mean, Re, flow, stride=1):
    """Hermite interpolant of U+(s) on [-1, 1] from the lower-half data.
    stride=2 keeps every second point (for the robustness check)."""
    y, U, dUdyp = mean[::stride, 0], mean[::stride, 2], mean[::stride, 3]
    if stride > 1 and y[-1] != mean[-1, 0]:          # always keep the last point
        y, U, dUdyp = np.r_[y, mean[-1, 0]], np.r_[U, mean[-1, 2]], np.r_[dUdyp, mean[-1, 3]]
    s = y - 1                                      # lower half: s in [-1, 0)
    dUds = dUdyp * Re                              # dU+/ds = Re_tau dU+/dy+
    if flow == "channel":                          # even about s = 0
        S = np.r_[s, -s[::-1]]
        V = np.r_[U, U[::-1]]
        D = np.r_[dUds, -dUds[::-1]]
    else:                                          # odd about s = 0, centre value U_c
        d = -s[-1]                                 # distance of last point to centre
        Upp = (dUds[-1] - dUds[-2]) / (s[-1] - s[-2])   # U'' at the last point
        # U'' falls linearly to 0 at the centre:  U_c = U + U' d + U'' d^2 / 3
        Uc = U[-1] + dUds[-1] * d + Upp * d**2 / 3
        S = np.r_[s, -s[::-1]]
        V = np.r_[U - Uc, -(U - Uc)[::-1]]
        D = np.r_[dUds, dUds[::-1]]
    return CubicHermiteSpline(S, V, D)


def legendre_coeffs(f):
    """L2 projection onto P_0..P_MDEG by Gauss quadrature (streamed over m)."""
    g = f(XQ)
    a = np.empty(MDEG + 1)
    P0, P1 = np.ones_like(XQ), XQ.copy()
    for k in range(MDEG + 1):
        P = P0 if k == 0 else P1
        a[k] = (k + 0.5) * (WQ * g * P).sum()
        if k >= 1:
            P0, P1 = P1, ((2 * k + 1) * XQ * P1 - k * P0) / (k + 1)
    return a


def spectra(f, Re):
    """Relative tails of the Legendre, cosine (low-pass and oracle) and Fourier
    expansions of f, as functions of the number of coefficients kept."""
    a = legendre_coeffs(f)
    w = 2 / (2 * np.arange(a.size) + 1)
    e = a**2 * w
    tail_leg = np.sqrt(np.maximum(e.sum() - np.cumsum(e), 0) / e.sum())     # after M+1 coefficients
    eo = np.sort(e)[::-1] / e.sum()
    tail_leg_or = np.sqrt(np.maximum(1 - np.cumsum(eo), 0))
    Nu = 1 << max(16, int(math.ceil(math.log2(40 * Re))))
    Uu = f(np.linspace(-1, 1, Nu))                 # closed uniform grid
    Up = f(-1 + 2 * np.arange(Nu) / Nu)            # periodic grid
    c = dct(Uu, type=2, norm="ortho"); ec = c**2 / (c**2).sum()
    F = np.abs(rfft(Up))**2; F[1:] *= 2; F /= F.sum()
    tails = {"legendre": tail_leg, "legendre_oracle": tail_leg_or,
             "cos_lowpass": np.sqrt(np.maximum(1 - np.cumsum(ec), 0)),
             "cos_oracle": np.sqrt(np.maximum(1 - np.cumsum(np.sort(ec)[::-1]), 0)),
             "fourier_lowpass": np.sqrt(np.maximum(1 - np.cumsum(F), 0))}
    return tails, a


def count(tails, key, t):
    """Number of coefficients the method `key` needs for relative truncation error t."""
    i = lc.first_below(tails[key], t)
    if i is None:
        return None
    return 2 * i + 1 if key == "fourier_lowpass" else i + 1   # Fourier: modes 0, +-1, ..., +-i


# the readout methods compared (keys of the tails returned by spectra)
METHODS = ("legendre", "legendre_oracle", "cos_lowpass", "cos_oracle", "fourier_lowpass")


def main():
    rows = {"channel": [], "couette": []}
    for path in sorted(glob.glob(DNS + "/*mean_prof*")):
        flow = "couette" if "Couette" in path else "channel"
        mean, Re = read(path)
        fluc, _ = read(path.replace("mean_prof", "vel_fluc_prof"))
        f = full_profile(mean, Re, flow)
        tails, a = spectra(f, Re)
        # robustness: the same spectra from every second DNS point
        tails2, _ = spectra(full_profile(mean, Re, flow, stride=2), Re)

        # normalisation:  ||U (x) 1||^2 / ||u||^2 = int U^2 / int (U^2 + u'u'), on the
        # lower half (both halves are mirror images); U in the frame used above
        y = mean[:, 0]
        Uh = f(y - 1)
        frac = np.trapezoid(Uh**2, y) / np.trapezoid(Uh**2 + np.interp(y, fluc[:, 0], fluc[:, 2]), y)

        # bulk velocity:  b_0 = U_b / ||u|| in the units of the 3D state.  One coefficient,
        # no truncation (theta = 0), to 0.5% of its own value; the norm ||u|| is NOT
        # delivered by the readout (it is a second input, see Appendix F 3).
        nrm = math.sqrt((a**2 * 2 / (2 * np.arange(a.size) + 1)).sum())     # ||U||_2 on [-1,1]
        b0 = abs(a[0]) / nrm * math.sqrt(frac)                               # a_0 in state units
        r = {"Re_tau": Re, "points_in_file": int(mean.shape[0]), "norm_fraction": float(frac),
             "U_b+": float(a[0]), "U_c+": float(L.legval(0.0, a)) if flow == "channel" else None,
             "norm_U+_L2": nrm,
             # b_0 is the coefficient of P_0; the count works with the orthonormal
             # coefficient ||P_0|| b_0 = sqrt(2) b_0, so 0.5% of b_0 is an error of
             # sqrt(2) * 5e-3 * b_0 on it (equivalently delta = 15 eps / (32 Lambda_0),
             # Lambda_0 = 1/sqrt(2), with eps = 5e-3 b_0).
             "Q_b0_half_percent": lc.overlap_queries_uniform(1, math.sqrt(2) * 5e-3 * b0, 0.0) if flow == "channel" else None}
        for eps in EPS:
            eff = eps * math.sqrt(frac)                 # accuracy in the units of the state
            c = {}
            for key in METHODS:
                Ks = [count(tails, key, th * eps) for th in lc.THETAS]
                c[key] = lc.best_theta(Ks, eff)
                c[key]["K_list"] = Ks                   # count for every theta of lc.THETAS
                c[key]["robust (every 2nd point)"] = count(tails2, key, c[key]["theta"] * eps)
            c["ratio_lowpass"] = c["cos_lowpass"]["Q"] / c["legendre"]["Q"]
            c["ratio_oracle"] = c["cos_oracle"]["Q"] / c["legendre_oracle"]["Q"]
            c["ratio_fourier"] = c["fourier_lowpass"]["Q"] / c["legendre"]["Q"]
            # advantage of QLR: queries of the competitor / queries of QLR
            r[str(eps)] = c
        rows[flow].append(r)
        print(f"{flow:8s} Re={Re:8.1f}  frac={frac:.4f}  U_b+={a[0]:.2f}  ",
              {e: (r[str(e)]["legendre"]["K"], r[str(e)]["legendre"]["theta"], r[str(e)]["cos_lowpass"]["K"],
                   r[str(e)]["cos_lowpass"]["theta"], f'{r[str(e)]["legendre"]["Q"]:.2e}', round(r[str(e)]["ratio_lowpass"]))
               for e in EPS}, flush=True)

    json.dump(rows, open(lc.data("profiles_dns.json"), "w"), indent=1, default=float)
    print("saved profiles_dns.json")


if __name__ == "__main__":
    main()
