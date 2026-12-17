"""
guaranteed_profiles.py -- guaranteed, measured and oracle Legendre counts for the
channel and Couette profiles, from the analytic bound of Theorem 9
(Sec. VI D, Table IV, Fig. 4; Appendix F 4).

THE GUARANTEED COUNT needs to know where U is analytic and how large it is
there.  A DNS profile is known only on the real interval, so the bound is
evaluated on the analytic eddy-viscosity model at the same Re_tau
(wall_model.py), which reproduces the DNS profile to a few per cent:

  channel:  dU/ds = -2 Re s / (1 + h),   h = sqrt(1 + w^2),
            w = (kappa Re / 3) (1 - s^2)(1 + 2 s^2) D,
            D = (1 - exp(-(1+s) Re/A)) (1 - exp(-(1-s) Re/A))
  Couette:  dU/ds =  2 Re   / (1 + h),   h = sqrt(1 + w^2),
            w = 2 kappa y_d D,  y_d = Re (1 - s^2)/2,  same D
  (the Couette profile is taken odd, U - U(0), as for the DNS in profiles_dns.py).

  * Singularities: h has branch points where w = +-i.  They sit about 5 viscous
    units off each wall, at about 45 degrees (channel: w ~ 2 kappa Re^2 zeta^2 / A
    near the wall, zeta = 1 + s), so rho_max - 1 ~ Re^{-1/2}.  We locate them by
    Newton's method from a dense set of starting points and take the smallest
    Bernstein parameter rho_max.
  * For rho < rho_max, U(z) on the ellipse E_rho is the integral of the slope
    along the straight segment from the wall -1 to z (inside E_rho, hence inside
    the domain of analyticity), with the branch of h followed continuously from
    h = +1 at the wall.  By symmetry (U even or odd, U(conj z) = conj U(z)) one
    quarter of the ellipse suffices.
  * The bound of Theorem 9 is then minimised over rho (bernstein.py).

MEASURED: smallest M whose true tail is <= theta eps (all degrees 0..M), for
the model and for the DNS profile.  ORACLE: fewest coefficients, largest first,
reaching the same tail; for an even (odd) profile it keeps only the even (odd)
degrees, roughly half.

Input:  data/dns/ and data/profiles_dns.json (run profiles_dns.py first).
Output: data/guaranteed_profiles.json (read by plugin_ducts.py,
        guaranteed_cosine_profiles.py, oracle_cosine_model_profiles.py and
        fair_comparison.py).
Run:    python3 guaranteed_profiles.py      (about 3 minutes)
"""
import json, math
import numpy as np
from numpy.polynomial import legendre as L
import qlr_constants as lc
import bernstein as B
from wall_model import KAPPA, A_PLUS, slope_channel, slope_couette, legendre_coeffs_of_U

EPS = [1e-2, 1e-3, 1e-4]
# readers of the Lee & Moser files and the profile reconstruction of profiles_dns.py
import glob
from profiles_dns import DNS, read, full_profile, legendre_coeffs


def w_of(s, Re, flow):
    """The function w of the header (complex s allowed): h = sqrt(1 + w^2)."""
    if flow == "channel":
        D = (1 - np.exp(-(1 + s) * Re / A_PLUS)) * (1 - np.exp(-(1 - s) * Re / A_PLUS))
        return (KAPPA * Re / 3) * (1 - s**2) * (1 + 2 * s**2) * D
    yd = Re * (1 - s**2) / 2
    return 2 * KAPPA * yd * (1 - np.exp(-(1 + s) * Re / A_PLUS)) * (1 - np.exp(-(1 - s) * Re / A_PLUS))


def num_of(s, Re, flow):
    """Numerator of the slope: dU/ds = num / (1 + h)."""
    return -2 * Re * s if flow == "channel" else 2 * Re + 0 * s


def branch_points(Re, flow):
    """Roots of 1 + w(s)^2 near the left wall, by Newton from a polar grid in zeta = 1 + s."""
    G = lambda s: 1 + w_of(s, Re, flow) ** 2
    r = np.geomspace(0.3 / Re, 400 / Re, 60)
    ph = np.linspace(0.02, np.pi - 0.02, 40)
    s = (-1 + r[:, None] * np.exp(1j * ph[None, :])).ravel()
    for _ in range(80):
        hstep = 1e-7 * (np.abs(s + 1) + 1e-12)
        dG = (G(s + hstep) - G(s - hstep)) / (2 * hstep)
        s = s - G(s) / dG
        s = np.where(np.abs(s + 1) > 2, np.nan, s)
    ok = np.isfinite(s) & (np.abs(G(s)) < 1e-8)
    roots = s[ok]
    rr = B.rho_of(roots)
    k = np.argmin(rr)
    return float(rr[k]), complex(roots[k])


def U_on_ellipse(rho, Re, flow, n=600, Nt=5000):
    """|U(z)| on the quarter ellipse Re z <= 0, Im z >= 0 (whole ellipse by symmetry)."""
    th = np.linspace(np.pi / 2, np.pi, n)
    z = 0.5 * (rho * np.exp(1j * th) + np.exp(-1j * th) / rho)
    # parameter t along the segment -1 -> z, clustered at the wall (t = 0)
    t = np.unique(np.r_[0.0, np.geomspace(1e-4 / Re, 1, Nt // 2), np.linspace(0, 1, Nt // 2)])
    S = -1 + t[None, :] * (z + 1)[:, None]                         # (n, Nt)
    W = w_of(S, Re, flow)
    H = np.sqrt(1 + W**2)
    for k in range(1, t.size):                                     # follow the branch continuously
        flip = np.abs(H[:, k] + H[:, k - 1]) < np.abs(H[:, k] - H[:, k - 1])
        H[flip, k] *= -1
    F = num_of(S, Re, flow) / (1 + H) * (z + 1)[:, None]           # dU/dt
    U = np.concatenate([np.zeros((n, 1)), np.cumsum(0.5 * (F[:, 1:] + F[:, :-1]) * np.diff(t)[None, :], axis=1)], axis=1)[:, -1]
    return U


def model_real(Re, flow):
    """Legendre coefficients of the model profile (odd part for Couette), its
    2-norm, and U(0), the shift that makes the Couette profile odd."""
    slope = slope_channel if flow == "channel" else slope_couette
    aU, _ = legendre_coeffs_of_U(slope, Re)
    U0 = L.legval(0.0, aU) if flow == "couette" else 0.0
    a = aU.copy(); a[0] -= U0
    nrm = math.sqrt((a**2 * 2 / (2 * np.arange(a.size) + 1)).sum())
    return a, nrm, U0


def counts_from_coeffs(a, t):
    """(measured, oracle) numbers of coefficients for relative tail <= t."""
    e = a**2 * 2 / (2 * np.arange(a.size) + 1); e = e / e.sum()
    tail = np.sqrt(np.maximum(1 - np.cumsum(e), 0))
    M = lc.first_below(tail, t)
    eo = np.cumsum(np.sort(e)[::-1])
    K = lc.first_below(1 - eo, t**2)
    return (None if M is None else M + 1), (None if K is None else K + 1)


def counts_list(a, ts):
    """counts_from_coeffs for every truncation error in ts."""
    return [counts_from_coeffs(a, t) for t in ts]


def main():
    DNSR = json.load(open(lc.data("profiles_dns.json")))
    out = {"channel": [], "couette": []}
    for path in sorted(glob.glob(DNS + "/*mean_prof*")):
        flow = "couette" if "Couette" in path else "channel"
        mean, Re = read(path)
        frac = next(r["norm_fraction"] for r in DNSR[flow] if abs(r["Re_tau"] - Re) < 1e-6)
        a_dns = legendre_coeffs(full_profile(mean, Re, flow))
        a_mod, nrm, U0 = model_real(Re, flow)
        rmax, sroot = branch_points(Re, flow)
        # check of the continuation: rho -> 1 must reproduce the real profile
        zc = U_on_ellipse(1 + 1e-9, Re, flow, n=7)
        th = np.linspace(np.pi / 2, np.pi, 7)
        xr = 0.5 * ((1 + 1e-9) * np.exp(1j * th) + np.exp(-1j * th) / (1 + 1e-9)).real
        chk = np.abs(zc - U0 * (flow == "couette") - L.legval(xr, a_mod)).max() / nrm
        # candidate parameters rho in (1, rho_max), and max |f| on each ellipse
        rhos = 1 + (rmax - 1) * np.linspace(0.04, 0.985, 40)
        fmax = []
        for rho in rhos:
            U = U_on_ellipse(rho, Re, flow) - (U0 if flow == "couette" else 0.0)
            fmax.append(np.abs(U).max() / nrm)
        fmax = np.array(fmax)
        rec = {"Re_tau": Re, "rho_max": rmax, "branch_point": [sroot.real, sroot.imag],
               "branch_point_wall_units": [(sroot.real + 1) * Re, sroot.imag * Re],
               "continuation_check": float(chk), "norm_fraction": frac}
        for eps in EPS:
            ts = [th * eps for th in lc.THETAS]                       # truncation error theta * eps
            th_ = [B.best_over_rho(rhos, fmax, t, 1) for t in ts]
            cm, cd = counts_list(a_mod, ts), counts_list(a_dns, ts)
            rec[str(eps)] = {"theory": th_, "K_theory": [x["count"] for x in th_],
                             "K_simplex_model": [x[0] for x in cm], "K_oracle_model": [x[1] for x in cm],
                             "K_simplex_dns": [x[0] for x in cd], "K_oracle_dns": [x[1] for x in cd]}
        out[flow].append(rec)
        i3 = int(np.argmin(np.abs(lc.THETAS - 1 / 3)))
        print(f"{flow} Re={Re:.0f}: rho_max={rmax:.4f} (branch pt {rec['branch_point_wall_units'][0]:.1f}+{rec['branch_point_wall_units'][1]:.1f}i wall units), "
              f"check {chk:.1e} | at theta=1/3: " + "  ".join(
                  f"eps={e:g}: th {rec[str(e)]['K_theory'][i3]} / "
                  f"simplex {rec[str(e)]['K_simplex_model'][i3]} [DNS {rec[str(e)]['K_simplex_dns'][i3]}] / "
                  f"oracle {rec[str(e)]['K_oracle_model'][i3]} [DNS {rec[str(e)]['K_oracle_dns'][i3]}]" for e in EPS), flush=True)
    json.dump(out, open(lc.data("guaranteed_profiles.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
