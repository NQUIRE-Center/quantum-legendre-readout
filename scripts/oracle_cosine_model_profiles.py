"""
oracle_cosine_model_profiles.py -- cosine counts of the model profiles, the same
functions on which the guaranteed cosine and QLR bounds are evaluated
(guaranteed_profiles.py, guaranteed_cosine_profiles.py).  A consistency check
for Sec. VI D and Appendix F 4: on one and the same function, every guaranteed
count must be at least the oracle count, and the ratio measures how tight each
bound is.

The model U is integrated from its analytic slope (wall_model.py) on a uniform
grid of 2^22 points (trapezoidal rule on a 4x finer grid), and its DCT-II is
taken.  For k <= 4e4 the aliasing error of the discrete coefficients is
O((k/N)^2) ~ 1e-4 relative, and the grid has at least 400 points per viscous
unit at Re_tau = 5186.

Input:  data/guaranteed_profiles.json (for the list of Re_tau).
Output: data/oracle_cosine_model_profiles.json (low-pass and oracle cosine
        counts of the model, for every eps and theta).
Run:    python3 oracle_cosine_model_profiles.py      (about 1 minute)
"""
import json

import numpy as np
from scipy.fft import dct

import qlr_constants as lc
from wall_model import slope_channel, slope_couette

EPS = [1e-2, 1e-3, 1e-4]
NU = 1 << 22                      # points of the uniform grid


def first_count(tail, t2):
    """Number of modes after which the squared tail is <= t2 (None if never)."""
    i = lc.first_below(tail, t2)
    return None if i is None else i + 1


def main():
    GP = json.load(open(lc.data("guaranteed_profiles.json")))
    out = {"channel": [], "couette": []}
    for flow in ("channel", "couette"):
        slope = slope_channel if flow == "channel" else slope_couette
        for r in GP[flow]:
            Re = r["Re_tau"]
            # U(s) = int_{-1}^s slope, by the trapezoidal rule on a 4x finer grid
            xf = np.linspace(-1, 1, 4 * (NU - 1) + 1)
            g = slope(xf, Re)
            U = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(xf))])
            if flow == "couette":
                # odd profile, U(0) = 0 (the fine grid has a point at the centre)
                U = U - U[(U.size - 1) // 2]
            U = U[::4]                                    # back to the grid of NU points
            del xf, g
            c = dct(U, type=2, norm="ortho")
            e = c**2 / (c**2).sum()                       # normalised mode energies
            tail_lp = 1 - np.cumsum(e)                    # low-pass: modes 0..K-1
            srt = np.cumsum(np.sort(e)[::-1])             # oracle: largest first
            rec = {"Re_tau": Re}
            for ee in EPS:
                t2s = [(th * ee) ** 2 for th in lc.THETAS]
                rec[str(ee)] = {"cos_lowpass_model": [first_count(tail_lp, t2) for t2 in t2s],
                                "cos_oracle_model": [first_count(1 - srt, t2) for t2 in t2s]}
            out[flow].append(rec)
            print(flow, round(Re), flush=True)
    json.dump(out, open(lc.data("oracle_cosine_model_profiles.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
