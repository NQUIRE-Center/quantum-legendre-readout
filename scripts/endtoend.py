"""
endtoend.py -- end-to-end classical simulation of quantum Legendre readout (QLR):
Sec. VI E and Fig. 5 of the paper.

WHAT IS SIMULATED
  The complete 2-norm readout of a function of one variable, Algorithm 1 of the
  paper, with everything that can be computed exactly computed exactly and only
  the measurement statistics sampled:

  * the encoded state: amplitudes sqrt(h) f(x_j) on the closed uniform grid
    x_j = 2j/(N-1) - 1 of N = 2^n points (Eq. (2)), with f normalised as in Eq. (3),
    h sum_j |f(x_j)|^2 = 1;
  * the weighted Legendre states |P_m^w> (Eq. (16)), the factors alpha_m^w
    (Eq. (17)) and Lambda_m (Lemma 3, Eq. (18)), and the overlaps <P_m^w|psi>, all exact, so
    that Delta_m = a_m - Lambda_m <P_m^w|psi> is the exact residue;
  * the Hadamard test: its success probabilities mu^re = (1 + Re z)/2 and
    mu^im = (1 + Im z)/2, z = <P_m^w|psi> (Eq. (B14) of Appendix B);
  * amplitude estimation [Brassard et al., Contemp. Math. 305, 53 (2002)]:
    each run is SAMPLED from its exact output distribution (below) instead of
    being simulated gate by gate;
  * the parameters of Algorithm 1: truncation share theta, accuracies eps''_m
    of the 2-norm allocation (Eq. (C2) of Appendix C), targets
    delta_m = 15 eps''_m / (32 sqrt(nu) Lambda_m) (Eq. (B16)), rounds
    Q_m = ceil(pi/delta_m + pi) (Eq. (B17)), medians of R runs with R the
    smallest odd integer whose binomial tail (Eq. (B18)) is
    <= gamma / ((M+1) nu), gamma = 0.05.

  The degree M is the smallest one whose exact truncation error is
  <= theta eps, and theta is the share (on qlr_constants.THETAS) that
  minimises the query count, as for the "measured" counts of Sec. VI A.

THE OUTPUT LAW OF AMPLITUDE ESTIMATION
  With a phase register of dimension K = Q + 1 (Q Grover iterations) and
  mu = sin^2(pi t), 0 <= t <= 1/2, the outcome y in {0, ..., K-1} has
  probability
      P(y) = [F_K(y/K - t) + F_K(y/K + t)] / 2,
      F_K(x) = sin^2(K pi x) / (K^2 sin^2(pi x)),   F_K(0) = 1,
  and the estimate is mu_hat = sin^2(pi y / K).  (The two eigenvectors of the
  Grover operator, with eigenphases +-t, are orthogonal, so the two terms add
  without interference.)

THE TWO TEST FAMILIES (Sec. VI E)
  * channel: mean velocity of the channel eddy-viscosity model of Appendix F 4
    (wall_model.py), Re_tau log-uniform in [150, 600], n = 18 qubits, real (nu = 1);
  * complex: the synthetic function
        f(x) = e^{i chi} [ tanh(5x) e^{i beta x} + 0.4 i / (1.3 - x) ],
    chi uniform in [0, 2 pi), beta uniform in [0, 8], n = 16 qubits, nu = 2.
    It is encoded directly; it is not the output of any physical model.
  40 functions of each family, 250 complete readouts of each, at eps = 1e-2 and
  1e-3 (40 000 runs), plus 750 runs at each eps on two fixed functions (channel at
  Re_tau = 182; complex with chi = 0, beta = 3) for n = 12, 14, 16, 18 (12 000 runs).

WHAT IS RECORDED (data/endtoend.json)
  * the 2-norm error ||f - f~||_2 of every run, in units of eps, and its
    truncation part ||f - f_M||_2;
  * how often a single amplitude-estimation run misses its bound (Eq. (B15))
    and how often a median of R runs misses its target delta_m;
  * the residue |Delta_m| of the channel at Re_tau = 182, eps = 1e-3, on 12 and
    18 qubits, with the target eps''_m/16 and the sufficient bound (Eq. (20)).

Run:  python3 endtoend.py          (about 3 minutes)
Then: python3 make_endtoend_figure.py   for Fig. 5.
Needs numpy and scipy.
"""
import json
import math
import time

import numpy as np
from scipy.special import roots_legendre

import qlr_constants as lc
from wall_model import slope_channel, legendre_coeffs_of_U

GAMMA = 0.05                     # failure probability of the whole readout
EPS_LIST = [1e-2, 1e-3]          # target accuracies in the 2-norm
N_FUNC = 40                      # functions drawn from each family
N_RUNS = 250                     # complete readouts of each drawn function
N_RUNS_FIXED = 750               # readouts of each fixed function, per n and eps
N_FIXED = [12, 14, 16, 18]       # qubit numbers of the fixed-function runs
SEED = 20261217

# Gauss-Legendre rule for the exact coefficients of the synthetic function
XG, WG = roots_legendre(4000)


# ---------------------------------------------------------------------------
# The two families of test functions
# ---------------------------------------------------------------------------
def channel_function(Re):
    """Channel eddy-viscosity profile U(s) at Re_tau = Re.

    Returns (value(x), legendre) where value evaluates U on any array of points
    and legendre are its Legendre coefficients (degree 3000, converged to
    machine precision; see wall_model.legendre_coeffs_of_U)."""
    aU, _ = legendre_coeffs_of_U(slope_channel, Re)
    # drop the coefficients below 1e-17 of the largest: they do not change any
    # value and make the evaluation on 2^18 points several times faster
    keep = np.nonzero(np.abs(aU) > 1e-17 * np.abs(aU).max())[0].max() + 1
    aU = aU[:keep]
    return (lambda x: np.polynomial.legendre.legval(x, aU)), aU


def complex_function(chi, beta):
    """Synthetic complex test function and its Legendre coefficients.

    The coefficients a_m = (m + 1/2) int f P_m are computed by a 4000-point
    Gauss-Legendre rule, exact to rounding for this function (its nearest
    singularities, at x = 1.3 and at the poles of tanh(5x), lie well outside
    the interval)."""
    def f(x):
        return np.exp(1j * chi) * (np.tanh(5 * x) * np.exp(1j * beta * x)
                                   + 0.4j / (1.3 - x))
    fx = f(XG)
    Mmax = 400                                   # far beyond any degree needed
    a = np.empty(Mmax + 1, dtype=complex)
    P0, P1 = np.ones_like(XG), XG.copy()
    for m in range(Mmax + 1):
        P = P0 if m == 0 else P1
        a[m] = (m + 0.5) * np.sum(WG * fx * P)
        if m >= 1:
            P0, P1 = P1, ((2 * m + 1) * XG * P1 - m * P0) / (m + 1)
    return f, a


# ---------------------------------------------------------------------------
# Exact quantities on the grid
# ---------------------------------------------------------------------------
def grid_quantities(fvals, Mmax, N):
    """Exact overlaps z_m = <P_m^w|psi>, factors Lambda_m and alpha_m^w for
    m = 0..Mmax, with |psi> the amplitude encoding of the grid values fvals
    (normalised here as in Eq. (3)).

    Returns (z, Lam, c) with c the normalisation: the encoded function is
    f = fvals / c."""
    x = lc.uniform_grid(N)
    h = 2.0 / (N - 1)
    w = lc.trapezoid_weights(N)
    c = math.sqrt(h * np.sum(np.abs(fvals) ** 2))
    psi = math.sqrt(h) * fvals / c                     # amplitudes of |psi>
    z = np.empty(Mmax + 1, dtype=complex)
    alpha_w = np.empty(Mmax + 1)
    Pm1, Pm = np.zeros_like(x), np.ones_like(x)        # P_{m-1}, P_m on the grid
    for m in range(Mmax + 1):
        wP = w * Pm
        alpha_w[m] = math.sqrt(np.sum(wP ** 2) / N)    # Eq. (17)
        z[m] = np.sum(wP * psi) / (math.sqrt(N) * alpha_w[m])   # <P_m^w|psi>
        Pm1, Pm = Pm, ((2 * m + 1) * x * Pm - m * Pm1) / (m + 1)
    m = np.arange(Mmax + 1)
    Lam = (m + 0.5) * math.sqrt(h * N) * alpha_w       # Eq. (18)
    return z, Lam, c


def tail_2norm(a, norm2):
    """||f - f_M||_2 for M = 0, 1, ..., from Parseval:
    ||f||^2 - sum_{m<=M} |a_m|^2 2/(2m+1)."""
    e = np.abs(a) ** 2 * 2.0 / (2 * np.arange(a.size) + 1)
    return np.sqrt(np.maximum(norm2 - np.cumsum(e), 0.0))


# ---------------------------------------------------------------------------
# Amplitude estimation, sampled from its exact output law
# ---------------------------------------------------------------------------
def ae_law(mu, Q):
    """Output distribution of amplitude estimation with Q Grover iterations
    (register dimension K = Q + 1) for success probability mu.
    Returns (P(y), mu_hat(y)) for y = 0..K-1."""
    K = Q + 1
    t = math.asin(math.sqrt(min(max(mu, 0.0), 1.0))) / math.pi
    y = np.arange(K)

    def F(xx):
        s = np.sin(math.pi * xx)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.sin(K * math.pi * xx) ** 2 / (K ** 2 * s ** 2)
        return np.where(np.abs(s) < 1e-15, 1.0, v)

    P = 0.5 * (F(y / K - t) + F(y / K + t))
    return P / P.sum(), np.sin(math.pi * y / K) ** 2


def sample_ae(rng, mu, Q, size):
    """`size` independent amplitude-estimation outcomes mu_hat."""
    P, mu_hat = ae_law(mu, Q)
    cdf = np.cumsum(P)
    idx = np.searchsorted(cdf, rng.random(size) * cdf[-1])
    return mu_hat[np.minimum(idx, P.size - 1)]


# ---------------------------------------------------------------------------
# One instance: plan the readout, then run it many times
# ---------------------------------------------------------------------------
def plan(a, norm2, Lam_all, eps, nu):
    """Truncation share theta, degree M, R and Q_m of Algorithm 1 that minimise
    the query count; the truncation error is the exact one."""
    tail = tail_2norm(a, norm2)
    best = None
    for th in lc.THETAS:
        M = lc.first_below(tail, th * eps)
        if M is None or M >= Lam_all.size:
            continue
        q, R, Qs = lc.qlr_queries([(k,) for k in range(M + 1)], eps, th,
                                  Lam_1d=Lam_all, nu=nu, gamma=GAMMA)
        if best is None or q < best["queries"]:
            best = {"theta": float(th), "M": M, "R": R, "Q": Qs, "queries": q,
                    "trunc": float(tail[M])}
    return best


def readout_runs(rng, a, z, Lam, p, eps, nu, runs, stats):
    """`runs` complete readouts with the plan p; returns the 2-norm errors.

    stats accumulates the misses of single runs and of medians."""
    M, R = p["M"], p["R"]
    m = np.arange(M + 1)
    w = 2.0 / (2 * m + 1)                               # ||P_m||_2^2
    eps2 = (1 - p["theta"]) * eps * np.sqrt((2 * m + 1) / (2 * M + 2))   # eps''_m
    a_hat = np.zeros((runs, M + 1), dtype=complex)
    parts = [("re", np.real)] if nu == 1 else [("re", np.real), ("im", np.imag)]
    for k in range(M + 1):
        Q = p["Q"][k]
        delta = 15 * eps2[k] / (32 * math.sqrt(nu) * Lam[k])
        for name, part in parts:
            mu = 0.5 * (1 + part(z[k]))                 # Hadamard-test probability
            mu_hat = sample_ae(rng, mu, Q, (runs, R))   # R runs per readout
            # single runs against the bound of Brassard et al. (Eq. (B15))
            bound = 2 * math.pi * math.sqrt(mu * (1 - mu)) / Q + math.pi ** 2 / Q ** 2
            stats["single_miss"] += int(np.sum(np.abs(mu_hat - mu) > bound))
            stats["single_total"] += mu_hat.size
            med = np.median(mu_hat, axis=1)             # median trick
            stats["median_miss"] += int(np.sum(np.abs(med - mu) > delta))
            stats["median_total"] += runs
            est = Lam[k] * (2 * med - 1)                # Eq. (B19)
            a_hat[:, k] += est if name == "re" else 1j * est
    # ||f - f~||^2 = ||f - f_M||^2 + sum_m |a_m - a~_m|^2 ||P_m||^2 (orthogonality)
    err2 = p["trunc"] ** 2 + np.sum(np.abs(a_hat - a[:M + 1]) ** 2 * w, axis=1)
    return np.sqrt(err2)


def instance(rng, kind, params, n, eps_list, runs, stats_by_eps):
    """Build one test function on n qubits, plan its readout at each eps and
    run it `runs` times; the miss counts are added to stats_by_eps."""
    N = 2 ** n
    x = lc.uniform_grid(N)
    if kind == "channel":
        fval, aU = channel_function(params["Re_tau"])
        z, Lam, c = grid_quantities(fval(x), 120, N)
        a = aU / c                                       # coefficients of f = U / c
        norm2 = float(np.sum(a ** 2 * 2.0 / (2 * np.arange(a.size) + 1)))
        nu = 1
    else:
        fval, af = complex_function(params["chi"], params["beta"])
        z, Lam, c = grid_quantities(fval(x), 120, N)
        a = af / c
        norm2 = float(np.sum(WG * np.abs(fval(XG)) ** 2)) / c ** 2
        nu = 2
    out = {"kind": kind, "n": n, **params}
    for eps in eps_list:
        p = plan(a, norm2, Lam, eps, nu)
        st = {"single_miss": 0, "single_total": 0, "median_miss": 0, "median_total": 0}
        err = readout_runs(rng, a, z, Lam, p, eps, nu, runs, st)
        for key, v in st.items():                       # add to the totals
            stats_by_eps[str(eps)][key] += v
        out[str(eps)] = {"theta": p["theta"], "M": p["M"], "R": p["R"],
                         "queries": p["queries"], "trunc_over_eps": p["trunc"] / eps,
                         "single_miss_rate": st["single_miss"] / st["single_total"],
                         "median_miss_rate": st["median_miss"] / st["median_total"],
                         "err_over_eps": np.round(err / eps, 5).tolist()}
    return out


# ---------------------------------------------------------------------------
# Panel (b) of Fig. 5: the residue of the dictionary
# ---------------------------------------------------------------------------
def residue_panel(Re=182.0, eps=1e-3, ns=(12, 18)):
    """|Delta_m| on n = 12 and 18 qubits for the channel model, with the target
    eps''_m / 16 (plan of the n = 18 readout) and the sufficient bound
    (m + 1/2)(m + 1)^2 h^2 C_f of Eq. (20), C_f = ||f||_inf + ||f'||_inf + V(f')."""
    fval, aU = channel_function(Re)
    res = {"Re_tau": Re, "eps": eps}
    for n in ns:
        N = 2 ** n
        z, Lam, c = grid_quantities(fval(lc.uniform_grid(N)), 120, N)
        a = aU / c
        res[f"Delta_n{n}"] = np.abs(a[:121] - Lam * np.real(z)).tolist()
        if n == max(ns):
            norm2 = float(np.sum(a ** 2 * 2.0 / (2 * np.arange(a.size) + 1)))
            p = plan(a, norm2, Lam, eps, 1)
            M = p["M"]
            m = np.arange(M + 1)
            eps2 = (1 - p["theta"]) * eps * np.sqrt((2 * m + 1) / (2 * M + 2))
            # C_f of the normalised profile f = U / c: f' = slope / c and the
            # total variation of f' from a fine sampling of the slope
            xs = np.linspace(-1, 1, 2 ** 22 + 1)
            g = slope_channel(xs, Re) / c
            Cf = (np.abs(fval(np.linspace(-1, 1, 20001))).max() / c
                  + np.abs(g).max() + np.abs(np.diff(g)).sum())
            res.update({"M": M, "theta": p["theta"], "C_f": float(Cf),
                        "target": (eps2 / 16).tolist()})
    for n in ns:
        h = 2.0 / (2 ** n - 1)
        m = np.arange(res["M"] + 1)
        res[f"bound_n{n}"] = ((m + 0.5) * (m + 1) ** 2 * h ** 2 * res["C_f"]).tolist()
    tgt = np.array(res["target"])
    M = res["M"]
    res["max_Delta_over_target"] = {
        str(n): float(np.max(np.array(res[f"Delta_n{n}"][:M + 1]) / tgt)) for n in ns}
    res["max_bound_over_target"] = {
        str(n): float(np.max(np.array(res[f"bound_n{n}"]) / tgt)) for n in ns}
    return res


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    stats = {str(e): {"single_miss": 0, "single_total": 0,
                      "median_miss": 0, "median_total": 0} for e in EPS_LIST}
    runs = []
    # random instances of the two families
    for i in range(N_FUNC):
        Re = float(np.exp(rng.uniform(np.log(150), np.log(600))))
        runs.append(instance(rng, "channel", {"Re_tau": Re}, 18, EPS_LIST, N_RUNS, stats))
        chi, beta = float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 8))
        runs.append(instance(rng, "complex", {"chi": chi, "beta": beta}, 16, EPS_LIST,
                             N_RUNS, stats))
        print(f"instance {i + 1}/{N_FUNC} done ({time.time() - t0:.0f} s)", flush=True)
    # fixed instances on several grids
    for n in N_FIXED:
        runs.append(instance(rng, "channel", {"Re_tau": 182.0, "fixed": True}, n,
                             EPS_LIST, N_RUNS_FIXED, stats))
        runs.append(instance(rng, "complex", {"chi": 0.0, "beta": 3.0, "fixed": True}, n,
                             EPS_LIST, N_RUNS_FIXED, stats))
        print(f"fixed instances on n = {n} done ({time.time() - t0:.0f} s)", flush=True)

    # summary printed in the form used in Sec. VI E
    allerr = np.concatenate([r[str(e)]["err_over_eps"] for r in runs for e in EPS_LIST])
    trunc = [r[str(e)]["trunc_over_eps"] for r in runs for e in EPS_LIST]
    thetas = [r[str(e)]["theta"] for r in runs for e in EPS_LIST]
    summary = {
        "runs": int(allerr.size),
        "max_err_over_eps": float(allerr.max()),
        "err_over_eps_range": [float(allerr.min()), float(allerr.max())],
        "err_over_eps_median": float(np.median(allerr)),
        "trunc_over_eps_range": [float(min(trunc)), float(max(trunc))],
        "theta_range": [float(min(thetas)), float(max(thetas))],
        "single_miss_rate": {e: s["single_miss"] / s["single_total"] for e, s in stats.items()},
        "median_miss_rate": {e: s["median_miss"] / s["median_total"] for e, s in stats.items()},
    }
    # single-run miss rate per instance and accuracy (range quoted in the text)
    rates = [r[str(e)]["single_miss_rate"] for r in runs for e in EPS_LIST]
    summary["single_miss_rate_range"] = [float(min(rates)), float(max(rates))]
    summary["median_miss_rate_max"] = float(max(r[str(e)]["median_miss_rate"]
                                                for r in runs for e in EPS_LIST))
    print(json.dumps(summary, indent=1))
    res = residue_panel()
    print("residue: max |Delta_m| / target:", res["max_Delta_over_target"],
          " max bound / target:", res["max_bound_over_target"])
    json.dump({"summary": summary, "stats": stats, "runs": runs, "residue": res},
              open(lc.data("endtoend.json"), "w"))
    print(f"wrote {lc.data('endtoend.json')} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
