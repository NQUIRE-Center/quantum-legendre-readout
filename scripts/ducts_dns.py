"""
ducts_dns.py -- coefficient and query counts for the mean streamwise velocity
U(y, z) of turbulent rectangular ducts, a function of two variables with walls
on all four sides (Sec. VI C, Table III, Fig. 3 of the paper).

DATA (data/duct/, fetched by data/download_data.sh)
  DNS of Vinuesa et al., J. Turbul. 15, 677 (2014) and Phys. Rev. Fluids 3,
  054606 (2018) (KTH duct database).  Cases, folder data/duct/AR_<aspect ratio>_<Re_tau>:
    AR_1_180, AR_1_360   square duct,          y in [-1,1], z in [-1,1]
    AR_3_180, AR_3_360   aspect-ratio-3 duct,  y in [-1,1], z in [-3,3]
  * One quadrant is given (y in [-1,0], z in [-AR,0]; corner at (-1,-AR), centre
    at (0,0)) on a mesh clustered at the walls, U scaled by the bulk velocity U_b.
  * AR = 1: the zcoord file has rows (u_tau along the wall, z, y); U is n x n.
    AR = 3: the zcoord file has rows (u_tau, z), the ycoord file the row y;
            U is n_y x n_z.
  * U is even in y and in z (the authors symmetrised over the four quadrants),
    so the full section is obtained by mirroring.
  * The section is mapped to the square [-1,1]^2, s = y, t = z / AR.  Legendre
    and cosine expansions are both done in (s, t); the relative 2-norm error is
    invariant under this affine map.
  * Between mesh points: quintic tensor spline.  Robustness check: rebuild the
    spline from every second mesh point (end points kept) and count again
    (the entry marked with a dagger in Table III).

WHAT IS COMPUTED, for each duct and each accuracy eps = 1e-2, 1e-3, 1e-4:
the number of coefficients each readout needs for a relative truncation error
theta * eps, and the resulting query count with the best theta for each method
(qlr_constants.best_theta).  These are the "measured" counts of Sec. VI A.

INDEX SETS (i = degree in s, j = degree in t)
  * simplex        i + j <= T                  (the set of Lemma 14, chosen a priori)
  * geo-simplex    i + j/AR <= T               (a priori: weights from the side
                                                lengths; equal to the simplex for AR = 1)
  * best weighted  i + j/w <= T, best w        (one tuned number)
  * box            max(i, j/w) <= B, best w
  * cross          max(i,1) max(j,1) <= K      (hyperbolic cross, Eq. (52))
  * oracle         the K largest coefficients  (bookkeeping only; not a method)
  The same shapes are applied to the cosine indices, and for the cosine readout
  we report the best of all of them (minimum over shapes and weights), the most
  generous choice for the competitor.  The grid-free cosine counts used in
  Table III are computed by ducts_cosine_exact.py.

  CDF--Chebyshev extraction in two variables (Rendon & Smid 2026; Appendix F 2)
  is also counted, with every unknown constant set to 1.

BUDGET: truncation <= theta eps (relative 2-norm), estimation (1 - theta) eps.
The three-dimensional state also carries the fluctuations, so eps is tightened
by sqrt(phi), phi = ||U||^2 / ||u||^2 the energy fraction (Eq. (73)), computed
from the DNS stress u'u'.

Outputs: data/ducts.json; data/ducts_U_<case>.npy (U on a 201 x 201 grid of
         the square, for Fig. 3).
Run:     python3 ducts_dns.py               (all four ducts, about 10 minutes)
         python3 ducts_dns.py AR_3_360      (one case; merged into data/ducts.json)
"""
import json, math, glob, os, sys, time
import numpy as np
from numpy.polynomial import legendre as L
from numpy.polynomial import chebyshev as C
from scipy.interpolate import RectBivariateSpline
from scipy.fft import dctn, fftn
import qlr_constants as lc

DATA = lc.data("duct")                       # folder with the KTH duct files
EPS = [1e-2, 1e-3, 1e-4]
WEIGHTS = np.geomspace(1 / 4, 8, 21)          # candidate anisotropy weights w (degree in t / degree in s)
# the KTH files use "%" for comments and contain Latin-1 characters
ld = lambda f: np.loadtxt(f, comments="%", encoding="latin-1")


# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
def load(case):
    """Return (AR, y, z, U, uu) for one quadrant; U[i, j] = U(y_i, z_j)."""
    AR, tag = int(case.split("_")[1]), case[3:]
    zc = ld(f"{DATA}/{case}/zcoord_{tag}.prof.txt")
    if AR == 1:
        z, y = zc[1], zc[2]
    else:
        z, y = zc[1], ld(f"{DATA}/{case}/ycoord_{tag}.prof.txt")
    U = ld(f"{DATA}/{case}/U_{tag}.prof.txt")
    uu = ld(f"{DATA}/{case}/uu_{tag}.prof.txt")
    assert U.shape == (y.size, z.size), (U.shape, y.size, z.size)
    return AR, y, z, U, uu


def mirror_spline(s, t, F, stride=1):
    """Mirror the quadrant (s, t in [-1,0]) to [-1,1]^2 (F even in both) and
    return a quintic spline.  stride > 1 drops mesh points (end points kept)."""
    def sub(n):
        idx = np.arange(0, n, stride)
        return idx if idx[-1] == n - 1 else np.r_[idx, n - 1]
    iy, iz = sub(s.size), sub(t.size)
    s, t, F = s[iy], t[iz], F[np.ix_(iy, iz)]
    S = np.r_[s, -s[-2::-1]]
    T = np.r_[t, -t[-2::-1]]
    Ff = np.block([[F, F[:, -2::-1]], [F[-2::-1, :], F[-2::-1, -2::-1]]])
    return RectBivariateSpline(S, T, Ff, kx=5, ky=5, s=0)


# ---------------------------------------------------------------------------
# 2. Legendre coefficients on [-1,1]^2 (Gauss projection, separable)
# ---------------------------------------------------------------------------
def legendre_energies(f, Ms, Mt, Ns, Nt):
    """Normalised energies |a_ij|^2 w_i w_j / ||f||^2, for i <= Ms, j <= Mt."""
    xs, ws = L.leggauss(Ns)
    xt, wt = L.leggauss(Nt)
    V = f(xs, xt)                                                   # (Ns, Nt)
    def proj(M, x, w):
        P = L.legvander(x, M).T                                     # (M+1, N): P_m(x_k)
        return (np.arange(M + 1) + 0.5)[:, None] * P * w[None, :]
    a = proj(Ms, xs, ws) @ V @ proj(Mt, xt, wt).T
    E = a**2 * np.outer(2 / (2 * np.arange(Ms + 1) + 1), 2 / (2 * np.arange(Mt + 1) + 1))
    nrm2 = (np.outer(ws, wt) * V**2).sum()
    return E / nrm2, math.sqrt(nrm2)


# ---------------------------------------------------------------------------
# 3. Index-set sizes reaching a given tail
# ---------------------------------------------------------------------------
def first_counts(level, E, t2s):
    """Shape = {level <= L}.  For each tail target t2, the smallest L with
    tail <= t2; return the number of lattice points in that shape (None if the
    array is too small).  Points of equal level are kept together."""
    o = np.argsort(level, kind="stable")
    lv, ce = level[o], np.cumsum(E[o])
    last = np.r_[np.nonzero(np.diff(lv) > 1e-12)[0], lv.size - 1]  # last index of each level
    tails = 1.0 - ce[last]
    out = []
    for t2 in t2s:
        k = int(np.argmax(tails <= t2))
        out.append(int(last[k] + 1) if tails[k] <= t2 else None)
    return out


def set_counts(E, t2s, AR, weights=WEIGHTS):
    """Sizes of all structured sets and the oracle for each tail target in t2s.
    E: normalised energies, rows = degree i in s, columns = degree j in t."""
    I, J = np.meshgrid(np.arange(E.shape[0], dtype=float), np.arange(E.shape[1], dtype=float), indexing="ij")
    I, J, e = I.ravel(), J.ravel(), E.ravel()
    simp = first_counts(I + J, e, t2s)
    geo = first_counts(I + J / AR, e, t2s)
    crs = first_counts(np.maximum(I, 1) * np.maximum(J, 1), e, t2s)
    ws = [first_counts(I + J / w, e, t2s) for w in weights]
    bx = [first_counts(np.maximum(I, J / w), e, t2s) for w in weights]
    es = np.cumsum(np.sort(e)[::-1])
    res = []
    for n, t2 in enumerate(t2s):
        out = {"simplex": simp[n], "geo_simplex": geo[n], "cross": crs[n]}
        ok = [(c[n], w) for c, w in zip(ws, weights) if c[n]]
        out["best_weighted"], out["best_w"] = min(ok) if ok else (None, None)
        okb = [(c[n], w) for c, w in zip(bx, weights) if c[n]]
        out["box"], out["box_w"] = min(okb) if okb else (None, None)
        out["oracle"] = int(np.argmax(1.0 - es <= t2) + 1) if 1.0 - es[-1] <= t2 else None
        res.append(out)
    return res


def best_structured(c):
    """Smallest structured (non-oracle) set: the count granted to the cosine readout."""
    vals = [c[k] for k in ("simplex", "geo_simplex", "best_weighted", "box", "cross") if c[k]]
    return min(vals)


# ---------------------------------------------------------------------------
# 4. Cosine (DCT-II on a closed uniform grid) and Fourier (periodic grid)
# ---------------------------------------------------------------------------
def cosine_fourier(f, Ns, Nt):
    """Normalised energies of the 2D DCT-II on an Ns x Nt closed uniform grid
    (array) and of the 2D DFT on the periodic grid (sorted, largest first)."""
    s, t = np.linspace(-1, 1, Ns), np.linspace(-1, 1, Nt)
    Cc = dctn(f(s, t), type=2, norm="ortho")
    Ec = Cc**2
    Ec /= Ec.sum()
    del Cc
    sp, tp = -1 + 2 * np.arange(Ns) / Ns, -1 + 2 * np.arange(Nt) / Nt
    F = np.abs(fftn(f(sp, tp), norm="ortho")) ** 2
    F /= F.sum()
    return Ec, np.sort(F.ravel())[::-1]


# ---------------------------------------------------------------------------
# 5. CDF--Chebyshev in 2D (Rendon & Smid): shift, cumulative
#    Psi(s,t) = int_{-1}^s int_{-1}^t psi~^2, sampled at Ms x Mt Chebyshev nodes,
#    tensor Chebyshev interpolation, mixed derivative, square root, unshift.
#    Noise propagation (their eq. 3.46 generalised to a rectangular node grid):
#        ||psi~^2 - est|| <= 2^{D/2} (Ms Mt)^3 eps_node = 2 (Ms Mt)^3 eps_node.
#    Measured here with EXACT samples, i.e. only the truncation part.
# ---------------------------------------------------------------------------
def cdf2d(f, nrm, c, AR, Ng=320):
    xs, ws = L.leggauss(Ng)
    xt, wt = L.leggauss(Ng * AR if AR > 1 else Ng)
    G = np.outer(ws, wt)
    psi = f(xs, xt) / nrm
    a = 1 / math.sqrt((G * (psi + c) ** 2).sum())
    g = a**2 * (psi + c) ** 2                                       # psi~^2
    ds, dt = 200, 200 * AR
    Ps = (np.arange(ds + 1) + 0.5)[:, None] * L.legvander(xs, ds).T * ws[None, :]
    Pt = (np.arange(dt + 1) + 0.5)[:, None] * L.legvander(xt, dt).T * wt[None, :]
    cPsi = L.legint(L.legint(Ps @ g @ Pt.T, lbnd=-1, axis=0), lbnd=-1, axis=1)
    Ms_list = list(range(6, 40, 2)) + list(range(40, 121, 8))
    Mt_list = Ms_list if AR == 1 else sorted(set(Ms_list + [int(AR * m) for m in Ms_list if AR * m <= 300]))
    err = {}
    Ts_cache = {}
    for Ms in Ms_list:
        for Mt in Mt_list:
            if AR == 1 and Mt != Ms:
                continue
            if Mt < Ms:
                continue
            ks = np.cos((2 * np.arange(1, Ms + 1) - 1) * np.pi / (2 * Ms))
            kt = np.cos((2 * np.arange(1, Mt + 1) - 1) * np.pi / (2 * Mt))
            Vk = L.legvander(ks, ds + 1) @ cPsi @ L.legvander(kt, dt + 1).T
            cc = np.linalg.solve(C.chebvander(ks, Ms - 1), Vk)
            cc = np.linalg.solve(C.chebvander(kt, Mt - 1), cc.T).T
            d2 = C.chebder(C.chebder(cc, axis=0), axis=1)
            est = C.chebvander(xs, Ms - 2) @ d2 @ C.chebvander(xt, Mt - 2).T
            rec = np.sqrt(np.maximum(est, 0)) / a - c
            err[(Ms, Mt)] = math.sqrt((G * (rec - psi) ** 2).sum())
    return err


def cdf_queries(err, eps, amp, theta):
    """Cheapest node grid with truncation <= theta eps, then noise budget (1 - theta) eps."""
    best = None
    for (Ms, Mt), e in err.items():
        if e > theta * eps:
            continue
        eps_sup = (1 - theta) * eps / 2                             # ||.||_2 <= 2 ||.||_inf
        eps_node = eps_sup / amp / (2 * (Ms * Mt) ** 3)
        Q = Ms * Mt * lc.R_median(0.05 / (Ms * Mt)) * (2 * math.ceil(math.pi / eps_node + math.pi) + 1)
        if best is None or Q < best[0]:
            best = (Q, Ms, Mt)
    return best


# ---------------------------------------------------------------------------
# 6. Driver
# ---------------------------------------------------------------------------
def analyse(case):
    """All counts for one duct; returns the record stored in data/ducts.json."""
    t0 = time.time()
    AR, y, z, U, uu = load(case)
    s, t = y, z / AR
    f = mirror_spline(s, t, U)
    f2 = mirror_spline(s, t, U, stride=2)
    fuu = mirror_spline(s, t, uu)
    # Legendre degrees kept in s and t, and Gauss nodes used for the projection
    Ms, Mt = 200, 200 * AR
    Ns, Nt = 800, 800 * AR
    E, nrm = legendre_energies(f, Ms, Mt, Ns, Nt)
    E2, _ = legendre_energies(f2, Ms, Mt, Ns, Nt)
    # energy in the last 20 degrees: checks that the expansion has converged
    tail = float(E[-20:, :].sum() + E[:, -20 * AR:].sum())
    # normalisation: the 3D state carries U and the fluctuations u'
    xs, ws = L.leggauss(Ns); xt, wt = L.leggauss(Nt)
    G = np.outer(ws, wt)
    Fq = f(xs, xt)
    frac = float((G * Fq**2).sum() / (G * (Fq**2 + fuu(xs, xt))).sum())
    # CDF shift: minimise ||psi + c||^2 / (2 min(psi + c)) (psi >= 0, zero at walls), area 4
    I1 = float((G * Fq).sum() / nrm)
    amp = lambda c: (1 + 2 * c * I1 + 4 * c**2) / (2 * c)
    cs = np.geomspace(0.05, 5, 400)
    c = float(cs[np.argmin([amp(v) for v in cs])])
    print(f"[{case}] AR={AR} mesh {U.shape}  tail beyond degree = {tail:.1e}  ||U||^2/||u||^2 = {frac:.3f}  "
          f"c = {c:.2f}, amp = {amp(c):.2f}   ({time.time()-t0:.0f}s)", flush=True)

    TH = lc.THETAS
    t2s = [(th * e) ** 2 for e in EPS for th in TH]                # all (eps, theta) pairs
    def split(lst):
        """list over (eps, theta) -> {eps: list over theta}"""
        return {e: lst[k * TH.size:(k + 1) * TH.size] for k, e in enumerate(EPS)}

    # cosine / Fourier on a ladder of uniform grids (convergence check)
    ladder = [1024, 2048, 4096] if AR == 1 else [512, 1024, 2048]
    cos_by_grid = {}
    for n in ladder:
        Ec, Ef = cosine_fourier(f, n, n * AR)
        cc = split(set_counts(Ec, t2s, AR))
        cF = np.cumsum(Ef)
        kf = split([int(np.argmax(1.0 - cF <= t2) + 1) if 1.0 - cF[-1] <= t2 else None for t2 in t2s])
        cos_by_grid[n] = {e: ([best_structured(c) for c in cc[e]], kf[e]) for e in EPS}
        print(f"   cosine grid {n}x{n*AR} done ({time.time()-t0:.0f}s)", flush=True)
        del Ec, Ef

    err = cdf2d(f, nrm, c, AR)
    rec = {"AR": AR, "mesh": list(U.shape), "tail_beyond_degree": tail, "norm_fraction": frac,
           "shift_c": c, "cdf_amp": amp(c), "cos_grid_ladder": ladder, "thetas": TH.tolist()}
    nmax = ladder[-1]
    LG, LG2 = split(set_counts(E, t2s, AR)), split(set_counts(E2, t2s, AR))
    for eps in EPS:
        eff = eps * math.sqrt(frac)
        lg, lg2 = LG[eps], LG2[eps]
        r = {"legendre": {k: [x[k] for x in lg] for k in lg[0]},
             "cosine_grid_best_structured": cos_by_grid[nmax][eps][0],
             "fourier_grid_oracle": cos_by_grid[nmax][eps][1]}
        best = {key: lc.best_theta(r["legendre"][key], eff) for key in ("simplex", "geo_simplex", "best_weighted", "oracle")}
        r["best"] = best
        i_s = int(np.argmin(np.abs(TH - best["simplex"]["theta"])))
        r["legendre_every2nd_at_theta"] = {k: lg2[i_s][k] for k in ("simplex", "geo_simplex", "oracle")}
        r["best"]["cosine_grid"] = lc.best_theta(r["cosine_grid_best_structured"], eff)
        i_c = int(np.argmin(np.abs(TH - r["best"]["cosine_grid"]["theta"])))
        r["cosine_grid_convergence"] = [cos_by_grid[n][eps][0][i_c] for n in ladder]
        r["best"]["fourier_grid_oracle"] = lc.best_theta(r["fourier_grid_oracle"], eff)
        # CDF--Chebyshev: best theta, counted on the two-variable state
        cd = [cdf_queries(err, eps, amp(c), float(th)) for th in TH]
        k = min((q[0], n) for n, q in enumerate(cd) if q)[1]
        r["best"]["cdf_2Dstate"] = {"Q": cd[k][0], "theta": float(TH[k]), "nodes": cd[k][1:]}
        r["best"]["qlr_simplex_2Dstate"] = lc.best_theta(r["legendre"]["simplex"], eps)
        rec[str(eps)] = r
        print(f"   eps={eps:g}  QLR simplex {best['simplex']} geo {best['geo_simplex']} oracle {best['oracle']} | every2nd {r['legendre_every2nd_at_theta']}")
        print(f"            cos grid {r['best']['cosine_grid']} (ladder {r['cosine_grid_convergence']}) | Fourier {r['best']['fourier_grid_oracle']} | CDF {r['best']['cdf_2Dstate']}", flush=True)
    np.save(lc.data(f"ducts_U_{case}.npy"), f(np.linspace(-1, 1, 201), np.linspace(-1, 1, 201)))
    return rec


if __name__ == "__main__":
    # all cases found in data/duct/, or only those named on the command line
    cases = sys.argv[1:] or sorted(os.path.basename(p) for p in glob.glob(DATA + "/AR_*"))
    OUTF = lc.data("ducts.json")
    out = json.load(open(OUTF)) if os.path.exists(OUTF) and sys.argv[1:] else {}
    for case in cases:
        out[case] = analyse(case)
        json.dump(out, open(OUTF, "w"), indent=1, default=float)
