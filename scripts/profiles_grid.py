"""
profiles_grid.py -- how many qubits per axis the grid condition of QLR asks for,
in the wall-normal direction of the channel and Couette profiles (Sec. VI A,
"The grid", and Appendix F 5, "Uniform-grid assumption").

THE CONDITION.  Theorem 10 (readout of a function, 2-norm) needs, for every
m <= M, the residue of the dictionary (Lemma 3, Eq. (19)) to be small:
    |Delta_m| <= eps''_m / 16,
    eps''_m = (1 - theta) eps sqrt((2m+1)/(2M+2))      (Eq. (C2), p = 2),
and N >= 8 (M+1)^{3/2} + 1 grid points for the state preparation.  Here theta
and M are those of QLR in Table II (data/profiles_dns.json), and the profile,
normalised to ||U||_2 = 1, is the encoded function.

For each profile and accuracy we report the smallest n = log2 N
  * by the bound : for which the sufficient bound of Eq. (20),
                   (m+1/2)(m+1)^2 h^2 C_f,  C_f = ||f||_inf + ||f'||_inf + V(f'),
                   meets the condition;
  * in fact      : for which the true residue
                   Delta_m = (m+1/2)(int f P_m - T_h(f P_m)) meets it,
                   T_h being the trapezoidal rule on the grid.
For comparison, a uniform grid that resolves the viscous sublayer
(Delta y+ <= 1 over the full gap 2 Re_tau) needs log2(2 Re_tau) qubits.

Input:  data/dns/ and data/profiles_dns.json (run profiles_dns.py first).
Output: data/profiles_grid.json
Run:    python3 profiles_grid.py      (a few seconds)
"""
import glob, json, math
import numpy as np
import qlr_constants as lc

from profiles_dns import DNS, EPS, read, full_profile, legendre_coeffs



def Pm_rows(M, x):
    """Rows m = 0..M of P_m(x), by the three-term recurrence."""
    P = np.empty((M + 1, x.size)); P[0] = 1.0
    if M >= 1:
        P[1] = x
    for m in range(1, M):
        P[m + 1] = ((2 * m + 1) * x * P[m] - m * P[m - 1]) / (m + 1)
    return P


def main():
    R = json.load(open(lc.data("profiles_dns.json")))   # theta and M of Table II
    out = {"channel": [], "couette": []}
    for path in sorted(glob.glob(DNS + "/*mean_prof*")):
        flow = "couette" if "Couette" in path else "channel"
        mean, Re = read(path)
        f = full_profile(mean, Re, flow)
        a = legendre_coeffs(f)
        nrm = math.sqrt((a**2 * 2 / (2 * np.arange(a.size) + 1)).sum())
        # C_f of the normalised profile, from a fine sampling: sup of f, sup of
        # f', and the total variation of f' as the sum of its increments
        xs = np.linspace(-1, 1, 2_000_001)
        F, D1 = f(xs) / nrm, f.derivative()(xs) / nrm
        Cf = float(np.abs(F).max() + np.abs(D1).max() + np.abs(np.diff(D1)).sum())
        r = next(x for x in R[flow] if abs(x["Re_tau"] - Re) < 1e-6)
        rec = {"Re_tau": Re, "C_f": Cf, "n_sublayer": math.ceil(math.log2(2 * Re))}
        for eps in EPS:
            th, M = r[str(eps)]["legendre"]["theta"], r[str(eps)]["legendre"]["K"] - 1
            m = np.arange(M + 1)
            e2 = (1 - th) * eps * np.sqrt((2 * m + 1) / (2 * M + 2))   # eps''_m
            # N >= 8 (M+1)^{3/2} + 1, needed by the state preparation (Thm. 4)
            n_min = math.ceil(math.log2(8 * (M + 1) ** 1.5 + 1))
            # by the bound
            n_b = n_min
            while True:
                h = 2 / (2**n_b - 1)
                if np.all((m + 0.5) * (m + 1) ** 2 * h**2 * Cf <= e2 / 16):
                    break
                n_b += 1
            # in fact: exact coefficients against their trapezoidal approximation
            exact = a[: M + 1] / nrm
            n_f = n_min
            while True:
                N = 2**n_f; x = np.linspace(-1, 1, N); h = 2 / (N - 1)
                w = np.ones(N); w[0] = w[-1] = 0.5
                T = (m + 0.5) * h * (Pm_rows(M, x) * (w * f(x) / nrm)).sum(1)
                if np.all(np.abs(exact - T) <= e2 / 16):
                    break
                n_f += 1
            rec[str(eps)] = {"theta": th, "M": M, "n_bound": n_b, "n_fact": n_f, "n_min_prep": n_min}
        out[flow].append(rec)
        print(f"{flow:8s} Re={Re:7.1f} C_f={Cf:6.0f} sublayer {rec['n_sublayer']} | " +
              "  ".join(f"eps={e:g}: bound {rec[str(e)]['n_bound']}, fact {rec[str(e)]['n_fact']}" for e in EPS), flush=True)
    json.dump(out, open(lc.data("profiles_grid.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
