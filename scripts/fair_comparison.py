"""
fair_comparison.py -- the comparison of Sec. VI D (Table IV, Fig. 4): guaranteed
against guaranteed, measured against measured, oracle against oracle, for QLR
and the cosine readout, on the channel and Couette profiles and on the ducts.

COUNTS.  Every input lists, for each accuracy eps, the number of coefficients a
method needs for the truncation error theta * eps, for every theta on
qlr_constants.THETAS.  Every method and every kind of count gets the theta that
minimises its own query count (qlr_constants.best_theta), with the estimation
budget (1 - theta) eps in the units of the state.

  guaranteed, standard (the bounds as stated in the theorems of Secs. IV and V)
      QLR     profiles: best of Theorem 9 (analytic bound, minimised over rho,
                        on the eddy-viscosity model) and Theorem 7 (bounded
                        variation of f^(k), k = 1..5);
              ducts:    the cross A_M of Eq. (60) that contains I_tau (Lemma 12).
                        The plug-in estimate of plugin_ducts.py is not a priori
                        and is not used.
      cosine  profiles: the first-order bound;  ducts: the mixed bound.
  guaranteed, exact (the sharpest bound the same regularity information gives)
      QLR     profiles: the one-variable tail of Eq. (59);
              ducts:    the level set I_tau of Lemma 12.
              (Each also takes the standard count when that is smaller.)
      cosine  profiles: best of the three truncations of Eq. (F2);
              ducts:    the mixed bound (no sharper one is available).
  guaranteed, parity: the exact counts restricted to the parity class of the
      profile, which is known in advance.
  measured: QLR on its prescribed set (degrees 0..M, or the simplex), the cosine
      readout low-pass (profiles) or on its best structured set (ducts); true
      truncation error (profiles_dns.py, ducts_dns.py, ducts_cosine_exact.py).
  oracle: the fewest coefficients of either basis (bookkeeping only).

Key names in data/fair_comparison.json: Q_<side>_<kind> (queries), K_<side>_<kind>
(coefficients) and theta_<side>_<kind>, with side QLR or cos and kind
guaranteed_standard, guaranteed_exact, guaranteed_parity, measured or oracle;
ratio_<kind> = Q_cos / Q_QLR, the advantage of QLR.

Inputs (data/): profiles_dns.json, guaranteed_profiles.json,
        guaranteed_cosine_profiles.json, ducts.json, guaranteed_cosine_ducts.json.
Output: data/fair_comparison.json (read by make_wall_figures.py).
Run:    python3 fair_comparison.py      (a few seconds)
"""
import json, math
import numpy as np
import qlr_constants as lc

TH = lc.THETAS
EPS = ["0.01", "0.001", "0.0001"]
best = lc.best_theta


def sym1d(K, parity):
    """Number of the degrees 0..K-1 of one parity."""
    M = K - 1
    return M // 2 + 1 if parity == "even" else (M + 1) // 2


def at(lst, theta):
    """Entry of a list over THETAS at the share theta."""
    return lst[int(np.argmin(np.abs(TH - theta)))]


def emin(*lists):
    """Elementwise minimum over theta of several count lists (None = unreachable)."""
    out = []
    for vals in zip(*lists):
        v = [x for x in vals if x is not None]
        out.append(min(v) if v else None)
    return out


def main():
    PROF = json.load(open(lc.data("profiles_dns.json")))
    T1 = json.load(open(lc.data("guaranteed_profiles.json")))
    C1 = json.load(open(lc.data("guaranteed_cosine_profiles.json")))
    DUCT = json.load(open(lc.data("ducts.json")))
    C2 = json.load(open(lc.data("guaranteed_cosine_ducts.json")))

    rows = []
    # ---- channel and Couette profiles ----
    for flow, par in (("channel", "even"), ("couette", "odd")):
        for d, t1, c1 in zip(PROF[flow], T1[flow], C1[flow]):
            Re = d["Re_tau"]
            for e in EPS:
                eff = float(e) * math.sqrt(d["norm_fraction"])
                q = c1[e]
                an, bv = t1[e]["K_theory"], q["qlr_theory_bv"]
                printed = emin(an, bv)
                printed_s = emin([sym1d(k, par) for k in an],
                                 [None if k is None else ((k - 1) // 2 + 1 if par == "even" else k // 2) for k in bv])
                exact = emin(printed, q["qlr_theory_weighted"])
                exact_s = emin(printed_s, q["qlr_theory_weighted_sym"])
                K = {"QLR_guaranteed_standard": printed, "QLR_guaranteed_exact": exact, "QLR_guaranteed_parity": exact_s,
                     "cos_guaranteed_standard": q["cos_theory_first_order"], "cos_guaranteed_exact": q["cos_theory"],
                     "cos_guaranteed_parity": q["cos_theory_sym"]}
                row = {"example": "profiles", "case": f"{flow} Re_tau={Re:.0f}", "eps": float(e), "eff": eff}
                for k, lst in K.items():
                    b = best(lst, eff)
                    row["Q_" + k], row["theta_" + k], row["K_" + k] = b["Q"], b["theta"], b["K"]
                for side, key in (("QLR", "legendre"), ("cos", "cos_lowpass")):
                    row[f"Q_{side}_measured"] = d[e][key]["Q"]; row[f"K_{side}_measured"] = d[e][key]["K"]
                for side, key in (("QLR", "legendre_oracle"), ("cos", "cos_oracle")):
                    row[f"Q_{side}_oracle"] = d[e][key]["Q"]; row[f"K_{side}_oracle"] = d[e][key]["K"]
                # tightness, at equal truncation error (the theta of the guaranteed QLR count)
                th = row["theta_QLR_guaranteed_exact"]
                row["QLR_guaranteed_over_measured"] = at(exact, th) / at(t1[e]["K_simplex_dns"], th)
                row["QLR_standard_over_measured"] = at(printed, th) / at(t1[e]["K_simplex_dns"], th)
                th = row["theta_cos_guaranteed_exact"]
                row["cos_guaranteed_over_oracle"] = at(q["cos_theory"], th) / at(d[e]["cos_oracle"]["K_list"], th)
                rows.append(row)

    # ---- ducts ----
    for case in ("AR_1_180", "AR_1_360", "AR_3_180", "AR_3_360"):
        for e in EPS:
            r2, c2 = DUCT[case][e], C2[case][e]
            eff = float(e) * math.sqrt(DUCT[case]["norm_fraction"])
            # Only rigorous a-priori bounds: the Korobov cross.  The simplex bound of
            # Lemma 14 needs rho and max|U| on the polyellipse, which for DNS data
            # can only be read off the coefficients (plugin_ducts.py); that
            # estimate is not a guarantee and is left out of the guaranteed counts.
            printed = c2["qlr_theory_korobov"]
            printed_s = c2["qlr_theory_korobov_sym"]
            exact = emin(printed, c2["qlr_theory_sharp"])
            exact_s = emin(printed_s, c2["qlr_theory_sharp_sym"])
            K = {"QLR_guaranteed_standard": printed, "QLR_guaranteed_exact": exact, "QLR_guaranteed_parity": exact_s,
                 "cos_guaranteed_standard": c2["cos_theory"], "cos_guaranteed_exact": c2["cos_theory"],
                 "cos_guaranteed_parity": c2["cos_theory_sym"]}
            row = {"example": "ducts", "case": case, "eps": float(e), "eff": eff}
            for k, lst in K.items():
                b = best(lst, eff)
                row["Q_" + k], row["theta_" + k], row["K_" + k] = b["Q"], b["theta"], b["K"]
            B = r2["best"]
            row["Q_QLR_measured"], row["K_QLR_measured"] = B["simplex"]["Q"], B["simplex"]["K"]
            row["Q_cos_measured"], row["K_cos_measured"] = B["cosine_exact_cross"]["Q"], B["cosine_exact_cross"]["K"]
            row["Q_QLR_oracle"], row["K_QLR_oracle"] = B["oracle"]["Q"], B["oracle"]["K"]
            row["Q_cos_oracle"], row["K_cos_oracle"] = B["cosine_exact_oracle"]["Q"], B["cosine_exact_oracle"]["K"]
            th = row["theta_QLR_guaranteed_exact"]
            row["QLR_guaranteed_over_measured"] = at(exact, th) / at(r2["legendre"]["simplex"], th)
            row["QLR_standard_over_measured"] = at(printed, th) / at(r2["legendre"]["simplex"], th)
            th = row["theta_cos_guaranteed_exact"]
            row["cos_guaranteed_over_oracle"] = at(c2["cos_theory"], th) / at(r2["cosine_exact"]["oracle_in_cross"], th)
            rows.append(row)

    # advantages of QLR: queries of the cosine readout / queries of QLR
    for row in rows:
        row["ratio_guaranteed_standard"] = row["Q_cos_guaranteed_standard"] / row["Q_QLR_guaranteed_standard"]
        row["ratio_guaranteed_exact"] = row["Q_cos_guaranteed_exact"] / row["Q_QLR_guaranteed_exact"]
        row["ratio_guaranteed_parity"] = row["Q_cos_guaranteed_parity"] / row["Q_QLR_guaranteed_parity"]
        row["ratio_measured"] = row["Q_cos_measured"] / row["Q_QLR_measured"]
        row["ratio_oracle"] = row["Q_cos_oracle"] / row["Q_QLR_oracle"]
        print(f"{row['example']} {row['case']:20s} eps={row['eps']:<7g} QLR K printed/exact/sym/meas/orc "
              f"{row['K_QLR_guaranteed_standard']}/{row['K_QLR_guaranteed_exact']}/{row['K_QLR_guaranteed_parity']}/{row['K_QLR_measured']}/{row['K_QLR_oracle']} | "
              f"cos {row['K_cos_guaranteed_standard']}/{row['K_cos_guaranteed_exact']}/{row['K_cos_guaranteed_parity']}/{row['K_cos_measured']}/{row['K_cos_oracle']} | "
              f"ratios printed {row['ratio_guaranteed_standard']:.3g} exact {row['ratio_guaranteed_exact']:.3g} parity {row['ratio_guaranteed_parity']:.3g} "
              f"measured {row['ratio_measured']:.3g}", flush=True)
    json.dump(rows, open(lc.data("fair_comparison.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
