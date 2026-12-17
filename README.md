# Quantum Legendre Readout (QLR): code and data

Code and processed data for

> D. Aguirre and M. Sanz, *Efficient Quantum Legendre Readout of Differentiable
> Functions and Applications to Partial Differential Equations* (2026).

The paper introduces quantum Legendre readout (QLR), a method to read out a
smooth function encoded in the amplitudes of a quantum state as a short list of
Legendre coefficients.  This repository reproduces every number, table and
figure of its Section VI (application to the mean velocity of wall-bounded
turbulence) and Appendices E and F, from published direct numerical
simulations (DNS).

Equation, theorem and appendix numbers in the code refer to the paper.

## Quick start

```bash
pip install -r requirements.txt        # numpy, scipy, sympy, matplotlib
bash data/download_data.sh             # fetch the DNS statistics (about 15 MB)
bash run_all.sh                        # about 2 hours on a laptop
```

The processed results are already in `data/`, so the figures can be redrawn
without running the pipeline:

```bash
cd scripts
python3 make_wall_figures.py           # Figs. 2-4
python3 make_endtoend_figure.py        # Fig. 5
```

Tested with Python 3.13, numpy 2.5, scipy 1.18, sympy 1.14 and matplotlib 3.11.
Fig. 1 (`make_schematic_figure.py`) also needs a LaTeX installation.

## What produces what

| Paper | Script(s) in `scripts/` | Output in `data/` |
|---|---|---|
| Fig. 1 (schematic of QLR) | `make_schematic_figure.py` | `figures/fig_schematic.pdf` |
| Sec. VI A, the grid; App. F 5 | `profiles_grid.py` | `profiles_grid.json` |
| Sec. VI B, Table II | `profiles_dns.py` | `profiles_dns.json` |
| Sec. VI B, CDF–Chebyshev comparison; App. F 2 | `profiles_cdf.py` | `profiles_cdf.json` |
| Sec. VI C, Table III | `ducts_dns.py`, then `ducts_cosine_exact.py` (App. F 1) | `ducts.json`, `ducts_U_*.npy`, `ducts_legendre_*.npy` |
| Sec. VI D, Table IV; App. F 4 | `guaranteed_profiles.py`, `guaranteed_cosine_profiles.py`, `guaranteed_cosine_ducts.py`, then `fair_comparison.py` | `guaranteed_*.json`, `fair_comparison.json` |
| Sec. VI D, checks (App. F 4) | `oracle_cosine_model_profiles.py`, `check_duct_seminorms.py`, `plugin_ducts.py` | `oracle_cosine_model_profiles.json`, `check_duct_seminorms.json`, `plugin_ducts.json` |
| Sec. VI E, end-to-end simulation | `endtoend.py` | `endtoend.json` |
| Figs. 2, 3, 4 | `make_wall_figures.py` | `figures/fig_ex_profiles.pdf`, `fig_ex_duct.pdf`, `fig_ex_guaranteed.pdf` |
| Fig. 5 | `make_endtoend_figure.py` | `figures/fig_endtoend.pdf` |
| App. E, beta(P_m) = 1 | `verify_beta.py` | printed |

Shared modules: `qlr_constants.py` (the explicit constants of the algorithm and
the query count), `wall_model.py` (the analytic eddy-viscosity models of
App. F 4) and `bernstein.py` (the analytic truncation bounds of Theorem 9 and
Lemma 14).  `run_all.sh` lists the scripts in dependency order.  Every script
starts with a description of what it computes, its inputs and its outputs.

## Data

The DNS statistics are not redistributed here: `data/download_data.sh` fetches
them from their authors' websites into `data/dns/` and `data/duct/`, and checks
them against the versions used in the paper (`data/checksums.sha256`).  Please
cite the original publications when you use them:

- Channel flow: M. Lee and R. D. Moser, J. Fluid Mech. **774**, 395 (2015).
- Plane Couette flow: M. Lee and R. D. Moser, J. Fluid Mech. **842**, 128 (2018).
- Rectangular ducts: R. Vinuesa *et al.*, J. Turbul. **15**, 677 (2014);
  R. Vinuesa, P. Schlatter and H. M. Nagib, Phys. Rev. Fluids **3**, 054606 (2018).

The duct files are hosted by KTH on an FTP server that may not answer; the
header of `download_data.sh` explains how to download them by hand.

## Conventions

- A *query* is one controlled application of the state-preparation oracle
  `U_psi`.  The failure probability is `gamma = 0.05`.
- The count of one coefficient is `nu R (2 Q_m + 1)` with
  `Q_m = ceil(pi/delta_m + pi)`, `delta_m = 15 eps''_m / (32 sqrt(nu) Lambda_m)`,
  `eps''_m = (1 - theta) eps (|I| ||P_m||^2)^(-1/2)` and `R` the smallest odd
  integer whose binomial tail is at most `gamma / (nu |I|)`.  For `|I|`
  coefficients the total is close to `13.4 R |I|^(3/2) / ((1 - theta) eps)`.
- The truncation gets `theta eps` and the estimation `(1 - theta) eps`.  Every
  method, competitors included, and every kind of count uses the share theta that
  minimises its own query count, over `theta = 0.02, 0.04, ..., 0.98`.
- Accuracies are relative 2-norm errors of the quantity read; the counts are made
  in the units of the three-dimensional state, which includes the energy
  fraction `phi` of Eq. (73).
- The competitors (cosine and Fourier readout) are granted the QLR machinery and
  constants; only their number of modes differs.  *Measured* counts use the
  true truncation error, *guaranteed* counts an a-priori bound, and *oracle*
  counts the fewest coefficients of either basis (bookkeeping only).

## License

The code is released under the MIT License (see `LICENSE`).  If you use it,
please cite the paper above.
