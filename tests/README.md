# Numerical validation

Run these commands in the directory containing `lqmfcg.py`.

```sh
python3 tests/run_checks.py
python3 tests/check_figure2.py
```

Both commands are included in `python3 run_all.py`. The first writes
`tests/validation.json` with Python, NumPy and SciPy versions and the
individual results. The second prints the hedge responses and refinement
diagnostics to the terminal. A failed check returns a nonzero exit status.

## Solver checks

| Check | Comparison | Passing criterion |
| --- | --- | --- |
| `rhs_against_audit` | Equations (4.4) and (4.5) against an independent implementation for state/control dimensions (3, 2), (2, 3) and (4, 2) | Maximum absolute difference below `1e-11` |
| `closed_form_trader` | Twice the Riccati solutions and the mean inventory against Angiuli et al. (2023), Appendix B.2 | Riccati errors below `1e-8` and mean error below `1e-5` |
| `conference_values` | Three price-of-anarchy ratios from the conference paper | Absolute differences below `6e-3` |
| `equilibrium_property` | Moment and fixed-flow costs, directional derivatives and perturbations of the group's feedback | Cost difference and absolute slopes below `1e-7`, positive sampled cost increases and second differences |
| `time_dependent_coefficients` | Graber (2016), §4 and Proposition 3.3 | Riccati residual below `1e-5` and mean control and state differences below `1e-8` |
| `monte_carlo` | Simulated moments and equilibrium and deviation costs against deterministic calculations | Discrepancies below four standard errors and a mean squared gap ratio between 3 and 5.5 |

The algebra check loads `tests/check_section4_algebra.py` in the standalone
release or `../Journal_LQ_MFCG/audits/check_section4_algebra.py` from the
research code directory. It reports `SKIP` if the file is missing.
A complete run includes all six checks. Running `python3 tests/run_checks.py --quick`
omits the Monte Carlo check and replaces the report with the shorter version.

The Monte Carlo test uses a two-dimensional model with 4,000 common-noise
paths, 100 agents per group and 200 Euler steps. It separately compares the
empirical group mean with the population mean for groups of 50 and 200
agents. The numerical comparisons include sampling error, time discretization
and finite-group effects.

## Figure 2 under time refinement

The test solves the two-asset game twice. The first run uses 201 output times
and relative and absolute tolerances of `1e-10` and `1e-12`. The second uses
401 times and tolerances of `1e-12` and `1e-14`.

- The private response at the midpoint rounds to 2.66 in all six regimes.
  The market-wide responses match the four bars in Figure 2(b) and the
  two interior examples in §6.2. At every sampled time before maturity,
  the two partial corners lie on opposite sides of both benchmarks.
- At the original midpoint holdings of the stock-impact-only desk, the
  signed hedge rates after a 12% shortfall are +0.0507 (private) and
  −0.0302 (market-wide). With both volatility loadings fixed at their
  original expected midpoint values, the rates are +0.2685 and +0.2013.
  A 20% shortfall in the fixed case gives +0.0741 and −0.0380.
- Dividing the planned buyback rate by the market-wide response gives
  the break-even shortfall. It rises from 11.09% of the initial stock
  position to 18.73% when volatility is fixed.

The test requires a sampled minimum singular value of `Sigma_1` above
`1e-3`, a decreasing maximum five-point residual in (4.4), and changes
below `1e-8` in the midpoint responses, reported trade rates and thresholds.
In the reference runs the minimum was 0.10, the largest condition number
was 21.1 and the residual fell from 0.00735 to 0.000629. The analytic
conditions for equilibrium are verified separately in §6.
