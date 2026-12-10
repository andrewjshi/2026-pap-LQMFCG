# Validation of the solver

```
python tests/run_checks.py            # from the codes directory, under a minute
python tests/run_checks.py --quick    # without the Monte Carlo check
```

The script prints PASS or FAIL for each check and writes the details, together with the
Python, NumPy and SciPy versions, to `validation.json`.

| Check | What is compared | Tolerance |
|---|---|---|
| `rhs_against_audit` | right-hand sides of (4.9) and the feedback matrices of Section 4.2 against `check_section4_algebra.py` (in `tests/` in the public repository, otherwise `Journal_LQ_MFCG/audits/`), random data in dimensions (3,2), (2,3), (4,2) | 1e-11 |
| `closed_form_trader` | `P`, `Pi` and the mean inventory against the closed form of Angiuli et al. (2023), Appendix B.2 | 1e-8 (1e-5 for the mean, which uses a quadrature) |
| `conference_values` | three price-of-anarchy values reported in Cao et al. (2026) | 6e-3 (they are reported to three digits) |
| `equilibrium_property` | cost from the deviation solver equals cost from the moment equations; zero directional derivative at the equilibrium; cost increase under perturbation | 1e-7 |
| `time_dependent_coefficients` | the discounted production model of Graber (2016), Section 4: his Riccati equation for `P`, and his Proposition 3.3 that the game and a control problem have the same equilibrium | 1e-5 (finite-difference residual), 1e-8 |
| `monte_carlo` | cost, within-group dispersion and mean of the empirical group mean from simulated agents; mean and covariance of the simulated population mean; the cost of a deviating group; and the decay of the distance between the empirical group mean and the population mean when the group is four times larger | 4 standard errors; decay ratio between 3 and 5.5 |

The first check is skipped if the audit file is not present.

The Monte Carlo check uses a random two-dimensional model with every coefficient active
(4000 common-noise paths, 100 agents, 200 Euler steps).

## Figure 2 under time refinement

From the directory containing `exp2/`, run

```sh
python3 tests/check_figure2.py
```

The check covers the 21 equal cooperation weights in panel (b), the two additional
corner regimes in panel (c), and the fixed-volatility comparison in Section 6.2.
It repeats the calculation with 401 equally spaced output times instead of 201,
tightening the relative and absolute solver tolerances from `1e-10` and `1e-12`
to `1e-12` and `1e-14`.

Across both grids, the smallest sampled singular value of `Sigma_1` was 0.10
and its largest sampled condition number was 21.1. The maximum absolute
residual in (4.9), computed with five-point finite differences for `P`, `Pi`
and `phi` at all output times, fell from 0.00735 to 0.000629. At the
0.12-unit stock shortfall, the midpoint hedge rates changed by less than
`8e-11`. Both cooperation weights at which the hedge trade changes direction
shifted by less than `5e-10`.
