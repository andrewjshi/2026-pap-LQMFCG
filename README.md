# Linear-Quadratic Extended Mean Field Control Games

These scripts reproduce the two trading examples in Section 6. They compare
partial cooperation with competition (MFG) and full cooperation (MFC).
In both examples a desk can internalize just one of two interactions.
Its strategy can then fall outside the range of both benchmarks.

## Reproduce the figures

Use Python 3.10 or later. From the repository root on macOS or Linux, run

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 exp1/run.py
python3 exp2/run.py
python3 summarize.py
```

| Example | Parameters | Figure | Numerical results |
| --- | --- | --- | --- |
| §6.1 · Single-asset liquidation | [exp1/model.py](exp1/model.py) | `exp1/figures/figure1.pdf` | `exp1/results.json` |
| §6.2 · Hedging a stock liquidation | [exp2/model.py](exp2/model.py) | `exp2/figures/figure2.pdf` | `exp2/results.json` |

The scripts create the figure directories and JSON files locally. The plots use a headless Matplotlib backend.

Each run replaces that example's outputs. For a faster preview,
`python3 exp1/run.py --quick` reduces the weight grid from 31 × 31 to
11 × 11 and the inventory penalty grid from 116 to 24 points. It also skips
the particle simulation. Use the default run for the paper's Figure 1.
Afterward, `python3 tex_tables.py` prints the single-asset cost rows in LaTeX.

## Figure 1 · Trading speed and cost

The first weight controls how much the desk internalizes the penalty on
its mean inventory. The second controls how much it internalizes the
price impact of its trades. Selling quickly reduces inventory costs
but lowers the value of the remaining shares. The two partial regimes
isolate these opposing incentives.

| Weights | Regime | Key under `regimes` | Expected inventory remaining at maturity |
| --- | --- | --- | ---: |
| (0, 0) | MFG | `game` | 19% |
| (1, 0) | Inventory penalty only | `group inventory limit` | 15% |
| (0, 1) | Price impact only | `group price impact` | 58% |
| (1, 1) | MFC | `cooperation` | 45% |

Panels (a) and (b) show expected holdings and signed trading rates.
Positive rates mean buying. Panel (c) breaks down the cost at
`c_X = 0.75`. The fastest desk has the highest cost here. Panel (d)
reports `100 × (PoA − 1)` from (6.2), with the MFC optimum recomputed
at each inventory penalty. See `inventory_limit_curve` in `exp1/results.json`.

## Figure 2 · Who sold fewer shares than planned?

The two weights now refer to price impact in the stock and the hedge,
respectively. Panel (a) shows the expected hedge position. A negative
holding is a short position. Panel (b) shows the **increase in the hedge
selling rate** per extra unit of stock at `t = 0.5`, holding the hedge
position fixed. A private sales shortfall raises only the trader's stock
holdings. A market-wide shortfall raises the desk average by the same amount.

| Regime | Private response | Market-wide response |
| --- | ---: | ---: |
| Stock impact only (1, 0) | 2.66 | 3.33 |
| MFG (0, 0) | 2.66 | 3.09 |
| MFC (1, 1) | 2.66 | 2.80 |
| Hedge impact only (0, 1) | 2.66 | 2.62 |

For the stock-impact-only desk, a shortfall of 12% of initial stock
leaves the trader buying back the hedge after a private shortfall and
selling it after a market-wide one. Fixing both execution volatility
loadings at the levels implied by the original expected midpoint trading
rate makes the trader buy in both cases at the same holdings.

In `exp2/results.json`, `regimes` gives the midpoint values,
`hedge_responses` contains the profiles at 101 times, and
`matched_additive_fills` compares the two volatility specifications
for (1, 0). The keys starting with `interior_` describe a supplementary
(0.4, 0.4) run. Run `python3 tests/check_figure2.py` for the two interior
cases in §6.2, (0.8, 0.2) and (0.2, 0.8), and the 20% shortfall comparison.

## Numerical method

[The solver](lqmfcg.py) integrates the Riccati and affine system (4.4)
backward, computes the feedback (4.14), then integrates the moment
equations forward and evaluates the cost in Appendix A.

| Code | Paper | Meaning |
| --- | --- | --- |
| `K0`, `K1`, `k1` | $\Psi_0,\Psi_1,\psi$ | Gains and offset in $v=-\Psi_0(X-\tilde X)-\Psi_1\tilde X-\psi$ |
| `m`, `a` | $m_t, a_t$ | Expected state and control, (A.1)–(A.2) |
| `Smu`, `Shat` | $\tilde V_t, \hat V_t$ | Covariance of the group mean and expected within-group covariance |
| `cost` | $J(v;\bar X,\bar v)$ | Representative group's equilibrium cost, (A.3) |

For the stated parameters, both games satisfy Assumption 1 and the
coefficient conditions of Proposition 4.6. The latter give Assumption 2.
Theorem 4.7 therefore supplies a unique equilibrium for every pair of
weights in the unit square. The sampled singular values and ODE residuals
are numerical diagnostics.

Both baseline runs use SciPy's DOP853 integrator, relative tolerance
`1e-10`, absolute tolerance `1e-12` and 201 output times. The auxiliary
two-weight sweep in Example 1 uses `1e-8`, `1e-10` and 41 times.
The reference environment in `exp2/results.json` uses Python 3.11.5,
NumPy 2.4.6, SciPy 1.17.1 and Matplotlib 3.10.9.

## Validation

```sh
python3 tests/run_checks.py
python3 tests/check_figure2.py
```

The first command writes `tests/validation.json`. The second prints the
Figure 2 checks on 201 and 401 output times. See the
[validation notes](tests/README.md) for the benchmarks, tolerances and
Monte Carlo comparisons.

To run both checks and regenerate both examples in one command, use
`python3 run_all.py`. With `--quick`, this skips the Monte Carlo checks
and runs the shorter first example. The Figure 2 checks and second example
still run in full.
