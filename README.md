# Linear-Quadratic Extended Mean Field Control Games

This repository reproduces the two liquidation examples in Section 6 of *Linear-Quadratic Extended Mean Field Control Games*. The examples compare trading under partial cooperation with the mean field game (MFG) and mean field control (MFC) benchmarks.

## Run the examples

From the repository root, install the dependencies using Python 3.10 or later.

```sh
python3 -m pip install -r requirements.txt
```

The figures were generated with Python 3.11.5, NumPy 2.4.6, SciPy 1.17.1, and Matplotlib 3.10.9.

Both examples use SciPy’s DOP853 solver for the baseline calculations, with relative tolerance `1e-10`, absolute tolerance `1e-12`, and 201 equally spaced output times. In `exp1`, the auxiliary sweep over the two cooperation weights uses relative tolerance `1e-8`, absolute tolerance `1e-10`, and 41 equally spaced output times for each weight pair.

| Paper example | Command | Figure | Numerical results |
| --- | --- | --- | --- |
| Section 6.1, single-asset liquidation with price impact | `python3 exp1/run.py` | `exp1/figures/figure1.pdf` (Figure 1) | `exp1/results.json` |
| Section 6.2, two-asset liquidation with uncertain execution | `python3 exp2/run.py` | `exp2/figures/figure2.pdf` (Figure 2) | `exp2/results.json` |

Each example defines its model and baseline parameters in `model.py` and its numerical comparisons in `run.py`. To preview the single-asset example on a coarser grid and skip the Monte Carlo check, run `python3 exp1/run.py --quick`. This writes to the same output paths. Use the default command to reproduce Figure 1.

## What the code computes

- **Single asset.** The desk can internalize the mean inventory penalty and price impact separately. The script computes expected inventories, trading rates, and costs across cooperation regimes, then varies the inventory penalty.
- **Two assets.** The stock trading rate determines exposure to individual and market-wide execution shocks. The script computes the hedge response to a stock-sale shortfall of the same size from either source. The JSON also reports the comparison with execution volatility held fixed.

Both examples use `lqmfcg.py` to solve the backward Riccati and affine equations for the equilibrium feedback and the forward moment equations for inventories and costs. They use `plotstyle.py` to render the figures.

## Validation

`tests/run_checks.py` checks the solver against independent references and writes `tests/validation.json`:

1. the right-hand sides of the Riccati and affine system (4.9) and the feedback matrices of Section 4.2 against a separate transcription of Section 4 (`tests/check_section4_algebra.py`), on random data;
2. the closed-form solution of the trader model of Angiuli et al. (2023);
3. three price-of-anarchy values reported in the conference paper of Cao et al. (2026), which were computed from a Hamilton–Jacobi–Bellman / Fokker–Planck system;
4. the moment equations and the equilibrium cost against a particle simulation of the primitive model (two-dimensional state, controlled volatility, common noise);
5. the cost of a deviating group against the same simulation;
6. the equilibrium property: one group's cost has zero directional derivative at the equilibrium strategy and increases under perturbations of its feedback;
7. a model with time-dependent coefficients, the discounted production model of Graber (2016, Section 4).

Checks 4 to 6 use only the primitive dynamics and cost of Section 2, so they do not depend on the derivation in Section 4. For tolerances and the conditioning and time-refinement checks for the two-asset example, see the [validation README](tests/README.md#figure-2-under-time-refinement).

```sh
python3 run_all.py            # validation and both examples, a few minutes
python3 run_all.py --quick    # coarse grids, no Monte Carlo
python3 tests/run_checks.py   # validation only
python3 tests/check_figure2.py # Figure 2 conditioning, residuals and refinement
```

`summarize.py` prints the main numbers of both examples from their `results.json` files, and `tex_tables.py` writes LaTeX cost rows for the single-asset example.
