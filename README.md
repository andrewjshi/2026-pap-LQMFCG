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
