"""Print LaTeX cost rows and verification results for the single-asset example."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def pm(value, se, digits=3):
    return f"${value:.{digits}f}\\pm{se:.{digits}f}$"


def simulation_summary(mc, consistency=None):
    """Monte Carlo diagnostics for the single-asset example."""
    lines = [f"  cost: {pm(mc['cost_mc'], mc['cost_se'])} vs {mc['cost_ode']:.4f}  (z={mc['z_cost']:.2f})"]
    ref = np.round(mc["mean_ode"], 4).tolist()
    lines.append(f"  group mean (agents): {np.round(mc['group_mean_mc'], 4).tolist()} +- "
                 f"{np.round(mc['group_mean_se'], 4).tolist()} vs {ref}  (z={mc['z_group_mean']:.2f})")
    lines.append(f"  dispersion (agents): {np.round(mc['dispersion_mc'], 4).tolist()} +- "
                 f"{np.round(mc['dispersion_se'], 4).tolist()} vs "
                 f"{np.round(mc['dispersion_ode'], 4).tolist()}  (z={mc['z_dispersion']:.2f})")
    lines.append(f"  population mean (Euler scheme): {np.round(mc['population_mean_mc'], 4).tolist()} +- "
                 f"{np.round(mc['population_mean_se'], 4).tolist()} vs {ref}  (z={mc['z_population_mean']:.2f})")
    lines.append(f"  population cov (Euler scheme): {np.round(mc['population_cov_mc'], 4).tolist()} +- "
                 f"{np.round(mc['population_cov_se'], 4).tolist()} vs "
                 f"{np.round(mc['population_cov_ode'], 4).tolist()}  (z={mc['z_population_cov']:.2f})")
    lines.append(f"  largest z: {mc['max_z']:.2f}; n = {mc['n_idio']}, paths = {mc['n_common']}, "
                 f"steps = {mc['n_steps']}")
    if consistency:
        gaps = {k: float(f"{v:.3g}") for k, v in consistency["mean_squared_gap"].items()}
        lines.append(f"  mean squared gap group/population by group size: {gaps}; "
                     f"ratio {consistency['gap_ratio']:.2f} for a size ratio "
                     f"{consistency['size_ratio']:g}")
    return "\n".join(lines)


def main():
    results = json.loads((HERE / "exp1" / "results.json").read_text())
    print("% Example 1: single-asset liquidation")
    for name, row in results["regimes"].items():
        c = row["components"]
        poa = "1" if name == "cooperation" else f"{row['price_of_anarchy']:.3f}"
        theta = "({:g},{:g})".format(*row["theta"])
        print(f"{name} ${theta}$ & ${100 * row['fraction_sold']:.0f}\\%$ & ${c['trading cost']:.3f}$ & "
              f"${c['inventory risk']:.3f}$ & ${c['price impact']:.3f}$ & ${c['terminal penalty']:.3f}$ & "
              f"${row['cost']:.3f}$ & ${poa}$ & ${row['std_group_mean_T']:.3f}$\\\\")
    print("  dispersion std at T:", {k: round(v["std_within_group_T"], 4)
                                     for k, v in results["regimes"].items()})
    print("  closed form:", results["closed_form_check"])
    print("  c_X = 3:", {k: round(v, 3) for k, v in results["inventory_limit_sweep"]["3"].items()})
    print("  surface:", results["price_of_anarchy_surface"])
    print("  deviation test:", results["equilibrium_check"]["max_abs_directional_derivative"],
          results["equilibrium_check"]["min_second_difference"])
    if "monte_carlo_check" in results:
        print(simulation_summary(results["monte_carlo_check"],
                                 results["monte_carlo_check"].get("group_consistency")))


if __name__ == "__main__":
    main()
