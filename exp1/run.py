"""Section 6.1: single-asset liquidation with price impact.

    python3 exp1/run.py            # full parameter grid and numerical checks
    python3 exp1/run.py --quick    # coarser parameter grid

Writes ``exp1/results.json`` and ``exp1/figures/figure1.pdf``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import lqmfcg as lq  # noqa: E402
import plotstyle as ps  # noqa: E402
from model import (COMPONENT_GROUPS, DEFAULTS, INITIAL_COV, INITIAL_MEAN, REGIMES,  # noqa: E402
                   angiuli_model, grouped_costs, trader_model)

plt = ps.plt


def closed_form_check():
    """Our (P, Pi) and moments against Appendix B.2 of Angiuli et al. (2023)."""
    c_alpha, c_X, c_h, c_g, sigma, T = 1.0, 0.75, 1.25, 1.0, 0.75, 1.0
    x0, var0 = 1.0, 0.25
    res = lq.analyze(angiuli_model(c_alpha, c_X, c_h, c_g, sigma, T), [x0], [[var0]], n=401)
    assert res["ok"] and res["assumption1"]["holds"]
    t = res["t"]
    eta = c_alpha * c_g / (c_alpha + c_g * (T - t))
    D = -c_h / (2 * c_alpha)
    root = np.sqrt(D * D + c_X / c_alpha)
    dp, dm = -D + root, -D - root
    E = np.exp((dp - dm) * (T - t))
    eta_bar = (-c_X * (E - 1) - c_g * (dp * E - dm)) / ((dm * E - dp) - c_g / c_alpha * (E - 1))
    dt = t[1] - t[0]
    cumulative = lambda y: np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * dt)])
    mean = x0 * np.exp(-cumulative(eta_bar) / c_alpha)
    # eta has the closed-form primitive  int_0^t eta = -c_alpha log(1 - c_g t / (c_alpha + c_g T))
    decay = (c_alpha + c_g * (T - t)) / (c_alpha + c_g * T)          # exp(-int_0^t eta / c_alpha)
    variance = var0 * decay ** 2 + sigma ** 2 * decay ** 2 * cumulative(decay ** -2)
    return dict(
        max_error_P=float(np.max(np.abs(2 * res["diag"]["P"][:, 0, 0] - eta))),
        max_error_Pi=float(np.max(np.abs(2 * res["diag"]["Pi"][:, 0, 0] - eta_bar))),
        max_abs_phi=float(np.max(np.abs(res["diag"]["phi"]))),
        max_error_mean=float(np.max(np.abs(res["m"][:, 0] - mean))),
        max_error_variance=float(np.max(np.abs(res["Shat"][:, 0, 0] - variance))),
        note="mean and variance references use the trapezoidal rule on 401 points")


def regimes():
    cooperative = trader_model(1.0, 1.0, **DEFAULTS)
    reference = lq.analyze(cooperative, INITIAL_MEAN, INITIAL_COV)["cost"]
    rows, curves = {}, {}
    for (theta_x, theta_v), name in REGIMES:
        model = trader_model(theta_x, theta_v, **DEFAULTS)
        assert lq.same_diagonal(model, cooperative)
        res = lq.analyze(model, INITIAL_MEAN, INITIAL_COV)
        assert res["ok"] and res["assumption1"]["holds"]
        rows[name] = dict(
            theta=[theta_x, theta_v], cost=res["cost"], price_of_anarchy=res["cost"] / reference,
            fraction_sold=float(1 - res["m"][-1, 0] / INITIAL_MEAN[0]),
            mean_inventory_T=float(res["m"][-1, 0]), mean_rate_0=float(res["a"][0, 0]),
            std_group_mean_T=float(np.sqrt(res["Smu"][-1, 0, 0])),
            std_within_group_T=float(np.sqrt(res["Shat"][-1, 0, 0])),
            sigma1_min_singular=res["sigma1_min_singular"],
            assumption1_margin=min(res["assumption1"]["block_i"], res["assumption1"]["block_ii"]),
            components=grouped_costs(res["components"]))
        curves[name] = res
    return rows, curves, reference


def poa_surface(n: int, reference: float):
    grid = np.linspace(0.0, 1.0, n)
    surface = np.zeros((n, n))
    worst_margin = np.inf
    for i, theta_v in enumerate(grid):
        for j, theta_x in enumerate(grid):
            model = trader_model(theta_x, theta_v, **DEFAULTS)
            res = lq.analyze(model, INITIAL_MEAN, INITIAL_COV, n=41, rtol=1e-8, atol=1e-10)
            assert res["ok"] and res["assumption1"]["holds"]
            surface[i, j] = res["cost"] / reference
            worst_margin = min(worst_margin, res["assumption1"]["block_ii"])
    return grid, surface, worst_margin


def inventory_limit_sweep():
    """The ranking of the two partial regimes as the inventory penalty increases."""
    out = {}
    for c_X in (0.25, 0.75, 1.5, 3.0, 6.0):
        params = dict(DEFAULTS, c_X=c_X)
        ref = lq.analyze(trader_model(1.0, 1.0, **params), INITIAL_MEAN, INITIAL_COV)["cost"]
        row = {}
        for theta, name in REGIMES:
            res = lq.analyze(trader_model(*theta, **params), INITIAL_MEAN, INITIAL_COV)
            assert res["ok"] and res["assumption1"]["holds"]
            row[name] = res["cost"] / ref
        out[f"{c_X:g}"] = row
    return out


def inventory_limit_curve(n: int):
    """Cost above the MFC optimum, in percent, as a function of c_X (other parameters fixed).

    The MFC optimum is recomputed for every c_X.  Also returns the values of c_X at which
    the ranking of two regimes changes (linear interpolation on the grid).
    """
    grid = np.linspace(0.25, 6.0, n)
    excess = {name: np.zeros(n) for _, name in REGIMES}
    for i, c_X in enumerate(grid):
        params = dict(DEFAULTS, c_X=float(c_X))
        ref = lq.analyze(trader_model(1.0, 1.0, **params), INITIAL_MEAN, INITIAL_COV)["cost"]
        for theta, name in REGIMES:
            res = lq.analyze(trader_model(*theta, **params), INITIAL_MEAN, INITIAL_COV)
            assert res["ok"] and res["assumption1"]["holds"]
            excess[name][i] = 100.0 * (res["cost"] / ref - 1.0)

    def crossings(a, b):
        d = excess[a] - excess[b]
        return [float(grid[i] - d[i] * (grid[i + 1] - grid[i]) / (d[i + 1] - d[i]))
                for i in range(n - 1) if d[i] * d[i + 1] < 0]

    names = [name for _, name in REGIMES]
    game, inventory, impact = names[0], names[1], names[2]
    changes = {"price impact only vs inventory limit only": crossings(impact, inventory),
               "price impact only vs game": crossings(impact, game),
               "inventory limit only vs game": crossings(inventory, game)}
    return grid, excess, changes


def monte_carlo_check():
    eq = lq.Equilibrium(trader_model(0.5, 0.5, **DEFAULTS))
    mom = lq.solve_moments(eq, INITIAL_MEAN, INITIAL_COV)
    sim = lq.simulate_particles(eq, INITIAL_MEAN, INITIAL_COV, n_common=4000, n_idio=100,
                                n_steps=400, seed=5)
    return dict(parameters="(theta_x, theta_v) = (0.5, 0.5)", n_common=4000, n_steps=400, seed=5,
                group_consistency=lq.group_consistency(eq, INITIAL_MEAN, INITIAL_COV, seed=50),
                **lq.compare_with_simulation(mom, sim, 100))


def figure(rows, curves, c_grid, excess, path):
    ps.apply()
    fig, axes = plt.subplots(2, 2, figsize=(ps.TEXT_WIDTH_IN, 4.5),
                             gridspec_kw=dict(wspace=0.42, hspace=0.78))
    (ax_x, ax_v), (ax_c, ax_p) = axes
    handles = []
    for ((tx, tv), name), colour, dash in zip(REGIMES, ps.CATEGORICAL, ps.DASHES):
        res = curves[name]
        name_shown = {(0.0, 0.0): "MFG", (1.0, 0.0): "Inventory penalty only",
                      (0.0, 1.0): "Price impact only", (1.0, 1.0): "MFC"}[(tx, tv)]
        label = name_shown + rf" $({tx:g},{tv:g})$"
        line, = ax_x.plot(res["t"], res["m"][:, 0], color=colour, linestyle=dash, label=label)
        ax_v.plot(res["t"], res["a"][:, 0], color=colour, linestyle=dash)
        handles.append(line)
    ax_x.set_xlabel("time $t$")
    ax_x.set_ylabel(r"expected inventory $m_t=\mathbb{E}[X_t]$")
    ax_v.set_xlabel("time $t$")
    ax_v.set_ylabel(r"expected trading rate $a_t=\mathbb{E}[v_t^\ast]$")
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=4,
               columnspacing=1.8)

    names = [name for _, name in REGIMES][::-1]
    shown = [{(0.0, 0.0): "MFG", (1.0, 1.0): "MFC"}.get(tuple(theta), rf"$({theta[0]:g},{theta[1]:g})$")
             for theta, _ in REGIMES][::-1]
    shades = [ps.ORDINAL[0], ps.ORDINAL[2], ps.ORDINAL[3], ps.ORDINAL[4]]
    left = np.zeros(len(names))
    for part, shade in zip(COMPONENT_GROUPS, shades):
        values = np.array([rows[name]["components"][part] for name in names])
        ax_c.barh(shown, values, left=left, height=0.5, color=shade, edgecolor="white",
                  linewidth=1.2, label=part)
        left += values
    for y, total in enumerate(left):
        ax_c.annotate(f"{total:.3f}", (total, y), xytext=(4, 0), textcoords="offset points",
                      va="center", fontsize=7.5)
    ax_c.set_xlim(0, left.max() * 1.14)
    ax_c.set_xlabel("expected cost")
    ax_c.grid(axis="y", visible=False)
    ax_c.tick_params(axis="y", length=0)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.36, -0.5), ncol=2, columnspacing=1.2,
                handlelength=1.2)

    for (_, name), colour, dash in zip(REGIMES, ps.CATEGORICAL, ps.DASHES):
        ax_p.plot(c_grid, excess[name], color=colour, linestyle=dash)
    ax_p.axvline(DEFAULTS["c_X"], color=ps.TEXT, linewidth=1.0, linestyle=(0, (4, 2)), zorder=1)
    ax_p.annotate("baseline", (DEFAULTS["c_X"], 1.0), xycoords=("data", "axes fraction"),
                  xytext=(4, -2), textcoords="offset points", ha="left", va="top", fontsize=7)
    ax_p.set_xlim(0, 6.15)
    ax_p.set_ylim(bottom=-1.0)
    ax_p.set_xlabel(r"inventory penalty strength  $c_X$")
    ax_p.set_ylabel("cost above MFC (%)")
    for ax, tag in zip((ax_x, ax_v, ax_c, ax_p), "abcd"):
        ps.panel_label(ax, f"({tag})")
    ps.save(fig, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    rows, curves, reference = regimes()
    grid, surface, worst_margin = poa_surface(11 if args.quick else 31, reference)
    c_grid, excess, changes = inventory_limit_curve(24 if args.quick else 116)
    eq = lq.Equilibrium(trader_model(0.5, 0.5, **DEFAULTS))
    results = dict(
        parameters=dict(DEFAULTS, initial_mean=INITIAL_MEAN, initial_cov=INITIAL_COV),
        closed_form_check=closed_form_check(),
        regimes=rows, cooperative_cost=reference,
        price_of_anarchy_surface=dict(grid_points_per_axis=len(grid), max=float(surface.max()),
                                      min=float(surface.min()),
                                      worst_assumption1_margin=float(worst_margin)),
        inventory_limit_sweep=inventory_limit_sweep(),
        inventory_limit_curve=dict(c_X=c_grid.tolist(),
                                   excess_cost_percent={k: v.tolist() for k, v in excess.items()},
                                   ranking_changes_at_c_X=changes),
        equilibrium_check=dict(parameters="(theta_x, theta_v) = (0.5, 0.5)",
                               **lq.deviation_test(eq, INITIAL_MEAN, INITIAL_COV, seed=2)))
    if not args.quick:
        results["monte_carlo_check"] = monte_carlo_check()
    (HERE / "results.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    figure(rows, curves, c_grid, excess, HERE / "figures" / "figure1.pdf")
    print(json.dumps(results, indent=2, default=float))


if __name__ == "__main__":
    main()
