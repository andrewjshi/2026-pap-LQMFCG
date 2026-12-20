"""Regenerate the two-asset trading example, its figure, and numerical checks."""

import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import lqmfcg as lq
import plotstyle as ps
from model import COMMON_SHARE, CORRELATION, FILL_SCALE, H, IMPACT, INITIAL, R, REGIMES, T, portfolio

MIDPOINT_SHORTFALL = 0.12


def summary(result):
    """The midpoint comparison starts at this regime's own expected inventory."""
    idx = len(result["t"]) // 2
    k_private, k_common, _ = result["eq"].gains(T / 2)
    rate = result["a"][idx, 1]
    peak = np.argmin(result["m"][:, 1])
    return dict(
        cost=result["cost"], initial_sell_rates=(-result["a"][0]).tolist(),
        peak_expected_short=-result["m"][peak, 1], time_of_peak=result["t"][peak],
        midpoint_rate=rate, private_response=k_private[1, 0], common_response=k_common[1, 0],
        rate_after_private_shortfall=rate - MIDPOINT_SHORTFALL * k_private[1, 0],
        rate_after_common_shortfall=rate - MIDPOINT_SHORTFALL * k_common[1, 0],
        midpoint_group_hedge_sd=np.sqrt(max(result["Smu"][idx, 1, 1], 0)),
        minimum_sampled_sigma1=result["sigma1_min_singular"],
        fixed_flow_convexity=result["assumption1"],
    )


def matched_additive_fills(baseline):
    """Freeze both fill loadings and compare feedback at the original midpoint inventories."""
    midpoint = len(baseline["t"]) // 2
    t = baseline["t"][midpoint]
    mean = baseline["m"][midpoint]
    rate = baseline["a"][midpoint]
    model = baseline["eq"].model
    coefficients = model.at(t)
    private_loading = coefficients["D"] @ rate
    common_loading = coefficients["G"] @ rate
    additive_model = model.replace(
        D=np.zeros_like(coefficients["D"]), G=np.zeros_like(coefficients["G"]),
        sigma=private_loading, sigma0=common_loading,
    )
    additive = lq.analyze(additive_model, INITIAL, n=len(baseline["t"]))
    assert additive["ok"] and additive["assumption1"]["holds"]
    assert additive["sigma1_min_singular"] > 1e-3
    comparison = dict(time=t, reference_mean=mean.tolist(), reference_rate=rate.tolist(),
                      private_loading=private_loading.tolist(), common_loading=common_loading.tolist())
    for name, result in (("rate_dependent", baseline), ("additive", additive)):
        private_gain, mean_gain, offset = result["eq"].gains(t)
        hedge_rate = (-mean_gain @ mean - offset)[1]
        comparison[name] = dict(
            unperturbed_hedge_rate=hedge_rate,
            common_response=mean_gain[1, 0],
            common_shortfall_at_zero_hedge_rate=hedge_rate / mean_gain[1, 0],
            rate_after_private_shortfall=hedge_rate - MIDPOINT_SHORTFALL * private_gain[1, 0],
            rate_after_common_shortfall=hedge_rate - MIDPOINT_SHORTFALL * mean_gain[1, 0],
        )
    return comparison


def equal_weight_hedge_rates(solve):
    """Hold the stock shortfall fixed and vary the two impact weights together."""
    def rates(weight):
        row = summary(solve((weight, weight)))
        return {shock: row[f"rate_after_{shock}_shortfall"] for shock in ("common", "private")}

    samples = [dict(weight=w, **rates(w)) for w in np.linspace(0, 1, 21)]
    switches = {}
    for shock in ("common", "private"):
        sampled_rates = [row[shock] for row in samples]
        assert np.all(np.diff(sampled_rates) < 0)
        switches[shock] = brentq(lambda w: rates(w)[shock], 0, 1, xtol=1e-10)
    return dict(sampled_midpoint_hedge_rates=samples, zero_rate_weights=switches)


def literature_benchmark(model, result):
    """Independent solution of the homogeneous no-fill-noise MFG, LM (2.16)."""
    risk = model.at(0)["Q"]
    matrix = np.block([[np.zeros((2, 2)), np.eye(2)],
                       [np.linalg.solve(R, risk), -0.5 * np.linalg.solve(R, IMPACT)]])
    terminal = np.hstack([H, R]) @ expm(T * matrix)
    initial_rate = np.linalg.solve(terminal[:, 2:], -terminal[:, :2] @ INITIAL)
    initial = np.concatenate([INITIAL, initial_rate])
    reference = np.array([expm(t * matrix) @ initial for t in result["t"]])
    observed = np.hstack([result["m"], result["a"]])
    error = np.max(np.abs(reference - observed))
    assert error < 1e-8
    return error


REGIME_LABELS = {"MFG": "MFG", "Stock impact only": "stock impact only",
                 "Hedge impact only": "hedge impact only", "MFC": "MFC"}


def hedge_responses(base, n=101):
    """Increase in hedge selling rate per extra unit of stock after either type of shortfall.

    With v = -K0 (X - mu) - K1 mu - k1, a private shortfall raises X only, so the hedge rate
    falls by K0[1, 0] per unit; a market-wide shortfall raises X and mu together, so it
    falls by K1[1, 0] per unit.  K0 depends only on P and is the same in every regime.
    """
    times = np.linspace(0, T, n)
    out = dict(t=times.tolist())
    for name, result in base.items():
        gains = [result["eq"].gains(t) for t in times]
        out[name] = dict(private=[g[0][1, 0] for g in gains], market=[g[1][1, 0] for g in gains])
    private = np.array([out[name]["private"] for name in base])
    assert np.max(np.abs(private - private[0])) < 1e-8  # private response is regime-independent
    return out


def figure(report, base):
    ps.apply()
    fig, (holdings, response) = ps.plt.subplots(1, 2, figsize=(ps.TEXT_WIDTH_IN, 2.9),
                                                gridspec_kw=dict(width_ratios=[1.15, 1]))
    responses = report["hedge_responses"]
    mid = len(responses["t"]) // 2
    for (name, (w1, w2)), color, dash in zip(REGIMES.items(), ps.CATEGORICAL, ps.DASHES):
        label = rf"{REGIME_LABELS[name]} $({w1:g},{w2:g})$"
        holdings.plot(base[name]["t"], base[name]["m"][:, 1], color=color, ls=dash, label=label)
    holdings.axhline(0, color=ps.MUTED, lw=.7)
    holdings.axvline(T / 2, color=ps.MUTED, ls=":", lw=.9)
    holdings.set(xlabel="time $t$", ylabel=r"expected hedge holdings $\mathbb{E}[X_t^{(2)}]$", xlim=(0, T))

    # (b) response at t = T/2 to one extra unit of stock
    private = responses["MFG"]["private"][mid]
    order = ["Stock impact only", "MFG", "MFC", "Hedge impact only"]  # largest to smallest
    color_of = dict(zip(REGIMES, ps.CATEGORICAL))
    names = order
    values = [private] + [responses[name]["market"][mid] for name in names]
    colors = [ps.NEUTRAL] + [color_of[name] for name in names]
    ticks = ["private\n(any regime)"] + ["({:g},{:g})".format(*REGIMES[name]) for name in names]
    xs = np.arange(len(values)) + np.array([0] + [0.5] * len(names))
    response.bar(xs, values, color=colors, width=.7)
    response.axhline(private, color=ps.MUTED, ls=":", lw=.9)
    for x, v in zip(xs, values):
        response.text(x, v + .04, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    response.set_xticks(xs, ticks, fontsize=7)
    response.text((xs[1] + xs[-1]) / 2, 3.75, "market-wide shortfall", ha="center", fontsize=7, color=ps.MUTED)
    response.set(ylabel="increase in hedge selling rate\nper extra unit of stock", ylim=(0, 3.9))
    holdings.set_title("hedge position during liquidation", fontsize=8, pad=34)
    response.set_title(r"hedge response at $t=1/2$ to one extra unit of stock", fontsize=8, pad=34)
    for ax, tag in zip((holdings, response), "ab"):
        ps.panel_label(ax, f"({tag})", offset=36)
    fig.subplots_adjust(left=.09, right=.99, bottom=.27, top=.74, wspace=.32)
    handles, labels = holdings.get_legend_handles_labels()
    holdings.legend(handles, labels, loc="lower left", bbox_to_anchor=(0, 1.02), borderaxespad=0,
                    fontsize=7, ncol=2, columnspacing=1.2, handlelength=2.4, frameon=False)
    ps.save(fig, HERE / "figures" / "figure2.pdf")


def main():
    cache = {}

    def solve(weights, correlation=CORRELATION, scale=FILL_SCALE, share=COMMON_SHARE):
        key = (weights, correlation, scale, share)
        if key not in cache:
            model = portfolio(weights, correlation, scale, share)
            planner = portfolio(REGIMES["MFC"], correlation, scale, share)
            assert lq.same_diagonal(model, planner, n=1)  # all coefficients are constant
            result = lq.analyze(model, INITIAL, n=201)
            assert result["ok"] and result["assumption1"]["holds"]
            assert result["sigma1_min_singular"] > 1e-3
            cache[key] = result
        return cache[key]

    base = {name: solve(weights) for name, weights in REGIMES.items()}
    shares = {b: solve(REGIMES["Stock impact only"], share=b) for b in (0, .25, .5, .75, 1)}
    benchmark = solve(REGIMES["MFG"], scale=0)
    reference_error = literature_benchmark(benchmark["eq"].model, benchmark)
    zero_cross = {name: solve(weights, correlation=0) for name, weights in REGIMES.items()}
    no_hedge_error = max(np.abs(result["m"][:, 1]).max() for result in zero_cross.values())
    assert no_hedge_error < 1e-12
    assert np.max(np.abs(shares[0]["Smu"])) < 1e-12

    sensitivity = []
    for rho in (.4, .5, .6):
        for scale in (.4, .6, .8):
            for name, weights in REGIMES.items():
                sensitivity.append(dict(regime=name, correlation=rho, fill_scale=scale,
                                        **summary(solve(weights, rho, scale))))

    for row in sensitivity:
        if row["regime"] == "Stock impact only":
            assert 0 < row["private_response"] < row["common_response"] and row["midpoint_rate"] > 0

    mixed_eq = base["Stock impact only"]["eq"]
    dev = lq.deviation_test(mixed_eq, INITIAL, n_directions=3, seed=29)
    assert abs(dev["equilibrium_cost"] - base["Stock impact only"]["cost"]) < 1e-8
    assert dev["max_abs_directional_derivative"] < 1e-6 and dev["min_cost_increase"] > 0
    midpoint = len(base["MFC"]["t"]) // 2
    interior_equilibrium = solve((.4, .4))
    interior = summary(interior_equilibrium)
    interior["weights"] = [.4, .4]
    interior["zero_rate_shortfalls"] = {
        shock: interior["midpoint_rate"] / interior[f"{shock}_response"]
        for shock in ("private", "common")
    }
    report = dict(
        parameters=dict(T=T, initial=INITIAL.tolist(), R=R.tolist(), H=H.tolist(),
                        impact=IMPACT.tolist(), Q=mixed_eq.model.at(0)["Q"].tolist(),
                        correlation=CORRELATION, fill_scale=FILL_SCALE, common_share=COMMON_SHARE,
                        midpoint_shortfall=MIDPOINT_SHORTFALL, weights=REGIMES),
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         matplotlib=ps.plt.matplotlib.__version__, integrator="DOP853",
                         rtol=1e-10, atol=1e-12, output_points=201),
        regimes={name: summary(result) for name, result in base.items()},
        midpoint_mean_riccati={name: result["diag"]["Pi"][midpoint].tolist()
                               for name, result in base.items()},
        matched_additive_fills=matched_additive_fills(base["Stock impact only"]),
        interior_matched_additive_fills=matched_additive_fills(interior_equilibrium),
        interior_midpoint=interior, equal_impact_weights=equal_weight_hedge_rates(solve),
        fill_variance_split={b: summary(result) for b, result in shares.items()},
        no_fill_noise={name: summary(solve(weights, scale=0)) for name, weights in REGIMES.items()},
        reference_max_error=reference_error, zero_correlation_max_mean_hedge=no_hedge_error,
        sensitivity=sensitivity, fixed_flow_deviations=dict(seed=29, directions=3, **dev),
        hedge_responses=hedge_responses(base),
    )
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    figure(report, base)
    print(f"Portfolio benchmark max error {reference_error:.2e}; results saved to {HERE}")


if __name__ == "__main__":
    main()
