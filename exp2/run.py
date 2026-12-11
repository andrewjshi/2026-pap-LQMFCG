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


def figure(report, base, interior_equilibrium):
    ps.apply()
    fig, (holdings, shortfall, weights) = ps.plt.subplots(1, 3, figsize=(ps.TEXT_WIDTH_IN, 2.9))
    interior = report["interior_midpoint"]
    shortfalls = np.array([.10, .14])
    roots = interior["zero_rate_shortfalls"]
    shortfall.axvspan(100 * roots["common"], 100 * roots["private"], color=ps.NEUTRAL, alpha=.18, lw=0)
    shortfall.axvline(100 * MIDPOINT_SHORTFALL, color=ps.MUTED, ls=":", lw=.9)
    shortfall.set(xlabel="stock shortfall (% of initial position)", ylabel=r"hedge trading rate $v^2_{0.5}$",
                  xlim=(10, 14))
    for shock, label, color, dash, offset in zip(("private", "common"), ("trader alone", "market-wide"),
                                                  ps.CATEGORICAL, ps.DASHES, ((11, 12), (-10, -15))):
        shortfall.plot(100 * shortfalls, interior["midpoint_rate"] - shortfalls * interior[f"{shock}_response"],
                       label=label, color=color, ls=dash)
        crossing = 100 * roots[shock]
        shortfall.plot(crossing, 0, "o", color=color, ms=3.2)
        shortfall.annotate(f"{crossing:.1f}%", xy=(crossing, 0), xytext=offset,
                           textcoords="offset points", ha="center", fontsize=7,
                           arrowprops=dict(arrowstyle="-", color=ps.MUTED, lw=.5))
        shortfall.plot(100 * MIDPOINT_SHORTFALL, interior[f"rate_after_{shock}_shortfall"],
                       "o", color=color, ms=3.5)

    equal_weights = report["equal_impact_weights"]
    samples = equal_weights["sampled_midpoint_hedge_rates"]
    switches = equal_weights["zero_rate_weights"]
    weights.axvspan(switches["common"], switches["private"], color=ps.NEUTRAL, alpha=.18, lw=0)
    for shock, label, color, dash in zip(("private", "common"), ("trader alone", "market-wide"),
                                         ps.CATEGORICAL, ps.DASHES):
        weights.plot([row["weight"] for row in samples], [row[shock] for row in samples],
                     label=label, color=color, ls=dash)
    weights.set(xlabel=r"cooperation weight $\theta_1=\theta_2$", ylabel=r"hedge trading rate $v^2_{0.5}$",
                xlim=(0, 1), xticks=np.linspace(0, 1, 6))

    # (a) expected hedge holdings over time in the four corner regimes and at (0.4, 0.4)
    for (name, (w1, w2)), color, dash in zip(REGIMES.items(), ps.CATEGORICAL, ps.DASHES):
        result = base[name]
        holdings.plot(result["t"], result["m"][:, 1], color=color, ls=dash,
                      label=rf"$({w1:g},{w2:g})$")
    holdings.plot(interior_equilibrium["t"], interior_equilibrium["m"][:, 1], color="black", lw=2.2,
                  label=r"$(0.4,0.4)$")
    holdings.axvline(T / 2, color=ps.MUTED, ls=":", lw=.9)
    holdings.set(xlabel="time $t$", ylabel=r"expected hedge holdings $m^2_t=\mathbb{E}[X^2_t]$", xlim=(0, T))

    for ax, tag in zip((holdings, shortfall, weights), "abc"):
        ax.axhline(0, color=ps.MUTED, lw=.7)
        ps.panel_label(ax, f"({tag})", offset=30)
    fig.subplots_adjust(left=.08, right=.97, bottom=.25, top=.84, wspace=.6)
    # (b) and (c) share one legend, centred above the pair
    left, right = shortfall.get_position().x0, weights.get_position().x1
    handles, labels = shortfall.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=((left + right) / 2, .855),
               fontsize=7, ncol=2, columnspacing=1.6, handlelength=2, frameon=False)
    holdings.legend(loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0,
                    fontsize=7, ncol=2, columnspacing=1.1, handlelength=2)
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
    )
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    figure(report, base, interior_equilibrium)
    print(f"Portfolio benchmark max error {reference_error:.2e}; results saved to {HERE}")


if __name__ == "__main__":
    main()
