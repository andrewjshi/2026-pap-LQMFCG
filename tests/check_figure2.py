"""Reproduce the conditioning and time-refinement checks for Figure 2."""

from functools import cache
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "exp2")]

import lqmfcg as lq
from exp2.model import INITIAL, REGIMES, T, portfolio
from exp2.run import MIDPOINT_SHORTFALL, equal_weight_hedge_rates


def max_ode_residual(result):
    """Maximum entrywise defect in (4.9), using five-point derivatives at every node."""
    times = result["t"]
    diag = result["diag"]
    model = result["eq"].model
    values = np.column_stack([diag[key].reshape(len(times), -1) for key in ("P", "Pi", "phi")])
    rhs = []
    for i, t in enumerate(times):
        terms = lq.riccati_rhs(model.at(t), diag["P"][i], diag["Pi"][i], diag["phi"][i])
        rhs.append(np.concatenate([term.ravel() for term in terms]))

    derivative = np.empty_like(values)
    derivative[2:-2] = values[:-4] - 8 * values[1:-3] + 8 * values[3:-1] - values[4:]
    # One-sided stencils for the first and last two times.
    edge = np.array([[-25, 48, -36, 16, -3], [-3, -10, 18, -6, 1]])
    derivative[:2] = edge @ values[:5]
    derivative[-2:] = -(edge @ values[:-6:-1])[::-1]
    derivative /= 12 * (times[1] - times[0])
    return np.max(np.abs(derivative - rhs))


def check_grid(n, rtol, atol):
    def solve(model):
        result = lq.analyze(model, INITIAL, n=n, rtol=rtol, atol=atol)
        if not result["ok"] or not result["assumption1"]["holds"]:
            raise ValueError("Portfolio solve or convexity check failed")
        return result

    @cache
    def solve_weights(weights):
        return solve(portfolio(weights))

    panel_b = equal_weight_hedge_rates(solve_weights)
    weights = set(REGIMES.values())
    for row in panel_b["sampled_midpoint_hedge_rates"]:
        weights.add((row["weight"], row["weight"]))
    cases = [solve_weights(pair) for pair in sorted(weights)]
    midpoint = n // 2
    means = [result["m"][midpoint] for result in cases]

    # Freeze both loadings at the original trading rate and keep the original holdings.
    interior = solve_weights((0.4, 0.4))
    model = interior["eq"].model
    c = model.at(T / 2)
    rate = interior["a"][midpoint]
    fixed = model.replace(D=np.zeros_like(c["D"]), G=np.zeros_like(c["G"]),
                          sigma=c["D"] @ rate, sigma0=c["G"] @ rate)
    cases.append(solve(fixed))
    means.append(interior["m"][midpoint])

    hedge_rates = []
    for result, mean in zip(cases, means):
        private, common, offset = result["eq"].gains(T / 2)
        base_rate = (-common @ mean - offset)[1]
        hedge_rates.append(base_rate - MIDPOINT_SHORTFALL * np.array([private[1, 0], common[1, 0]]))
    diag = [result["diag"] for result in cases]
    return {
        "min_singular": min(d["sigma1_min_singular"].min() for d in diag),
        "max_condition": max((d["sigma1_max_singular"] / d["sigma1_min_singular"]).max() for d in diag),
        "max_residual": max(map(max_ode_residual, cases)),
        "rates": np.array(hedge_rates),
        "crossings": [panel_b["zero_rate_weights"][shock] for shock in ("private", "common")],
    }


def main():
    base = check_grid(201, 1e-10, 1e-12)
    fine = check_grid(401, 1e-12, 1e-14)
    min_singular = min(base["min_singular"], fine["min_singular"])
    max_condition = max(base["max_condition"], fine["max_condition"])
    rate_change = np.max(np.abs(fine["rates"] - base["rates"]))
    crossing_change = np.max(np.abs(np.subtract(fine["crossings"], base["crossings"])))
    print(f"Minimum sampled singular value of Sigma_1  {min_singular:.8g}")
    print(f"Maximum sampled condition number of Sigma_1  {max_condition:.8g}")
    print(f"Maximum ODE residual on 201 and 401 nodes  {base['max_residual']:.6g}  {fine['max_residual']:.6g}")
    print(f"Maximum change in midpoint hedge rates  {rate_change:.6g}")
    print(f"Maximum change in zero-rate cooperation weights  {crossing_change:.6g}")
    if not (min_singular > 1e-3 and fine["max_residual"] < base["max_residual"]
            and rate_change < 1e-8 and crossing_change < 1e-8):
        raise SystemExit("Figure 2 refinement check failed")


if __name__ == "__main__":
    main()
