"""Check the Figure 2 claims in Section 6.2 and their stability under time refinement."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "exp2")]

import lqmfcg as lq
from exp2.model import INITIAL, REGIMES, T, portfolio
from exp2.run import MIDPOINT_SHORTFALL


# Figure 2 shows the corners. Section 6.2 also reports two interior cases.
WEIGHTS = {**REGIMES, "(0.8, 0.2)": (0.8, 0.2), "(0.2, 0.8)": (0.2, 0.8)}


def max_ode_residual(result):
    """Maximum entrywise defect in (4.4), using five-point derivatives at every node."""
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

    solutions = {name: solve(portfolio(weights)) for name, weights in WEIGHTS.items()}
    midpoint = n // 2

    # Increase in hedge selling rate per extra unit of stock at t = T/2.
    responses = {}
    for name, result in solutions.items():
        private, common, _ = result["eq"].gains(T / 2)
        responses[name] = (private[1, 0], common[1, 0])

    # The partial regimes bracket both benchmarks at every preterminal sample.
    # At T the gains need not be strictly ordered.
    market_paths = {
        name: np.array([solutions[name]["eq"].gains(t)[1][1, 0] for t in solutions[name]["t"][:-1]])
        for name in REGIMES
    }
    for name in ("MFG", "MFC"):
        if not (np.all(market_paths["Stock impact only"] > market_paths[name])
                and np.all(market_paths[name] > market_paths["Hedge impact only"])):
            raise ValueError(f"Market-wide responses do not bracket {name} on the {n}-point grid")

    # Reversal in the text: the stock-impact-only desk, with control-dependent and with
    # fixed execution volatility (both loadings frozen at the expected midpoint rate,
    # feedback evaluated at the same holdings).
    stock = solutions["Stock impact only"]
    model = stock["eq"].model
    c = model.at(T / 2)
    rate = stock["a"][midpoint]
    fixed = solve(model.replace(D=np.zeros_like(c["D"]), G=np.zeros_like(c["G"]),
                                sigma=c["D"] @ rate, sigma0=c["G"] @ rate))
    mean = stock["m"][midpoint]
    def trade(result, shortfall):
        private, common, offset = result["eq"].gains(T / 2)
        base_rate = (-common @ mean - offset)[1]
        gains = np.array([private[1, 0], common[1, 0]])
        return base_rate - shortfall * gains, base_rate / common[1, 0]

    original_12, original_threshold = trade(stock, MIDPOINT_SHORTFALL)
    fixed_12, fixed_threshold = trade(fixed, MIDPOINT_SHORTFALL)
    fixed_20, _ = trade(fixed, 0.20)
    if not (fixed_20[0] > 0 > fixed_20[1] and original_threshold < fixed_threshold):
        raise ValueError(f"Fixed-volatility comparison failed on the {n}-point grid")

    cases = list(solutions.values()) + [fixed]
    diag = [result["diag"] for result in cases]
    return {
        "min_singular": min(d["sigma1_min_singular"].min() for d in diag),
        "max_condition": max((d["sigma1_max_singular"] / d["sigma1_min_singular"]).max() for d in diag),
        "max_residual": max(map(max_ode_residual, cases)),
        "responses": responses,
        "reversal": np.array([original_12, fixed_12]),
        "fixed_20": fixed_20,
        "thresholds": np.array([original_threshold, fixed_threshold]),
    }


def main():
    base = check_grid(201, 1e-10, 1e-12)
    fine = check_grid(401, 1e-12, 1e-14)
    min_singular = min(base["min_singular"], fine["min_singular"])
    max_condition = max(base["max_condition"], fine["max_condition"])
    names = list(WEIGHTS)
    response_change = max(abs(a - b) for name in names
                          for a, b in zip(fine["responses"][name], base["responses"][name]))
    reversal_change = np.max(np.abs(fine["reversal"] - base["reversal"]))
    r = base["responses"]
    private = [r[name][0] for name in names]
    market = {name: r[name][1] for name in names}
    print(f"Minimum sampled singular value of Sigma_1  {min_singular:.8g}")
    print(f"Maximum sampled condition number of Sigma_1  {max_condition:.8g}")
    print(f"Maximum ODE residual on 201 and 401 nodes  {base['max_residual']:.6g}  {fine['max_residual']:.6g}")
    for name in names:
        print(f"{name:18} private {r[name][0]:.4f}  market-wide {r[name][1]:.4f}")
    print("Stock impact only, 12% shortfall (private, market-wide):")
    print(f"  control-dependent volatility  {base['reversal'][0][0]:+.4f}  {base['reversal'][0][1]:+.4f}")
    print(f"  fixed volatility              {base['reversal'][1][0]:+.4f}  {base['reversal'][1][1]:+.4f}")
    print(f"Fixed volatility, 20% shortfall  {base['fixed_20'][0]:+.4f}  {base['fixed_20'][1]:+.4f}")
    print("Market-wide break-even shortfalls (control-dependent, fixed): "
          f"{base['thresholds'][0]:.2%}, {base['thresholds'][1]:.2%}")
    print(f"Maximum change under refinement: responses {response_change:.3g}, reversal rates {reversal_change:.3g}")
    claims = [
        round(private[0], 2) == 2.66,
        [round(market[k], 2) for k in ("Stock impact only", "MFG", "MFC", "Hedge impact only")]
        == [3.33, 3.09, 2.80, 2.62],
        max(private) - min(private) < 1e-8,                                   # private response regime-independent
        market["Stock impact only"] > max(market["MFG"], market["MFC"]),      # (1,0) above both benchmarks
        market["Hedge impact only"] < min(market["MFG"], market["MFC"]),      # (0,1) below both benchmarks
        market["(0.8, 0.2)"] > max(market["MFG"], market["MFC"]),
        market["(0.2, 0.8)"] < min(market["MFG"], market["MFC"]),
        round(market["(0.8, 0.2)"], 2) == 3.18,
        round(market["(0.2, 0.8)"], 2) == 2.75,
        base["reversal"][0][0] > 0 > base["reversal"][0][1],                  # reversal with control-dependent volatility
        np.all(base["reversal"][1] > 0),                                      # no reversal with fixed volatility
        np.max(np.abs(fine["fixed_20"] - base["fixed_20"])) < 1e-8,
        np.max(np.abs(fine["thresholds"] - base["thresholds"])) < 1e-8,
    ]
    if not (all(claims) and min_singular > 1e-3 and fine["max_residual"] < base["max_residual"]
            and response_change < 1e-8 and reversal_change < 1e-8):
        raise SystemExit(f"Figure 2 check failed: claims {claims}")


if __name__ == "__main__":
    main()
