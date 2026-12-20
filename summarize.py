"""Print the headline numbers of the two liquidation examples from their results files.

    python summarize.py

Useful for checking the numbers quoted in Section 6 against a fresh run.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rounded(value, digits=4):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    return value


def main():
    single_asset = json.loads((HERE / "exp1" / "results.json").read_text())
    print("EXAMPLE 1: SINGLE-ASSET LIQUIDATION")
    print("  closed form:", json.dumps(single_asset["closed_form_check"]))
    for key, row in single_asset["regimes"].items():
        print("  ", key, json.dumps(rounded(row)))
    print("  surface:", json.dumps(rounded(single_asset["price_of_anarchy_surface"])))
    print("  inventory-limit sweep:", json.dumps(rounded(single_asset["inventory_limit_sweep"])))
    print("  check:", json.dumps(rounded(single_asset["equilibrium_check"], 12)))
    if "monte_carlo_check" in single_asset:
        print("  Monte Carlo:", json.dumps(rounded(single_asset["monte_carlo_check"])))

    two_asset = json.loads((HERE / "exp2" / "results.json").read_text())
    print("EXAMPLE 2: TWO-ASSET LIQUIDATION")
    for name, row in two_asset["regimes"].items():
        print("  ", name, json.dumps(rounded(row)))
    print("  stock impact only (1, 0), 12% shortfall at identical holdings:")
    comparison = two_asset["matched_additive_fills"]
    for label, key in (("control-dependent volatility", "rate_dependent"), ("fixed volatility", "additive")):
        print("   ", label, json.dumps(rounded(comparison[key])))


if __name__ == "__main__":
    main()
