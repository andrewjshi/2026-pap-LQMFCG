"""Section 6.1: single-asset liquidation with price impact.

Each trader holds an inventory X and trades at rate v:

    dX = v dt + sigma dW + sigma0 dW0.

The idiosyncratic noise models the trader's own order flow and the common noise
an order flow shared by all traders.  The price moves in the direction of
trading, at rate c_h times an average trading rate, so that holding inventory x
while the average trading rate is nu earns c_h x nu per unit of time.  The
running cost is

    f = (c_alpha / 2) v^2             trading cost
        + c_q x^2                      individual inventory risk
        + (c_X / 2) m^2                penalty on the average inventory m
        - c_h x nu                     price impact,

    m  = (1 - theta_x) xbar + theta_x xtilde,
    nu = (1 - theta_v) vbar + theta_v vtilde,

and the terminal cost is (c_g / 2) x^2.  The two parameters say which aggregate
the group internalizes:

    theta_x   whose average inventory is penalized: the whole market (0) or
              the trader's own group (1);
    theta_v   whose trading moves the price the trader faces: the whole market
              (0) or the trader's own group (1).

(theta_x, theta_v) = (0, 0) is a mean field game of price impact,
(1, 1) is the cooperative (mean field control) problem, and
(1, 0) with c_q = 0 and sigma0 = 0 is the trader model of
Angiuli, Detering, Fouque, Lauriere and Lin (2023), Section 5.2.

In the notation of (2.4)-(2.5), after the reduction of Remark 2.2:

    R  = c_alpha / 2      Q  = c_q            H = c_g / 2
    Qt = c_X theta_x^2 / 2    Qb = c_X (1 - theta_x)^2 / 2    M = c_X theta_x (1 - theta_x)
    St = -c_h theta_v / 2     L  = -c_h (1 - theta_v) / 2

Assumption 1(ii) holds on the whole square if c_q c_alpha >= c_h^2 / 2.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import lqmfcg as lq  # noqa: E402

# c_alpha, c_X, c_h, c_g and sigma are the values of Angiuli et al. (2023);
# c_q and sigma0 are added here.
DEFAULTS = dict(c_alpha=1.0, c_X=0.75, c_h=1.25, c_g=1.0, c_q=0.9, sigma=0.75, sigma0=0.3, T=1.0)
INITIAL_MEAN = [1.0]
INITIAL_COV = [[0.25]]

REGIMES = [((0.0, 0.0), "game"), ((1.0, 0.0), "group inventory limit"),
           ((0.0, 1.0), "group price impact"), ((1.0, 1.0), "cooperation")]


def trader_model(theta_x: float, theta_v: float, c_alpha: float = 1.0, c_X: float = 0.75,
                 c_h: float = 1.25, c_g: float = 1.0, c_q: float = 0.9, sigma: float = 0.75,
                 sigma0: float = 0.3, T: float = 1.0) -> lq.Model:
    return lq.Model(
        1, 1, T, B=[[1.0]], sigma=[sigma], sigma0=[sigma0],
        R=[[c_alpha / 2]], Q=[[c_q]], H=[[c_g / 2]],
        Qt=[[c_X * theta_x ** 2 / 2]], Qb=[[c_X * (1 - theta_x) ** 2 / 2]],
        M=[[c_X * theta_x * (1 - theta_x)]],
        St=[[-c_h * theta_v / 2]], L=[[-c_h * (1 - theta_v) / 2]])


def angiuli_model(c_alpha: float = 1.0, c_X: float = 0.75, c_h: float = 1.25,
                  c_g: float = 1.0, sigma: float = 0.75, T: float = 1.0) -> lq.Model:
    """The trader model of Angiuli et al. (2023) itself."""
    return trader_model(1.0, 0.0, c_alpha, c_X, c_h, c_g, c_q=0.0, sigma=sigma, sigma0=0.0, T=T)


COMPONENT_GROUPS = {
    "trading cost": ("R",),
    "inventory risk": ("Q", "Qt", "Qb", "M"),
    "price impact": ("St", "L"),
    "terminal penalty": ("H",),
}


def grouped_costs(components):
    """Split the equilibrium cost into the four named parts."""
    grouped = {name: sum(components[k] for k in keys) for name, keys in COMPONENT_GROUPS.items()}
    assert abs(sum(grouped.values()) - sum(components.values())) < 1e-9
    return grouped
