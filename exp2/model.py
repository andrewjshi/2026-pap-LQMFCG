"""Two-asset specialization of Lehalle--Mouzouni with grouped trading and uncertain fills."""

import numpy as np

import lqmfcg as lq


T = 1.0
INITIAL = np.array([1.0, 0.0])
R = np.diag([1.0, 0.1])
H = np.diag([2.5, 1.5])
IMPACT = np.diag([2.4, 0.55])
REGIMES = {"MFG": (0, 0), "Stock impact only": (1, 0), "Hedge impact only": (0, 1), "MFC": (1, 1)}
CORRELATION = 0.6
FILL_SCALE = 0.6
COMMON_SHARE = 0.5


def portfolio(weights, correlation=CORRELATION, fill_scale=FILL_SCALE, common_share=COMMON_SHARE):
    """Asset-specific impact weights and a variance-preserving split of stock fill risk."""
    if not (-1 <= correlation <= 1 and 0 <= common_share <= 1 and fill_scale >= 0):
        raise ValueError("Invalid correlation, common variance share, or fill scale")
    cross_risk = np.sqrt(4.0 * 2.0) * correlation
    risk = np.array([[4.0, cross_risk], [cross_risk, 2.0]])
    loading = np.diag([fill_scale, 0.0])
    own_impact = IMPACT @ np.diag(weights)
    return lq.Model(
        2, 2, T, B=np.eye(2),
        D=np.sqrt(1 - common_share) * loading, G=np.sqrt(common_share) * loading,
        Q=risk, R=R, H=H, St=-0.5 * own_impact, L=-0.5 * (IMPACT - own_impact),
    )
