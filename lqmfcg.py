"""Numerical solution of linear-quadratic extended mean field control games.

This module implements the finite-dimensional reduction of Section 4 of the
paper "Linear-Quadratic Extended Mean Field Control Games" and the moment
equations of Appendix A.  Equation numbers in the comments refer to that paper.

Conventions (identical to the paper)
------------------------------------
* state in R^d, control in R^dv, one-dimensional idiosyncratic noise W and
  common noise W0;
* tilde = group conditional mean given W0, bar = population mean;
* the running and terminal costs are (2.4)-(2.5), *without* a prefactor 1/2;
* the adjoint is one half of the cost derivative, so that P_T = H.

Coefficient names used in the code (suffix ``t`` = tilde, ``b`` = bar):

    dynamics   A At Ab  B Bt Bb  b          (drift, (2.1))
               C Ct Cb  D Dt Db  sigma      (idiosyncratic volatility, (2.2))
               F Ft Fb  G Gt Gb  sigma0     (common-noise volatility, (2.3))
    running    Q Qt Qb M   R Rt Rb N   S St Sb K L   q qb r rb    ((2.4))
    terminal   H Ht Hb HM  h hb                                    ((2.5))

Every coefficient may be given as a constant array or as a callable ``t ->
array``; terminal coefficients are constants.  Anything omitted is zero.

Main entry points
-----------------
``Model``                 container for the coefficients
``solve_riccati``         backward ODE system (4.4) for (P, Pi, phi)
``Equilibrium``           feedback gains and closed-loop coefficients
``solve_moments``         forward moment ODEs and the equilibrium cost
``fixed_flow_cost``       cost of a group that deviates to another affine
                          feedback while the population flow is held fixed
``simulate_particles``    Monte Carlo simulation of the primitive model
``check_assumption1``     numerical check of Assumption 1(i)-(ii)
``diagonal_signature``    the data that two models must share for their
                          equilibrium costs to be comparable
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
from scipy.integrate import solve_ivp

__all__ = [
    "Model",
    "feedback_matrices",
    "riccati_rhs",
    "solve_riccati",
    "Equilibrium",
    "solve_moments",
    "analyze",
    "Strategy",
    "equilibrium_strategy",
    "fixed_flow_cost",
    "deviation_test",
    "simulate_particles",
    "compare_with_simulation",
    "group_consistency",
    "check_assumption1",
    "diagonal_signature",
    "same_diagonal",
    "running_cost",
    "terminal_cost",
    "COST_KEYS",
]

_DYN = ("A", "B", "C", "D", "F", "G")
_SUFFIXES = ("", "t", "b")
_RUNNING = ("Q", "Qt", "Qb", "M", "R", "Rt", "Rb", "N", "S", "St", "Sb", "K", "L",
            "q", "qb", "r", "rb")
_TERMINAL = ("H", "Ht", "Hb", "HM", "h", "hb")
COST_KEYS = _RUNNING + _TERMINAL


def _shapes(d: int, dv: int) -> Dict[str, tuple]:
    shapes = {}
    for name in ("A", "C", "F"):
        for suffix in _SUFFIXES:
            shapes[name + suffix] = (d, d)
    for name in ("B", "D", "G"):
        for suffix in _SUFFIXES:
            shapes[name + suffix] = (d, dv)
    for name in ("b", "sigma", "sigma0", "q", "qb", "h", "hb"):
        shapes[name] = (d,)
    for name in ("r", "rb"):
        shapes[name] = (dv,)
    for name in ("Q", "Qt", "Qb", "M", "H", "Ht", "Hb", "HM"):
        shapes[name] = (d, d)
    for name in ("R", "Rt", "Rb", "N"):
        shapes[name] = (dv, dv)
    for name in ("S", "St", "Sb", "K", "L"):
        shapes[name] = (dv, d)
    return shapes


class Model:
    """Coefficients of an LQ extended MFCG on the horizon [0, T]."""

    def __init__(self, d: int, dv: int, T: float, **coefficients):
        self.d, self.dv, self.T = int(d), int(dv), float(T)
        self.shapes = _shapes(self.d, self.dv)
        unknown = set(coefficients) - set(self.shapes)
        if unknown:
            raise KeyError(f"unknown coefficient(s): {sorted(unknown)}")
        self._const: Dict[str, np.ndarray] = {}
        self._func: Dict[str, Callable[[float], np.ndarray]] = {}
        for name, shape in self.shapes.items():
            value = coefficients.get(name)
            if value is None:
                self._const[name] = np.zeros(shape)
            elif callable(value):
                if name in _TERMINAL:
                    raise ValueError(f"terminal coefficient {name} must be constant")
                self._func[name] = value
            else:
                self._const[name] = np.array(value, dtype=float).reshape(shape)
        for name in ("Q", "Qt", "Qb", "R", "Rt", "Rb", "H", "Ht", "Hb"):
            if name in self._const:
                matrix = self._const[name]
                if not np.allclose(matrix, matrix.T):
                    raise ValueError(f"{name} must be symmetric")

    def at(self, t: float) -> Dict[str, np.ndarray]:
        """All coefficients at time ``t`` as a dictionary of arrays."""
        if not self._func:
            return self._const
        values = dict(self._const)
        for name, func in self._func.items():
            values[name] = np.array(func(t), dtype=float).reshape(self.shapes[name])
        return values

    def replace(self, **coefficients) -> "Model":
        """A copy of the model with some coefficients replaced."""
        merged = {**self._const, **self._func, **coefficients}
        return Model(self.d, self.dv, self.T, **merged)


# ---------------------------------------------------------------------------
# Section 4: feedback matrices and the coefficient ODEs
# ---------------------------------------------------------------------------

def aggregates(c: Dict[str, np.ndarray]):
    """The aggregates U^g = U + U~ and U^p = U + U~ + U-bar of Section 4.1."""
    g = {name: c[name] + c[name + "t"] for name in _DYN}
    p = {name: g[name] + c[name + "b"] for name in _DYN}
    return g, p


@dataclass
class FeedbackMatrices:
    Sigma0: np.ndarray
    Lambda0: np.ndarray
    Sigma1: np.ndarray
    Lambda1: np.ndarray
    alpha: np.ndarray
    Theta: np.ndarray


def feedback_matrices(c, P, Pi, phi) -> FeedbackMatrices:
    """Feedback coefficients in (4.5), Section 4.1."""
    g, p = aggregates(c)
    Sigma0 = c["R"] + c["D"].T @ P @ c["D"] + c["G"].T @ P @ c["G"]
    Lambda0 = c["B"].T @ P + c["D"].T @ P @ c["C"] + c["G"].T @ P @ c["F"] + c["S"]
    calR = c["R"] + c["Rt"] + 0.5 * c["N"]
    Sigma1 = calR + g["D"].T @ P @ p["D"] + g["G"].T @ Pi @ p["G"]
    Lambda1 = (g["B"].T @ Pi + g["D"].T @ P @ p["C"] + g["G"].T @ Pi @ p["F"]
               + c["S"] + c["St"] + c["K"])
    alpha = (g["B"].T @ phi + g["D"].T @ P @ c["sigma"]
             + g["G"].T @ Pi @ c["sigma0"] + c["r"])
    Theta = (Pi @ p["B"] + g["C"].T @ P @ p["D"] + g["F"].T @ Pi @ p["G"]
             + (c["S"] + c["St"] + c["L"]).T)
    return FeedbackMatrices(Sigma0, Lambda0, Sigma1, Lambda1, alpha, Theta)


def riccati_rhs(c, P, Pi, phi):
    """Time derivatives (dP/dt, dPi/dt, dphi/dt) prescribed by (4.4)."""
    g, p = aggregates(c)
    fb = feedback_matrices(c, P, Pi, phi)
    dP = -(P @ c["A"] + c["A"].T @ P + c["C"].T @ P @ c["C"] + c["F"].T @ P @ c["F"]
           + c["Q"] - fb.Lambda0.T @ np.linalg.solve(fb.Sigma0, fb.Lambda0))
    dPi = -(Pi @ p["A"] + g["A"].T @ Pi + g["C"].T @ P @ p["C"] + g["F"].T @ Pi @ p["F"]
            + c["Q"] + c["Qt"] + 0.5 * c["M"]
            - fb.Theta @ np.linalg.solve(fb.Sigma1, fb.Lambda1))
    dphi = -(g["A"].T @ phi + Pi @ c["b"] + g["C"].T @ P @ c["sigma"]
             + g["F"].T @ Pi @ c["sigma0"] + c["q"]
             - fb.Theta @ np.linalg.solve(fb.Sigma1, fb.alpha))
    return dP, dPi, dphi


class RiccatiSolution:
    """Solution (P, Pi, phi) of (4.4), or a record of where it broke down."""

    def __init__(self, model: Model, dense=None, breakdown_time: Optional[float] = None,
                 reason: str = ""):
        self.model = model
        self.ok = dense is not None
        self.breakdown_time = breakdown_time
        self.reason = reason
        self._dense = dense

    def __call__(self, t: float):
        d = self.model.d
        y = self._dense(t)
        P = y[: d * d].reshape(d, d)
        Pi = y[d * d: 2 * d * d].reshape(d, d)
        phi = y[2 * d * d:]
        return 0.5 * (P + P.T), Pi, phi


def solve_riccati(model: Model, rtol: float = 1e-10, atol: float = 1e-12,
                  blow_up_bound: float = 1e6) -> RiccatiSolution:
    """Integrate (4.4) backward from T to 0.

    The integration stops, and ``ok`` is set to False, if an entry of
    (P, Pi, phi) exceeds ``blow_up_bound`` in absolute value or if the smallest
    singular value of Sigma_1 falls below 1/``blow_up_bound``. These are numerical
    safeguards. The coefficient conditions in Proposition 4.6 are checked
    analytically for the two examples in Section 6.
    """
    d = model.d
    cT = model.at(model.T)
    yT = np.concatenate([cT["H"].ravel(),
                         (cT["H"] + cT["Ht"] + 0.5 * cT["HM"]).ravel(),
                         cT["h"]])

    def unpack(y):
        return y[: d * d].reshape(d, d), y[d * d: 2 * d * d].reshape(d, d), y[2 * d * d:]

    def rhs(t, y):
        P, Pi, phi = unpack(y)
        dP, dPi, dphi = riccati_rhs(model.at(t), P, Pi, phi)
        return np.concatenate([dP.ravel(), dPi.ravel(), dphi])

    def bounded(t, y):
        return blow_up_bound - np.max(np.abs(y))

    def invertible(t, y):
        P, Pi, phi = unpack(y)
        Sigma1 = feedback_matrices(model.at(t), P, Pi, phi).Sigma1
        return np.linalg.svd(Sigma1, compute_uv=False).min() - 1.0 / blow_up_bound

    bounded.terminal = True
    invertible.terminal = True
    if invertible(model.T, yT) <= 0:
        return RiccatiSolution(model, breakdown_time=model.T,
                               reason="Sigma_1 is singular at the terminal time")
    try:
        result = solve_ivp(rhs, [model.T, 0.0], yT, method="DOP853", dense_output=True,
                           rtol=rtol, atol=atol, events=[bounded, invertible])
    except np.linalg.LinAlgError:
        return RiccatiSolution(model, breakdown_time=float("nan"),
                               reason="Sigma_0 or Sigma_1 became singular")
    if result.status != 0:
        reason = ("(P, Pi, phi) exceeded the bound" if len(result.t_events[0])
                  else "Sigma_1 lost invertibility" if len(result.t_events[1])
                  else result.message)
        return RiccatiSolution(model, breakdown_time=float(result.t[-1]), reason=reason)
    return RiccatiSolution(model, dense=result.sol)


@dataclass
class ClosedLoop:
    """Coefficients of the closed-loop mean and fluctuation dynamics (Appendix A)."""
    calA: np.ndarray
    beta: np.ndarray
    calF: np.ndarray
    gamma: np.ndarray
    Ahat: np.ndarray
    Chat: np.ndarray
    Fhat: np.ndarray
    calC: np.ndarray
    varsigma: np.ndarray


class Equilibrium:
    """Feedback gains in (4.14) of Theorem 4.7."""

    def __init__(self, model: Model, riccati: Optional[RiccatiSolution] = None, **kwargs):
        self.model = model
        self.riccati = riccati if riccati is not None else solve_riccati(model, **kwargs)
        self.ok = self.riccati.ok

    def matrices(self, t: float) -> FeedbackMatrices:
        P, Pi, phi = self.riccati(t)
        return feedback_matrices(self.model.at(t), P, Pi, phi)

    def gains(self, t: float):
        """Return (K0, K1, k1), called (Psi_0, Psi_1, psi) in Appendix A.

        In (4.14), v* = -K0 (X - mu) - K1 mu - k1. Here mu is the
        conditional group mean at equilibrium.
        """
        fb = self.matrices(t)
        K0 = np.linalg.solve(fb.Sigma0, fb.Lambda0)
        K1 = np.linalg.solve(fb.Sigma1, fb.Lambda1)
        k1 = np.linalg.solve(fb.Sigma1, fb.alpha)
        return K0, K1, k1

    def closed_loop(self, t: float) -> ClosedLoop:
        c = self.model.at(t)
        g, p = aggregates(c)
        K0, K1, k1 = self.gains(t)
        return ClosedLoop(
            calA=p["A"] - p["B"] @ K1, beta=c["b"] - p["B"] @ k1,
            calF=p["F"] - p["G"] @ K1, gamma=c["sigma0"] - p["G"] @ k1,
            Ahat=c["A"] - c["B"] @ K0, Chat=c["C"] - c["D"] @ K0, Fhat=c["F"] - c["G"] @ K0,
            calC=p["C"] - p["D"] @ K1, varsigma=c["sigma"] - p["D"] @ k1)

    def diagnostics(self, n: int = 201) -> Dict[str, np.ndarray]:
        """P, Pi, phi, the asymmetry of Pi and the singular values of Sigma_1 on a grid."""
        ts = np.linspace(0.0, self.model.T, n)
        P, Pi, phi, smin, smax, asym_pi, asym_s1, s0min = [], [], [], [], [], [], [], []
        for t in ts:
            p_, pi_, phi_ = self.riccati(t)
            fb = feedback_matrices(self.model.at(t), p_, pi_, phi_)
            sv = np.linalg.svd(fb.Sigma1, compute_uv=False)
            P.append(p_); Pi.append(pi_); phi.append(phi_)
            smin.append(sv.min()); smax.append(sv.max())
            asym_pi.append(np.linalg.norm(pi_ - pi_.T))
            asym_s1.append(np.linalg.norm(fb.Sigma1 - fb.Sigma1.T))
            s0min.append(np.linalg.eigvalsh(0.5 * (fb.Sigma0 + fb.Sigma0.T)).min())
        return dict(t=ts, P=np.array(P), Pi=np.array(Pi), phi=np.array(phi),
                    sigma1_min_singular=np.array(smin), sigma1_max_singular=np.array(smax),
                    pi_asymmetry=np.array(asym_pi), sigma1_asymmetry=np.array(asym_s1),
                    sigma0_min_eig=np.array(s0min))


# ---------------------------------------------------------------------------
# Appendix A: moment equations and equilibrium cost
# ---------------------------------------------------------------------------

def _running_components(c, K0, K1, k1, m, Smu, Shat) -> Dict[str, float]:
    """Expected running cost at equilibrium, split by coefficient of (2.4)."""
    M2 = Smu + np.outer(m, m)
    a = -K1 @ m - k1
    Eaa = K1 @ Smu @ K1.T + np.outer(a, a)
    Ema = -Smu @ K1.T + np.outer(m, a)          # E[mu (mu^v)^T]
    Evv = K0 @ Shat @ K0.T + Eaa                # E[v v^T]
    Exv = -Shat @ K0.T + Ema                    # E[X v^T]
    tr = np.trace
    return {
        "Q": tr(c["Q"] @ (Shat + M2)), "Qt": tr(c["Qt"] @ M2), "Qb": tr(c["Qb"] @ M2),
        "M": tr(c["M"] @ M2),
        "R": tr(c["R"] @ Evv), "Rt": tr(c["Rt"] @ Eaa), "Rb": tr(c["Rb"] @ Eaa),
        "N": tr(c["N"] @ Eaa),
        "S": 2 * tr(c["S"] @ Exv), "St": 2 * tr(c["St"] @ Ema), "Sb": 2 * tr(c["Sb"] @ Ema),
        "K": 2 * tr(c["K"] @ Ema), "L": 2 * tr(c["L"] @ Ema),
        "q": 2 * c["q"] @ m, "qb": 2 * c["qb"] @ m, "r": 2 * c["r"] @ a, "rb": 2 * c["rb"] @ a,
    }


def _terminal_components(c, m, Smu, Shat) -> Dict[str, float]:
    M2 = Smu + np.outer(m, m)
    tr = np.trace
    return {"H": tr(c["H"] @ (Shat + M2)), "Ht": tr(c["Ht"] @ M2), "Hb": tr(c["Hb"] @ M2),
            "HM": tr(c["HM"] @ M2), "h": 2 * c["h"] @ m, "hb": 2 * c["hb"] @ m}


def solve_moments(eq: Equilibrium, mean0, cov0=None, n: int = 201,
                  rtol: float = 1e-10, atol: float = 1e-12) -> Dict[str, np.ndarray]:
    """Equilibrium moments (A.1)-(A.2) and cost (A.3).

    Returns, on a uniform grid of ``n`` times,

    ``m``      E[mu_t], the expected group mean (= E[X_t]);
    ``a``      E[mu^v_t], the expected mean control;
    ``Smu``    V-tilde, the covariance of the group mean due to common noise;
    ``Shat``   V-hat, the expected covariance within the group;
    ``cost``   the equilibrium cost of the representative group;
    ``components``  the same cost split by coefficient of (2.4)-(2.5).
    """
    if not eq.ok:
        raise RuntimeError("the coefficient ODEs (4.4) were not solved on [0, T]")
    model = eq.model
    d = model.d
    mean0 = np.array(mean0, dtype=float).reshape(d)
    cov0 = np.zeros((d, d)) if cov0 is None else np.array(cov0, dtype=float).reshape(d, d)
    keys = list(_RUNNING)

    def unpack(y):
        return (y[:d], y[d: d + d * d].reshape(d, d),
                y[d + d * d: d + 2 * d * d].reshape(d, d))

    def rhs(t, y):
        m, Smu, Shat = unpack(y)
        cl = eq.closed_loop(t)
        K0, K1, k1 = eq.gains(t)
        dm = cl.calA @ m + cl.beta
        w = cl.calF @ m + cl.gamma
        dSmu = cl.calA @ Smu + Smu @ cl.calA.T + cl.calF @ Smu @ cl.calF.T + np.outer(w, w)
        u = cl.calC @ m + cl.varsigma
        dShat = (cl.Ahat @ Shat + Shat @ cl.Ahat.T + cl.Chat @ Shat @ cl.Chat.T
                 + cl.Fhat @ Shat @ cl.Fhat.T + cl.calC @ Smu @ cl.calC.T + np.outer(u, u))
        comp = _running_components(model.at(t), K0, K1, k1, m, Smu, Shat)
        return np.concatenate([dm, dSmu.ravel(), dShat.ravel(), [comp[k] for k in keys]])

    y0 = np.concatenate([mean0, np.zeros(d * d), cov0.ravel(), np.zeros(len(keys))])
    ts = np.linspace(0.0, model.T, n)
    sol = solve_ivp(rhs, [0.0, model.T], y0, method="DOP853", t_eval=ts, rtol=rtol, atol=atol)
    if sol.status != 0:
        raise RuntimeError("moment equations failed: " + sol.message)
    base = d + 2 * d * d
    m = sol.y[:d].T
    Smu = sol.y[d: d + d * d].T.reshape(-1, d, d)
    Shat = sol.y[d + d * d: base].T.reshape(-1, d, d)
    components = {k: float(sol.y[base + i, -1]) for i, k in enumerate(keys)}
    components.update({k: float(v) for k, v in
                       _terminal_components(model.at(model.T), m[-1], Smu[-1], Shat[-1]).items()})
    a = np.array([-(eq.gains(t)[1] @ mm) - eq.gains(t)[2] for t, mm in zip(ts, m)])
    return dict(t=ts, m=m, a=a, Smu=Smu, Shat=Shat, components=components,
                cost=float(sum(components.values())))


def analyze(model: Model, mean0, cov0=None, n: int = 201, rtol: float = 1e-10,
            atol: float = 1e-12) -> Dict[str, object]:
    """Solve (4.4) and (A.1)-(A.3) and report numerical diagnostics.

    The returned dictionary contains everything from ``solve_moments`` together
    with ``eq`` (the ``Equilibrium``), ``diag`` (see ``Equilibrium.diagnostics``),
    ``assumption1`` (see ``check_assumption1``) and ``sigma1_min_singular`` (the
    smallest singular value of Sigma_1 on the output grid). These samples
    alone cannot establish the uniform bound (4.6). On integration failure
    the result contains ``ok=False``, ``breakdown_time`` and ``reason``.
    """
    eq = Equilibrium(model, rtol=rtol, atol=atol)
    if not eq.ok:
        return dict(ok=False, breakdown_time=eq.riccati.breakdown_time,
                    reason=eq.riccati.reason)
    out = solve_moments(eq, mean0, cov0, n=n, rtol=rtol, atol=atol)
    diag = eq.diagnostics(n)
    out.update(ok=True, eq=eq, diag=diag, assumption1=check_assumption1(model),
               sigma1_min_singular=float(diag["sigma1_min_singular"].min()))
    return out


# ---------------------------------------------------------------------------
# Primitive costs (used by the Monte Carlo check; independent of the moments)
# ---------------------------------------------------------------------------

def _bil(left, matrix, right):
    """left^T matrix right, batched over leading axes."""
    return np.einsum("...i,ij,...j->...", left, matrix, right)


def running_cost(c, x, xt, xb, v, vt, vb):
    """The running cost (2.4), evaluated pointwise on batches of arguments."""
    return (_bil(x, c["Q"], x) + _bil(xt, c["Qt"], xt) + _bil(xb, c["Qb"], xb)
            + _bil(x, c["M"], xb)
            + _bil(v, c["R"], v) + _bil(vt, c["Rt"], vt) + _bil(vb, c["Rb"], vb)
            + _bil(v, c["N"], vb)
            + 2 * _bil(v, c["S"], x) + 2 * _bil(vt, c["St"], xt) + 2 * _bil(vb, c["Sb"], xb)
            + 2 * _bil(vt, c["K"], xb) + 2 * _bil(vb, c["L"], xt)
            + 2 * x @ c["q"] + 2 * xb @ c["qb"] + 2 * v @ c["r"] + 2 * vb @ c["rb"])


def terminal_cost(c, x, xt, xb):
    """The terminal cost (2.5), evaluated pointwise on batches of arguments."""
    return (_bil(x, c["H"], x) + _bil(xt, c["Ht"], xt) + _bil(xb, c["Hb"], xb)
            + _bil(x, c["HM"], xb) + 2 * x @ c["h"] + 2 * xb @ c["hb"])


# ---------------------------------------------------------------------------
# Unilateral deviations of one group (fixed population flow)
# ---------------------------------------------------------------------------

@dataclass
class Strategy:
    """Affine feedback  v = -L0 (X - X~) - L1 X~ - L2 mu - ell  for one group.

    Here X~ is the group's own conditional mean and mu is the population mean,
    which follows the mean SDE in Step 1 of Proposition 4.1 during a deviation.
    Each field is a callable ``t -> array``.
    """
    L0: Callable[[float], np.ndarray]
    L1: Callable[[float], np.ndarray]
    L2: Callable[[float], np.ndarray]
    ell: Callable[[float], np.ndarray]


def equilibrium_strategy(eq: Equilibrium, own_mean_weight: float = 1.0) -> Strategy:
    """The equilibrium control written as a ``Strategy``.

    The mean feedback K1 may be split between the group's own mean (weight
    ``own_mean_weight``) and the population mean; every split generates the same
    process when the whole group uses it.
    """
    w = own_mean_weight
    return Strategy(L0=lambda t: eq.gains(t)[0], L1=lambda t: w * eq.gains(t)[1],
                    L2=lambda t: (1 - w) * eq.gains(t)[1], ell=lambda t: eq.gains(t)[2])


def fixed_flow_cost(eq: Equilibrium, strategy: Strategy, mean0, cov0=None,
                    rtol: float = 1e-10, atol: float = 1e-12) -> float:
    """Cost of a group using ``strategy`` against the fixed equilibrium flow.

    The population mean mu follows the SDE in Step 1 of Proposition 4.1.
    Its mean control is -K1 mu - k1.  The group's own conditional mean X~ then solves a
    linear SDE driven by W0, so that Z = (X~, mu) and X - X~ have closed first
    and second moments.  The cost (2.4)-(2.5) is evaluated from those moments,
    with tilde arguments equal to the group's own means and bar arguments equal
    to the population means.
    """
    if not eq.ok:
        raise RuntimeError("the coefficient ODEs (4.4) were not solved on [0, T]")
    model = eq.model
    d, dv = model.d, model.dv
    mean0 = np.array(mean0, dtype=float).reshape(d)
    cov0 = np.zeros((d, d)) if cov0 is None else np.array(cov0, dtype=float).reshape(d, d)
    Ex = np.hstack([np.eye(d), np.zeros((d, d))])     # X~ = Ex Z
    Em = np.hstack([np.zeros((d, d)), np.eye(d)])     # mu = Em Z
    zero_d, zero_v = np.zeros(d), np.zeros(dv)

    def maps(t):
        c = model.at(t)
        g, p = aggregates(c)
        _, K1, k1 = eq.gains(t)
        L0, L1, L2, ell = strategy.L0(t), strategy.L1(t), strategy.L2(t), strategy.ell(t)
        Tv, tv = np.hstack([-L1, -L2]), -ell                    # group mean control
        Tb, tb = np.hstack([np.zeros((dv, d)), -K1]), -k1       # population mean control
        cl = eq.closed_loop(t)
        # dZ = (AA Z + bb) dt + (FF Z + ff) dW0
        AA = np.vstack([g["A"] @ Ex + c["Ab"] @ Em + g["B"] @ Tv + c["Bb"] @ Tb, cl.calA @ Em])
        bb = np.concatenate([c["b"] + g["B"] @ tv + c["Bb"] @ tb, cl.beta])
        FF = np.vstack([g["F"] @ Ex + c["Fb"] @ Em + g["G"] @ Tv + c["Gb"] @ Tb, cl.calF @ Em])
        ff = np.concatenate([c["sigma0"] + g["G"] @ tv + c["Gb"] @ tb, cl.gamma])
        # d(X - X~) = Ah (X - X~) dt + (Ch (X - X~) + CC Z + cc) dW + Fh (X - X~) dW0
        Ah, Ch, Fh = c["A"] - c["B"] @ L0, c["C"] - c["D"] @ L0, c["F"] - c["G"] @ L0
        CC = g["C"] @ Ex + c["Cb"] @ Em + g["D"] @ Tv + c["Db"] @ Tb
        cc = c["sigma"] + g["D"] @ tv + c["Db"] @ tb
        return c, L0, Tv, tv, Tb, tb, AA, bb, FF, ff, Ah, Ch, Fh, CC, cc

    def quad(left, matrix, right, mZ, M2Z):
        """E[(U Z + u)^T matrix (V Z + v)] for left = (U, u) and right = (V, v)."""
        (U, u), (V, v) = left, right
        return (np.trace(U.T @ matrix @ V @ M2Z) + u @ matrix @ V @ mZ
                + (U @ mZ) @ matrix @ v + u @ matrix @ v)

    def rate(t, mZ, SZ, Sh):
        c, L0, Tv, tv, Tb, tb = maps(t)[:6]
        M2Z = SZ + np.outer(mZ, mZ)
        xt, xb, vt, vb = (Ex, zero_d), (Em, zero_d), (Tv, tv), (Tb, tb)
        q = lambda left, matrix, right: quad(left, matrix, right, mZ, M2Z)
        value = (np.trace(c["Q"] @ Sh) + q(xt, c["Q"], xt) + q(xt, c["Qt"], xt)
                 + q(xb, c["Qb"], xb) + q(xt, c["M"], xb)
                 + np.trace(c["R"] @ L0 @ Sh @ L0.T) + q(vt, c["R"], vt) + q(vt, c["Rt"], vt)
                 + q(vb, c["Rb"], vb) + q(vt, c["N"], vb)
                 - 2 * np.trace(c["S"] @ Sh @ L0.T) + 2 * q(vt, c["S"], xt)
                 + 2 * q(vt, c["St"], xt) + 2 * q(vb, c["Sb"], xb)
                 + 2 * q(vt, c["K"], xb) + 2 * q(vb, c["L"], xt)
                 + 2 * c["q"] @ (Ex @ mZ) + 2 * c["qb"] @ (Em @ mZ)
                 + 2 * c["r"] @ (Tv @ mZ + tv) + 2 * c["rb"] @ (Tb @ mZ + tb))
        return value

    n2 = 2 * d

    def unpack(y):
        return (y[:n2], y[n2: n2 + n2 * n2].reshape(n2, n2),
                y[n2 + n2 * n2: n2 + n2 * n2 + d * d].reshape(d, d))

    def rhs(t, y):
        mZ, SZ, Sh = unpack(y)
        c, L0, Tv, tv, Tb, tb, AA, bb, FF, ff, Ah, Ch, Fh, CC, cc = maps(t)
        dmZ = AA @ mZ + bb
        w = FF @ mZ + ff
        dSZ = AA @ SZ + SZ @ AA.T + FF @ SZ @ FF.T + np.outer(w, w)
        u = CC @ mZ + cc
        dSh = (Ah @ Sh + Sh @ Ah.T + Ch @ Sh @ Ch.T + Fh @ Sh @ Fh.T
               + CC @ SZ @ CC.T + np.outer(u, u))
        return np.concatenate([dmZ, dSZ.ravel(), dSh.ravel(), [rate(t, mZ, SZ, Sh)]])

    y0 = np.concatenate([mean0, mean0, np.zeros(n2 * n2), cov0.ravel(), [0.0]])
    sol = solve_ivp(rhs, [0.0, model.T], y0, method="DOP853", rtol=rtol, atol=atol)
    if sol.status != 0:
        raise RuntimeError("deviation moment equations failed: " + sol.message)
    mZ, SZ, Sh = unpack(sol.y[:, -1])
    cT = model.at(model.T)
    M2Z = SZ + np.outer(mZ, mZ)
    xt, xb = (Ex, zero_d), (Em, zero_d)
    terminal = (np.trace(cT["H"] @ Sh) + quad(xt, cT["H"], xt, mZ, M2Z)
                + quad(xt, cT["Ht"], xt, mZ, M2Z) + quad(xb, cT["Hb"], xb, mZ, M2Z)
                + quad(xt, cT["HM"], xb, mZ, M2Z)
                + 2 * cT["h"] @ (Ex @ mZ) + 2 * cT["hb"] @ (Em @ mZ))
    return float(sol.y[-1, -1] + terminal)


def deviation_test(eq: Equilibrium, mean0, cov0=None, n_directions: int = 8, seed: int = 0,
                   step: float = 2e-3, large: float = 0.2,
                   own_mean_weight: float = 0.5) -> Dict[str, float]:
    """Numerical test of the equilibrium property within affine feedback strategies.

    One group perturbs all four ingredients of its feedback along
    ``n_directions`` random directions, modulated in time by cos(w t), while the
    population flow stays at its equilibrium.  Returned are

    ``max_abs_directional_derivative``  the largest directional derivative of the
        group's cost at the equilibrium strategy (central differences with one
        Richardson step); it vanishes at an equilibrium;
    ``min_second_difference``           the smallest second difference, which is
        positive when the equilibrium strategy is a strict local minimizer;
    ``min_cost_increase``               the smallest cost increase under the
        finite perturbation of size ``large``.
    """
    model = eq.model
    d, dv = model.d, model.dv
    base = equilibrium_strategy(eq, own_mean_weight=own_mean_weight)
    j_eq = fixed_flow_cost(eq, base, mean0, cov0)
    rng = np.random.default_rng(seed)
    slopes, seconds, increases = [], [], []
    for _ in range(n_directions):
        d0, d1, d2 = (rng.normal(size=(dv, d)) for _ in range(3))
        de = rng.normal(size=dv)
        w = rng.uniform(0.5, 3.0)

        def perturbed(eps, d0=d0, d1=d1, d2=d2, de=de, w=w):
            bump = lambda t: np.cos(w * t)
            return Strategy(L0=lambda t: base.L0(t) + eps * bump(t) * d0,
                            L1=lambda t: base.L1(t) + eps * bump(t) * d1,
                            L2=lambda t: base.L2(t) + eps * bump(t) * d2,
                            ell=lambda t: base.ell(t) + eps * bump(t) * de)

        jp, jm = (fixed_flow_cost(eq, perturbed(s), mean0, cov0) for s in (step, -step))
        jp2, jm2 = (fixed_flow_cost(eq, perturbed(s), mean0, cov0) for s in (step / 2, -step / 2))
        slopes.append((4 * (jp2 - jm2) / step - (jp - jm) / (2 * step)) / 3)
        seconds.append((jp - 2 * j_eq + jm) / step ** 2)
        increases.append(fixed_flow_cost(eq, perturbed(large), mean0, cov0) - j_eq)
    return dict(equilibrium_cost=j_eq,
                max_abs_directional_derivative=float(np.max(np.abs(slopes))),
                min_second_difference=float(np.min(seconds)),
                min_cost_increase=float(np.min(increases)))


# ---------------------------------------------------------------------------
# Monte Carlo simulation of the primitive model
# ---------------------------------------------------------------------------

def simulate_particles(eq: Equilibrium, mean0, cov0=None, strategy: Optional[Strategy] = None,
                       n_common: int = 2000, n_idio: int = 400, n_steps: int = 400,
                       seed: int = 0, keep_paths: int = 0) -> Dict[str, np.ndarray]:
    """Euler--Maruyama simulation of one group of ``n_idio`` agents.

    For each of ``n_common`` common-noise paths the population mean mu follows
    the mean SDE in Step 1 of Proposition 4.1. The agents of one group follow the
    primitive dynamics (2.1)-(2.3) with the group's *empirical* mean in the
    tilde slots.  The agents use ``strategy`` (default: the equilibrium
    control).  Nothing from the moment equations is used, so the output is an
    independent check of ``solve_moments`` and ``fixed_flow_cost``; it carries
    Monte Carlo error, time-discretization error of order 1/``n_steps`` and a
    finite-group error of order 1/``n_idio``.
    """
    model = eq.model
    d, dv, T = model.d, model.dv, model.T
    rng = np.random.default_rng(seed)
    strategy = strategy or equilibrium_strategy(eq)
    mean0 = np.array(mean0, dtype=float).reshape(d)
    cov0 = np.zeros((d, d)) if cov0 is None else np.array(cov0, dtype=float).reshape(d, d)
    dt = T / n_steps
    eigval, eigvec = np.linalg.eigh(0.5 * (cov0 + cov0.T))
    root = eigvec @ np.diag(np.sqrt(np.clip(eigval, 0.0, None)))   # Gaussian initial law
    X = mean0 + rng.standard_normal((n_common, n_idio, d)) @ root.T
    mu = np.tile(mean0, (n_common, 1))
    cost = np.zeros(n_common)
    paths = np.zeros((keep_paths, n_steps + 1, d))
    group_paths = np.zeros((keep_paths, n_steps + 1, d))
    if keep_paths:
        paths[:, 0], group_paths[:, 0] = mu[:keep_paths], X[:keep_paths].mean(axis=1)
    for step in range(n_steps):
        t = step * dt
        c = model.at(t)
        _, K1, k1 = eq.gains(t)
        cl = eq.closed_loop(t)
        L0, L1, L2, ell = strategy.L0(t), strategy.L1(t), strategy.L2(t), strategy.ell(t)
        Xt = X.mean(axis=1)                                   # empirical group mean
        vt = -Xt @ L1.T - mu @ L2.T - ell                     # group mean control
        vb = -mu @ K1.T - k1                                  # population mean control
        v = -(X - Xt[:, None, :]) @ L0.T + vt[:, None, :]
        xt_, xb_, vt_, vb_ = Xt[:, None, :], mu[:, None, :], vt[:, None, :], vb[:, None, :]
        cost += dt * running_cost(c, X, xt_, xb_, v, vt_, vb_).mean(axis=1)
        dW = np.sqrt(dt) * rng.standard_normal((n_common, n_idio, 1))
        dW0 = np.sqrt(dt) * rng.standard_normal((n_common, 1))
        drift = (X @ c["A"].T + xt_ @ c["At"].T + xb_ @ c["Ab"].T + v @ c["B"].T
                 + vt_ @ c["Bt"].T + vb_ @ c["Bb"].T + c["b"])
        vol = (X @ c["C"].T + xt_ @ c["Ct"].T + xb_ @ c["Cb"].T + v @ c["D"].T
               + vt_ @ c["Dt"].T + vb_ @ c["Db"].T + c["sigma"])
        vol0 = (X @ c["F"].T + xt_ @ c["Ft"].T + xb_ @ c["Fb"].T + v @ c["G"].T
                + vt_ @ c["Gt"].T + vb_ @ c["Gb"].T + c["sigma0"])
        X = X + drift * dt + vol * dW + vol0 * dW0[:, None, :]
        mu = mu + (mu @ cl.calA.T + cl.beta) * dt + (mu @ cl.calF.T + cl.gamma) * dW0
        if keep_paths:
            paths[:, step + 1], group_paths[:, step + 1] = mu[:keep_paths], X[:keep_paths].mean(axis=1)
    cT = model.at(T)
    Xt = X.mean(axis=1)
    cost += terminal_cost(cT, X, Xt[:, None, :], mu[:, None, :]).mean(axis=1)
    Xhat = X - Xt[:, None, :]
    shat_samples = np.einsum("cni,cnj->cij", Xhat, Xhat) / (n_idio - 1)

    def moments(sample):
        centered = sample - sample.mean(axis=0)
        outer = np.einsum("ci,cj->cij", centered, centered)
        return (sample.mean(axis=0), sample.std(axis=0, ddof=1) / np.sqrt(n_common),
                outer.sum(axis=0) / (n_common - 1),
                np.sqrt(np.var(outer, axis=0, ddof=1) / n_common))

    mean_mu, mean_mu_se, cov_mu, cov_mu_se = moments(mu)
    mean_group, mean_group_se, cov_group, cov_group_se = moments(Xt)
    gap = np.sum((Xt - mu) ** 2, axis=1)
    return dict(
        cost=float(cost.mean()), cost_se=float(cost.std(ddof=1) / np.sqrt(n_common)),
        # statistics of the group of agents (primitive dynamics, empirical means)
        mean_group=mean_group, mean_group_se=mean_group_se,
        cov_group=cov_group, cov_group_se=cov_group_se,
        shat=shat_samples.mean(axis=0),
        shat_se=shat_samples.std(axis=0, ddof=1) / np.sqrt(n_common),
        # mean squared distance between the group's empirical mean and the population mean
        group_minus_population_ms=float(gap.mean()),
        group_minus_population_ms_se=float(gap.std(ddof=1) / np.sqrt(n_common)),
        group_minus_population_rms=float(np.sqrt(gap.mean())),
        # statistics of the population mean, Euler scheme for the mean SDE
        mean_mu=mean_mu, mean_mu_se=mean_mu_se, cov_mu=cov_mu, cov_mu_se=cov_mu_se,
        population_paths=paths, group_paths=group_paths,
        t=np.linspace(0.0, T, n_steps + 1))


def compare_with_simulation(moments: Dict[str, np.ndarray], sim: Dict[str, np.ndarray],
                            n_idio: int) -> Dict[str, object]:
    """Compare ``solve_moments`` with ``simulate_particles`` at the terminal time.

    From the simulated agents: the cost, the dispersion within the group and
    the mean of the group's empirical mean.  From the simulated population
    flow: the mean and covariance of the Euler approximation.  Discrepancies are
    reported in units of the Monte Carlo standard error (``z``); they also
    contain the Euler bias and finite-group effects of order 1/``n_idio``.
    """
    mT, SmuT, ShatT = moments["m"][-1], moments["Smu"][-1], moments["Shat"][-1]
    z = lambda value, ref, se: float(np.max(np.abs(np.asarray(value) - ref) / se))
    out = dict(
        n_idio=n_idio,
        cost_ode=moments["cost"], cost_mc=sim["cost"], cost_se=sim["cost_se"],
        z_cost=abs(sim["cost"] - moments["cost"]) / sim["cost_se"],
        mean_ode=mT.tolist(),
        group_mean_mc=sim["mean_group"].tolist(), group_mean_se=sim["mean_group_se"].tolist(),
        z_group_mean=z(sim["mean_group"], mT, sim["mean_group_se"]),
        dispersion_ode=ShatT.tolist(), dispersion_mc=sim["shat"].tolist(),
        dispersion_se=sim["shat_se"].tolist(),
        z_dispersion=z(sim["shat"], ShatT, sim["shat_se"]),
        population_mean_mc=sim["mean_mu"].tolist(), population_mean_se=sim["mean_mu_se"].tolist(),
        z_population_mean=z(sim["mean_mu"], mT, sim["mean_mu_se"]),
        population_cov_ode=SmuT.tolist(), population_cov_mc=sim["cov_mu"].tolist(),
        population_cov_se=sim["cov_mu_se"].tolist(),
        z_population_cov=z(sim["cov_mu"], SmuT, sim["cov_mu_se"]),
        group_cov_mc=sim["cov_group"].tolist(),
        mean_gap_ms_mc=sim["group_minus_population_ms"])
    out["max_z"] = max(out[k] for k in ("z_cost", "z_group_mean", "z_dispersion",
                                        "z_population_mean", "z_population_cov"))
    return out


def group_consistency(eq: Equilibrium, mean0, cov0=None, sizes=(50, 200), n_common: int = 1000,
                      n_steps: int = 400, seed: int = 0) -> Dict[str, object]:
    """Consistency of the equilibrium, tested on groups of increasing size.

    For each group size n, the mean squared distance at time T between the
    empirical mean of a group of n agents using the equilibrium control and
    the population mean mu_T.  The equilibrium is consistent when this tends
    to zero as n grows; for independent-like agents the rate is 1/n, so
    multiplying n by k should divide the distance by about k.
    """
    gaps, errors = {}, {}
    for i, n in enumerate(sizes):
        sim = simulate_particles(eq, mean0, cov0, n_common=n_common, n_idio=n, n_steps=n_steps,
                                 seed=seed + i)
        gaps[str(n)] = sim["group_minus_population_ms"]
        errors[str(n)] = sim["group_minus_population_ms_se"]
    first, last = str(sizes[0]), str(sizes[-1])
    return dict(sizes=list(sizes), n_common=n_common, n_steps=n_steps,
                mean_squared_gap=gaps, standard_error=errors,
                size_ratio=sizes[-1] / sizes[0], gap_ratio=gaps[first] / gaps[last])


# ---------------------------------------------------------------------------
# Checks on the data
# ---------------------------------------------------------------------------

def check_assumption1(model: Model, n: int = 101) -> Dict[str, float]:
    """Smallest eigenvalues of the matrices in Assumption 1(i)-(ii) on a time grid.

    Assumption 1 holds (on the grid) when ``block_i``, ``block_ii``, ``H`` and
    ``H_plus_Ht`` are nonnegative and ``R`` and ``R_plus_Rt`` are positive.
    """
    out = dict(block_i=np.inf, R=np.inf, block_ii=np.inf, R_plus_Rt=np.inf)
    eig = lambda matrix: float(np.linalg.eigvalsh(0.5 * (matrix + matrix.T)).min())
    for t in np.linspace(0.0, model.T, n):
        c = model.at(t)
        out["block_i"] = min(out["block_i"], eig(np.block([[c["Q"], c["S"].T], [c["S"], c["R"]]])))
        out["R"] = min(out["R"], eig(c["R"]))
        Sm = c["S"] + c["St"]
        out["block_ii"] = min(out["block_ii"], eig(np.block([[c["Q"] + c["Qt"], Sm.T],
                                                             [Sm, c["R"] + c["Rt"]]])))
        out["R_plus_Rt"] = min(out["R_plus_Rt"], eig(c["R"] + c["Rt"]))
    cT = model.at(model.T)
    out["H"] = eig(cT["H"])
    out["H_plus_Ht"] = eig(cT["H"] + cT["Ht"])
    out["holds"] = bool(min(out["block_i"], out["block_ii"], out["H"], out["H_plus_Ht"]) > -1e-10
                        and min(out["R"], out["R_plus_Rt"]) > 0)
    return out


def diagonal_signature(model: Model, t: float) -> Dict[str, np.ndarray]:
    """What the model looks like when group and population means coincide.

    Two models with the same signature at every time describe the same system
    and the same cost along any symmetric profile; they differ only in which
    interactions a group internalizes.  Their equilibrium costs are then
    comparable.  Quadratic forms are recorded by their symmetric
    parts.
    """
    c = model.at(t)
    sym = lambda matrix: 0.5 * (matrix + matrix.T)
    sig = {name: c[name] for name in _DYN}
    sig.update({name + "_mean": c[name + "t"] + c[name + "b"] for name in _DYN})
    sig.update(b=c["b"], sigma=c["sigma"], sigma0=c["sigma0"])
    sig.update(Q=c["Q"], state_mean=sym(c["Qt"] + c["Qb"] + c["M"]),
               R=c["R"], control_mean=sym(c["Rt"] + c["Rb"] + c["N"]),
               S=c["S"], cross_mean=c["St"] + c["Sb"] + c["K"] + c["L"],
               q=c["q"] + c["qb"], r=c["r"] + c["rb"],
               H=c["H"], terminal_mean=sym(c["Ht"] + c["Hb"] + c["HM"]), h=c["h"] + c["hb"])
    return sig


def same_diagonal(model_a: Model, model_b: Model, n: int = 11, tol: float = 1e-12) -> bool:
    """True if the two models have the same diagonal signature on a time grid."""
    for t in np.linspace(0.0, min(model_a.T, model_b.T), n):
        sa, sb = diagonal_signature(model_a, t), diagonal_signature(model_b, t)
        if any(np.max(np.abs(sa[k] - sb[k])) > tol for k in sa):
            return False
    return model_a.T == model_b.T
