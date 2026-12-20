"""Validation of ``lqmfcg.py``.

Run from the ``codes`` directory:

    python tests/run_checks.py            # all checks, about one minute
    python tests/run_checks.py --quick    # skip the Monte Carlo checks

Results are written to ``tests/validation.json``.  The checks are

1. the right-hand sides of (4.4) against the audited transcription in
   ``check_section4_algebra.py`` (a copy in ``tests/`` if present, otherwise
   ``Journal_LQ_MFCG/audits/``) on random data;
2. a scalar model with a closed-form solution (the trader model of
   Angiuli et al. 2023, Appendix B.2);
3. the three price-of-anarchy values reported in the conference paper
   (Cao et al. 2026), which were obtained there from the HJB--Fokker--Planck
   system;
4. the moment equations and the equilibrium cost against a Monte Carlo
   simulation of the primitive particle model (two-dimensional state,
   controlled volatility, common noise);
5. the fixed-flow deviation cost against the same simulator;
6. the equilibrium property itself: the cost of a group has a vanishing
   directional derivative at the equilibrium strategy and does not decrease
   along random perturbations of its feedback gains;
7. a model with time-dependent coefficients (the production model of
   Graber 2016, Section 4): his Riccati equation, and his result that the game
   has the same equilibrium as a control problem.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import lqmfcg as lq  # noqa: E402


def random_model(seed: int, d: int = 2, dv: int = 2, T: float = 1.0, scale: float = 0.25):
    """A random model satisfying Assumption 1, with every coefficient active."""
    rng = np.random.default_rng(seed)
    coeff = {}
    for name in ("A", "C", "F"):
        for suffix in ("", "t", "b"):
            coeff[name + suffix] = scale * rng.normal(size=(d, d))
    for name in ("B", "D", "G"):
        for suffix in ("", "t", "b"):
            coeff[name + suffix] = scale * rng.normal(size=(d, dv))
    coeff["B"] = coeff["B"] + np.eye(d, dv)
    blocks = []
    for _ in range(2):
        block = rng.normal(size=(d + dv, d + dv))
        blocks.append(0.3 * block.T @ block + np.eye(d + dv))
    first, mean = blocks
    coeff.update(Q=first[:d, :d], R=first[d:, d:], S=first[d:, :d])
    coeff.update(Qt=mean[:d, :d] - coeff["Q"], Rt=mean[d:, d:] - coeff["R"],
                 St=mean[d:, :d] - coeff["S"])
    for name, shape in (("M", (d, d)), ("N", (dv, dv)), ("K", (dv, d)), ("L", (dv, d)),
                        ("Sb", (dv, d))):
        coeff[name] = scale * rng.normal(size=shape)
    for name, shape in (("Qb", (d, d)), ("Rb", (dv, dv)), ("Hb", (d, d))):
        half = rng.normal(size=shape)
        coeff[name] = scale * half @ half.T
    for name in ("b", "sigma", "sigma0", "q", "qb", "h", "hb"):
        coeff[name] = scale * rng.normal(size=d)
    for name in ("r", "rb"):
        coeff[name] = scale * rng.normal(size=dv)
    half = rng.normal(size=(d, d))
    coeff["H"] = 0.3 * half @ half.T
    half = rng.normal(size=(d, d))
    coeff["Ht"] = 0.2 * half @ half.T
    coeff["HM"] = scale * rng.normal(size=(d, d))
    return lq.Model(d, dv, T, **coeff)


# -- 1 ----------------------------------------------------------------------

def check_against_audit():
    path = HERE / "check_section4_algebra.py"
    if not path.exists():
        path = HERE.parents[1] / "Journal_LQ_MFCG" / "audits" / "check_section4_algebra.py"
    if not path.exists():
        return dict(skipped=f"{path} not found")
    spec = importlib.util.spec_from_file_location("audit", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    worst = 0.0
    for seed, d, dv in ((1, 3, 2), (2, 2, 3), (3, 4, 2)):
        model = random_model(seed, d, dv)
        c = model.at(0.0)
        rng = np.random.default_rng(100 + seed)
        half = rng.normal(size=(d, d))
        P = half @ half.T + np.eye(d)
        Pi = np.eye(d) + 0.3 * rng.normal(size=(d, d))
        phi = rng.normal(size=d)
        ours = lq.riccati_rhs(c, P, Pi, phi)
        ref = audit.reduced(c, P, Pi, phi)
        fb = lq.feedback_matrices(c, P, Pi, phi)
        pairs = [(ours[0], ref["p_dot"]), (ours[1], ref["pi_dot"]), (ours[2], ref["phi_dot"]),
                 (fb.Sigma0, ref["sigma0"]), (fb.Sigma1, ref["sigma1"]),
                 (fb.Lambda0, ref["lambda0"]), (fb.Lambda1, ref["lambda1"]),
                 (fb.alpha, ref["alpha"]), (fb.Theta, ref["left"])]
        worst = max(worst, max(float(np.max(np.abs(x - y))) for x, y in pairs))
    return dict(max_abs_difference=worst, passed=worst < 1e-11)


# -- 2 ----------------------------------------------------------------------

def trader_model(c_alpha=1.0, c_X=0.75, c_h=1.25, c_g=1.0, sigma=0.75, T=1.0):
    """The LQ trader model of Angiuli et al. (2023), Section 5.2."""
    return lq.Model(1, 1, T, B=[[1.0]], sigma=[sigma], R=[[c_alpha / 2]], Qt=[[c_X / 2]],
                    L=[[-c_h / 2]], H=[[c_g / 2]])


def check_closed_form():
    c_alpha, c_X, c_h, c_g, T = 1.0, 0.75, 1.25, 1.0, 1.0
    eq = lq.Equilibrium(trader_model(c_alpha, c_X, c_h, c_g, T=T))
    diag = eq.diagnostics(201)
    t = diag["t"]
    eta = c_alpha * c_g / (c_alpha + c_g * (T - t))
    D = -c_h / (2 * c_alpha)
    root = np.sqrt(D * D + c_X / c_alpha)
    dp, dm = -D + root, -D - root
    E = np.exp((dp - dm) * (T - t))
    eta_bar = (-c_X * (E - 1) - c_g * (dp * E - dm)) / ((dm * E - dp) - c_g / c_alpha * (E - 1))
    err_P = float(np.max(np.abs(2 * diag["P"][:, 0, 0] - eta)))
    err_Pi = float(np.max(np.abs(2 * diag["Pi"][:, 0, 0] - eta_bar)))
    mom = lq.solve_moments(eq, [1.0], [[0.25]], n=201)
    dt = t[1] - t[0]
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (eta_bar[1:] + eta_bar[:-1]) * dt)])
    err_mean = float(np.max(np.abs(mom["m"][:, 0] - np.exp(-integral / c_alpha))))
    return dict(max_error_P=err_P, max_error_Pi=err_Pi, max_error_mean=err_mean,
                passed=max(err_P, err_Pi) < 1e-8 and err_mean < 1e-5)


# -- 3 ----------------------------------------------------------------------

def benchmark_model(lam1, lam2, c_alpha, k_alpha, k_x, sigma0=0.0, T=1.0):
    """dX = v dt + X dW + sigma0 dW0 with the two-pillar benchmark cost."""
    return lq.Model(
        1, 1, T, B=[[1.0]], C=[[1.0]], sigma0=[sigma0],
        Q=[[k_x / 2]], Qt=[[k_x * (lam1 ** 2 - lam1)]], Qb=[[k_x * (1 - lam1) ** 2]],
        M=[[k_x * (1 - lam1) * (2 * lam1 - 1)]],
        R=[[(c_alpha + k_alpha) / 2]], Rt=[[k_alpha * (lam2 ** 2 - lam2)]],
        Rb=[[k_alpha * (1 - lam2) ** 2]], N=[[k_alpha * (1 - lam2) * (2 * lam2 - 1)]])


def check_conference_values():
    def cost(model):
        return lq.solve_moments(lq.Equilibrium(model), [1.0])["cost"]
    exp1 = lambda lam: benchmark_model(lam, 1.0, 2.0, 0.0, 1.0)
    exp2 = lambda l1, l2: benchmark_model(l1, l2, 2.0, 3.0, 2.0)
    values = {"exp1_lambda0": cost(exp1(0.0)) / cost(exp1(1.0)),
              "exp2_corner00": cost(exp2(0.0, 0.0)) / cost(exp2(1.0, 1.0)),
              "exp2_corner10": cost(exp2(1.0, 0.0)) / cost(exp2(1.0, 1.0))}
    reported = {"exp1_lambda0": 1.081, "exp2_corner00": 1.007, "exp2_corner10": 1.16}
    return dict(computed=values, reported=reported,
                passed=all(abs(values[k] - reported[k]) < 6e-3 for k in values))


# -- 4, 5 -------------------------------------------------------------------

def check_monte_carlo():
    model = random_model(11, 2, 2, T=1.0, scale=0.2)
    eq = lq.Equilibrium(model)
    assert eq.ok and lq.check_assumption1(model)["holds"]
    mean0, cov0 = np.array([1.0, -0.5]), np.array([[0.3, 0.1], [0.1, 0.2]])
    mom = lq.solve_moments(eq, mean0, cov0)
    sim = lq.simulate_particles(eq, mean0, cov0, n_common=4000, n_idio=100, n_steps=200, seed=7)
    cmp = lq.compare_with_simulation(mom, sim, 100)
    out = {k: cmp[k] for k in ("cost_ode", "cost_mc", "cost_se", "z_cost", "z_group_mean",
                               "z_dispersion", "z_population_mean", "z_population_cov", "max_z")}
    consistency = lq.group_consistency(eq, mean0, cov0, sizes=(50, 200), n_common=1000,
                                       n_steps=200, seed=70)
    out["gap_ratio_when_group_is_4_times_larger"] = consistency["gap_ratio"]
    # a deviating group: scaled gains and a shifted offset
    eqs = lq.equilibrium_strategy(eq, own_mean_weight=0.6)
    deviation = lq.Strategy(L0=lambda t: 1.4 * eqs.L0(t), L1=lambda t: 0.5 * eqs.L1(t),
                            L2=lambda t: eqs.L2(t) + 0.2, ell=lambda t: eqs.ell(t) + 0.3)
    dev_ode = lq.fixed_flow_cost(eq, deviation, mean0, cov0)
    dev = lq.simulate_particles(eq, mean0, cov0, strategy=deviation, n_common=4000,
                                n_idio=100, n_steps=200, seed=8)
    out.update(deviation_cost_ode=dev_ode, deviation_cost_mc=dev["cost"],
               deviation_cost_se=dev["cost_se"],
               deviation_z=abs(dev["cost"] - dev_ode) / dev["cost_se"])
    # Monte Carlo error plus an O(dt) + O(1/n_idio) bias: accept 4 standard errors
    out["passed"] = bool(max(out["max_z"], out["deviation_z"]) < 4.0
                         and 3.0 < out["gap_ratio_when_group_is_4_times_larger"] < 5.5)
    return out


# -- 6 ----------------------------------------------------------------------

def check_equilibrium_property():
    results = {}
    for label, model in (("random_2d", random_model(11, 2, 2, T=1.0, scale=0.2)),
                         ("benchmark_game", benchmark_model(0.0, 0.0, 2.0, 3.0, 2.0, sigma0=0.5)),
                         ("benchmark_mixed", benchmark_model(0.6, 0.3, 2.0, 3.0, 2.0, sigma0=0.5))):
        eq = lq.Equilibrium(model)
        d, dv = model.d, model.dv
        mean0 = np.linspace(1.0, -0.5, d)
        cov0 = 0.2 * np.eye(d)
        test = lq.deviation_test(eq, mean0, cov0, n_directions=6, seed=5)
        results[label] = dict(cost_from_deviation_solver=test["equilibrium_cost"],
                              cost_from_moments=lq.solve_moments(eq, mean0, cov0)["cost"],
                              max_abs_slope=test["max_abs_directional_derivative"],
                              min_increase=min(test["min_cost_increase"],
                                               test["min_second_difference"]))
    passed = all(abs(r["cost_from_deviation_solver"] - r["cost_from_moments"]) < 1e-7
                 and r["max_abs_slope"] < 1e-7 and r["min_increase"] > 0 for r in results.values())
    results["passed"] = bool(passed)
    return results


# -- 7 ----------------------------------------------------------------------

def check_time_dependent_coefficients():
    """The production model of Graber (2016), Section 4, whose coefficients are discounted.

    dX = -v dt + nu X dW + nu0 X dW0,
    f = e^{-mu t} (v^2 + 2 beta v vbar - 2 alpha v),   g = e^{-mu T} x^2.

    Checked: (a) P satisfies the Riccati equation printed in his Section 4.1,
    p' + (nu^2 + nu0^2) p - e^{mu t} p^2 = 0; (b) his Proposition 3.3, that the
    game has the same equilibrium as the control problem with running cost
    e^{-mu t} (v^2 + beta vtilde^2 - 2 alpha v).
    """
    mu, nu, nu0, alpha, beta, T = 0.1, 0.2, 0.3, 0.5, 1.0, 2.0
    disc = lambda t: np.exp(-mu * t)
    common = dict(B=[[-1.0]], C=[[nu]], F=[[nu0]], R=lambda t: [[disc(t)]],
                  r=lambda t: [-alpha * disc(t)], H=[[disc(T)]])
    game = lq.Model(1, 1, T, N=lambda t: [[2 * beta * disc(t)]], **common)
    planner = lq.Model(1, 1, T, Rt=lambda t: [[beta * disc(t)]], **common)
    res_game = lq.analyze(game, [0.6], [[0.01]], n=2001)
    res_planner = lq.analyze(planner, [0.6], [[0.01]], n=2001)
    t, p = res_game["t"], res_game["diag"]["P"][:, 0, 0]
    residual = np.gradient(p, t) + (nu ** 2 + nu0 ** 2) * p - np.exp(mu * t) * p ** 2
    out = dict(max_riccati_residual=float(np.max(np.abs(residual[2:-2]))),
               max_mean_control_difference=float(np.max(np.abs(res_game["a"] - res_planner["a"]))),
               max_mean_state_difference=float(np.max(np.abs(res_game["m"] - res_planner["m"]))),
               max_group_mean_variance_difference=float(
                   np.max(np.abs(res_game["Smu"] - res_planner["Smu"]))))
    out["passed"] = bool(out["max_riccati_residual"] < 1e-5
                         and out["max_mean_control_difference"] < 1e-8
                         and out["max_mean_state_difference"] < 1e-8)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="skip the Monte Carlo checks")
    args = parser.parse_args()
    checks = [("rhs_against_audit", check_against_audit),
              ("closed_form_trader", check_closed_form),
              ("conference_values", check_conference_values),
              ("equilibrium_property", check_equilibrium_property),
              ("time_dependent_coefficients", check_time_dependent_coefficients)]
    if not args.quick:
        checks.append(("monte_carlo", check_monte_carlo))
    report = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    ok = True
    for name, func in checks:
        start = time.time()
        report[name] = func()
        if "skipped" in report[name]:
            print(f"SKIP  {name}  ({report[name]['skipped']})")
            continue
        passed = report[name]["passed"]
        ok = ok and passed
        print(f"{'PASS' if passed else 'FAIL'}  {name}  ({time.time() - start:.1f}s)")
        print("      " + json.dumps(report[name], default=float)[:600])
    (HERE / "validation.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    print("all executed checks passed" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
