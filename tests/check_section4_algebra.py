"""Check the Section 4 coefficient identities against the Section 3 FBSDE.

Adjoints use one half of the cost derivatives, as in Graber's convention.
These are algebraic checks with noncommuting matrices, not ODE solvability
or stochastic convergence tests. Run from Journal_LQ_MFCG with:
python3 audits/check_section4_algebra.py --output audits/section4_algebra.json
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np


def act(matrix, rows):
    return rows @ matrix.T


def running_objective(c, x, v, bar_x, bar_v):
    """The unscaled group cost; terms depending only on fixed bars cancel."""
    mean_x, mean_v = x.mean(axis=0), v.mean(axis=0)
    individual = ((act(c["Q"], x)*x).sum(axis=1)+x@(c["M"]@bar_x)
                  +(act(c["R"], v)*v).sum(axis=1)+v@(c["N"]@bar_v)
                  +2*(act(c["S"], x)*v).sum(axis=1)+2*x@c["q"]+2*v@c["r"])
    group = (mean_x@c["Qt"]@mean_x+mean_v@c["Rt"]@mean_v
             +2*mean_v@c["St"]@mean_x+2*mean_v@c["K"]@bar_x
             +2*bar_v@c["L"]@mean_x)
    return float(individual.mean()+group)


def data(seed, d, k):
    rng = np.random.default_rng(seed)
    c = {}
    for name in ("A", "C", "F"):
        for suffix in ("", "t", "b"):
            c[name + suffix] = 0.2 * rng.normal(size=(d, d))
    for name in ("B", "D", "G"):
        for suffix in ("", "t", "b"):
            c[name + suffix] = 0.2 * rng.normal(size=(d, k))
    blocks = []
    for _ in range(2):
        block = rng.normal(size=(d + k, d + k))
        blocks.append(block.T @ block + np.eye(d + k))
    f, m = blocks
    c.update(Q=f[:d, :d], R=f[d:, d:], S=f[d:, :d])
    c.update(Qt=m[:d, :d] - c["Q"], Rt=m[d:, d:] - c["R"],
             St=m[d:, :d] - c["S"])
    for name, shape in (("M", (d, d)), ("N", (k, k)),
                        ("K", (k, d)), ("L", (k, d))):
        c[name] = 0.2 * rng.normal(size=shape)
    for name in ("b", "sigma", "sigma0", "q"):
        c[name] = 0.2 * rng.normal(size=d)
    c["r"] = 0.2 * rng.normal(size=k)
    p = rng.normal(size=(d, d))
    p = p.T @ p + np.eye(d)
    pi = np.eye(d) + 0.3 * rng.normal(size=(d, d))
    phi = rng.normal(size=d)
    return rng, c, p, pi, phi


def reduced(c, p, pi, phi):
    g = {name: c[name] + c[name + "t"] for name in "ABCDFG"}
    m = {name: g[name] + c[name + "b"] for name in "ABCDFG"}
    sigma0 = c["R"] + c["D"].T@p@c["D"] + c["G"].T@p@c["G"]
    lambda0 = c["B"].T@p + c["D"].T@p@c["C"] + c["G"].T@p@c["F"] + c["S"]
    sigma1 = c["R"]+c["Rt"] + 0.5*c["N"] + g["D"].T@p@m["D"] + g["G"].T@pi@m["G"]
    lambda1 = g["B"].T@pi + g["D"].T@p@m["C"] + g["G"].T@pi@m["F"] + c["S"]+c["St"]+c["K"]
    alpha = g["B"].T@phi + g["D"].T@p@c["sigma"] + g["G"].T@pi@c["sigma0"] + c["r"]
    left = pi@m["B"] + g["C"].T@p@m["D"] + g["F"].T@pi@m["G"] + (c["S"]+c["St"]+c["L"]).T
    p_dot = -(p@c["A"] + c["A"].T@p + c["C"].T@p@c["C"] + c["F"].T@p@c["F"] + c["Q"] - lambda0.T@np.linalg.solve(sigma0, lambda0))
    pi_dot = -(pi@m["A"] + g["A"].T@pi + g["C"].T@p@m["C"] + g["F"].T@pi@m["F"] + c["Q"]+c["Qt"]+0.5*c["M"] - left@np.linalg.solve(sigma1, lambda1))
    phi_dot = -(g["A"].T@phi + pi@c["b"] + g["C"].T@p@c["sigma"] + g["F"].T@pi@c["sigma0"] + c["q"] - left@np.linalg.solve(sigma1, alpha))
    return dict(g=g, m=m, sigma0=sigma0, sigma1=sigma1,
                lambda0=lambda0, lambda1=lambda1, alpha=alpha, left=left,
                p_dot=p_dot, pi_dot=pi_dot, phi_dot=phi_dot)


def corrected_graber_reference(c, p, pi, phi, mean, chi):
    """Graber (2016), (2.26), (2.27), (2.32), in his coefficient class.

    Our tilded coefficients are his barred coefficients. Restore G^T P G
    in Sigma_0 and the homogeneous phi terms in the affine terminal ODE.
    This translation does not call reduced(); Pi is symmetric in MFC.
    """
    asum, bsum = c["A"]+c["At"], c["B"]+c["Bt"]
    csum, dsum = c["C"]+c["Ct"], c["D"]+c["Dt"]
    fsum, gsum = c["F"]+c["Ft"], c["G"]+c["Gt"]
    qbar, rbar = 0.37*c["q"], -0.23*c["r"]
    q, r = c["q"]-qbar, c["r"]-rbar
    sigma0 = c["R"]+c["D"].T@p@c["D"]+c["G"].T@p@c["G"]
    sigma1 = c["R"]+c["Rt"]+dsum.T@p@dsum+gsum.T@pi@gsum
    lambda0 = c["B"].T@p+c["D"].T@p@c["C"]+c["G"].T@p@c["F"]+c["S"]
    lambda1 = bsum.T@pi+dsum.T@p@csum+gsum.T@pi@fsum+c["S"]+c["St"]
    left0 = p@c["B"]+c["C"].T@p@c["D"]+c["F"].T@p@c["G"]+c["S"].T
    left1 = pi@bsum+csum.T@p@dsum+fsum.T@pi@gsum+(c["S"]+c["St"]).T
    p_dot = -(c["A"].T@p+p@c["A"]+c["C"].T@p@c["C"]+c["F"].T@p@c["F"]
              +c["Q"]-left0@np.linalg.solve(sigma0, lambda0))
    pi_dot = -(asum.T@pi+pi@asum+csum.T@p@csum+fsum.T@pi@fsum
               +c["Q"]+c["Qt"]-left1@np.linalg.solve(sigma1, lambda1))
    phi_coefficient = asum.T-lambda1.T@np.linalg.solve(sigma1, bsum.T)
    phi_dot = -phi_coefficient@phi+lambda1.T@np.linalg.solve(sigma1, r+rbar)-(q+qbar)
    alpha = bsum.T@phi+r+rbar
    vhat = -act(np.linalg.solve(sigma0, lambda0), chi)
    mean_control = -np.linalg.solve(sigma1, lambda1@mean+alpha)
    # Nonzero sensitivities ensure these samples exercise both corrections.
    printed_sigma0 = c["R"]+c["D"].T@p@c["D"]
    volatility_correction = np.linalg.solve(sigma0, lambda0)-np.linalg.solve(printed_sigma0, lambda0)
    affine_correction = phi_coefficient@phi
    return dict(sigma0=sigma0, sigma1=sigma1, lambda0=lambda0, lambda1=lambda1,
                alpha=alpha, left=left1, p_dot=p_dot, pi_dot=pi_dot, phi_dot=phi_dot,
                vhat=vhat, mean_control=mean_control,
                volatility_correction=float(np.max(np.abs(volatility_correction))),
                affine_correction=float(np.max(np.abs(affine_correction))))


def check_unrestricted_identities(rng, c, p, pi, phi, mean, chi, r):
    """Check drift and stationarity before imposing feedback or the ODEs."""
    g, m = r["g"], r["m"]
    a = rng.normal(size=c["r"].shape)
    vhat = rng.normal(size=(len(chi), len(a)))
    vhat -= vhat.mean(axis=0)
    p_dot = rng.normal(size=p.shape)
    p_dot = (p_dot+p_dot.T)/2
    pi_dot = rng.normal(size=pi.shape)
    phi_dot = rng.normal(size=phi.shape)
    x, v = chi+mean, vhat+a
    y = act(p, chi)+pi@mean+phi
    z = act(p, act(c["C"], chi)+act(c["D"], vhat)+m["C"]@mean+m["D"]@a+c["sigma"])
    z0 = act(p, act(c["F"], chi)+act(c["G"], vhat))+pi@(m["F"]@mean+m["G"]@a+c["sigma0"])
    # The full Section 3 driver, without aggregate simplifications.
    ym, zm, z0m = y.mean(axis=0), z.mean(axis=0), z0.mean(axis=0)
    driver = (act(c["A"].T, y)+c["At"].T@ym+act(c["C"].T, z)+c["Ct"].T@zm
              +act(c["F"].T, z0)+c["Ft"].T@z0m+act(c["Q"], x)
              +(c["Qt"]+0.5*c["M"])@mean+act(c["S"].T, v)
              +(c["St"]+c["L"]).T@a+c["q"])
    # Compare the collected backward driver with its unexpanded Section 3 form.
    expanded_driver = (
        act(c["A"].T@p+c["C"].T@p@c["C"]+c["F"].T@p@c["F"]+c["Q"], chi)
        +act(c["C"].T@p@c["D"]+c["F"].T@p@c["G"]+c["S"].T, vhat)
        +(g["A"].T@pi+g["C"].T@p@m["C"]+g["F"].T@pi@m["F"]
          +c["Q"]+c["Qt"]+0.5*c["M"])@mean
        +(g["C"].T@p@m["D"]+g["F"].T@pi@m["G"]
          +(c["S"]+c["St"]+c["L"]).T)@a
        +g["A"].T@phi+g["C"].T@p@c["sigma"]+g["F"].T@pi@c["sigma0"]+c["q"])
    ito = (act(p_dot, chi)+act(p, act(c["A"], chi)+act(c["B"], vhat))
           +pi_dot@mean+pi@(m["A"]@mean+m["B"]@a+c["b"])+phi_dot)
    # The drift correction displayed in eq:s4-drift-matching.
    p_coefficient = p_dot+p@c["A"]+c["A"].T@p+c["C"].T@p@c["C"]+c["F"].T@p@c["F"]+c["Q"]
    pi_coefficient = pi_dot+pi@m["A"]+g["A"].T@pi+g["C"].T@p@m["C"]+g["F"].T@pi@m["F"]+c["Q"]+c["Qt"]+0.5*c["M"]
    correction = (act(p_coefficient, chi)+act(r["lambda0"].T, vhat)
                  +pi_coefficient@mean+r["left"]@a+phi_dot+g["A"].T@phi
                  +pi@c["b"]+g["C"].T@p@c["sigma"]+g["F"].T@pi@c["sigma0"]+c["q"])
    stationarity = (act(c["B"].T, y)+c["Bt"].T@ym+act(c["D"].T, z)+c["Dt"].T@zm
                    +act(c["G"].T, z0)+c["Gt"].T@z0m+act(c["R"], v)
                    +(c["Rt"]+0.5*c["N"])@a+act(c["S"], x)
                    +(c["St"]+c["K"])@mean+c["r"])
    split = (act(r["sigma0"], vhat)+act(r["lambda0"], chi)
             +r["sigma1"]@a+r["lambda1"]@mean+r["alpha"])
    # Check the half-gradient convention directly against the actual cost.
    # Symmetric differences are exact for this quadratic, with bars fixed.
    eta = rng.normal(size=x.shape)
    u = rng.normal(size=v.shape)
    cost_slope = (running_objective(c, x+eta, v+u, mean, a)
                  -running_objective(c, x-eta, v-u, mean, a))/2
    adjoint_linear = (act(c["A"].T, y)+c["At"].T@ym+act(c["C"].T, z)+c["Ct"].T@zm
                      +act(c["F"].T, z0)+c["Ft"].T@z0m)
    control_adjoint = (act(c["B"].T, y)+c["Bt"].T@ym+act(c["D"].T, z)+c["Dt"].T@zm
                       +act(c["G"].T, z0)+c["Gt"].T@z0m)
    predicted_slope = 2*np.mean(((driver-adjoint_linear)*eta).sum(axis=1)
                                +((stationarity-control_adjoint)*u).sum(axis=1))
    return dict(backward_driver_expansion=float(np.max(np.abs(driver-expanded_driver))),
                unrestricted_drift_identity=float(np.max(np.abs(ito+driver-correction))),
                unrestricted_stationarity_identity=float(np.max(np.abs(stationarity-split))),
                running_cost_normalization=abs(cost_slope-predicted_slope))


def check(seed, d, k):
    rng, c, p, pi, phi = data(seed, d, k)
    r = reduced(c, p, pi, phi)
    g, m = r["g"], r["m"]
    mean = rng.normal(size=d)
    chi = rng.normal(size=(9, d))
    chi -= chi.mean(axis=0)
    a = -np.linalg.solve(r["sigma1"], r["lambda1"]@mean+r["alpha"])
    vhat = -act(np.linalg.solve(r["sigma0"], r["lambda0"]), chi)
    x, v = chi+mean, vhat+a
    y = act(p, chi)+pi@mean+phi
    z = act(p, act(c["C"], chi)+act(c["D"], vhat)+m["C"]@mean+m["D"]@a+c["sigma"])
    z0 = act(p, act(c["F"], chi)+act(c["G"], vhat))+pi@(m["F"]@mean+m["G"]@a+c["sigma0"])
    ym, zm, z0m = y.mean(axis=0), z.mean(axis=0), z0.mean(axis=0)
    stationarity = (act(c["B"].T, y)+c["Bt"].T@ym+act(c["D"].T, z)+c["Dt"].T@zm
                    +act(c["G"].T, z0)+c["Gt"].T@z0m+act(c["R"], v)
                    +(c["Rt"]+0.5*c["N"])@a+act(c["S"], x)
                    +(c["St"]+c["K"])@mean+c["r"])
    driver = (act(c["A"].T, y)+c["At"].T@ym+act(c["C"].T, z)+c["Ct"].T@zm
              +act(c["F"].T, z0)+c["Ft"].T@z0m+act(c["Q"], x)
              +(c["Qt"]+0.5*c["M"])@mean+act(c["S"].T, v)
              +(c["St"]+c["L"]).T@a+c["q"])
    mean_drift = m["A"]@mean+m["B"]@a+c["b"]
    ito_drift = (act(r["p_dot"], chi)+act(p, act(c["A"], chi)+act(c["B"], vhat))
                 +r["pi_dot"]@mean+pi@mean_drift+r["phi_dot"])
    full_common = act(c["F"], chi)+act(c["G"], vhat)+m["F"]@mean+m["G"]@a+c["sigma0"]
    mean_common = m["F"]@mean+m["G"]@a+c["sigma0"]
    ito_common = act(p, full_common)+(pi-p)@mean_common
    hmat = p
    htilde = np.eye(d)/3
    hcross = 2*(pi-p-htilde)
    terminal = act(hmat, x)+(htilde+0.5*hcross)@mean+phi
    error = lambda value: float(np.max(np.abs(value)))
    errors = dict(stationarity=error(stationarity), adjoint_drift=error(ito_drift+driver),
                  common_diffusion=error(ito_common-z0), terminal_matching=error(terminal-y),
                  conditional_control=error(v.mean(axis=0)-a))
    errors.update(check_unrestricted_identities(rng, c, p, pi, phi, mean, chi, r))
    # The terminal adjoint is one half of the true terminal-cost gradient.
    eta_terminal = rng.normal(size=x.shape)
    def terminal_objective(rows):
        conditional_mean = rows.mean(axis=0)
        return float(((act(hmat, rows)*rows).sum(axis=1)+rows@(hcross@mean)
                      +2*rows@phi).mean()+conditional_mean@htilde@conditional_mean)
    terminal_slope = (terminal_objective(x+eta_terminal)-terminal_objective(x-eta_terminal))/2
    errors["terminal_cost_normalization"] = abs(terminal_slope-2*np.mean((y*eta_terminal).sum(axis=1)))
    # MFG: remove tilded coefficients, retaining external couplings K and L.
    mfg = {name: value.copy() for name, value in c.items()}
    for name in "ABCDFG":
        mfg[name+"t"].fill(0)
    for name in ("Qt", "Rt", "St"):
        mfg[name].fill(0)
    mf = reduced(mfg, p, pi, phi)
    pop = {name: mfg[name]+mfg[name+"b"] for name in "ABCDFG"}
    mf_sigma = mfg["R"]+0.5*mfg["N"]+mfg["D"].T@p@pop["D"]+mfg["G"].T@pi@pop["G"]
    mf_lambda = mfg["B"].T@pi+mfg["D"].T@p@pop["C"]+mfg["G"].T@pi@pop["F"]+mfg["S"]+mfg["K"]
    mf_theta = pi@pop["B"]+mfg["C"].T@p@pop["D"]+mfg["F"].T@pi@pop["G"]+(mfg["S"]+mfg["L"]).T
    mf_alpha = mfg["B"].T@phi+mfg["D"].T@p@mfg["sigma"]+mfg["G"].T@pi@mfg["sigma0"]+mfg["r"]
    mf_pi_dot = -(pi@pop["A"]+mfg["A"].T@pi+mfg["C"].T@p@pop["C"]+mfg["F"].T@pi@pop["F"]
                  +mfg["Q"]+0.5*mfg["M"]-mf_theta@np.linalg.solve(mf_sigma, mf_lambda))
    mf_phi_dot = -(mfg["A"].T@phi+pi@mfg["b"]+mfg["C"].T@p@mfg["sigma"]+mfg["F"].T@pi@mfg["sigma0"]
                   +mfg["q"]-mf_theta@np.linalg.solve(mf_sigma, mf_alpha))
    errors["mfg_mean_matrices"] = max(error(mf["sigma1"]-mf_sigma),
                                      error(mf["lambda1"]-mf_lambda), error(mf["left"]-mf_theta))
    errors["mfg_mean_riccati"] = error(mf["pi_dot"]-mf_pi_dot)
    errors["mfg_affine_equation"] = error(mf["phi_dot"]-mf_phi_dot)
    errors["mfg_fluctuation_unchanged"] = error(mf["p_dot"]-r["p_dot"])
    # MFC: remove external population dependence, retaining internal mean terms.
    mfc = {name: value.copy() for name, value in c.items()}
    for name in "ABCDFG":
        mfc[name+"b"].fill(0)
    for name in ("M", "N", "K", "L"):
        mfc[name].fill(0)
    pi_symmetric = pi.T@pi+np.eye(d)
    sym = reduced(mfc, p, pi_symmetric, phi)
    errors["mfc_left_transpose"] = error(sym["left"]-sym["lambda1"].T)
    errors["mfc_sigma_symmetry"] = error(sym["sigma1"]-sym["sigma1"].T)
    errors["mfc_riccati_symmetry"] = error(sym["pi_dot"]-sym["pi_dot"].T)
    # Check the actual displayed MFC matrices and mean equation, not only symmetry.
    own = {name: mfc[name]+mfc[name+"t"] for name in "ABCDFG"}
    mfc_sigma = (mfc["R"]+mfc["Rt"]+own["D"].T@p@own["D"]
                 +own["G"].T@pi_symmetric@own["G"])
    mfc_lambda = (own["B"].T@pi_symmetric+own["D"].T@p@own["C"]
                  +own["G"].T@pi_symmetric@own["F"]+mfc["S"]+mfc["St"])
    mfc_pi_dot = -(pi_symmetric@own["A"]+own["A"].T@pi_symmetric
                   +own["C"].T@p@own["C"]+own["F"].T@pi_symmetric@own["F"]
                   +mfc["Q"]+mfc["Qt"]-mfc_lambda.T@np.linalg.solve(mfc_sigma, mfc_lambda))
    errors["mfc_displayed_matrices"] = max(error(sym["sigma1"]-mfc_sigma),
                                           error(sym["lambda1"]-mfc_lambda))
    errors["mfc_displayed_mean_equation"] = error(sym["pi_dot"]-mfc_pi_dot)
    # With H=P_T and tilde H=Pi_T-H, the terminal adjoint also matches.
    mfc_h, mfc_htilde = p, pi_symmetric-p
    mfc_terminal = act(mfc_h, x)+mfc_htilde@mean+phi
    errors["mfc_displayed_terminal_condition"] = error(mfc_terminal-(act(p, chi)+pi_symmetric@mean+phi))
    # Graber has no affine dynamics or linear terminal cost. Keep phi nonzero
    # at the comparison time to test the missing homogeneous terms in its ODE.
    comparison = {name: value.copy() for name, value in mfc.items()}
    for name in ("b", "sigma", "sigma0"):
        comparison[name].fill(0)
    constructed = reduced(comparison, p, pi_symmetric, phi)
    reference = corrected_graber_reference(comparison, p, pi_symmetric, phi, mean, chi)
    errors["graber_corrected_matrices"] = max(error(constructed[name]-reference[name])
                                               for name in ("sigma0", "sigma1", "lambda0", "lambda1", "alpha", "left"))
    errors["graber_corrected_fluctuation_riccati"] = error(constructed["p_dot"]-reference["p_dot"])
    errors["graber_corrected_mean_riccati"] = error(constructed["pi_dot"]-reference["pi_dot"])
    errors["graber_corrected_affine_equation"] = error(constructed["phi_dot"]-reference["phi_dot"])
    errors["graber_corrected_feedback"] = max(
        error(-act(np.linalg.solve(constructed["sigma0"], constructed["lambda0"]), chi)-reference["vhat"]),
        error(-np.linalg.solve(constructed["sigma1"], constructed["lambda1"]@mean+constructed["alpha"])-reference["mean_control"]))
    assert reference["volatility_correction"] > 1e-8
    assert reference["affine_correction"] > 1e-8
    # With all mean interactions removed, the P and Pi equations coincide.
    lq = {name: value.copy() for name, value in c.items()}
    for name in "ABCDFG":
        lq[name+"t"].fill(0)
        lq[name+"b"].fill(0)
    for name in ("Qt", "Rt", "St", "M", "N", "K", "L"):
        lq[name].fill(0)
    plain = reduced(lq, p, p, phi)
    errors["ordinary_lq_riccati"] = error(plain["p_dot"]-plain["pi_dot"])
    assert max(errors.values()) < 1e-10, errors
    return dict(seed=seed, state_dimension=d, control_dimension=k,
                sigma1_condition_number=float(np.linalg.cond(r["sigma1"])),
                sigma1_asymmetry=error(r["sigma1"]-r["sigma1"].T), residuals=errors,
                graber_correction_sensitivity=dict(volatility=reference["volatility_correction"],
                                                    affine=reference["affine_correction"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = dict(scope="Algebraic FBSDE residual and special-case checks; no ODE existence claim",
                  adjoint_normalization="one half of the cost derivatives; objective unchanged",
                  reference_comparison="Graber (2016), (2.26), (2.27), (2.32), with Sigma_0 and affine-equation corrections",
                  python=platform.python_version(), numpy=np.__version__, tolerance=1e-10,
                  cases=[check(*case) for case in [(4111, 3, 2), (4112, 2, 3), (4113, 4, 2)]])
    rendered = json.dumps(result, indent=2)+"\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")
