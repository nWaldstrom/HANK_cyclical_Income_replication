"""
verify_all_props.py

Verify the propositions and corollaries stated in paper/main.tex and its
included section files against the primitive linearised system used in the
analytical part of the paper.

The checks are scalar/static analogues of the sequence-space expressions.
They are intentionally strict for exact identities and use explicit limit
tolerances for propositions stated as limits.
"""

from __future__ import annotations

import numpy as np


N = 2_000
EXACT_TOL = 1e-10
LIMIT_TOL = 1e-7
RNG = np.random.RandomState(42)


def solve_system(params: dict[str, float], shock_type: str) -> dict[str, float]:
    """Solve the primitive static system."""
    aL = params["alpha_L"]
    a = params["alpha"]
    kP = params["kappa_P"]
    kW = params["kappa_W"]
    phi = params["phi"]
    omega = params["omega"]
    W = params["W"]
    MZ = params["M_Z"]
    MPi = params["M_Pi"]
    MF = params.get("M_F", 0.0)
    Mtau = params.get("M_tau", MZ)
    iota = params.get("iota", 0.0)
    eta = params.get("eta", 1.0)
    alpha_star = params.get("alpha_star", a)

    dmu = params.get("d_mu", 0.0) if shock_type == "markup" else 0.0
    dpx = params.get("d_PX", 0.0) if shock_type == "costpush" else 0.0
    dtau = params.get("d_tau", 0.0) if shock_type == "tariff" else 0.0

    profit_y_coeff = 1.0 - (1.0 - omega) * (1.0 - aL)
    foreign_windfall = (1.0 - omega) * (1.0 - aL) / aL * dpx
    tariff_transfer = (1.0 / aL - (1.0 - a)) * dtau
    tariff_switching = a * eta * (1.0 + alpha_star / (1.0 - a)) * dtau

    A = np.zeros((10, 10))
    b = np.zeros(10)

    # Unknowns: dY, dP_H, dmc, dW_nom, dP, dw, dL, dPi, dZ, dC.
    A[0, 1] = 1.0
    A[0, 2] = -kP
    b[0] = kP * dmu

    A[1, 2] = 1.0
    A[1, 5] = -aL
    b[1] = (1.0 - aL) * (dpx + dtau)

    A[2, 3] = 1.0
    A[2, 5] = kW
    A[2, 6] = -kW * W / phi
    A[2, 4] = -iota * W

    A[3, 4] = 1.0
    A[3, 1] = -1.0
    b[3] = a / (1.0 - a) * dtau

    A[4, 5] = 1.0
    A[4, 3] = -1.0
    A[4, 4] = W

    A[5, 6] = 1.0
    A[5, 0] = -aL

    A[6, 7] = 1.0
    A[6, 0] = -profit_y_coeff
    A[6, 8] = 1.0
    b[6] = (
        -(1.0 - omega) * (1.0 - aL) / aL * dpx
        - ((1.0 - aL) + a / (1.0 - a)) / aL * dtau
    )

    A[7, 8] = 1.0
    A[7, 5] = -1.0
    A[7, 0] = -W * aL

    A[8, 0] = 1.0
    A[8, 9] = -(1.0 - a)
    b[8] = alpha_star * MF * foreign_windfall + tariff_switching

    A[9, 9] = 1.0
    A[9, 8] = -MZ
    A[9, 7] = -MPi
    b[9] = Mtau * tariff_transfer

    x = np.linalg.solve(A, b)
    names = ["dY", "dP_H", "dmc", "dW_nom", "dP", "dw", "dL", "dPi", "dZ", "dC"]
    return dict(zip(names, x))


def theta_mu(p: dict[str, float]) -> float:
    return p["W"] * p["kappa_P"] / (
        1.0 + p["kappa_W"] + p["alpha_L"] * p["W"] * p["kappa_P"]
    )


def theta_l(p: dict[str, float]) -> float:
    return p["W"] * p["alpha_L"] * p["kappa_W"] / p["phi"] / (
        1.0 + p["kappa_W"] + p["alpha_L"] * p["W"] * p["kappa_P"]
    )


def theta_mu_indexed(p: dict[str, float]) -> float:
    pass_through = (1.0 - p.get("iota", 0.0)) * p["kappa_P"]
    return p["W"] * pass_through / (
        1.0 + p["kappa_W"] + p["alpha_L"] * p["W"] * pass_through
    )


def theta_l_indexed(p: dict[str, float]) -> float:
    pass_through = (1.0 - p.get("iota", 0.0)) * p["kappa_P"]
    return p["W"] * p["alpha_L"] * p["kappa_W"] / p["phi"] / (
        1.0 + p["kappa_W"] + p["alpha_L"] * p["W"] * pass_through
    )


def multiplier(p: dict[str, float], theta_l_value: float | None = None) -> float:
    MZ = p["M_Z"]
    MPi = p["M_Pi"]
    a = p["alpha"]
    aL = p["alpha_L"]
    omega = p["omega"]
    mu = p["mu"]
    TL = theta_l(p) if theta_l_value is None else theta_l_value
    profit_y_coeff = 1.0 - (1.0 - omega) * (1.0 - aL)
    denom = (
        1.0 / (1.0 - a)
        - MZ * profit_y_coeff
        - (MZ - MPi) * (TL - (mu - 1.0) / mu - omega * (1.0 - aL))
    )
    return 1.0 / denom


def random_params(rng: np.random.RandomState) -> dict[str, float]:
    aL = rng.uniform(0.4, 0.85)
    mu = rng.uniform(1.1, 1.4)
    W = (1.0 / mu - (1.0 - aL)) / aL
    if W <= 0.01:
        aL = 0.7
        mu = 1.2
        W = (1.0 / mu - (1.0 - aL)) / aL

    a = rng.uniform(0.05, 0.4)
    return {
        "alpha_L": aL,
        "alpha": a,
        "alpha_star": rng.uniform(0.05, 0.4),
        "kappa_P": rng.uniform(0.01, 0.5),
        "kappa_W": rng.uniform(0.01, 0.5),
        "phi": rng.uniform(0.3, 3.0),
        "mu": mu,
        "omega": rng.uniform(0.01, 0.99),
        "M_Z": rng.uniform(0.3, 0.8),
        "M_Pi": rng.uniform(0.01, 0.25),
        "M_F": rng.uniform(0.05, 0.6),
        "M_tau": rng.uniform(0.2, 0.9),
        "W": W,
        "d_mu": rng.uniform(-0.3, 0.3),
        "d_PX": rng.uniform(0.1, 2.0),
        "d_tau": rng.uniform(0.01, 0.3),
        "iota": 0.0,
        "eta": rng.uniform(0.5, 2.0),
    }


def add(checks: dict[str, list[float]], name: str, err: float) -> None:
    checks.setdefault(name, []).append(float(abs(err)))


def random_colsum_matrix(n: int) -> np.ndarray:
    """Return a non-negative matrix with ones' M = ones'."""
    M = RNG.uniform(0.0, 1.0, size=(n, n))
    return M / M.sum(axis=0, keepdims=True)


def markup_npv_residual(p: dict[str, float]) -> float:
    n = 8
    q = np.ones(n)
    pi = RNG.normal(size=n)
    MZ = random_colsum_matrix(n)
    MPi = random_colsum_matrix(n)
    a = p["alpha"]
    coeff = 1.0 - (1.0 - p["omega"]) * (1.0 - p["alpha_L"])
    y = np.linalg.solve(np.eye(n) / (1.0 - a) - coeff * MZ, -(MZ - MPi) @ pi)
    return q @ y


def costpush_npv_residual(p: dict[str, float]) -> float:
    n = 8
    q = np.ones(n)
    px = RNG.uniform(0.01, 0.3, size=n)
    pi = RNG.normal(size=n)
    MZ = random_colsum_matrix(n)
    MPi = random_colsum_matrix(n)
    MF = random_colsum_matrix(n)

    a = p["alpha"]
    aL = p["alpha_L"]
    omega = p["omega"]
    alpha_star = p["alpha_star"]
    coeff = 1.0 - (1.0 - omega) * (1.0 - aL)
    direct = (1.0 - omega) * (1.0 - aL) / aL * (MZ - alpha_star / (1.0 - a) * MF) @ px
    y = np.linalg.solve(
        np.eye(n) / (1.0 - a) - coeff * MZ,
        -(MZ - MPi) @ pi - direct,
    )
    predicted = (
        -((1.0 - omega) * (1.0 - aL) / aL)
        / (1.0 / (1.0 - a) - coeff)
        * q
        @ (np.eye(n) - alpha_star / (1.0 - a) * MF)
        @ px
    )
    return q @ y - predicted


def run_checks() -> tuple[dict[str, list[float]], dict[str, float]]:
    checks: dict[str, list[float]] = {}
    tolerances: dict[str, float] = {}

    for _ in range(N):
        p = random_params(RNG)
        a = p["alpha"]
        aL = p["alpha_L"]
        omega = p["omega"]
        dpx = p["d_PX"]
        dtau = p["d_tau"]
        coeff = 1.0 - (1.0 - omega) * (1.0 - aL)

        sol_mu = solve_system(p, "markup")
        lhs = sol_mu["dY"] / (1.0 - a)
        rhs = coeff * p["M_Z"] * sol_mu["dY"] - (p["M_Z"] - p["M_Pi"]) * sol_mu["dPi"]
        add(checks, "prop:Y_resp1", lhs - rhs)

        p_eq = dict(p)
        p_eq["M_Pi"] = p_eq["M_Z"]
        add(checks, "coro:zero_Y", solve_system(p_eq, "markup")["dY"])
        add(checks, "coro:npv_markup", markup_npv_residual(p))

        Tm = theta_mu(p)
        TL = theta_l(p)
        M = multiplier(p)
        dY_prop2 = -M * (p["M_Z"] - p["M_Pi"]) * Tm * p["d_mu"]
        add(checks, "prop:Y_resp2", dY_prop2 - sol_mu["dY"])
        add(checks, "def:markup_dw_decomposition", sol_mu["dw"] - (-Tm * p["d_mu"] + TL * sol_mu["dY"]))

        p_rigid_p = dict(p)
        p_rigid_p["kappa_P"] = 1e-12
        add(checks, "prop:flexPW_kappaP_to_0", solve_system(p_rigid_p, "markup")["dY"])
        tolerances["prop:flexPW_kappaP_to_0"] = LIMIT_TOL

        p_flex_p = dict(p)
        p_flex_p["kappa_P"] = 1e10
        sol_flex_p = solve_system(p_flex_p, "markup")
        M_flex_p = multiplier(p_flex_p, theta_l_value=0.0)
        dY_flex_p = -M_flex_p * (p["M_Z"] - p["M_Pi"]) * (1.0 / aL) * p["d_mu"]
        add(checks, "prop:flexPW_kappaP_to_inf", sol_flex_p["dY"] - dY_flex_p)
        tolerances["prop:flexPW_kappaP_to_inf"] = LIMIT_TOL

        p_flex_w = dict(p)
        p_flex_w["kappa_W"] = 1e10
        add(checks, "prop:flexPW_kappaW_to_inf", solve_system(p_flex_w, "markup")["dY"])
        tolerances["prop:flexPW_kappaW_to_inf"] = LIMIT_TOL

        sol_cp = solve_system(p, "costpush")
        foreign_term = (
            (1.0 - omega)
            * (1.0 - aL)
            / aL
            * (p["M_Z"] - p["alpha_star"] / (1.0 - a) * p["M_F"])
            * dpx
        )
        lhs_cp = sol_cp["dY"] / (1.0 - a)
        rhs_cp = coeff * p["M_Z"] * sol_cp["dY"] - (p["M_Z"] - p["M_Pi"]) * sol_cp["dPi"] - foreign_term
        add(checks, "prop:Y_resp1_cost", lhs_cp - rhs_cp)
        add(checks, "prop:Y_resp1_cost_MF_nonzero", lhs_cp - rhs_cp)

        p_rank = dict(p)
        p_rank["M_Pi"] = p_rank["M_Z"]
        sol_rank = solve_system(p_rank, "costpush")
        denom = 1.0 - (1.0 - a) * coeff * p["M_Z"]
        dY_rank = (
            -(1.0 - a)
            * (1.0 - omega)
            * (1.0 - aL)
            / aL
            * (p["M_Z"] - p["alpha_star"] / (1.0 - a) * p["M_F"])
            / denom
            * dpx
        )
        add(checks, "coro:RANK_equiv_costpush", sol_rank["dY"] - dY_rank)
        add(checks, "coro:RANK_equiv_costpush_MF_nonzero", sol_rank["dY"] - dY_rank)

        dY_cp = (
            -M * (p["M_Z"] - p["M_Pi"]) * (1.0 - aL) * Tm * dpx
            - M
            * (p["M_Pi"] - p["alpha_star"] / (1.0 - a) * p["M_F"])
            * (1.0 - omega)
            * (1.0 - aL)
            / aL
            * dpx
        )
        add(checks, "prop:Y_resp2_cost", dY_cp - sol_cp["dY"])
        add(checks, "prop:Y_resp2_cost_MF_nonzero", dY_cp - sol_cp["dY"])
        add(checks, "coro:npv_cost", costpush_npv_residual(p))
        add(checks, "coro:npv_cost_MF_nonzero", costpush_npv_residual(p))

        p_mu_equiv = dict(p)
        p_mu_equiv["omega"] = 1.0
        p_mu_equiv["d_mu"] = (1.0 - aL) * dpx
        p_cp_equiv = dict(p)
        p_cp_equiv["omega"] = 1.0
        add(
            checks,
            "prop:markup_px_equiv",
            solve_system(p_mu_equiv, "markup")["dY"] - solve_system(p_cp_equiv, "costpush")["dY"],
        )

        p_tau = dict(p)
        p_tau["omega"] = 0.0
        sol_tau = solve_system(p_tau, "tariff")
        Tm_tau = theta_mu(p_tau)
        M_tau_mult = multiplier(p_tau)
        dY_tau = (
            -M_tau_mult
            * (p_tau["M_Z"] - p_tau["M_Pi"])
            * Tm_tau
            * (p_tau["alpha"] / ((1.0 - p_tau["alpha"]) * p_tau["kappa_P"]) + (1.0 - aL))
            * dtau
            + M_tau_mult
            * (1.0 - aL * (1.0 - p_tau["alpha"]))
            / aL
            * (p_tau["M_tau"] - p_tau["M_Pi"] / (1.0 - p_tau["alpha"]))
            * dtau
            + M_tau_mult
            * p_tau["alpha"]
            / (1.0 - p_tau["alpha"])
            * p_tau["eta"]
            * (1.0 + p_tau["alpha_star"] / (1.0 - p_tau["alpha"]))
            * dtau
        )
        add(checks, "prop:dY_tariff", dY_tau - sol_tau["dY"])

        p_tau_npv = dict(p_tau)
        p_tau_npv["M_Pi"] = 1.0
        p_tau_npv["M_Z"] = 1.0
        p_tau_npv["M_tau"] = 1.0
        sol_tau_npv = solve_system(p_tau_npv, "tariff")
        denominator = 1.0 + (1.0 - p_tau_npv["alpha"]) / p_tau_npv["alpha"] * (
            1.0 - p_tau_npv["omega"]
        ) * (1.0 - aL)
        predicted_tau_npv = (
            (
                p_tau_npv["eta"] * (1.0 + p_tau_npv["alpha_star"] / (1.0 - p_tau_npv["alpha"]))
                - (1.0 - aL * (1.0 - p_tau_npv["alpha"])) / aL
            )
            / denominator
            * dtau
        )
        add(checks, "coro:npv_tariff", sol_tau_npv["dY"] - predicted_tau_npv)

        p_wi = dict(p)
        p_wi["omega"] = 1.0
        p_wi["iota"] = RNG.uniform(0.1, 0.9)
        sol_wi = solve_system(p_wi, "markup")
        Tm_wi = theta_mu_indexed(p_wi)
        TL_wi = theta_l_indexed(p_wi)
        M_wi = multiplier(p_wi, theta_l_value=TL_wi)
        dY_wi = -M_wi * (p_wi["M_Z"] - p_wi["M_Pi"]) * Tm_wi * p_wi["d_mu"]
        add(checks, "prop:Y_resp2_wageindex", dY_wi - sol_wi["dY"])

        p_full_index = dict(p_wi)
        p_full_index["iota"] = 1.0
        add(checks, "prop:Y_resp2_wageindex_iota_1", solve_system(p_full_index, "markup")["dY"])

    return checks, tolerances


def main() -> int:
    checks, tolerances = run_checks()

    print("=" * 78)
    print(f"PAPER PROPOSITION/COROLLARY VERIFICATION ({N} random parameter draws)")
    print("=" * 78)

    all_pass = True
    for name in sorted(checks):
        max_err = max(checks[name])
        tol = tolerances.get(name, EXACT_TOL)
        ok = max_err < tol
        all_pass = all_pass and ok
        tag = "PASS" if ok else "FAIL"
        print(f"  {name:36s}: max_err = {max_err:.2e}  tol = {tol:.0e}  [{tag}]")

    print("=" * 78)
    if all_pass:
        print("ALL PAPER PROPOSITIONS AND COROLLARIES PASS")
        return 0

    print("FAILED CHECKS")
    for name in sorted(checks):
        max_err = max(checks[name])
        tol = tolerances.get(name, EXACT_TOL)
        if max_err >= tol:
            print(f"  {name}: max_err = {max_err:.6e}, tol = {tol:.6e}")
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
