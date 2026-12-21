"""Sequence-space implementation used by ``main.ipynb``.

The model uses inflation rates as unknowns and constructs price levels,
exchange rates, wages, taxes, and debt recursively inside ``td_path``. In the
sequence-space implementation, these recursive levels are additional unknowns
with their laws of motion as residual targets.
"""

from __future__ import annotations

import copy
import hashlib
import pickle
import warnings
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import sequence_jacobian as sj
from sequence_jacobian import grids, misc, interpolate

AGGREGATE_SHOCK_PERSISTENCE = 0.85


X0_HA_MAIN = np.array(
    [
        1.00000000e-04,
        8.54688425e-01,
        1.00000000e00,
        2.50000000e-01,
        1.17001702e00,
        4.20000001e-01,
        8.04997164e-01,
        8.55256966e00,
    ]
)

X0_RA_MAIN = np.array(
    [
        1.00000000e-03,
        7.70687294e-01,
        1.00000000e00,
        2.50000000e-01,
        1.29754313e00,
        5.47245570e-01,
        7.83742812e-01,
        9.6,
    ]
)

_HOUSEHOLD_CALIBRATION_CACHE = {}
_DEFAULT_SS_CACHE = {}
_HOUSEHOLD_JACOBIAN_CACHE = OrderedDict()
_HOUSEHOLD_JACOBIAN_CACHE_SIZE = 2
_GE_FACTOR_CACHE = {}


def clear_ge_factorization_cache():
    """Release the optional cached GE LU factorization."""
    _GE_FACTOR_CACHE.clear()


# Inputs and internal steady-state objects used by the remapped HA block.
# Macro parameters are deliberately excluded so shock and policy variants can
# share the same Jacobian when the household problem is unchanged.
_HOUSEHOLD_JACOBIAN_STATE = (
    "a_grid", "e_grid", "pi_e", "Pi", "div_rule", "tax_rule",
    "ra", "ra_debt", "Z_hh", "Div_hh", "Tax", "LT", "beta", "eis",
    "a", "c", "D", "Dbeg", "Va", "alpha_share", "c_home", "c_foreign",
    "A", "C", "C_HOME", "C_FOREIGN",
)


def _cached_household_jacobian(ss, T):
    digest = hashlib.blake2b(digest_size=20)
    digest.update(str(int(T)).encode())
    for name in _HOUSEHOLD_JACOBIAN_STATE:
        if name not in ss:
            raise KeyError(f"Missing household steady-state value: {name}")
        value = np.asarray(ss[name])
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    key = digest.digest()
    if key in _HOUSEHOLD_JACOBIAN_CACHE:
        _HOUSEHOLD_JACOBIAN_CACHE.move_to_end(key)
        return _HOUSEHOLD_JACOBIAN_CACHE[key]
    jacobian = household.jacobian(
        sj.SteadyStateDict(ss),
        inputs=["ra", "ra_debt", "Z_hh", "Div_hh", "Tax", "LT"],
        outputs=list(household.outputs),
        T=T,
    )
    _HOUSEHOLD_JACOBIAN_CACHE[key] = {household.name: jacobian}
    if len(_HOUSEHOLD_JACOBIAN_CACHE) > _HOUSEHOLD_JACOBIAN_CACHE_SIZE:
        _HOUSEHOLD_JACOBIAN_CACHE.popitem(last=False)
    return _HOUSEHOLD_JACOBIAN_CACHE[key]


class DefaultNamespace(SimpleNamespace):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        value = np.array([0.0])
        setattr(self, name, value)
        return value


def _scalar(x):
    return float(np.asarray(x).reshape(-1)[0])


def _cache_float(value):
    return None if value is None else round(float(value), 12)


def nonlinspace(lo, hi, n, phi):
    x = np.empty(n)
    x[0] = lo
    for i in range(1, n):
        x[i] = x[i - 1] + (hi - x[i - 1]) / (n - i) ** phi
    return x


def _permanent_income_grid(
    perm_var_share,
    total_log_income_var,
    n_perm=3,
    probs=None,
    persistence=0.999999,
):
    if int(n_perm) != 3:
        raise ValueError("Only a three-point permanent-income grid is supported.")
    probs = np.array([0.25, 0.5, 0.25] if probs is None else probs, dtype=float)
    if probs.shape != (3,) or np.any(probs <= 0.0):
        raise ValueError("Permanent-income probabilities must be three positive values.")
    probs = probs / np.sum(probs)

    perm_var = float(perm_var_share) * float(total_log_income_var)
    high_log_gap = np.sqrt(perm_var / (2.0 * probs[0])) if perm_var > 0.0 else 0.0
    log_grid = np.array([-high_log_gap, 0.0, high_log_gap])
    level_grid = np.exp(log_grid)
    level_grid = level_grid / np.sum(probs * level_grid)

    persistence = float(np.clip(persistence, 0.0, 1.0))
    Pi_perm = persistence * np.eye(3) + (1.0 - persistence) * probs[np.newaxis, :]
    return level_grid, probs, Pi_perm


def _income_components(
    e_grid,
    pi_e,
    div_rule,
    tax_rule,
    r,
    ra_debt,
    Z,
    Div,
    Tax,
    LT,
):
    div = Div * div_rule / np.sum(pi_e * div_rule)
    tax = Tax * tax_rule / np.sum(pi_e[:, np.newaxis] * tax_rule)
    labor_inc = Z * e_grid / np.sum(pi_e * e_grid)
    return (labor_inc + div + LT)[:, np.newaxis] - tax


def hh_init(
    a_grid,
    e_grid,
    pi_e,
    div_rule,
    tax_rule,
    r,
    ra_debt,
    Z,
    Div,
    Tax,
    LT,
    eis,
):
    r_full = np.where(a_grid < 0.0, ra_debt, r)
    inc = _income_components(
        e_grid,
        pi_e,
        div_rule,
        tax_rule,
        r,
        ra_debt,
        Z,
        Div,
        Tax,
        LT,
    )
    coh = (1.0 + r_full)[np.newaxis, :] * a_grid[np.newaxis, :] + inc
    coh = np.maximum(coh, 1e-12)
    Va = (1.0 + r_full)[np.newaxis, :] * (0.1 * coh) ** (-1.0 / eis)
    return Va


def import_split(c, alpha_share):
    """Split total consumption into home and foreign goods at fixed shares.

    Shares can vary across idiosyncratic states. They do not enter the Euler
    equation: every household still faces the common CPI. At the symmetric
    steady state this matches CES expenditure shares. Relative-price switching
    is applied to the aggregates in ``demand_and_markets``.
    """
    c_home = (1.0 - alpha_share) * c
    c_foreign = alpha_share * c
    return c_home, c_foreign


@sj.het(
    exogenous="Pi",
    policy="a",
    backward="Va",
    backward_init=hh_init,
    hetoutputs=[import_split],
)
def hank_household(
    Va_p,
    a_grid,
    e_grid,
    pi_e,
    div_rule,
    tax_rule,
    r,
    ra_debt,
    Z,
    Div,
    Tax,
    LT,
    beta,
    eis,
):
    r_full = np.where(a_grid < 0.0, ra_debt, r)
    inc = _income_components(
        e_grid,
        pi_e,
        div_rule,
        tax_rule,
        r,
        ra_debt,
        Z,
        Div,
        Tax,
        LT,
    )
    c_nextgrid = (beta * Va_p) ** (-eis)
    coh = (1 + r) * a_grid[np.newaxis, :] + inc
    a = interpolate.interpolate_y(c_nextgrid + a_grid, coh, a_grid)
    misc.setmin(a, a_grid[0])
    c = coh - a
    Va = (1.0 + r_full[np.newaxis, :]) * c ** (-1.0 / eis)
    return Va, a, c


def cpi(PF, PH, tau, alpha, eta):
    P = (alpha * (PF * (1.0 + tau)) ** (1.0 - eta) + (1.0 - alpha) * PH ** (1.0 - eta)) ** (
        1.0 / (1.0 - eta)
    )
    return P


@sj.solved(
    unknowns={"PF": 1.0, "PH": 1.0, "W": 1.0},
    targets=["PF_lom", "PH_lom", "W_lom"],
)
def price_defs(PF, PH, W, piF, piH, piW, tau, alpha, eta):
    P = cpi(PF, PH, tau, alpha, eta)
    pi = P / P(-1) - 1.0
    PF_lom = PF / PF(-1) - 1.0 - piF
    PH_lom = PH / PH(-1) - 1.0 - piH
    W_lom = W / W(-1) - 1.0 - piW
    Q = PF / P
    w = W / P
    E = PF
    PH_P = PH / P
    PF_P = PF * (1.0 + tau) / P
    return P, pi, PF_lom, PH_lom, W_lom, Q, w, E, PH_P, PF_P


@sj.simple
def monetary(pi, eps_i, phi_pi, rss, Q):
    pi_p = pi(+1)
    r_pre = rss + (phi_pi - 1.0) * pi + eps_i
    r = r_pre(-1)
    r_ante = r_pre
    i = r_ante + pi_p
    Q_uip = Q - Q(+1) * (1.0 + rss) / (1.0 + r_ante)
    return r, r_ante, i, Q_uip


@sj.simple
def bond_pricing(i, pi, bond_q, bond_dur):
    bond_q_res = bond_q - (1.0 + bond_dur * bond_q(+1)) / (1.0 + i)
    r_nom = (1.0 + bond_dur * bond_q) / bond_q(-1) - 1.0 - pi
    return bond_q_res, r_nom


@sj.simple
def one_period_returns(r, r_nom, sNom_assets, sNom_debt):
    ra = r * (1.0 - sNom_assets) + sNom_assets * r_nom
    ra_debt = r * (1.0 - sNom_debt) + sNom_debt * r_nom
    return ra, ra_debt


def calibrated_fiscal_feedback(ss, annual_tax_response=0.1, periods_per_year=4):
    """Translate annual tax-rate feedback into quarterly tax-receipts feedback.

    Debt is measured in real market-value units. GDP is value added, not gross
    output Y. This maps the discretionary tax response at the steady-state base;
    it does not add the automatic revenue response to changes in labor income.
    """
    labor_income = float(np.asarray(ss["Z"]).squeeze())
    gdp = float(np.asarray(ss["GDP"]).squeeze())
    if periods_per_year <= 0 or gdp <= 0 or annual_tax_response < 0:
        raise ValueError("Fiscal calibration requires positive frequency/GDP and a nonnegative slope")
    return annual_tax_response / periods_per_year * labor_income / gdp


@sj.simple
def fiscal_block(r, B, Bss, rss, TZ, tau, imports_guess, rho_B, TaxRich, G, balanced_budget):
    tariff_rev = tau * imports_guess
    Gov_cost = TZ - tariff_rev + G
    B_lag = B(-1)
    Tax_ss = rss * Bss
    # Tax feedback is on lagged debt; current outlays/revenue move debt first.
    # The balanced-budget comparison instead rebates/finances flows immediately.
    Tax_rule = (1.0 + r) * B_lag + Gov_cost - Bss if balanced_budget else Tax_ss + rho_B * (B_lag - Bss)
    fiscal_res = B - ((1.0 + r) * B_lag + Gov_cost - Tax_rule)
    Tax = Tax_ss if TaxRich else Tax_rule
    Tdiv = -(Tax_rule - Tax_ss) if TaxRich else 0.0
    return Tax, Tdiv, fiscal_res


@sj.simple
def nkpc_block(piH, PH_P, markup, eps_pi, beta, kappa_p, Y, procyc_mu):
    piH_p = piH(+1)
    mc = PH_P / markup - procyc_mu*(Y/Y.ss-1) - eps_pi + (
        piH * (1.0 + piH) - beta * piH_p * (1.0 + piH_p)
    ) / kappa_p
    markups = 1.0 / mc
    return mc, markups


@sj.simple
def investment_state(
    Y,
    mc,
    alpha_K,
    K,
):
    if alpha_K > 0.0:
        K_lag = K(-1)
        Raux = (Y / (K_lag ** alpha_K)) ** (1.0 / (1.0 - alpha_K))
        mcR = (1.0 - alpha_K) * mc * Y / Raux
    else:
        Raux = Y
        mcR = mc
    return Raux, mcR


@sj.simple
def investment_accumulation(K, alpha_K, delta_K):
    if alpha_K > 0.0:
        I = K - (1.0 - delta_K) * K(-1)
    else:
        I = 0.0
    return I


@sj.simple
def investment_targets(Y, mc, r, K, I, OS, OS_ss, alpha_K, delta_K, sI, qI, phiK):
    if alpha_K > 0.0:
        MPK_p = alpha_K * mc(+1) * Y(+1) / K
        qI_res = (
            MPK_p / (1.0 + r)
            + (1.0 - delta_K) * qI(+1) / (1.0 + r)
            - qI
            - phiK / 2.0 * (I / K - delta_K) ** 2
            + phiK * (I / K - delta_K) * I / K
        )
        Kfoc = phiK * I / K - (delta_K * phiK + (qI - 1.0))
        financing = I - delta_K * K(-1) - sI * (OS - OS_ss)
    else:
        MPK_p = 0.0
        qI_res = 0.0
        Kfoc = 0.0
        financing = 0.0
    return Kfoc, qI_res, financing, MPK_p


@sj.simple
def production_leontief(
    mcR,
    piH,
    w,
    Y,
    Raux,
    I,
    PH_P,
    PMX_F,
    E,
    P,
    tau,
    eX,
    prod,
    chi,
    nu,
    alpha_L,
    markup_inf_cost,
    kappa_p,
    virtual_rotemberg,
    Fcost_firms,
    omega,
    XF_cost_ss,
    OS_guess,
    Tdiv,
):
    PX_M = PMX_F * E * (1.0 + tau)
    PX_M_P = PX_M / P
    pX = (chi * PH_P ** (1.0 - eX) + (1.0 - chi) * PX_M_P ** (1.0 - eX)) ** (
        1.0 / (1.0 - eX)
    )

    nu_float = float(nu)
    if np.isclose(nu_float, 0.0):
        X = (1.0 - alpha_L) * Raux
        L = alpha_L * Raux / prod
        L_res = mcR - (alpha_L * w / prod + (1.0 - alpha_L) * pX)
    else:
        exp = (nu_float - 1.0) / nu_float
        X = (1.0 - alpha_L) * Raux * (pX / mcR) ** (-nu_float)
        L = (w / mcR) ** (-nu_float) * alpha_L * Raux / prod ** (1.0 - nu_float)
        Leff = L * prod
        L_res = Raux - (
            (1.0 - alpha_L) ** (1.0 / nu_float) * X**exp
            + alpha_L ** (1.0 / nu_float) * Leff**exp
        ) ** (1.0 / exp)

    XH = chi * X * (PH_P / pX) ** (-eX)
    XF = (1.0 - chi) * X * (PX_M_P / pX) ** (-eX)
    Z = w * L

    eps = markup_inf_cost / (markup_inf_cost - 1.0)
    theta_P = eps / kappa_p
    inf_cost = theta_P / 2.0 * piH**2 * Y * (1.0 - virtual_rotemberg)

    VA = PH_P * Y - pX * X - inf_cost - Fcost_firms
    OS = VA - Z
    div = OS - I
    OS_res = OS - OS_guess
    import_ownership_income = omega * (XF * PX_M_P - XF_cost_ss)
    div_out = div + import_ownership_income + Tdiv
    GDP = PH_P * Y - pX * X
    return Z, X, XH, XF, pX, L, inf_cost, L_res, VA, div, OS, OS_res, div_out, GDP, PX_M_P, PX_M


@sj.simple
def household_inputs(Z, eps_beta, TZ, div_out):
    Z_hh = Z + eps_beta + TZ
    Div_hh = div_out
    LT = 0.0
    return Z_hh, Div_hh, LT


household = hank_household.remap({"Z": "Z_hh", "Div": "Div_hh", "r": "ra"})


@sj.solved(unknowns={"C": 1.0, "CR": 1.0, "A": 8.0}, targets=["total_budget", "budget", "euler"])
def ra_household_block(A, C, CR, Z, div_out, Tax, ra, beta, ss_Z, ss_A, iota_SGU, sHtM, alpha):
    dZ = Z - ss_Z
    inc_r = ss_Z + (1.0 - sHtM) * dZ + div_out - Tax
    A_res = ss_A - A
    total_budget = C - (CR + sHtM * dZ)
    budget = CR + A - ((1.0 + ra) * A(-1) + inc_r)
    iota = (A / ss_A) ** iota_SGU - 1.0
    euler = 1.0 / CR - (1.0 + ra(+1) - iota) * beta * (1.0 / CR(+1))
    C_HOME = (1.0 - alpha) * C
    C_FOREIGN = alpha * C
    return A_res, total_budget, budget, euler, C_HOME, C_FOREIGN


@sj.simple
def demand_and_markets(
    PH,
    E,
    P,
    PH_P,
    PF,
    tau,
    PX_M_P,
    XF,
    XF_cost_ss,
    omega,
    A,
    B,
    r,
    Y,
    XH,
    inf_cost,
    I,
    G,
    C_HOME,
    C_FOREIGN,
    alpha_star,
    eta,
    imports_guess,
):
    PH_s = PH / E
    CH_s = alpha_star * PH_s ** (-eta)
    CH = (PH / P) ** (-eta) * C_HOME
    CF = (PF * (1.0 + tau) / P) ** (-eta) * C_FOREIGN
    gross_imports = PF / P * CF + PX_M_P * XF / (1.0 + tau)
    import_ownership_income = omega * (XF * PX_M_P - XF_cost_ss)
    imports = gross_imports - import_ownership_income
    imports_govrev = PF / P * CF + XF * PX_M_P / (1.0 + tau)
    NX = PH / P * CH_s - imports
    NFA = A - B
    NFA_res = (NFA - NFA(-1)) - (NFA(-1) * r + NX)
    import_res = imports_guess - imports_govrev
    goods_mkt = PH_P * (Y - XH) - (inf_cost + PH_P * (CH + CH_s) + I + PH_P*G)
    return CH_s, CH, CF, imports, NX, NFA, NFA_res, import_res, goods_mkt, PH_s


@sj.simple
def wage_pc(piW, pi, w_index, frisch, psi, L, w, markup_w, kappa_w, beta):
    piW_p = piW(+1)
    pi_p = pi(+1)
    lhs = piW * (1.0 + piW) - w_index * pi
    numerator = psi * L ** (1.0 / frisch)
    denominator = w / markup_w
    rhs = kappa_w * (numerator / denominator - 1.0) + beta * (
        piW_p * (1.0 + piW_p) - w_index * pi_p
    )
    NKWPC = lhs - rhs
    return NKWPC


def create_model(kind="HA"):
    hh_block = household if kind.upper() == "HA" else ra_household_block
    return sj.create_model(
        [
            price_defs,
            monetary,
            bond_pricing,
            one_period_returns,
            fiscal_block,
            nkpc_block,
            investment_accumulation,
            investment_state,
            production_leontief,
            investment_targets,
            household_inputs,
            hh_block,
            demand_and_markets,
            wage_pc,
        ]
    )


def household_calibration(
    Z=0.8049971642471008,
    Div=0.19500283575289912,
    Tax=0.08552569639223,
    r=0.01,
    beta=0.9762482978885392,
    vartheta=15.0,
    eis=1.0,
    amin=0.0,
    amax=1500.0,
    n_a=200,
    rho_e=0.966,
    sd_e=0.5,
    n_e=7,
    perm_inc_var_share=0.0,
    perm_inc_grid_points=1,
    perm_inc_total_var=None,
    perm_inc_probs=None,
    perm_inc_persistence=0.999999,
):
    perm_inc_var_share = float(perm_inc_var_share)
    total_log_income_var = float(sd_e**2 if perm_inc_total_var is None else perm_inc_total_var)
    if perm_inc_var_share > 0.0:
        if not 0.0 < perm_inc_var_share < 1.0:
            raise ValueError("perm_inc_var_share must be between zero and one.")
        idio_sd = np.sqrt((1.0 - perm_inc_var_share) * total_log_income_var)
        eps_grid, pi_eps, Pi_eps = grids.markov_rouwenhorst(rho_e, idio_sd, n_e)
        p_grid, p_probs, Pi_perm = _permanent_income_grid(
            perm_inc_var_share,
            total_log_income_var,
            n_perm=perm_inc_grid_points,
            probs=perm_inc_probs,
            persistence=perm_inc_persistence,
        )
        e_grid = np.kron(p_grid, eps_grid)
        pi_e = np.kron(p_probs, pi_eps)
        Pi = np.kron(Pi_perm, Pi_eps)
        e_grid = e_grid / np.sum(pi_e * e_grid)
    else:
        e_grid, pi_e, Pi = grids.markov_rouwenhorst(rho_e, sd_e, n_e)
    a_grid = nonlinspace(amin, amax, n_a, 1.6)
    return {
        "a_grid": a_grid,
        "e_grid": np.asarray(e_grid, dtype=float),
        "Pi": np.asarray(Pi, dtype=float),
        "pi_e": np.asarray(pi_e, dtype=float),
        "div_rule": np.asarray(e_grid, dtype=float) ** vartheta,
        "tax_rule": np.asarray(e_grid, dtype=float)[:, np.newaxis],
        "alpha_share": np.full((e_grid.size, a_grid.size), 0.25),
        "r": r,
        "ra_debt": r,
        "Z": Z,
        "Div": Div,
        "Tax": Tax,
        "LT": 0.0,
        "beta": beta,
        "vartheta": vartheta,
        "eis": eis,
        "rho_e": float(rho_e),
        "sd_e": float(sd_e),
        "n_e": int(n_e),
        "perm_inc_var_share": perm_inc_var_share,
        "perm_inc_grid_points": int(perm_inc_grid_points),
        "perm_inc_total_var": total_log_income_var,
        "perm_inc_persistence": float(perm_inc_persistence),
    }


def solve_ssj_household(calibration):
    return hank_household.steady_state(
        calibration,
        backward_tol=1e-9,
        backward_maxit=20_000,
        forward_tol=1e-11,
        forward_maxit=200_000,
    )


def _ssj_mpc_moments(calibration, T=100):
    hh_ss = solve_ssj_household(calibration)
    ss = dict(calibration)
    ss.update(
        {
            "a": np.asarray(hh_ss.internals["hank_household"]["a"], dtype=float),
            "c": np.asarray(hh_ss.internals["hank_household"]["c"], dtype=float),
            "D": np.asarray(hh_ss.internals["hank_household"]["D"], dtype=float),
            "Dbeg": np.asarray(hh_ss.internals["hank_household"]["Dbeg"], dtype=float),
            "Va": np.asarray(hh_ss.internals["hank_household"]["Va"], dtype=float),
            "A": float(hh_ss["A"]),
            "C": float(hh_ss["C"]),
        }
    )
    Js = household_jacobians(ss, T=T)
    mpc_ann_lt = annualize(np.asarray(Js["C"]["LT"])[:, 0])[0]
    mpc_q_div = np.asarray(Js["C"]["Div"])[0, 0]
    return mpc_ann_lt, mpc_q_div, hh_ss


def calibrate_ssj_household(
    Z=0.8049971642471008,
    Div=0.19500283575289912,
    Tax=0.08552569639223,
    r=0.01,
    beta=0.9762482978885392,
    vartheta=15.0,
    eis=1.0,
    MPC_target=0.51,
    MPC_Pi_target=0.04,
    T=200,
    amin=0.0,
    rho_e=0.966,
    sd_e=0.5,
    n_e=7,
    perm_inc_var_share=0.0,
    perm_inc_grid_points=1,
    perm_inc_total_var=None,
    perm_inc_persistence=0.999999,
):
    amin = _scalar(amin)
    cache_key = (
        round(float(Z), 12),
        round(float(Div), 12),
        round(float(Tax), 12),
        round(float(r), 12),
        round(float(beta), 12),
        round(float(vartheta), 12),
        round(float(eis), 12),
        round(float(MPC_target), 12),
        round(float(MPC_Pi_target), 12),
        int(T),
        round(float(amin), 12),
        round(float(rho_e), 12),
        round(float(sd_e), 12),
        int(n_e),
        round(float(perm_inc_var_share), 12),
        int(perm_inc_grid_points),
        _cache_float(perm_inc_total_var),
        round(float(perm_inc_persistence), 12),
    )
    if cache_key in _HOUSEHOLD_CALIBRATION_CACHE:
        calibration, hh_ss, moments = _HOUSEHOLD_CALIBRATION_CACHE[cache_key]
        return dict(calibration), hh_ss, dict(moments)

    from scipy import optimize

    base = household_calibration(
        Z=Z,
        Div=Div,
        Tax=Tax,
        r=r,
        beta=beta,
        vartheta=vartheta,
        eis=eis,
        amin=amin,
        rho_e=rho_e,
        sd_e=sd_e,
        n_e=n_e,
        perm_inc_var_share=perm_inc_var_share,
        perm_inc_grid_points=perm_inc_grid_points,
        perm_inc_total_var=perm_inc_total_var,
        perm_inc_persistence=perm_inc_persistence,
    )

    # def residual(x):
    #     trial = dict(base)
    #     trial["beta"] = float(x[0])
    #     trial["vartheta"] = float(x[1])
    #     trial["div_rule"] = np.asarray(trial["e_grid"], dtype=float) ** trial["vartheta"]
    #     with warnings.catch_warnings():
    #         warnings.simplefilter("ignore", RuntimeWarning)
    #         mpc_ann_lt, mpc_q_div, _ = _ssj_mpc_moments(trial, T=T)
    #     return np.array([mpc_ann_lt - MPC_target, mpc_q_div - MPC_Pi_target])

    # sol = optimize.least_squares(
    #     residual,
    #     np.array([beta, vartheta]),
    #     bounds=([0.90, 0.0], [0.999, 80.0]),
    #     xtol=1e-7,
    #     ftol=1e-7,
    #     gtol=1e-7,
    #     max_nfev=80,
    # )
    # res = residual(sol.x)
    # if np.max(np.abs(res)) > 5e-4:
    #     raise RuntimeError(
    #         f"SSJ household calibration failed: residuals={res}, message={sol.message}"
    #     )

    def residual(x):
        trial = dict(base)
        trial["beta"] = float(x[0])
        # trial["vartheta"] = float(x[1])
        # trial["div_rule"] = np.asarray(trial["e_grid"], dtype=float) ** trial["vartheta"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mpc_ann_lt, mpc_q_div, _ = _ssj_mpc_moments(trial, T=T)
        return np.array([mpc_ann_lt - MPC_target])

    sol = optimize.least_squares(
        residual,
        np.array([beta]),
        bounds=([0.90, 0.999]),
        xtol=1e-7,
        ftol=1e-7,
        gtol=1e-7,
        max_nfev=80,
    )
    res = residual(sol.x)
    if np.max(np.abs(res)) > 5e-4:
        raise RuntimeError(
            f"SSJ household calibration failed: residuals={res}, message={sol.message}"
        )

    calibration = dict(base)
    calibration["beta"] = float(sol.x[0])
    # calibration["vartheta"] = float(sol.x[1])
    # calibration["div_rule"] = np.asarray(calibration["e_grid"], dtype=float) ** calibration["vartheta"]
    mpc_ann_lt, mpc_q_div, hh_ss = _ssj_mpc_moments(calibration, T=T)
    moments = {"MPC_ann_LT": mpc_ann_lt, "MPC_Q_div": mpc_q_div}
    _HOUSEHOLD_CALIBRATION_CACHE[cache_key] = (dict(calibration), hh_ss, dict(moments))
    return calibration, hh_ss, moments


def _ssj_ge_objects(
    x,
    beta,
    vartheta,
    alpha_K=0.0,
    delta_K=0.025,
    nu=0.0,
    amin=0.0,
    eis=1.0,
    rho_e=0.966,
    sd_e=0.5,
    n_e=7,
    perm_inc_var_share=0.0,
    perm_inc_grid_points=1,
    perm_inc_total_var=None,
    perm_inc_persistence=0.999999,
):
    chi, alpha_L, prod, alpha, Y, alpha_star, w, B = np.asarray(x, dtype=float)
    chi = float(max(chi, 1e-12))
    alpha_L = float(np.clip(alpha_L, 1e-8, 0.999999))
    alpha = float(np.clip(alpha, 1e-8, 0.999999))
    prod = float(max(prod, 1e-8))
    Y = float(max(Y, 1e-8))
    alpha_star = float(max(alpha_star, 1e-8))
    w = float(max(w, 1e-8))
    B = float(max(B, 1e-8))

    default_params = setup_default_parameters(kind="HA")
    r = float(default_params["rss"])
    markup = float(default_params["markup"])
    mc = 1.0 / markup
    alpha_K = float(max(alpha_K, 0.0))
    delta_K = float(max(delta_K, 0.0))
    nu = float(max(nu, 0.0))
    eX = float(default_params["eX"])
    EX_VA_ratio = 0.42
    CF_importshare = 0.25

    pX = 1.0
    if np.isclose(nu, 0.0):
        X = (1.0 - alpha_L) * Y
        L = alpha_L * Y / prod
        L_res = mc - (alpha_L * w / prod + (1.0 - alpha_L) * pX)
    else:
        exp = (nu - 1.0) / nu
        X = (1.0 - alpha_L) * Y * (pX / mc) ** (-nu)
        L = (w / mc) ** (-nu) * alpha_L * Y / prod ** (1.0 - nu)
        Leff = L * prod
        L_res = Y - (
            (1.0 - alpha_L) ** (1.0 / nu) * X**exp
            + alpha_L ** (1.0 / nu) * Leff**exp
        ) ** (1.0 / exp)
    XH = chi * X
    XF = (1.0 - chi) * X
    Z = w * L
    VA = Y - X
    K = alpha_K * mc * Y / (r + delta_K) if alpha_K > 0.0 else 0.0
    I = delta_K * K
    OS = VA - Z
    div = OS - I
    Tax = r * B

    hh_calib = household_calibration(
        Z=Z,
        Div=div,
        Tax=Tax,
        r=r,
        beta=beta,
        vartheta=vartheta,
        eis=eis,
        amin=amin,
        rho_e=rho_e,
        sd_e=sd_e,
        n_e=n_e,
        perm_inc_var_share=perm_inc_var_share,
        perm_inc_grid_points=perm_inc_grid_points,
        perm_inc_total_var=perm_inc_total_var,
        perm_inc_persistence=perm_inc_persistence,
    )
    hh_ss = solve_ssj_household(hh_calib)
    hh_internals = hh_ss.internals["hank_household"]
    C = float(hh_ss["C"])
    A = float(hh_ss["A"])

    CH_s = alpha_star
    CF = alpha * C
    CH = (1.0 - alpha) * C
    NX = CH_s - (CF + XF)
    imports_guess = CF + XF
    imports = CF + XF
    goods_mkt = (Y - XH) - (CH + CH_s + I)
    GDP = VA

    res = np.array(
        [
            EX_VA_ratio - CH_s / VA,
            chi - 0.0001,
            NX,
            L_res,
            VA - 1.0,
            CF_importshare - CF / (CF + CH),
            L - 1.0,
            A - B,
        ],
        dtype=float,
    )
    vals = {
        "chi": chi,
        "alpha_L": alpha_L,
        "prod": prod,
        "alpha": alpha,
        "Y": Y,
        "alpha_star": alpha_star,
        "w": w,
        "B": B,
        "r": r,
        "Tax": Tax,
        "mc": mc,
        "eX": eX,
        "nu": nu,
        "pX": pX,
        "X": X,
        "XH": XH,
        "XF": XF,
        "L": L,
        "Z": Z,
        "L_res": L_res,
        "VA": VA,
        "div": div,
        "OS": OS,
        "K": K,
        "I": I,
        "C": C,
        "A": A,
        "CH_s": CH_s,
        "CF": CF,
        "CH": CH,
        "NX": NX,
        "imports_guess": imports_guess,
        "imports": imports,
        "goods_mkt": goods_mkt,
        "GDP": GDP,
        "hh_calib": hh_calib,
        "hh_ss": hh_ss,
        "hh_internals": hh_internals,
        "residuals": res,
    }
    return res, vals


def _ssj_ra_ge_objects(x, alpha_K=0.0, delta_K=0.025, ss_A_RA=None):
    chi, alpha_L, prod, alpha, Y, alpha_star, w, B = np.asarray(x, dtype=float)
    chi = float(max(chi, 1e-12))
    alpha_L = float(np.clip(alpha_L, 1e-8, 0.999999))
    alpha = float(np.clip(alpha, 1e-8, 0.999999))
    prod = float(max(prod, 1e-8))
    Y = float(max(Y, 1e-8))
    alpha_star = float(max(alpha_star, 1e-8))
    w = float(max(w, 1e-8))
    B = float(max(B, 1e-8))

    default_params = setup_default_parameters(kind="RA")
    ss_A_RA = float(default_params["ss_A_RA"] if ss_A_RA is None else ss_A_RA)
    r = float(default_params["rss"])
    markup = float(default_params["markup"])
    mc = 1.0 / markup
    eX = float(default_params["eX"])
    EX_VA_ratio = 0.42
    CF_importshare = 0.25
    alpha_K = float(max(alpha_K, 0.0))
    delta_K = float(max(delta_K, 0.0))

    K = alpha_K * mc * Y / (r + delta_K) if alpha_K > 0.0 else 0.0
    I = delta_K * K
    if alpha_K > 0.0:
        Raux = (Y / (K**alpha_K)) ** (1.0 / (1.0 - alpha_K))
        mcR = (1.0 - alpha_K) * mc * Y / Raux
    else:
        Raux = Y
        mcR = mc

    pX = 1.0
    X = (1.0 - alpha_L) * Raux
    XH = chi * X
    XF = (1.0 - chi) * X
    L = alpha_L * Raux / prod
    Z = w * L
    L_res = mcR - (alpha_L * w / prod + (1.0 - alpha_L) * pX)
    VA = Y - X
    OS = VA - Z
    div = OS - I
    Tax = r * B
    A = float(ss_A_RA)
    C = Z + div - Tax + r * A

    CH_s = alpha_star
    CF = alpha * C
    CH = (1.0 - alpha) * C
    NX = CH_s - (CF + XF)
    imports_guess = CF + XF
    imports = CF + XF
    goods_mkt = (Y - XH) - (CH + CH_s + I)
    GDP = VA

    res = np.array(
        [
            EX_VA_ratio - CH_s / VA,
            chi - 0.0001,
            NX,
            L_res,
            VA - 1.0,
            CF_importshare - CF / (CF + CH),
            L - 1.0,
            A - B,
        ],
        dtype=float,
    )
    vals = {
        "chi": chi,
        "alpha_L": alpha_L,
        "prod": prod,
        "alpha": alpha,
        "Y": Y,
        "alpha_star": alpha_star,
        "w": w,
        "B": B,
        "r": r,
        "Tax": Tax,
        "mc": mc,
        "eX": eX,
        "pX": pX,
        "X": X,
        "XH": XH,
        "XF": XF,
        "L": L,
        "Z": Z,
        "L_res": L_res,
        "VA": VA,
        "div": div,
        "OS": OS,
        "K": K,
        "I": I,
        "Raux": Raux,
        "mcR": mcR,
        "C": C,
        "A": A,
        "CH_s": CH_s,
        "CF": CF,
        "CH": CH,
        "NX": NX,
        "imports_guess": imports_guess,
        "imports": imports,
        "goods_mkt": goods_mkt,
        "GDP": GDP,
        "residuals": res,
    }
    return res, vals


def solve_ssj_ra_ge_steady_state(
    x0=np.array([1.00000000e-03, 7.70687294e-01, 1.00000000e00, 2.50000000e-01,
                 1.29754313e00, 5.47245570e-01, 7.83742812e-01, 9.6]),
    tol=1e-8,
    alpha_K=0.0,
    delta_K=0.025,
    ss_A_RA=None,
):
    from scipy import optimize

    def residual(x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res, _ = _ssj_ra_ge_objects(x, alpha_K=alpha_K, delta_K=delta_K, ss_A_RA=ss_A_RA)
        if not np.all(np.isfinite(res)):
            return np.full(8, 1e6)
        return res

    sol = optimize.root(residual, np.asarray(x0, dtype=float), method="lm")
    res, vals = _ssj_ra_ge_objects(sol.x, alpha_K=alpha_K, delta_K=delta_K, ss_A_RA=ss_A_RA)
    if (not sol.success) or np.max(np.abs(res)) > 5e-5:
        lb = np.array([1e-12, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8])
        ub = np.array([1.0, 1.0, 10.0, 1.0, 10.0, 10.0, 10.0, 100.0])
        sol = optimize.least_squares(
            residual,
            np.clip(np.asarray(sol.x, dtype=float), lb, ub),
            bounds=(lb, ub),
            xtol=tol,
            ftol=tol,
            gtol=tol,
            max_nfev=500,
        )
        res, vals = _ssj_ra_ge_objects(sol.x, alpha_K=alpha_K, delta_K=delta_K, ss_A_RA=ss_A_RA)
    if (not sol.success) or np.max(np.abs(res)) > 5e-5:
        raise RuntimeError(f"SSJ RA steady-state calibration failed: residuals={res}")
    vals["x0"] = np.asarray(sol.x, dtype=float)
    return vals


def solve_ssj_ge_steady_state(
    beta,
    vartheta,
    x0=X0_HA_MAIN,
    tol=1e-8,
    alpha_K=0.0,
    delta_K=0.025,
    nu=0.0,
    amin=0.0,
    eis=1.0,
    rho_e=0.966,
    sd_e=0.5,
    n_e=7,
    perm_inc_var_share=0.0,
    perm_inc_grid_points=1,
    perm_inc_total_var=None,
    perm_inc_persistence=0.999999,
):
    from scipy import optimize
    amin = _scalar(amin)

    def residual(x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                res, _ = _ssj_ge_objects(
                    x,
                    beta,
                    vartheta,
                    alpha_K=alpha_K,
                    delta_K=delta_K,
                    nu=nu,
                    amin=amin,
                    eis=eis,
                    rho_e=rho_e,
                    sd_e=sd_e,
                    n_e=n_e,
                    perm_inc_var_share=perm_inc_var_share,
                    perm_inc_grid_points=perm_inc_grid_points,
                    perm_inc_total_var=perm_inc_total_var,
                    perm_inc_persistence=perm_inc_persistence,
                )
            except (FloatingPointError, OverflowError, ValueError):
                return np.full(8, 1e6)
        if not np.all(np.isfinite(res)):
            return np.full(8, 1e6)
        return res

    x0_arr = np.asarray(x0, dtype=float)
    lb = np.array([1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8])
    ub = np.array([1.0, 1.0, 10.0, 1.0, 10.0, 10.0, 10.0, 100.0])
    try:
        sol = optimize.root(residual, x0_arr, method="hybr", options={"maxfev": 1000})
        use_fallback = (not sol.success) or np.max(np.abs(residual(sol.x))) > 1e-6
    except (FloatingPointError, OverflowError, ValueError):
        use_fallback = True
    if use_fallback:
        sol = optimize.least_squares(
            residual,
            np.clip(x0_arr, lb, ub),
            bounds=(lb, ub),
            xtol=tol,
            ftol=tol,
            gtol=tol,
            max_nfev=500,
        )
    res, vals = _ssj_ge_objects(
        sol.x,
        beta,
        vartheta,
        alpha_K=alpha_K,
        delta_K=delta_K,
        nu=nu,
        amin=amin,
        eis=eis,
        rho_e=rho_e,
        sd_e=sd_e,
        n_e=n_e,
        perm_inc_var_share=perm_inc_var_share,
        perm_inc_grid_points=perm_inc_grid_points,
        perm_inc_total_var=perm_inc_total_var,
        perm_inc_persistence=perm_inc_persistence,
    )
    if (not np.all(np.isfinite(res))) or (not np.all(np.isfinite([vals.get("C", np.nan), vals.get("A", np.nan)]))) or np.max(np.abs(res)) > 5e-5:
        raise RuntimeError(f"SSJ GE steady-state calibration failed: residuals={res}")
    vals["x0"] = np.asarray(sol.x, dtype=float)
    return vals


def default_ssj_steady_state(
    T=200,
    beta=None,
    vartheta=None,
    eis=None,
    alpha_K=None,
    delta_K=None,
    nu=None,
    kind="HA",
    calib=False,
    MPC_target=None,
    MPC_Pi_target=None,
    x0=X0_HA_MAIN,
    amin=None,
    ss_A_RA=None,
    rho_e=None,
    sd_e=None,
    n_e=None,
    perm_inc_var_share=None,
    perm_inc_grid_points=None,
    perm_inc_total_var=None,
    perm_inc_persistence=None,
):
    default_params = setup_default_parameters(kind=kind, T=T)
    beta = float(default_params["beta_HA"] if beta is None else beta)
    vartheta = float(default_params["vartheta"] if vartheta is None else vartheta)
    eis = float(default_params["eis"] if eis is None else eis)
    alpha_K = float(default_params["alpha_K"] if alpha_K is None else alpha_K)
    delta_K = float(default_params["delta_K"] if delta_K is None else delta_K)
    nu = float(default_params["nu"] if nu is None else nu)
    MPC_target = float(default_params["MPC_target"] if MPC_target is None else MPC_target)
    MPC_Pi_target = float(default_params["MPC_Pi_target"] if MPC_Pi_target is None else MPC_Pi_target)
    amin = _scalar(default_params["amin"] if amin is None else amin)
    ss_A_RA = float(default_params["ss_A_RA"] if ss_A_RA is None else ss_A_RA)
    rho_e = float(default_params["rho_e"] if rho_e is None else rho_e)
    sd_e = float(default_params["sd_e"] if sd_e is None else sd_e)
    n_e = int(default_params["n_e"] if n_e is None else n_e)
    perm_inc_var_share = float(default_params["perm_inc_var_share"] if perm_inc_var_share is None else perm_inc_var_share)
    perm_inc_grid_points = int(default_params["perm_inc_grid_points"] if perm_inc_grid_points is None else perm_inc_grid_points)
    perm_inc_total_var = default_params["perm_inc_total_var"] if perm_inc_total_var is None else perm_inc_total_var
    perm_inc_persistence = float(default_params["perm_inc_persistence"] if perm_inc_persistence is None else perm_inc_persistence)
    cache_key = (
        int(T),
        round(float(beta), 12),
        round(float(vartheta), 12),
        round(float(eis), 12),
        round(float(alpha_K), 12),
        round(float(delta_K), 12),
        round(float(nu), 12),
        str(kind).upper(),
        bool(calib),
        round(float(MPC_target), 12),
        round(float(MPC_Pi_target), 12),
        round(float(amin), 12),
        round(float(ss_A_RA), 12),
        round(float(rho_e), 12),
        round(float(sd_e), 12),
        int(n_e),
        round(float(perm_inc_var_share), 12),
        int(perm_inc_grid_points),
        _cache_float(perm_inc_total_var),
        round(float(perm_inc_persistence), 12),
    )
    if cache_key in _DEFAULT_SS_CACHE:
        return copy.deepcopy(_DEFAULT_SS_CACHE[cache_key])

    alpha_K = float(max(alpha_K, 0.0))
    delta_K = float(max(delta_K, 0.0))
    nu = float(max(nu, 0.0))
    base_r = float(default_params["rss"])
    base_markup = float(default_params["markup"])
    base_mc = 1.0 / base_markup
    base_Y = 1.1700170145173951
    base_K = alpha_K * base_mc * base_Y / (base_r + delta_K) if alpha_K > 0.0 else 0.0
    base_I = delta_K * base_K
    base_VA = 1.0
    base_Z = 0.8049971642471008
    base_OS = base_VA - base_Z
    base_div = base_OS - base_I
    base_B = ss_A_RA
    base_Tax = base_r * base_B
    base_alpha = 0.25
    base_alpha_star = 0.42000000000000004
    base_chi = 0.0001
    base_alpha_L = 0.854688425546082
    base_prod = 1.0
    base_frisch = float(
        default_params["frisch_RA"] if str(kind).upper() == "RA" else default_params["frisch"]
    )
    base_X = 0.17001701451739526
    base_XH = base_chi * base_X
    base_XF = base_X - base_XH

    ge_vals = None
    if str(kind).upper() == "RA":
        ge_vals = solve_ssj_ra_ge_steady_state(
            x0=x0, alpha_K=alpha_K, delta_K=delta_K, ss_A_RA=ss_A_RA
        )
        hh_calib = household_calibration(
            Z=ge_vals["Z"],
            Div=ge_vals["div"],
            Tax=ge_vals["Tax"],
            r=ge_vals["r"],
            beta=beta,
            vartheta=vartheta,
            eis=eis,
            amin=amin,
            rho_e=rho_e,
            sd_e=sd_e,
            n_e=n_e,
            perm_inc_var_share=perm_inc_var_share,
            perm_inc_grid_points=perm_inc_grid_points,
            perm_inc_total_var=perm_inc_total_var,
            perm_inc_persistence=perm_inc_persistence,
        )
        hh_ss = solve_ssj_household(hh_calib)
        mpc_moments = {}
    elif calib:
        hh_calib, hh_ss, mpc_moments = calibrate_ssj_household(
            Z=base_Z,
            Div=base_div,
            Tax=base_Tax,
            r=base_r,
            beta=beta,
            vartheta=vartheta,
            eis=eis,
            MPC_target=MPC_target,
            MPC_Pi_target=MPC_Pi_target,
            T=min(T, 100),
            amin=amin,
            rho_e=rho_e,
            sd_e=sd_e,
            n_e=n_e,
            perm_inc_var_share=perm_inc_var_share,
            perm_inc_grid_points=perm_inc_grid_points,
            perm_inc_total_var=perm_inc_total_var,
            perm_inc_persistence=perm_inc_persistence,
        )
        beta = hh_calib["beta"]
        vartheta = hh_calib["vartheta"]
        ge_vals = solve_ssj_ge_steady_state(
            beta,
            vartheta,
            x0=x0,
            alpha_K=alpha_K,
            delta_K=delta_K,
            nu=nu,
            amin=amin,
            eis=eis,
            rho_e=rho_e,
            sd_e=sd_e,
            n_e=n_e,
            perm_inc_var_share=perm_inc_var_share,
            perm_inc_grid_points=perm_inc_grid_points,
            perm_inc_total_var=perm_inc_total_var,
            perm_inc_persistence=perm_inc_persistence,
        )
        for _ in range(2):
            hh_calib, hh_ss, mpc_moments = calibrate_ssj_household(
                Z=ge_vals["Z"],
                Div=ge_vals["div"],
                Tax=ge_vals["Tax"],
                r=ge_vals["r"],
                beta=beta,
                vartheta=vartheta,
                eis=eis,
                MPC_target=MPC_target,
                MPC_Pi_target=MPC_Pi_target,
                T=min(T, 100),
                amin=amin,
                rho_e=rho_e,
                sd_e=sd_e,
                n_e=n_e,
                perm_inc_var_share=perm_inc_var_share,
                perm_inc_grid_points=perm_inc_grid_points,
                perm_inc_total_var=perm_inc_total_var,
                perm_inc_persistence=perm_inc_persistence,
            )
            beta = hh_calib["beta"]
            vartheta = hh_calib["vartheta"]
            ge_vals = solve_ssj_ge_steady_state(
                beta,
                vartheta,
                x0=ge_vals["x0"],
                alpha_K=alpha_K,
                delta_K=delta_K,
                nu=nu,
                amin=amin,
                eis=eis,
                rho_e=rho_e,
                sd_e=sd_e,
                n_e=n_e,
                perm_inc_var_share=perm_inc_var_share,
                perm_inc_grid_points=perm_inc_grid_points,
                perm_inc_total_var=perm_inc_total_var,
                perm_inc_persistence=perm_inc_persistence,
            )
        hh_calib = ge_vals["hh_calib"]
        hh_ss = ge_vals["hh_ss"]
    elif alpha_K > 0.0 or nu > 0.0:
        try:
            ge_vals = solve_ssj_ge_steady_state(
                beta,
                vartheta,
                x0=x0,
                alpha_K=alpha_K,
                delta_K=delta_K,
                nu=nu,
                amin=amin,
                eis=eis,
                rho_e=rho_e,
                sd_e=sd_e,
                n_e=n_e,
                perm_inc_var_share=perm_inc_var_share,
                perm_inc_grid_points=perm_inc_grid_points,
                perm_inc_total_var=perm_inc_total_var,
                perm_inc_persistence=perm_inc_persistence,
            )
        except RuntimeError:
            ge_vals = solve_ssj_ge_steady_state(
                beta,
                vartheta,
                x0=X0_HA_MAIN,
                alpha_K=alpha_K,
                delta_K=delta_K,
                nu=nu,
                amin=amin,
                eis=eis,
                rho_e=rho_e,
                sd_e=sd_e,
                n_e=n_e,
                perm_inc_var_share=perm_inc_var_share,
                perm_inc_grid_points=perm_inc_grid_points,
                perm_inc_total_var=perm_inc_total_var,
                perm_inc_persistence=perm_inc_persistence,
            )
        hh_calib = ge_vals["hh_calib"]
        hh_ss = ge_vals["hh_ss"]
        mpc_moments = {}
    else:
        hh_calib = household_calibration(
            Z=base_Z,
            Div=base_div,
            Tax=base_Tax,
            r=base_r,
            beta=beta,
            vartheta=vartheta,
            eis=eis,
            amin=amin,
            rho_e=rho_e,
            sd_e=sd_e,
            n_e=n_e,
            perm_inc_var_share=perm_inc_var_share,
            perm_inc_grid_points=perm_inc_grid_points,
            perm_inc_total_var=perm_inc_total_var,
            perm_inc_persistence=perm_inc_persistence,
        )
        hh_ss = solve_ssj_household(hh_calib)
        mpc_moments = {}
    hh_internals = hh_ss.internals["hank_household"]
    base_C = float(hh_ss["C"])
    base_A = float(hh_ss["A"])
    base_CH_s = base_alpha_star
    base_CF = base_alpha * base_C
    base_CH = (1.0 - base_alpha) * base_C
    base_imports = base_CF

    ss = dict(hh_calib)
    ss.update(
        {
            "Y": base_Y,
            "PF": 1.0,
            "PH": 1.0,
            "P": 1.0,
            "Q": 1.0,
            "W": base_Z,
            "pi": 0.0,
            "piF": 0.0,
            "piH": 0.0,
            "piW": 0.0,
            "w": base_Z,
            "E": 1.0,
            "PH_P": 1.0,
            "PF_P": 1.0,
            "r": base_r,
            "r_ante": base_r,
            "i": base_r,
            "r_nom": base_r,
            "bond_q": 1.0 / (1.0 + base_r),
            "bond_q_ss": 1.0 / (1.0 + base_r),
            "bond_dur": float(default_params["bond_dur"]),
            "sNom_assets": float(default_params["sNom_assets"]),
            "sNom_debt": float(default_params["sNom_debt"]),
            "amin": amin,
            "B": base_B,
            "Bss": base_B,
            "Tax": base_Tax,
            "mc": base_mc,
            "Z": base_Z,
            "X": base_X,
            "XH": base_XH,
            "XF": base_XF,
            "pX": 1.0,
            "L": 1.0,
            "VA": base_VA,
            "div": base_div,
            "OS": base_OS,
            "OS_guess": base_OS,
            "K": base_K,
            "I": base_I,
            "Iss": base_I,
            "qI": 1.0,
            "phiK": float(default_params.get("phiK", 13.0)),
            "Raux": base_Y if alpha_K == 0.0 else (base_Y / (base_K**alpha_K)) ** (1.0 / (1.0 - alpha_K)),
            "mcR": base_mc if alpha_K == 0.0 else (1.0 - alpha_K) * base_mc * base_Y / ((base_Y / (base_K**alpha_K)) ** (1.0 / (1.0 - alpha_K))),
            "Kss": base_K,
            "mcss": base_mc,
            "ss_Y": base_Y,
            "OS_ss": base_OS,
            "C": base_C,
            "A": base_A,
            "CR": base_C,
            "CH_s": base_CH_s,
            "CH": base_CH,
            "CF": base_CF,
            "imports": base_imports,
            "imports_guess": base_imports,
            "NX": 0.0,
            "NFA": base_A - base_B,
            "goods_mkt": 0.0,
            "PMX_F": 1.0,
            "PX_M_P": 1.0,
            "PX_M": 1.0,
            "tau": 0.0,
            "eps_i": 0.0,
            "eps_pi": 0.0,
            "eps_beta": 0.0,
            "TZ": 0.0,
            "G": float(default_params.get("G", 0.0)),
            "Tdiv": 0.0,
            "XF_cost_ss": base_XF,
            "inf_cost": 0.0,
            "GDP": 1.0,
            "alpha_K": alpha_K,
            "delta_K": delta_K,
            "sI": float(default_params.get("sI", 0.2)),
            "alpha": base_alpha,
            "alpha_star": base_alpha_star,
            "eta": float(default_params["eta"]),
            "rss": base_r,
            "ss_pi": 0.0,
            "phi_pi": float(default_params["phi_pi"]),
            "rho_B": 0.0,  # Filled from the final calibrated tax base below.
            "balanced_budget": bool(default_params["balanced_budget"]),
            "TaxRich": bool(default_params["TaxRich"]),
            "eX": float(default_params["eX"]),
            "nu": nu,
            "prod": base_prod,
            "chi": base_chi,
            "alpha_L": base_alpha_L,
            "markup": base_markup,
            "markup_w": float(default_params["markup_w"]),
            "markup_inf_cost": float(default_params["markup_inf_cost"]),
            "kappa_p": float(default_params["kappa_p"]),
            "procyc_mu" : float(default_params["procyc_mu"]),
            "kappa_w": float(default_params["kappa_w"]),
            "virtual_rotemberg": float(default_params["virtual_rotemberg"]),
            "Fcost_firms": float(default_params["Fcost_firms"]),
            "omega": float(default_params["omega"]),
            "frisch": base_frisch,
            "w_index": float(default_params["w_index"]),
            "ra": base_r,
            "ra_debt": base_r,
            "ss_Z": base_Z,
            "ss_inc": base_Z + base_div - base_Tax,
            "ss_CR": base_C,
            "ss_A": base_A,
            "iota_SGU": 0.0003,
            "sHtM": float(default_params["sHtM"]),
            "M_RA": np.zeros((T, T)),
            "Z_hh": base_Z,
            "Div_hh": base_div,
            "LT": 0.0,
            "P_res": 0.0,
            "pi_res": 0.0,
            "PF_lom": 0.0,
            "PH_lom": 0.0,
            "W_lom": 0.0,
            "Q_uip": 0.0,
            "bond_q_res": 0.0,
            "fiscal_res": 0.0,
            "PF_res": 0.0,
            "L_res": 0.0,
            "NKWPC": 0.0,
            "import_res": 0.0,
            "OS_res": 0.0,
            "Kfoc": 0.0,
            "qI_res": 0.0,
            "financing": 0.0,
            "MPK_p": alpha_K * base_mc * base_Y / base_K if alpha_K > 0.0 else 0.0,
            "NFA_res": 0.0,
            "A_res": 0.0,
            "total_budget": 0.0,
            "budget": 0.0,
            "euler": 0.0,
            "T": T,
            "MPC_ann_LT": mpc_moments.get("MPC_ann_LT", np.nan),
            "MPC_Q_div": mpc_moments.get("MPC_Q_div", np.nan),
        }
    )
    if ge_vals is not None:
        ss.update(
            {
                "Y": ge_vals["Y"],
                "W": ge_vals["w"],
                "w": ge_vals["w"],
                "B": ge_vals["B"],
                "Bss": ge_vals["B"],
                "Tax": ge_vals["Tax"],
                "mc": ge_vals["mc"],
                "Z": ge_vals["Z"],
                "X": ge_vals["X"],
                "XH": ge_vals["XH"],
                "XF": ge_vals["XF"],
                "pX": ge_vals["pX"],
                "L": ge_vals["L"],
                "VA": ge_vals["VA"],
                "div": ge_vals["div"],
                "OS": ge_vals["OS"],
                "OS_guess": ge_vals["OS"],
                "K": ge_vals["K"],
                "I": ge_vals["I"],
                "Iss": ge_vals["I"],
                "qI": 1.0,
                "phiK": float(default_params.get("phiK", 13.0)),
                "Raux": ge_vals["Y"] if alpha_K == 0.0 else (ge_vals["Y"] / (ge_vals["K"] ** alpha_K)) ** (1.0 / (1.0 - alpha_K)),
                "mcR": ge_vals["mc"] if alpha_K == 0.0 else (1.0 - alpha_K) * ge_vals["mc"] * ge_vals["Y"] / ((ge_vals["Y"] / (ge_vals["K"] ** alpha_K)) ** (1.0 / (1.0 - alpha_K))),
                "Kss": ge_vals["K"],
                "mcss": ge_vals["mc"],
                "ss_Y": ge_vals["Y"],
                "OS_ss": ge_vals["OS"],
                "C": ge_vals["C"],
                "A": ge_vals["A"],
                "CR": ge_vals["C"],
                "CH_s": ge_vals["CH_s"],
                "CH": ge_vals["CH"],
                "CF": ge_vals["CF"],
                "imports": ge_vals["imports"],
                "imports_guess": ge_vals["imports_guess"],
                "NX": ge_vals["NX"],
                "NFA": ge_vals["A"] - ge_vals["B"],
                "goods_mkt": ge_vals["goods_mkt"],
                "XF_cost_ss": ge_vals["XF"],
                "GDP": ge_vals["GDP"],
                "alpha": ge_vals["alpha"],
                "alpha_star": ge_vals["alpha_star"],
                "eX": ge_vals["eX"],
                "nu": ge_vals.get("nu", nu),
                "prod": ge_vals["prod"],
                "chi": ge_vals["chi"],
                "alpha_L": ge_vals["alpha_L"],
                "alpha_K": alpha_K,
                "delta_K": delta_K,
                "sI": float(default_params.get("sI", 0.2)),
                "Z_hh": ge_vals["Z"],
                "Div_hh": ge_vals["div"],
                "ss_Z": ge_vals["Z"],
                "ss_inc": ge_vals["Z"] + ge_vals["div"] - ge_vals["Tax"],
                "ss_CR": ge_vals["C"],
                "ss_A": ge_vals["A"],
                "CR": ge_vals["C"],
                "L_res": ge_vals["L_res"],
                "import_res": 0.0,
                "OS_res": 0.0,
                "Kfoc": 0.0,
                "qI_res": 0.0,
                "financing": 0.0,
                "MPK_p": alpha_K * ge_vals["mc"] * ge_vals["Y"] / ge_vals["K"] if alpha_K > 0.0 else 0.0,
                "NFA_res": 0.0,
                "x0": ge_vals["x0"],
                "ge_residuals": ge_vals["residuals"],
            }
        )
    ss["div_out"] = ss["div"] + ss["omega"] * (ss["XF"] * ss["PX_M_P"] - ss["XF_cost_ss"])
    ss["Div_hh"] = ss["div_out"]
    ss["a"] = np.asarray(hh_internals["a"], dtype=float)
    ss["c"] = np.asarray(hh_internals["c"], dtype=float)
    ss["D"] = np.asarray(hh_internals["D"], dtype=float)
    ss["Dbeg"] = np.asarray(hh_internals["Dbeg"], dtype=float)
    ss["Va"] = np.asarray(hh_internals["Va"], dtype=float)
    ss["psi"] = ss["w"] / ss["markup_w"] / ss["L"] ** (1.0 / ss["frisch"])
    alpha_ss = float(ss["alpha"])
    ss["alpha_share"] = np.full(np.asarray(ss["c"]).shape, alpha_ss)
    ss["c_home"] = (1.0 - ss["alpha_share"]) * np.asarray(ss["c"], dtype=float)
    ss["c_foreign"] = ss["alpha_share"] * np.asarray(ss["c"], dtype=float)
    ss["C_HOME"] = float(np.vdot(ss["D"], ss["c_home"]))
    ss["C_FOREIGN"] = float(np.vdot(ss["D"], ss["c_foreign"]))
    if str(kind).upper() == "RA":
        # The RANK basket follows its own aggregate consumption, not the
        # auxiliary heterogeneous-household policies stored for diagnostics.
        ss["C_HOME"] = (1.0 - alpha_ss) * float(ss["C"])
        ss["C_FOREIGN"] = alpha_ss * float(ss["C"])
    ss["rho_B"] = calibrated_fiscal_feedback(ss)
    _DEFAULT_SS_CACHE[cache_key] = copy.deepcopy(ss)
    return ss


UNKNOWN_BASE = ["Y", "imports_guess", "OS_guess"]
TARGET_BASE = ["goods_mkt", "import_res", "OS_res"]
UNKNOWN_LEVELS = ["piF", "piH", "piW", "B"]
TARGET_LEVELS = ["L_res", "Q_uip", "NKWPC", "fiscal_res"]
UNKNOWN_FULL = UNKNOWN_BASE + UNKNOWN_LEVELS
TARGET_FULL = TARGET_BASE + TARGET_LEVELS


def _investment_target_name(model):
    rule = str(getattr(model.par, "investment_rule", "unconstrained")).lower()
    constrained = bool(getattr(model.par, "investment_financing", False))
    constrained = constrained or rule in {"constrained", "constraint", "financing", "financial", "finance"}
    return "financing" if constrained else "Kfoc"


_SJ_MODEL_CACHE = {}


def get_model(kind="HA"):
    kind = kind.upper()
    if kind not in _SJ_MODEL_CACHE:
        _SJ_MODEL_CACHE[kind] = create_model(kind=kind)
    return _SJ_MODEL_CACHE[kind]


def solve_sj_impulse(ss, shock, unknowns=UNKNOWN_FULL, targets=TARGET_FULL, kind="HA", Js=None,
                     cache_factorization=False):
    model = get_model(kind=kind)
    unknowns = list(unknowns)
    targets = list(targets)
    if "bond_q" not in unknowns:
        unknowns.append("bond_q")
    if "bond_q_res" not in targets:
        targets.append("bond_q_res")
    ssj_ss = sj.SteadyStateDict(ss)
    impulse = sj.ImpulseDict(shock)
    Js = {} if Js is None else Js
    factored = None
    if cache_factorization:
        # Include the full effective steady state so parameter changes cannot
        # silently reuse an obsolete GE factorization. This cache is opt-in:
        # one T=1300 LU factor occupies roughly 0.9 GB.
        key = hashlib.blake2b(
            pickle.dumps((kind, unknowns, targets, impulse.T, ss,
                          tuple((name, id(value)) for name, value in sorted(Js.items()))), protocol=5),
            digest_size=20,
        ).digest()
        if _GE_FACTOR_CACHE.get("key") == key:
            factored = _GE_FACTOR_CACHE["factor"]
        else:
            _GE_FACTOR_CACHE.clear()
            factored = model.jacobian(ssj_ss, unknowns, targets, impulse.T, Js=Js).factored(impulse.T)
            _GE_FACTOR_CACHE.update(key=key, factor=factored)
    return model.solve_impulse_linear(
        ssj_ss, unknowns, targets, impulse, Js=Js, H_U_factored=factored
    )


def household_jacobians(ss, T=800):
    ssj_ss = sj.SteadyStateDict(ss)
    return hank_household.jacobian(
        ssj_ss,
        inputs=["Z", "Div", "Tax", "LT"],
        outputs=["C", "A"],
        T=T,
    )


def micro_transfer_mpc(model_or_ss, T=None, transfer=None):
    """Quarter-0 state-level MPC out of a one-period lump-sum transfer."""
    if hasattr(model_or_ss, "_ss_dict"):
        ss = dict(model_or_ss._ss_dict)
        T = int(model_or_ss.par.T if T is None else T)
    else:
        ss = dict(model_or_ss)
        T = int(ss.get("T", 200) if T is None else T)
    transfer = 0.01 * _scalar(ss["Z"]) if transfer is None else _scalar(transfer)
    hh_ss = solve_ssj_household(ss)
    dLT = np.zeros(T)
    dLT[0] = transfer
    impulse = hank_household._impulse_nonlinear(
        hh_ss,
        sj.ImpulseDict({"LT": dLT}),
        outputs=["C", "A"],
        internals=["c", "a", "D"],
        ss_initial=hh_ss,
    )
    internals = impulse.internals["hank_household"]
    dc = np.asarray(internals["c"], dtype=float)
    dD = np.asarray(internals["D"], dtype=float)
    mpc_q = dc[0] / transfer
    c_p = np.asarray(ss["c"], dtype=float)[np.newaxis, :, :] + dc
    D_p = np.asarray(ss["D"], dtype=float)[np.newaxis, :, :] + dD
    return mpc_q, c_p, D_p, impulse


def weighted_percentile_rank(values, weights):
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    flat = values.ravel()
    w = weights.ravel()
    order = np.argsort(flat, kind="mergesort")
    w_sorted = w[order]
    cdf = np.cumsum(w_sorted)
    total = float(cdf[-1])
    rank_sorted = (cdf - 0.5 * w_sorted) / total
    rank = np.empty_like(rank_sorted)
    rank[order] = rank_sorted
    return rank.reshape(values.shape)


def import_shares_from_score(score, c, D, alpha, gap, lo=0.01, hi=0.99):
    """State-level import shares that rise with ``score``.

    ``gap`` is the share difference between the highest-score and lowest-score
    household before clipping. Shares are then shifted so the
    consumption-weighted mean stays at the aggregate import share ``alpha``.
    """
    alpha = float(alpha)
    rank = weighted_percentile_rank(score, D)
    shares = np.clip(alpha + float(gap) * (rank - 0.5), lo, hi)
    mass = float(np.vdot(D, c))
    for _ in range(40):
        mean = float(np.vdot(D, c * shares) / mass)
        if abs(mean - alpha) < 1e-10:
            break
        shares = np.clip(shares + (alpha - mean), lo, hi)
    return shares


def import_shares_from_earnings(e_grid, c, D, alpha, percentile_gap=0.10, low=0.25, high=0.75):
    """Import shares that decline with exogenous earnings.

    The share is the same for every household in an earnings state. Its slope
    is set so the earnings state at percentile ``low`` imports ``percentile_gap``
    more than the state at percentile ``high``. A level shift keeps the
    consumption-weighted mean equal to the aggregate import share ``alpha``.
    """
    e_grid = np.asarray(e_grid, dtype=float).reshape(-1)
    D = np.asarray(D, dtype=float)
    c = np.asarray(c, dtype=float)
    mass_e = D.sum(axis=1)
    order = np.argsort(e_grid, kind="mergesort")
    mass_sorted = mass_e[order]
    cdf = np.cumsum(mass_sorted)
    total = float(cdf[-1])
    mid_sorted = (cdf - 0.5 * mass_sorted) / total
    right_sorted = cdf / total
    mid = np.empty_like(mid_sorted)
    mid[order] = mid_sorted

    def state_at(p):
        idx_sorted = int(np.searchsorted(right_sorted, p, side="left"))
        idx_sorted = min(max(idx_sorted, 0), len(order) - 1)
        return int(order[idx_sorted]), float(mid_sorted[idx_sorted])

    i_low, r_low = state_at(low)
    i_high, r_high = state_at(high)
    if i_low == i_high:
        raise RuntimeError("The requested earnings percentiles fall in the same state.")
    slope = float(percentile_gap) / (r_high - r_low)
    raw = (-slope * mid)[:, None] * np.ones_like(D)
    mass = float(np.vdot(D, c))
    mean = float(np.vdot(D, c * raw) / mass)
    shares = raw - mean + float(alpha)
    info = {
        "i_low": i_low,
        "i_high": i_high,
        "e_low": float(e_grid[i_low]),
        "e_high": float(e_grid[i_high]),
        "percentile_low": r_low,
        "percentile_high": r_high,
        "share_low": float(shares[i_low, 0]),
        "share_high": float(shares[i_high, 0]),
    }
    return shares, info


def install_import_shares(model, shares):
    """Install a fixed import-share grid without changing household policy."""
    ss = model._ss_dict
    ss["alpha_share"] = np.asarray(shares, dtype=float)
    ss["c_home"] = (1.0 - ss["alpha_share"]) * np.asarray(ss["c"], dtype=float)
    ss["c_foreign"] = ss["alpha_share"] * np.asarray(ss["c"], dtype=float)
    ss["C_HOME"] = float(np.vdot(ss["D"], ss["c_home"]))
    ss["C_FOREIGN"] = float(np.vdot(ss["D"], ss["c_foreign"]))
    if hasattr(model, "par"):
        model.par.C_HOME = ss["C_HOME"]
        model.par.C_FOREIGN = ss["C_FOREIGN"]
    return ss["alpha_share"]


def import_shares_from_mpc(mpc, c, D, alpha, gap, lo=0.01, hi=0.99):
    """Higher-MPC households import more. See ``import_shares_from_score``."""
    return import_shares_from_score(mpc, c, D, alpha, gap, lo=lo, hi=hi)


def apply_import_mpc_correlation(model, gap, mpc=None, score=None):
    """Hold the steady state fixed and correlate import shares with a score.

    By default the score is the quarterly lump-sum MPC. Pass ``score`` to use
    another household-level characteristic, such as minus earnings.
    """
    ss = model._ss_dict
    if score is None:
        if mpc is None:
            mpc, _, _, _ = micro_transfer_mpc(model)
        score = mpc
    shares = import_shares_from_score(score, ss["c"], ss["D"], ss["alpha"], gap)
    return install_import_shares(model, shares)


def annualize(x):
    x = np.asarray(x)
    n = len(x) // 4
    return np.array([np.sum(x[4 * i : 4 * (i + 1)]) for i in range(n)])


def _namespace_from_ss(ss):
    ns = DefaultNamespace()
    for k, v in ss.items():
        if isinstance(v, (int, float, np.floating)):
            setattr(ns, k, np.array([float(v)]))
        else:
            setattr(ns, k, v)
    # Original notebook often uses lowercase ``div`` and occasionally ``Div``.
    if not hasattr(ns, "Div") and hasattr(ns, "div"):
        ns.Div = ns.div
    return ns


def _ss_dict_from_namespace(ns):
    out = {}
    for k, v in ns.__dict__.items():
        if isinstance(v, np.ndarray) and v.shape == (1,):
            out[k] = float(v[0])
        else:
            out[k] = v
    return out


_MISSING_SETTING = object()


def _settings_scalar(value):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        value = value.item() if hasattr(value, "item") else value
        return value if np.isfinite(value) else _MISSING_SETTING
    return _MISSING_SETTING


def setup_default_parameters(kind="HA", T=200):
    """Model defaults used by the SJ notebook adapter."""
    params = {
        "AR_pol": False,
        "DCP": False,
        "Fcost_firms": 0.0,
        "Kss": 0.0,
        "MPC_Pi_target": 0.04,
        "MPC_target": 0.51,
        "OS_ss": 0.0,
        "TaxRich": False,
        "omega": 0.0,
        "amin": 0.0,
        "alpha_K": 0.0,
        "beta_HA": 0.9766702677332639,
        "beta_SP": None,
        "beta_slope": 0.0,
        "bond_dur": 0.0,
        "delta_K": 0.025,
        "nu": 0.0,
        "eX": 0.1,
        "eis": 1.0,
        "rho_B": None,  # At model creation: (0.1 / 4) * steady-state labor income / GDP.
        "balanced_budget": False,
        "epsilon_A": 0.01,
        "equity": True,
        "eta": 1.3,
        "frisch": 0.5,
        "frisch_RA": 0.5,
        "kappa_p": 0.17,
        "procyc_mu": 0.0,
        "kappa_w": 0.01,
        "markup": 1.2,
        "markup_inf_cost": 1.2,
        "markup_w": 1.2,
        "mcss": 0.0,
        "no_dom_inputs": True,
        "vartheta": 15.0,
        "phiK": 13.0,
        "phi_pi": 1.0,
        "rho_G": 0.9,
        "rho_eta": 0.0,
        "rss": 0.01,
        "sHtM": 0.0,
        "sNom_assets": 0.0,
        "sNom_debt": 0.0,
        "sigma_s": None,
        "sI": 0.2,
        "ss_A_RA": 8.552,
        "thetaF": 1e-10,
        "tol_broyden": 1e-6,
        "union_disutil": False,
        "use_RA_lin": True,
        "virtual_rotemberg": 1.0,
        "w_index": 0.0,
        "wealth_eff": 0.0,
        'G' : 0.0 
    }

    kind = kind.upper()
    params.update(
        {
            "T": T,
            "use_HA": kind == "HA",
            "unknowns": UNKNOWN_BASE,
            "targets": TARGET_BASE,
            "calib_HA": True,
            "MPC_Pi_target": 0.04,
            "rho_e": 0.966,
            "sd_e": 0.5,
            "n_e": 7,
            "perm_inc_var_share": 0.0,
            "perm_inc_grid_points": 1,
            "perm_inc_total_var": None,
            "perm_inc_persistence": 0.999999,
            "x0": X0_RA_MAIN.copy() if kind == "RA" else X0_HA_MAIN.copy(),
            "M_RA": np.zeros((T, T)),
            "sI": 0.2,
            "investment_rule": "unconstrained",
            "phiK": 13.0,
        }
    )
    return params


class SSJNotebookModel:
    """Small adapter exposing the names used by ``main.ipynb``."""

    def __init__(self, kind="HA", T=200, newpars=None):
        self.kind = kind
        self.par = DefaultNamespace()
        self.sol = DefaultNamespace()
        self.ss = DefaultNamespace()
        self.ss.HA = DefaultNamespace()
        for k, v in setup_default_parameters(kind=kind, T=T).items():
            setattr(self.par, k, v)
        if newpars:
            for k, v in newpars.items():
                setattr(self.par, k, v)
        self.par.use_HA = kind.upper() == "HA"
        self.steady_state(calib=bool(getattr(self.par, "calib_HA", False)))

    def _make_ss(self):
        ss = default_ssj_steady_state(
            T=self.par.T,
            beta=self.par.beta_HA,
            vartheta=self.par.vartheta,
            eis=self.par.eis,
            alpha_K=self.par.alpha_K,
            delta_K=self.par.delta_K,
            nu=self.par.nu,
            kind=self.kind,
            calib=bool(getattr(self, "_calib_current", getattr(self.par, "calib_HA", False))),
            MPC_target=self.par.MPC_target,
            MPC_Pi_target=self.par.MPC_Pi_target,
            x0=self.par.x0,
            amin=self.par.amin,
            ss_A_RA=self.par.ss_A_RA,
            rho_e=self.par.rho_e,
            sd_e=self.par.sd_e,
            n_e=self.par.n_e,
            perm_inc_var_share=self.par.perm_inc_var_share,
            perm_inc_grid_points=self.par.perm_inc_grid_points,
            perm_inc_total_var=self.par.perm_inc_total_var,
            perm_inc_persistence=self.par.perm_inc_persistence,
        )
        self.par.beta_HA = ss["beta"]
        self.par.vartheta = ss["vartheta"]
        if "x0" in ss:
            self.par.x0 = np.asarray(ss["x0"], dtype=float)
        if self.kind.upper() == "RA":
            ss["beta"] = 1.0 / (1.0 + ss["r"])
        for k, v in self.par.__dict__.items():
            if k in ss and isinstance(v, (int, float, np.floating)):
                ss[k] = float(v)
        if self.par.rho_B is None:
            self.par.rho_B = calibrated_fiscal_feedback(ss)
            ss["rho_B"] = self.par.rho_B
        return ss

    def steady_state(self, calib=False, x0_in=None, print_MPCs=False):
        if x0_in is not None:
            self.par.x0 = np.asarray(x0_in, dtype=float)
        self._calib_current = bool(calib)
        self._ss_dict = self._make_ss()
        for k, v in self._ss_dict.items():
            if isinstance(v, (int, float, np.floating)) and k not in self.par.__dict__:
                setattr(self.par, k, float(v))
        self.ss = _namespace_from_ss(self._ss_dict)
        self.ss.HA = DefaultNamespace(
            D=self._ss_dict["D"],
            c=self._ss_dict["c"],
            a=self._ss_dict["a"],
        )
        self.par.HA_ss_dict = {
            "a_grid": self._ss_dict["a_grid"],
            "e_grid": self._ss_dict["e_grid"],
            "Pi": self._ss_dict["Pi"],
            "Pi_e": self._ss_dict["Pi"],
            "pi_e": self._ss_dict["pi_e"],
            "div_rule": self._ss_dict["div_rule"],
            "tax_rule": self._ss_dict["tax_rule"],
            "r": np.array([self._ss_dict["r"]]),
            "Z": np.array([self._ss_dict["Z"]]),
            "Div": np.array([self._ss_dict["Div_hh"]]),
            "Tax": np.array([self._ss_dict["Tax"]]),
            "LT": np.array([0.0]),
            "beta": self._ss_dict["beta"],
            "eis": self._ss_dict["eis"],
            "a": self._ss_dict["a"],
            "c": self._ss_dict["c"],
            "D": self._ss_dict["D"],
            "A": self._ss_dict["A"],
            "C": self._ss_dict["C"],
            "vartheta": self.par.vartheta,
        }
        if self.kind.upper() == "RA":
            Js = self._ra_household_jacobians(T=self.par.T)
            self.par.M_RA = np.asarray(Js["C"]["Z"])
            self.par.M_Z = self.par.M_RA
            self.par.M_Pi = np.asarray(Js["C"]["div_out"])
            self.par.M_LT = self.par.M_RA
            self.par.M_tau = np.asarray(Js["C"]["Tax"])
        else:
            Js = household_jacobians(self._ss_dict, T=self.par.T)
            self.par.M_Z = np.asarray(Js["C"]["Z"])
            self.par.M_Pi = np.asarray(Js["C"]["Div"])
            self.par.M_tau = np.asarray(Js["C"]["Tax"])
            self.par.M_LT = np.asarray(Js["C"]["LT"])
        self._calib_current = bool(getattr(self.par, "calib_HA", False))
        return self

    def get_HA_funcs(self):
        return None

    def get_HA_ss(self, calib=False, print_MPCs=False):
        self.steady_state(calib=calib, print_MPCs=print_MPCs)
        return self.par.HA_ss_dict

    def _ra_household_jacobians(self, T=None):
        T = self.par.T if T is None else T
        return ra_household_block.jacobian(
            sj.SteadyStateDict(self._ss_dict),
            inputs=["Z", "div_out", "Tax"],
            outputs=["C"],
            T=T,
        )

    def get_RA_mpc(self, T=None):
        J = np.asarray(self._ra_household_jacobians(T=T)["C"]["Z"])
        return J[:, 0], J

    def print_calibration(self):
        print("=" * 50)
        print("SSJ calibration summary")
        print("=" * 50)
        for k in ["Y", "C", "A", "VA", "Z", "div", "B"]:
            print(f"  {k:12s} = {float(np.asarray(getattr(self.ss, k)).reshape(-1)[0]):.6f}")
        print(f"  beta_HA     = {self.par.beta_HA:.6f}")
        print(f"  vartheta     = {self.par.vartheta:.3f}")
        if hasattr(self.par, "M_LT"):
            mpc_ann_lt = annualize(np.asarray(self.par.M_LT)[:, 0])[0]
            mpc_q_div = np.asarray(self.par.M_Pi)[0, 0]
            print(f"  MPC target  = {self.par.MPC_target:.3f}")
            print(f"  MPC_ann LT  = {mpc_ann_lt:.6f}")
            print(f"  MPC_Q div   = {mpc_q_div:.6f}")
        print("=" * 50)


def get_HA_model(newpars=None, x0=None, T=200):
    pars = dict(newpars or {})
    if x0 is not None:
        pars["x0"] = np.asarray(x0, dtype=float)
    return SSJNotebookModel("HA", T=T, newpars=pars)


def get_cached_HA_model(newpars=None, x0=None, T=200, cache_dir=None):
    """Reuse a fully calibrated HA model across notebook kernel restarts."""
    if cache_dir is None:
        return get_HA_model(newpars, x0=x0, T=T), False

    import hashlib
    import importlib.metadata
    import os
    import pickle
    import sys

    cache_dir = Path(cache_dir)
    identity = (
        int(T),
        dict(newpars or {}),
        None if x0 is None else np.asarray(x0, dtype=float),
        sys.version_info[:3],
        np.__version__,
        importlib.metadata.version("sequence-jacobian"),
        importlib.metadata.version("scipy"),
        importlib.metadata.version("numba"),
    )
    digest = hashlib.sha256(Path(__file__).read_bytes() + pickle.dumps(identity, protocol=5)).hexdigest()
    cache_path = cache_dir / f"HA_{digest}.pkl"
    try:
        with cache_path.open("rb") as f:
            return pickle.load(f), True
    except FileNotFoundError:
        pass

    model = get_HA_model(newpars, x0=x0, T=T)
    cache_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
    with temporary_path.open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary_path, cache_path)
    return model, False


def get_RA_model(newpars=None, x0=None, T=200):
    pars = dict(newpars or {})
    if x0 is not None:
        pars["x0"] = np.asarray(x0, dtype=float)
    return SSJNotebookModel("RA", T=T, newpars=pars)


def IRF_lin(model, unknowns, shocks, scale=0.1, upars=None, do_lvl=False, **kwargs):
    ss = dict(model._ss_dict)
    if upars:
        ss.update(upars)
    for k, v in model.ss.__dict__.items():
        if k in ss and isinstance(v, np.ndarray) and v.shape == (1,):
            ss[k] = float(v[0])
    for k, v in model.par.__dict__.items():
        if k in {"bond_q", "bond_q_ss"}:
            continue
        if k in ss and isinstance(v, (int, float, np.floating)):
            ss[k] = float(v)
    if all(k in ss for k in ("PF", "P", "CF", "XF", "PX_M_P", "tau")):
        ss["imports_guess"] = (
            ss["PF"] / ss["P"] * ss["CF"]
            + ss["XF"] * ss["PX_M_P"] / (1.0 + ss["tau"])
        )
    if getattr(model, "kind", "HA").upper() == "RA":
        ss["M_RA"] = np.asarray(model.par.M_RA)
        ss["ss_Z"] = _scalar(ss.get("Z", ss.get("ss_Z")))
        ss["ss_inc"] = _scalar(ss["Z"]) + _scalar(ss["div"]) - _scalar(ss["Tax"])
        ss["ss_CR"] = _scalar(ss["C"])
        ss["ss_A"] = _scalar(ss["A"])
        ss["CR"] = _scalar(ss.get("CR", ss["C"]))
        ss["total_budget"] = 0.0
        ss["sHtM"] = float(getattr(model.par, "sHtM", 0.0))
    shock_base = {k: np.asarray(v, dtype=float) for k, v in dict(shocks).items()}
    stale_base_unknowns = ["piW", "Y", "piF", "piH", "imports_guess", "OS_guess"]
    unknowns = list(UNKNOWN_FULL if unknowns is None else unknowns)
    if unknowns == stale_base_unknowns:
        unknowns = list(UNKNOWN_FULL)
    targets_arg = kwargs.pop("targets", None)
    if targets_arg is None:
        if unknowns == UNKNOWN_FULL:
            targets = list(TARGET_FULL)
        elif unknowns == UNKNOWN_BASE:
            targets = list(TARGET_BASE)
        else:
            par_targets = list(getattr(model.par, "targets", []))
            targets = par_targets if len(par_targets) == len(unknowns) else list(TARGET_FULL)
    else:
        targets = list(targets_arg)
    if float(getattr(model.par, "alpha_K", 0.0)) > 0.0:
        if "K" not in unknowns:
            unknowns.append("K")
        investment_target = _investment_target_name(model)
        if investment_target == "Kfoc":
            if "qI" not in unknowns:
                unknowns.append("qI")
            for target in ["qI_res", "Kfoc"]:
                if target not in targets:
                    targets.append(target)
        elif investment_target not in targets:
            targets.append(investment_target)
    Js = kwargs.pop("Js", None)
    cache_factorization = kwargs.pop("cache_factorization", False)
    if cache_factorization and Js is not None:
        raise ValueError("cache_factorization requires the model's own household Jacobian")
    if Js is None and getattr(model, "kind", "HA").upper() == "HA":
        Js = _cached_household_jacobian(ss, len(next(iter(shock_base.values()))))
    irf = solve_sj_impulse(
        ss,
        shock_base,
        unknowns=unknowns,
        targets=targets,
        kind=getattr(model, "kind", "HA"),
        Js=Js,
        cache_factorization=cache_factorization,
    )
    out = {k: np.asarray(v) for k, v in irf.items()}
    if do_lvl:
        for k, v in list(out.items()):
            if k in ss and isinstance(ss[k], (int, float, np.floating)):
                out[k] = v + ss[k]
    return out


class _JMReplacement:
    @staticmethod
    def IRF_lin(*args, **kwargs):
        return IRF_lin(*args, **kwargs)


JM = _JMReplacement()
