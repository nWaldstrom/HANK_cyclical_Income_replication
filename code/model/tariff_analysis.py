"""Tariff pass-through shared by notebook decompositions and verification."""

import numpy as np


def integrated_phillips(model):
    """Return price/wage level operators kappa * U * Psi."""
    T = int(model.par.T)
    dates = np.arange(T)
    distance = dates[None, :] - dates[:, None]
    beta = float(np.asarray(model.ss.beta).squeeze())
    psi = np.where(distance >= 0, beta ** np.maximum(distance, 0), 0.0)
    integrated = np.cumsum(psi, axis=0)
    return model.par.kappa_p * integrated, model.par.kappa_w * integrated


def tariff_passthrough(model, kappa_P=None, kappa_W=None):
    """Positive coefficient in dw = ThetaW dY - ThetaTau dtau.

    Retains -(1/mu)d(P_H/P) in the CPI-deflated price Phillips curve.
    The direct solve also covers kappa_p=0 without inverting kappa_P.
    """
    if kappa_P is None or kappa_W is None:
        kappa_P, kappa_W = integrated_phillips(model)
    p = model.par
    alpha = float(np.asarray(p.alpha).squeeze())
    alpha_L = float(np.asarray(p.alpha_L).squeeze())
    mu = float(np.asarray(p.markup).squeeze())
    W = float(np.asarray(model.ss.W).squeeze())
    eye = np.eye(int(p.T))
    a_tau = alpha / (1 - alpha)
    lhs = eye + kappa_W + alpha_L * W * kappa_P
    rhs = W * (a_tau * eye + (1 - alpha_L + a_tau / mu) * kappa_P)
    return np.linalg.solve(lhs, rhs)


def tariff_npv(model, shock):
    """Infinite-horizon PV identity evaluated on the supplied shock horizon.

    Requires household PV conditions and budget-consistent revenue rebates.
    Returns output in levels; table normalization is applied by the caller.
    """
    p = model.par
    alpha = float(np.asarray(p.alpha).squeeze())
    alpha_L = float(np.asarray(p.alpha_L).squeeze())
    alpha_star = float(np.asarray(p.alpha_star).squeeze())
    eta = float(np.asarray(p.eta).squeeze())
    r = float(np.asarray(model.ss.r).squeeze())
    imports = 1 / alpha_L - (1 - alpha)
    if imports <= 0:
        raise ValueError('Tariff NPV requires positive imports')
    q = (1 + r) ** (-np.arange(len(shock)))
    return (alpha / alpha_L
            * (eta * (1 + alpha_star / (1 - alpha)) - imports)
            / imports * (q @ np.asarray(shock)))
