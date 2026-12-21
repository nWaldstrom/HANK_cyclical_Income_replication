"""Fiscal-shock markup calibration: Nekarda and Ramey (2020), Table 2.

Match the ratio of cumulative log-markup to log-output responses over quarters
0,...,19 to 0.67, at the main.ipynb baseline (T=1300). The monetary-policy
illustration reuses these fiscal-calibrated coefficients; it is not retargeted.
Recalibrate if the baseline parameters or fiscal shock process change.
"""
import numpy as np

MARKUP_ELASTICITY_TARGET = 0.67
MARKUP_ELASTICITY_QUARTERS = 20
# Rounded T=1300 baseline solutions give the one-dimensional solver a nearby start.
PROCYCLICAL_MARKUP_INITIAL_GUESSES = {0.01: 0.96, 0.2: 4.19}


def fiscal_markup_elasticity(model, irfs):
    """Ratio of undiscounted sums of relative responses, not impact ratios."""
    horizon = MARKUP_ELASTICITY_QUARTERS
    mu = float(np.asarray(model.par.markup).squeeze())
    output = float(np.asarray(model.ss.Y).squeeze())
    return float((np.asarray(irfs['markups'])[:horizon]/mu).sum() /
                 (np.asarray(irfs['Y'])[:horizon]/output).sum())


def fiscal_variant_label(case):
    coefficient = f"{case['procyc_mu']:.4f}" if case['procyc_mu'] else '0'
    return rf"$\kappa^W={case['kappa_w']:g},\ \lambda_\mu={coefficient}$"
