"""Check fiscal timing and accounting in the sequence-space fiscal block.

Run from the repository root: python code/proposition_checks/test_fiscal_rule.py
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import sequence_jacobian as sj

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from model import calibrated_fiscal_feedback, fiscal_block, get_RA_model


class FiscalRuleTests(unittest.TestCase):
    def test_frequency_and_tax_base_conversion(self):
        # Gross output deliberately differs from GDP to catch denominator errors.
        ss = dict(Z=.8, GDP=1., Y=1.5)
        self.assertAlmostEqual(calibrated_fiscal_feedback(ss), .02)
        self.assertAlmostEqual(calibrated_fiscal_feedback(ss, periods_per_year=1), .08)
        self.assertAlmostEqual(calibrated_fiscal_feedback(ss, annual_tax_response=.2), .04)
        self.assertAlmostEqual(calibrated_fiscal_feedback(dict(Z=8., GDP=10.)), .02)

    def test_model_default_and_explicit_override(self):
        automatic = get_RA_model(T=12)
        self.assertAlmostEqual(automatic.par.rho_B,
                               calibrated_fiscal_feedback(automatic._ss_dict))
        explicit = get_RA_model(newpars={'rho_B': .04}, T=12)
        self.assertAlmostEqual(explicit.par.rho_B, .04)
        self.assertAlmostEqual(explicit._ss_dict['rho_B'], .04)

    def test_budget_and_incidence(self):
        horizon = 120
        time = np.arange(horizon)
        zero = np.zeros(horizon)
        rate, debt_ss = 0.01, 8.0
        feedback = calibrated_fiscal_feedback(dict(Z=.8, GDP=1.))
        shocks = dict(G=.01 * .8**time, TZ=.003 * .7**time,
                      tau=.02 * .85**time, r=.001 * .5**time)
        cases = [{name: path} for name, path in shocks.items()] + [shocks]
        for balanced_budget in (False, True):
            for tax_rich in (False, True):
                for case in cases:
                    with self.subTest(balanced_budget=balanced_budget,
                                      tax_rich=tax_rich, shocks=list(case)):
                        ss = sj.SteadyStateDict(dict(
                            r=rate, B=debt_ss, Bss=debt_ss, rss=rate,
                            TZ=0., tau=0., imports_guess=.5, rho_B=feedback,
                            TaxRich=tax_rich, G=0., balanced_budget=balanced_budget))
                        # Independent first-order government budget recursion.
                        debt, taxes = np.zeros(horizon), np.zeros(horizon)
                        for t in range(horizon):
                            lag = debt[t - 1] if t else 0.
                            deficit = ((1 + rate) * lag + debt_ss * case.get('r', zero)[t]
                                       + case.get('G', zero)[t] + case.get('TZ', zero)[t]
                                       - .5 * case.get('tau', zero)[t])
                            taxes[t] = deficit if balanced_budget else feedback * lag
                            debt[t] = deficit - taxes[t]
                        response = fiscal_block.impulse_linear(ss, {'B': debt, **case})
                        np.testing.assert_allclose(response['fiscal_res'], 0, atol=1e-9)
                        np.testing.assert_allclose(response['Tax'],
                                                   0 if tax_rich else taxes, atol=1e-9)
                        np.testing.assert_allclose(response['Tdiv'],
                                                   -taxes if tax_rich else 0, atol=1e-9)
                        if balanced_budget:
                            np.testing.assert_allclose(debt, 0, atol=1e-12)
                        else:
                            self.assertEqual(taxes[0], 0.)

    def test_zero_feedback_fixes_taxes(self):
        ss = sj.SteadyStateDict(dict(
            r=.01, B=8., Bss=8., rss=.01, TZ=0., tau=0., imports_guess=.5,
            rho_B=0., TaxRich=False, G=0., balanced_budget=False))
        response = fiscal_block.impulse_linear(ss, {'B': np.ones(10) * .02})
        np.testing.assert_allclose(response['Tax'], 0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
