"""Independent checks for tariff pass-through and present-value accounting."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.optimize import root

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from tariff_analysis import tariff_passthrough, tariff_npv


def model(T=1):
    p = SimpleNamespace(T=T, alpha=.25, alpha_L=.8546884348647678,
                        markup=1.2, kappa_p=.17, kappa_w=.01,
                        alpha_star=.42, eta=1.3)
    W = (1 / p.markup - (1 - p.alpha_L)) / p.alpha_L
    return SimpleNamespace(par=p, ss=SimpleNamespace(W=W, beta=0., r=.01))


class TariffChecks(unittest.TestCase):
    def test_nonlinear_price_wage_system(self):
        m = model()
        p, W = m.par, m.ss.W
        def solve(tau):
            # Constant Q=1 and the nonlinear CES CPI fix P_H/P.
            h = ((1 - p.alpha * (1 + tau)**(1 - p.eta))
                 / (1 - p.alpha))**(1 / (1 - p.eta))
            def residual(x):
                w, P = x
                PH, wage_growth = h * P, w * P / W
                mc = p.alpha_L * w + (1 - p.alpha_L) * (1 + tau)
                return [(PH - 1) * PH - p.kappa_p * (mc - h / p.markup),
                        (wage_growth - 1) * wage_growth - p.kappa_w * (W / w - 1)]
            sol = root(residual, [W, 1.], tol=1e-11)
            self.assertLess(np.max(np.abs(residual(sol.x))), 1e-11)
            return sol.x[0]
        eps = 1e-5
        numerical = (solve(eps) - solve(-eps)) / (2 * eps)
        self.assertAlmostEqual(numerical, -tariff_passthrough(m)[0, 0], places=8)

    def test_rigid_prices_still_transmit_consumer_tariff(self):
        m = model()
        m.par.kappa_p = 0.
        # Wages/consumer CPI still move even though home prices are fixed.
        expected = m.ss.W * m.par.alpha / (1 - m.par.alpha) / (1 + m.par.kappa_w)
        self.assertAlmostEqual(tariff_passthrough(m)[0, 0], expected)

    def test_rank_basket_matches_aggregate_budget(self):
        from model import get_RA_model
        m = get_RA_model(newpars={'ss_A_RA': 12.}, T=4)
        ss = m._ss_dict
        self.assertAlmostEqual(ss['C_HOME'] + ss['C_FOREIGN'], ss['C'], places=11)
        self.assertAlmostEqual(ss['C_HOME'], ss['CH'], places=11)
        self.assertAlmostEqual(ss['C_FOREIGN'], ss['CF'], places=11)

    def test_pv_from_income_and_goods_market_budget(self):
        m = model(T=800)
        p = m.par
        tau = .1 * .85 ** np.arange(p.T)
        q = (1 + m.ss.r)**(-np.arange(p.T))
        imports = 1 / p.alpha_L - (1 - p.alpha)
        private_cost = imports / (1 - p.alpha)
        switching = p.alpha * p.eta * (1 + p.alpha_star / (1 - p.alpha))
        # Solve the two independent scalar PV budget equations directly:
        # PVC = alpha_L PVY - private_cost PVtau + imports PVtau
        # PVY = (1-alpha) PVC + switching PVtau.
        lhs = np.array([[-p.alpha_L, 1.], [1., -(1 - p.alpha)]])
        rhs = np.array([(imports - private_cost) * (q @ tau), switching * (q @ tau)])
        PVY, _ = np.linalg.solve(lhs, rhs)
        self.assertAlmostEqual(PVY, tariff_npv(m, tau), places=12)
        # Without expenditure switching tariffs reduce PV income/output.
        p.eta = 0.
        self.assertLess(tariff_npv(m, tau), 0.)


if __name__ == '__main__':
    unittest.main()
