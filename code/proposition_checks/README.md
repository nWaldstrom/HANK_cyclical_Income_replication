# Numerical checks

From the repository root:

```sh
python code/proposition_checks/verify_all_props.py
python code/proposition_checks/test_fiscal_rule.py
python code/proposition_checks/test_tariffs.py
```

- verify_all_props.py checks the static scalar counterparts of the propositions and corollaries against primitive solutions over 2,000 draws from a fixed-seed pseudorandom generator. It reports maximum errors and exits nonzero when a tolerance is exceeded.
- test_fiscal_rule.py verifies the fiscal timing, budget and incidence rules in the sequence-space implementation.
- test_tariffs.py independently checks tariff price pass-through and present-value accounting against a nonlinear price-wage system and the income and goods-market budgets.

These scripts require NumPy, SciPy and sequence-jacobian. The main notebook, cost-push attribution and tariff integration checks provide additional checks in the full dynamic model.
