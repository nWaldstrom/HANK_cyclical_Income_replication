# Replication guide by manuscript result

Figure and table numbers follow the November 2026 manuscript. Paths are relative to the replication package root.

## Figures

| Figure | Collected figure PDF | Producer and notebook section | Generated file |
| --- | --- | --- | --- |
| 1a | `output/figures/calib/iMPCs.pdf` | code/model/main.ipynb — Household MPCs | `code/model/figs/calib/iMPCs.pdf` |
| 1b | `output/figures/calib/iMPCs_Z.pdf` | code/model/main.ipynb — Household MPCs | `code/model/figs/calib/iMPCs_Z.pdf` |
| 1c | `output/figures/calib/iMPCs_div.pdf` | code/model/main.ipynb — Household MPCs | `code/model/figs/calib/iMPCs_div.pdf` |
| 2a | `output/figures/data/MPC_income_concentration.pdf` | code/MPC_empirics/mpc_income_scatter.py | `code/MPC_empirics/output/MPC_income_concentration.pdf` |
| 2b | `output/figures/data/MPC_scatter_twin.pdf` | code/MPC_empirics/mpc_income_scatter.py | `code/MPC_empirics/output/MPC_scatter_twin.pdf` |
| 3 | `output/figures/positive/markup_base_RA_HA_equal_HA.pdf` | code/model/main.ipynb — Markup shocks | `code/model/figs/positive/markup_base_RA_HA_equal_HA.pdf` |
| 4 | `output/figures/positive/markup_profit_corr.pdf` | code/model/main.ipynb — Profit-income distribution | `code/model/figs/positive/markup_profit_corr.pdf` |
| 5a | `output/figures/positive/markup_flexP.pdf` | code/model/main.ipynb — Price flexibility | `code/model/figs/positive/markup_flexP.pdf` |
| 5b | `output/figures/positive/markup_flexW.pdf` | code/model/main.ipynb — Wage flexibility | `code/model/figs/positive/markup_flexW.pdf` |
| 6 | `output/figures/positive/costpush_base_RA_HA_equal_HA.pdf` | code/model/main.ipynb — Imported material-price (cost-push) shocks | `code/model/figs/positive/costpush_base_RA_HA_equal_HA.pdf` |
| 7a | `output/figures/positive/government_spending_responses.pdf` | code/model/main.ipynb — Government spending shocks | `code/model/figs/positive/government_spending_responses.pdf` |
| 7b | `output/figures/positive/government_spending_responses_flex_wage.pdf` | code/model/main.ipynb — Government spending shocks | `code/model/figs/positive/government_spending_responses_flex_wage.pdf` |
| 8 | `output/figures/positive/tau_rhoB_tradeel.pdf` | code/model/main.ipynb — Rebate timing and trade elasticities | `code/model/figs/positive/tau_rhoB_tradeel.pdf` |
| A.1 | `output/figures/positive/costpush_source_attribution.pdf` | code/model/costpush_attribution.py | `code/model/figs/positive/costpush_source_attribution.pdf` |
| A.2 | `output/figures/positive/markup_equiv_costpush.pdf` | code/model/main.ipynb — Markup and material-price shock equivalence | `code/model/figs/positive/markup_equiv_costpush.pdf` |
| A.3 | `output/figures/positive/markup_equiv_costpush_elasticity.pdf` | code/model/main.ipynb — Elasticity of substitution | `code/model/figs/positive/markup_equiv_costpush_elasticity.pdf` |
| A.4 | `output/figures/positive/monpol_responses.pdf` | code/model/main.ipynb — Monetary policy shock | `code/model/figs/positive/monpol_responses.pdf` |
| A.5 | `output/figures/positive/monpol_responses_flex_wage.pdf` | code/model/main.ipynb — Monetary policy shock | `code/model/figs/positive/monpol_responses_flex_wage.pdf` |
| A.6 (left) | `output/figures/positive/markup_Fisher.pdf` | code/model/main.ipynb — Fisher effects | `code/model/figs/positive/markup_Fisher.pdf` |
| A.6 (right) | `output/figures/positive/Fisher_markup_duration.pdf` | code/model/main.ipynb — Fisher effects | `code/model/figs/positive/Fisher_markup_duration.pdf` |
| A.7 | `output/figures/positive/Fisher_borrower_saver.pdf` | code/model/main.ipynb — Fisher effects | `code/model/figs/positive/Fisher_borrower_saver.pdf` |
| A.8 | `output/figures/positive/markup_investment.pdf` | code/model/main.ipynb — Investment | `code/model/figs/positive/markup_investment.pdf` |
| A.9 | `output/figures/positive/markup_fiscal_policy.pdf` | code/model/main.ipynb — Fiscal transfers | `code/model/figs/positive/markup_fiscal_policy.pdf` |
| A.10 | `output/figures/positive/markup_monetary_policy.pdf` | code/model/main.ipynb — Monetary policy | `code/model/figs/positive/markup_monetary_policy.pdf` |
| A.11 | `output/figures/positive/markup_wageindex.pdf` | code/model/main.ipynb — Wage indexation | `code/model/figs/positive/markup_wageindex.pdf` |

## Tables

| Table | Location in manuscript | Producer |
| --- | --- | --- |
| 1 — Calibration | Inline in the quantitative section | `code/model/model.py` and the Steady-state calibration section of `code/model/main.ipynb`; cited targets are listed in the table. |
| 2 — First-year decomposition and present-value output effects | Quantitative section | `code/model/main.ipynb`, Quantitative summary tables section, followed by `code/model/run_tariff_checks.py --update-tables`, generating `code/model/tables/summary_table.tex`. |
| Tariff-only decomposition | Supplementary numerical results | Same section and checker, generating `code/model/tables/tariff_decomposition.tex`. |

## Numerical statements

| Manuscript location | Reported results and how to reproduce |
| --- | --- |
| Section on the calibration of MPCs | Annual transfer MPC target 0.51, annual labor-income MPC about 0.4, annual profit MPC target 0.04. Run the steady state and dynamic MPC sections of the notebook. The cited empirical target estimates come from the references in the manuscript. |
| Markup shock calibration | Trade openness 42% of GDP, imported final consumption share 25%, labor share about 0.855, price Phillips slope 0.17, wage Phillips slope 0.01. See Table 1, the baseline model defaults and steady state notebook cells. |
| Government spending and markup cyclicality | Target cumulative markup elasticity 0.67, implied coefficients approximately 0.96 and 4.19 for wage slopes 0.01 and 0.2. Run government spending and monetary-policy notebook cells, using the calibration helper in `code/model/government_calibration.py`. |
| Quantitative calibration | Discount factor approximately 0.979, calibrated wealth-to-GDP approximately 10.8, RANK stationarity parameter 0.0003; steady-state calibration in the notebook and model. Other fixed parameters and shock sizes are documented in Table 1 and the manuscript calibration section. |
| Quantitative decomposition | Price pass-through accounts for 67% of first-year markup contraction. Fiscal wage-feedback shares are 2% and 17%; procyclical markups change first-year output from 0.89% to 0.75% and 1.14% to 0.74%. Tariff HANK output changes from 3.77% to 5.10% under immediate rebates and to 0.62% under low trade elasticity and delayed rebates. Markup NPV is zero in the open economy and -6.22% in the closed HANK economy. All are reported in Table 2 and generated by the Quantitative summary tables section. |
| Quantitative cost-push attribution | Roughly half domestic redistribution and half foreign leakage, including feedback effects; run `code/model/costpush_attribution.py` and inspect generated attribution diagnostics and Figure A.1. |
| Appendix, heterogeneous import shares | NPV around 1.7% when households at the 25th earnings percentile import 10 percentage points more than those at the 75th percentile. See `code/model/import_mpc_npv.py`. |
| Appendix, Fisher effects | Duration 4.5 years with bond parameter 0.94 and borrowing limit of minus one quarter’s steady-state labor income. See the Fisher effects notebook section and Figure A.6. |

External empirical estimates cited in the text are documented in the bibliography. The analytical propositions and corollaries derive from the manuscript model; the supplementary proposition-check scripts provide numerical checks.

