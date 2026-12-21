# Numerical model

The main notebook calibrates the representative-agent (RANK) and heterogeneous-agent (HANK) models, using the public sequence-jacobian package. All calibration parameters and transcribed empirical MPC targets used in the model are in the notebook and model implementation.

From the repository root, use `python run_all.py` for the integrated workflow. To inspect or execute the notebook directly, open `code/model/main.ipynb` in Jupyter. In a terminal, the following commands reproduce and validate the model analysis:

```sh
cd code/model
python -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output main.executed.ipynb main.ipynb
python costpush_attribution.py
python run_tariff_checks.py --update-tables
python import_mpc_npv.py
```

The notebook uses a 1,300-quarter horizon and restricts BLAS threads on dense solves. The baseline steady-state and impulse-response caches are generated in `.cache/`. The first execution may be substantially slower than subsequent executions. No private sequence-space fork is needed by the APIs used in the code.

## Results

| Analysis | Generator | Generated paths relative to this directory |
| --- | --- | --- |
| Intertemporal MPC calibration | main.ipynb | figs/calib/iMPCs.pdf, iMPCs_Z.pdf, iMPCs_div.pdf |
| Markup shock and nominal rigidities | main.ipynb | figs/positive/markup_base_RA_HA_equal_HA.pdf, markup_flexP.pdf, markup_flexW.pdf, markup_profit_corr.pdf |
| Markup policy and extensions | main.ipynb | figs/positive/markup_fiscal_policy.pdf, markup_monetary_policy.pdf, markup_wageindex.pdf, markup_investment.pdf |
| Fisher effects | main.ipynb | figs/positive/markup_Fisher.pdf, Fisher_markup_duration.pdf, Fisher_borrower_saver.pdf |
| Imported-material shocks | main.ipynb | figs/positive/costpush_base_RA_HA_equal_HA.pdf, markup_equiv_costpush.pdf, markup_equiv_costpush_elasticity.pdf |
| Government spending and monetary shocks | main.ipynb | figs/positive/government_spending_responses.pdf, government_spending_responses_flex_wage.pdf, monpol_responses.pdf, monpol_responses_flex_wage.pdf |
| Tariff responses | main.ipynb | figs/positive/tau_rhoB_tradeel.pdf |
| Quantitative summary table and tariff decomposition | main.ipynb, run_tariff_checks.py | tables/summary_table.tex, tables/tariff_decomposition.tex, tables/tariff_checks.json, tables/tariff_checked_paths.npz |
| Domestic redistribution versus foreign leakage | costpush_attribution.py | figs/positive/costpush_source_attribution.pdf, tables/costpush_attribution.csv, tables/costpush_attribution.json, tables/costpush_attribution_diagnostics.json |
| Heterogeneous import shares and markup NPV | import_mpc_npv.py | figs/import_mpc/markup_npv.pdf |

The notebook's calibration and printed output provide the calibration and comparative-static numerical statements in the manuscript. The cost-push attribution JSON records first-year contribution shares, NPV and diagnostic errors. The import-share script reproduces the Appendix footnote exercise in which households at the 25th percentile import 10 percentage points more than households at the 75th percentile. It prints the resulting NPV of output under both common and heterogeneous import shares.

The published summary table has minor formatting edits relative to the generated table, including rounding of fiscal calibration labels. Its numeric cells should agree at the displayed precision.

## Dependencies

Python, sequence-jacobian 1.0.0, numpy, scipy, numba (via sequence-jacobian), pandas, matplotlib, threadpoolctl, IPython, Jupyter, nbconvert, nbformat and ipykernel. See the repository environment definition for versions.

See [../proposition_checks/README.md](../proposition_checks/README.md) for additional numerical checks.
