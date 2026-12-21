# Empirical MPC figures

From the replication repository root:

```bash
python data/prepare_data.py
python code/MPC_empirics/mpc_income_scatter.py
```

The first command downloads and verifies the empirical inputs (see [data README](../../data/README.md)). The second uses the FKZ regression sample to predict household MPCs in the 2013 SCF and estimates income-weighted MPCs and uncertainty. It uses the common plotting settings in `code/model/global_fig_settings.py`.

The script prints the regression coefficients, sample sizes, predicted MPC summaries, wage- and capital-income-weighted MPCs, and covariance components for the fitted income-share relationship. It generates the two PDF figures used in the paper in its local `output/` directory.

- `MPC_scatter_twin.pdf`
- `MPC_income_concentration.pdf`

The Python dependencies are NumPy, pandas, SciPy, statsmodels and matplotlib. No Stata installation is needed for these figures.

To use data files stored in another location, run the data preparation script with `--data-dir` pointing to that location and set the environment variable `MPC_DATA_DIR` to the same directory before running the empirical analysis.
