# Aggregate Demand and the Cyclical Distribution of Income

Replication package for Nicolai Waldstrøm, [*Aggregate Demand and the Cyclical Distribution of Income*](https://nwaldstrom.netlify.app/files/research/HANK_Redist_nov2026.pdf) (November 2026 manuscript). [Local PDF copy](HANK_Redist_nov2026.pdf).

This repository contains the sequence-space quantitative model, the empirical MPC analysis, analytical checks. The model generates the main-text and appendix figures and the quantitative decomposition table.

## Requirements

- Conda or Miniforge, with a Python environment created from `environment.yml`.
- Internet access for the first retrieval of the three empirical data files, or local copies from the archives described in [data/README.md](data/README.md).
- Sufficient time and memory for the long-horizon HANK calculations. Dense Jacobian and general-equilibrium solves use horizons up to 1,300 quarters. Several runs can be computationally expensive and the first run creates reusable caches. Measured runtime and peak memory are pending a complete fresh execution.

The Python environment specifies the versions found in the author's local environment, including Python 3.13.9 and sequence-jacobian 1.0.0. Its installation has yet to be verified in a clean environment.

## Reproduce the results

From the repository root:

```sh
conda env create -f environment.yml
conda activate hank_supply
python run_all.py
```

The runner retrieves and verifies the empirical inputs, runs the empirical analysis and model notebook, executes the cost-push attribution, tariff and import-share exercises, and runs standalone numerical proposition checks. It collects the 25 manuscript figure PDFs and the numerical table in `output/`.

Additional commands are available for individual workflows:

```sh
python run_all.py --only empirics
python run_all.py --only model
python run_all.py --only checks
```

The full workflow can also be run with `--skip-checks` when repeating figure and table production.

For offline empirical input preparation, see [data/README.md](data/README.md). If the three exact data files are already available in another directory, set the environment variable `MPC_DATA_DIR` to that directory's absolute path before running the replication script. The runner validates those files before using them.

## Repository contents

| Path | Contents |
| --- | --- |
| [code/model/](code/model/) | Quantitative HANK and RANK model, notebook, figure and table scripts |
| [code/MPC_empirics/](code/MPC_empirics/) | Empirical analysis of MPCs across income sources |
| [code/proposition_checks/](code/proposition_checks/) | Standalone numerical checks of propositions and implementation |
| [data/](data/) | Data sources, download instructions and SHA-256 verification code |
| [RESULTS.md](RESULTS.md) | Figure and table replication guide |
| `output/` | Generated figures, tables, execution notebook, logs and verification reports |

See [RESULTS.md](RESULTS.md) for a result-by-result map. The model and empirical directories include more detailed instructions for running their analyses independently.

## Verification

The runner records package versions, reports missing or stale outputs, checks that the summary table contains 120 finite numerical entries, and records SHA-256 fingerprints of generated figures.

**Replication status:** the package structure, source dependencies and references have been inspected. A clean Python environment installation, data-download execution and full numerical run are pending because Conda and Python are unavailable on the execution shell PATH, and direct Python execution was denied. No measured numerical runtime or fresh numerical agreement is claimed.

## Data and citation

The empirical scripts obtain the exact historical SCF data and FKZ inputs from their documented original repositories. Third-party dataset files are omitted from Git and checked against SHA-256 fingerprints of the inputs used for the paper. See [data/README.md](data/README.md) for source references and terms.

If using the code, please cite the paper. Machine-readable citation information is in [CITATION.cff](CITATION.cff).

## Code license

The original replication code is released under the [MIT License](LICENSE), copyright © 2026 Nicolai Waldstrøm. Third-party input data remain subject to the terms of their source repositories.
