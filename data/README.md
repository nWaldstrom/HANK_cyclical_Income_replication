# Empirical data

The two empirical MPC figures use three third-party survey files. The model simulations are calibrated in code and do not require these files. The raw survey records are obtained from their original repositories.

## Acquire the inputs

From the repository root, run:

```bash
python data/prepare_data.py
```

The downloader extracts just the two required Stata files from the original FKZ archive and downloads the SCF replicate weights. It checks all three inputs against the SHA-256 fingerprints of the versions used for the paper. An existing file is validated before reuse. Downloads may take several minutes.

For offline preparation, obtain the ZIP files manually and run:

```bash
python data/prepare_data.py --fkz-archive /path/to/FKZ_replication_package.zip --weights-archive /path/to/scf2013rw1s.zip
```

Alternatively, place the three exact files listed below directly in this directory and run the downloader to validate them. Consult the source repositories for their applicable data terms.

| Local file | Source |
|---|---|
| FKZdata.dta | Original FKZ replication archive, https://doi.org/10.5281/zenodo.4115399 |
| rscfp2013.dta | Historic 2013 SCF summary extract in the same FKZ archive |
| scf2013rw1s.zip | Federal Reserve Board, 2013 SCF Stata replicate weights, https://www.federalreserve.gov/econres/files/scf2013rw1s.zip |

Use the historical SCF extract distributed with FKZ. The Federal Reserve Board periodically updates its summary extract files to express dollar variables in newer price levels. A different extract would affect nominal income and wealth bracket assignments.

## Original sources

- Andreas Fuster, Greg Kaplan and Basit Zafar (2021), “What Would You Do with $500? Spending Responses to Gains, Losses, News, and Loans,” *Review of Economic Studies*, 88(4), 1760–1795. [Original paper](https://academic.oup.com/restud/article/88/4/1760/5962017). [Replication archive](https://doi.org/10.5281/zenodo.4115399).
- Board of Governors of the Federal Reserve System, [2013 Survey of Consumer Finances](https://www.federalreserve.gov/econres/scf_2013.htm). The replicate-weight ZIP supports the SCF sampling variance calculations.

The FKZ package provides the supplementary survey modules from the New York Fed Survey of Consumer Expectations and the historical SCF extract. The archived FKZ README describes the data provenance. Other FKZ datasets and Stata programs are unnecessary for these two figures.

## File fingerprints

The downloader defines the SHA-256 values for the three source files in `prepare_data.py`. If a source file changes, obtain the original version before repeating the analysis.
