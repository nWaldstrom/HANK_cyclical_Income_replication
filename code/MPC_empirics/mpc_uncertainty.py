"""Pointwise uncertainty for SCF share-on-predicted-MPC fits.

SCF sampling variance uses the Federal Reserve's 999 bootstrap replicates
(WT1B* times MM*) on the first implicate. Imputation variance uses the five
implicates. FKZ first-stage variance uses an HC1 covariance for its weighted
regression and is propagated through the SCF fit by a numerical delta method.
The FKZ term assumes independent survey respondents conditional on the supplied
survey weights; no FKZ replicate weights are available in this package.
"""

from pathlib import Path
from urllib.request import Request, urlopen
import zipfile

import numpy as np
import pandas as pd


REPLICATE_URL = "https://www.federalreserve.gov/econres/files/scf2013rw1s.zip"


def _replicate_archive(data_dir):
    archive = Path(data_dir) / "scf2013rw1s.zip"
    if not archive.exists():
        request = Request(REPLICATE_URL, headers={
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://www.federalreserve.gov/econres/scf_2013.htm",
        })
        temporary = archive.with_suffix(".zip.part")
        try:
            with urlopen(request, timeout=60) as source, temporary.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
            temporary.replace(archive)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(
                f"Download the official 2013 SCF replicate weights from {REPLICATE_URL} "
                f"and place the ZIP at {archive}"
            ) from exc
    return archive


def _weighted_line(x, y, weight):
    """Return intercept and slope of a weighted linear fit, omitting 0/0 shares."""
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(weight) & (weight > 0)
    x, y, weight = x[valid], y[valid], weight[valid]
    sw = weight.sum()
    xm = np.dot(weight, x) / sw
    ym = np.dot(weight, y) / sw
    slope = np.dot(weight, (x - xm) * (y - ym)) / np.dot(weight, (x - xm) ** 2)
    return np.array([ym - slope * xm, slope])


def _implicate_fits(predicted_mpc, share, scf):
    implicate = _implicate_numbers(scf)
    if set(np.unique(implicate)) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected all five SCF implicates")
    weights = scf["wgt"].to_numpy()
    return np.array([
        _weighted_line(predicted_mpc[implicate == i], share[implicate == i],
                       weights[implicate == i])
        for i in range(1, 6)
    ])


def _implicate_numbers(scf):
    # The public file adds 65536 to Y1 for some cases as a disclosure measure.
    difference = scf["Y1"].to_numpy() - 10 * scf["YY1"].to_numpy()
    return ((difference - 1) % 65536 + 1).astype(int)


def _sampling_covariance(predicted_mpc, share, scf, data_dir):
    implicate = _implicate_numbers(scf)
    first = implicate == 1
    ids = scf.loc[first, "YY1"].to_numpy()
    archive = _replicate_archive(data_dir)
    columns = ["YY1"] + [f"WT1B{i}" for i in range(1, 1000)] + [
        f"MM{i}" for i in range(1, 1000)
    ]
    with zipfile.ZipFile(archive) as z, z.open("p13_rw1.dta") as source:
        replicates = pd.read_stata(source, columns=columns,
                                   convert_categoricals=False).set_index("YY1").loc[ids]
    base = np.nan_to_num(replicates[[f"WT1B{i}" for i in range(1, 1000)]].to_numpy(),
                         nan=0.0)
    multiplicity = np.nan_to_num(replicates[[f"MM{i}" for i in range(1, 1000)]].to_numpy(),
                                 nan=0.0)
    weights = base * multiplicity
    x, y = predicted_mpc[first], share[first]
    valid = np.isfinite(x) & np.isfinite(y)
    x, y, weights = x[valid], y[valid], weights[valid]

    sw = weights.sum(axis=0)
    sx = x @ weights
    sy = y @ weights
    sxx = (x * x) @ weights
    sxy = (x * y) @ weights
    slope = (sxy - sx * sy / sw) / (sxx - sx * sx / sw)
    fits = np.column_stack((sy / sw - slope * sx / sw, slope))
    if not np.isfinite(fits).all():
        raise ValueError("An SCF replicate produced a degenerate fit")
    return np.cov(fits, rowvar=False, ddof=1)


def fit_with_uncertainty(scf, share, first_stage, data_dir):
    """Return fitted line coefficients and their two-stage covariance matrix.

    The line is the mean of the five implicate-specific WLS fits. Its covariance
    is SCF replicate variance + 6/5 imputation variance + propagated HC1 FKZ
    coefficient variance. Independent datasets make the covariance sum valid to
    first order. Use [1, x] @ covariance @ [1, x] for pointwise variance.
    """
    share = np.asarray(share, dtype=float)
    names = first_stage.params.index
    design = np.column_stack([
        np.ones(len(scf)) if name == "Intercept" else scf[name].to_numpy()
        for name in names
    ])
    beta = first_stage.params.to_numpy()

    def fit_at(coefficients):
        mpc = np.clip(design @ coefficients, 0, 1)
        return _implicate_fits(mpc, share, scf).mean(axis=0)

    mpc = np.clip(design @ beta, 0, 1)
    implicate_fits = _implicate_fits(mpc, share, scf)
    estimate = implicate_fits.mean(axis=0)
    imputation_cov = 1.2 * np.cov(implicate_fits, rowvar=False, ddof=1)
    sampling_cov = _sampling_covariance(mpc, share, scf, data_dir)

    # Centered differences propagate the first-stage coefficient covariance
    # through both clipping and the SCF weighted linear fit.
    jacobian = np.empty((2, len(beta)))
    for j in range(len(beta)):
        step = 1e-5 * max(1.0, abs(beta[j]))
        plus, minus = beta.copy(), beta.copy()
        plus[j] += step
        minus[j] -= step
        jacobian[:, j] = (fit_at(plus) - fit_at(minus)) / (2 * step)
    fkz_cov = first_stage.get_robustcov_results(cov_type="HC1").cov_params()
    first_stage_cov = jacobian @ fkz_cov @ jacobian.T
    total_cov = sampling_cov + imputation_cov + first_stage_cov
    return estimate, total_cov, {
        "SCF sampling": sampling_cov,
        "SCF imputation": imputation_cov,
        "FKZ first stage": first_stage_cov,
    }
