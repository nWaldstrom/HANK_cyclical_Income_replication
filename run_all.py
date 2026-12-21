"""Reproduce the paper's figures, table, and numerical checks."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "code" / "model"
EMPIRICS = ROOT / "code" / "MPC_empirics"
CHECKS = ROOT / "code" / "proposition_checks"
OUTPUT = ROOT / "output"

# Figure paths relative to output/figures.
FIGURES = [
    "calib/iMPCs.pdf",
    "calib/iMPCs_Z.pdf",
    "calib/iMPCs_div.pdf",
    "data/MPC_income_concentration.pdf",
    "data/MPC_scatter_twin.pdf",
    "positive/markup_base_RA_HA_equal_HA.pdf",
    "positive/markup_profit_corr.pdf",
    "positive/markup_flexP.pdf",
    "positive/markup_flexW.pdf",
    "positive/costpush_base_RA_HA_equal_HA.pdf",
    "positive/government_spending_responses.pdf",
    "positive/government_spending_responses_flex_wage.pdf",
    "positive/tau_rhoB_tradeel.pdf",
    "positive/costpush_source_attribution.pdf",
    "positive/markup_equiv_costpush.pdf",
    "positive/markup_equiv_costpush_elasticity.pdf",
    "positive/monpol_responses.pdf",
    "positive/monpol_responses_flex_wage.pdf",
    "positive/markup_Fisher.pdf",
    "positive/Fisher_markup_duration.pdf",
    "positive/Fisher_borrower_saver.pdf",
    "positive/markup_investment.pdf",
    "positive/markup_fiscal_policy.pdf",
    "positive/markup_monetary_policy.pdf",
    "positive/markup_wageindex.pdf",
]


def run_script(script, cwd, name, *args):
    """Run a script in the active environment and preserve a transcript."""
    log_path = OUTPUT / "logs" / f"{name}.log"
    command = [sys.executable, "-u", str(script), *args]
    print(f"\nRunning {name}", flush=True)
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg")
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command, cwd=cwd, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", bufsize=1,
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise RuntimeError(f"{name} failed. See {log_path}")


def run_notebook():
    """Execute the notebook in a fresh kernel and save the executed copy."""
    import nbformat
    from jupyter_client import AsyncKernelManager
    from nbclient import NotebookClient

    notebook = nbformat.read(MODEL / "main.ipynb", as_version=4)
    manager = AsyncKernelManager(kernel_name="python3")
    manager.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(
        notebook, km=manager, timeout=None,
        resources={"metadata": {"path": str(MODEL)}},
    )
    client.on_cell_start = lambda cell, cell_index: print(
        f"Notebook cell {cell_index + 1}/{len(notebook.cells)}", flush=True
    )
    try:
        client.execute(cleanup_kc=True)
    finally:
        nbformat.write(notebook, OUTPUT / "main.executed.ipynb")


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def table_rows(path):
    """Read the six numerical columns of the paper's 20 summary-table rows."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = line.split("&")
        if len(cells) != 8:
            continue
        try:
            values = [
                Decimal(cell.replace(r"\bfseries", "").replace(r"\\", "").strip())
                for cell in cells[2:]
            ]
        except InvalidOperation:
            continue
        rows.append(values)
    return rows


def collect(stage, started):
    """Collect and verify outputs generated in this run."""
    report = {"stage": stage, "figures": [], "table": None}
    missing = []

    for relative in FIGURES:
        empirical = relative.startswith("data/")
        if (stage == "model" and empirical) or (stage == "empirics" and not empirical):
            continue
        source = (EMPIRICS / "output" / Path(relative).name if empirical
                  else MODEL / "figs" / relative)
        if not source.is_file() or source.stat().st_size == 0:
            missing.append(str(source.relative_to(ROOT)))
            continue
        if source.stat().st_mtime < started - 1:
            missing.append(f"{source.relative_to(ROOT)} (stale output)")
            continue
        destination = OUTPUT / "figures" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        report["figures"].append({
            "path": relative, "sha256": checksum(destination),
        })

    if stage in ("all", "model"):
        source = MODEL / "tables" / "summary_table.tex"
        if not source.is_file() or source.stat().st_mtime < started - 1:
            missing.append(str(source.relative_to(ROOT)))
        else:
            tables = OUTPUT / "tables"
            tables.mkdir(exist_ok=True)
            for artifact in sorted((MODEL / "tables").iterdir()):
                if artifact.is_file() and artifact.stat().st_mtime >= started - 1:
                    shutil.copy2(artifact, tables / artifact.name)
            actual = table_rows(source)
            valid = len(actual) == 20 and all(
                value.is_finite() for row in actual for value in row
            )
            report["table"] = {
                "generated_rows": len(actual),
                "numerical_cells": sum(len(row) for row in actual),
                "complete": valid,
            }
            extra_figure = MODEL / "figs" / "import_mpc" / "markup_npv.pdf"
            if extra_figure.is_file() and extra_figure.stat().st_mtime >= started - 1:
                destination = OUTPUT / "figures" / "import_mpc" / extra_figure.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(extra_figure, destination)

    report["missing_or_stale"] = missing
    report_path = OUTPUT / f"verification_{stage}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verification report: {report_path}", flush=True)
    if missing:
        raise RuntimeError("Missing or stale replication outputs: " + ", ".join(missing))
    if report["table"] is not None and not report["table"]["complete"]:
        raise RuntimeError("The generated summary table is incomplete; see the report")
    print(f"Collected {len(report['figures'])} manuscript figure files.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("all", "model", "empirics", "checks"), default="all")
    parser.add_argument("--skip-checks", action="store_true", help="Skip standalone proposition checks")
    args = parser.parse_args()
    if args.skip_checks and args.only == "checks":
        parser.error("--skip-checks conflicts with --only checks")

    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "logs").mkdir(exist_ok=True)
    started = time.time()
    packages = ("numpy", "scipy", "numba", "pandas", "matplotlib", "statsmodels",
                "sympy", "threadpoolctl", "sequence-jacobian", "nbclient", "nbformat")
    (OUTPUT / "environment.json").write_text(json.dumps({
        "python": sys.version, "packages": {name: version(name) for name in packages},
    }, indent=2) + "\n", encoding="utf-8")

    if args.only in ("all", "empirics"):
        data_dir = Path(os.environ.get("MPC_DATA_DIR", ROOT / "data")).resolve()
        os.environ["MPC_DATA_DIR"] = str(data_dir)
        run_script(ROOT / "data" / "prepare_data.py", ROOT, "prepare_data", "--data-dir", str(data_dir))
        run_script(EMPIRICS / "mpc_income_scatter.py", EMPIRICS, "empirics")

    if args.only in ("all", "model"):
        run_notebook()
        run_script(MODEL / "costpush_attribution.py", MODEL, "costpush_attribution")
        run_script(MODEL / "run_tariff_checks.py", MODEL, "tariff_checks", "--update-tables")
        run_script(MODEL / "import_mpc_npv.py", MODEL, "import_mpc_npv")

    if args.only in ("all", "checks") and not args.skip_checks:
        for script in ("verify_all_props.py", "test_fiscal_rule.py", "test_tariffs.py"):
            run_script(CHECKS / script, CHECKS, Path(script).stem)

    if args.only != "checks":
        collect(args.only, started)
    print(f"Completed in {(time.time() - started) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
