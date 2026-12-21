"""Regenerate and validate tariff table rows after the analytical corrections.

Run: python code/model/run_tariff_checks.py --T 1300 --update-tables
Generated tables and diagnostics are written under code/model/tables/.
"""
import argparse
import ast
from copy import deepcopy
import json
import hashlib
import pickle
from pathlib import Path
import re
import sys

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from threadpoolctl import threadpool_limits

import model as sc
from costpush_attribution import baseline_models, scalar
from tariff_analysis import integrated_phillips, tariff_npv, tariff_passthrough

HERE = Path(__file__).resolve().parent


def notebook_helpers():
    """Load the analytical helpers by function name, independent of notebook cell order."""
    nb = json.loads((HERE / 'main.ipynb').read_text(encoding='utf-8'))
    ns = dict(np=np, tariff_npv=tariff_npv, tariff_passthrough=tariff_passthrough,
              integrated_phillips=integrated_phillips,
              lu_factor=lu_factor, lu_solve=lu_solve, threadpool_limits=threadpool_limits,
              get_model_parameter=lambda model, name: getattr(model.par, name),
              MODEL_LABELS_SUMMARY={'RA': 'RANK', 'HA': 'HANK'})

    # These cells also contain calls and notebook-specific settings. Compile only
    # their function definitions; the checker supplies its own model and shocks.
    required = {'get_redist_channel', '_append_structural_row'}
    loaded = set()
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if not any(f'def {name}(' in source for name in required):
            continue
        tree = ast.parse(source)
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), 'main.ipynb', 'exec'), ns)
        loaded.update(node.name for node in functions)
    if not required.issubset(loaded):
        raise RuntimeError(f'Missing analytical notebook helpers: {required - loaded}')
    return ns


def calculate(T):
    ns = notebook_helpers()
    bases = baseline_models(T)
    shock = .1 * sc.AGGREGATE_SHOCK_PERSISTENCE ** np.arange(T)
    variants = [('Baseline', 1.3, False), ('BB, eta=1.3', 1.3, True),
                ('Delayed, eta=1.3', 1.3, False), ('BB, eta=0.5', .5, True),
                ('Delayed, eta=0.5', .5, False)]
    rows = []
    paths = {}
    for label, eta, balanced in variants:
        for name, base in bases.items():
            model = deepcopy(base)
            model.par.eta = eta
            model.par.balanced_budget = balanced
            print(f'{name} {label}: solving T={T}', flush=True)
            identity = hashlib.sha256(Path(sc.__file__).read_bytes() + pickle.dumps(
                (model.par.__dict__, model._ss_dict, shock), protocol=5)).hexdigest()
            cache = HERE / '.cache' / 'tariff_checks' / f'{name}_{identity}.npz'
            if cache.exists():
                with np.load(cache) as data:
                    irfs = {key: data[key].copy() for key in data.files}
            else:
                irfs = sc.IRF_lin(model, sc.UNKNOWN_FULL, {'tau': shock}, scale=1, do_lvl=False)
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache, **irfs)
            data = ns['get_redist_channel'](
                model, shock, irfs['Y'], dTransfer=-irfs['Tax'], shock_type='tariffs')
            _, Y, price, _, rebate_income, switching, pv_formula = data
            structural = []
            model_key = 'RA' if name == 'RANK' else 'HA'
            ns['_append_structural_row'](
                structural, 'Tariff', label, model_key, model, 'tariffs', shock, irfs)
            row = structural[0]
            Yss = scalar(model.ss.Y)
            if name == 'RANK':
                assert np.isclose(scalar(model.ss.C_HOME),
                                  (1-scalar(model.par.alpha))*scalar(model.ss.C), atol=1e-12)
            q = (1 + scalar(model.ss.r)) ** (-np.arange(T))
            error = np.max(np.abs(Y - irfs['Y']))
            peak = max(np.max(np.abs(irfs['Y'])), 1e-12)
            alpha, aL = scalar(model.par.alpha), scalar(model.par.alpha_L)
            imports = 1 / aL - (1 - alpha)
            income_loss = imports / (1 - alpha)
            row.update(
                NPV_formula_pct=float(100 * pv_formula / (4 * Yss)),
                NPV_analytical_pct=float(100 * (q @ Y) / (4 * Yss)),
                NPV_simulated_pct=float(100 * (q @ irfs['Y']) / (4 * Yss)),
                first_year_simulated_pct=float(100 * np.mean(irfs['Y'][:4]) / Yss),
                output_max_error=float(error), output_relative_error=float(error / peak),
                household_jacobian_error=float(np.max(np.abs(irfs['C']
                    - model.par.M_Z @ irfs['Z'] - model.par.M_Pi @ irfs['div']
                    - model.par.M_tau @ irfs['Tax']))),
                goods_market_error=float(np.max(np.abs(irfs['Y'] - (1-alpha)*irfs['C']
                    - alpha*eta*(1+scalar(model.par.alpha_star)/(1-alpha))*shock))),
                income_identity_error=float(np.max(np.abs(
                    irfs['Z'] + irfs['div'] - aL * irfs['Y'] + income_loss * shock))),
                real_wage_error=float(np.max(np.abs(
                    irfs['w'] - ns['get_thetas'](model)[1] @ irfs['Y']
                    + tariff_passthrough(model) @ shock))),
                rebate_pv_error=float(q @ (-irfs['Tax'] - imports * shock)),
                rebated_income_pv=float(q @ rebate_income),
            )
            print(json.dumps(row), flush=True)
            # Numerical block derivatives and the tiny domestic-input share
            # create small differences from the paper's exact-import baseline.
            assert error / peak < .002, row
            assert abs(row['Total (% of Y)'] - row['first_year_simulated_pct']) < .02, row
            assert abs(row['NPV_analytical_pct'] - row['NPV_formula_pct']) < .02, row
            assert abs(row['NPV_simulated_pct'] - row['NPV_formula_pct']) < .05, row
            assert row['income_identity_error'] < 1e-4, row
            assert row['real_wage_error'] < 1e-4, row
            assert abs(row['rebate_pv_error']) < 1e-4, row
            rows.append(row)
            for key in ('Y', 'w', 'Z', 'div', 'Tax', 'C'):
                paths[f'{name}_{label}_{key}'] = np.asarray(irfs[key])
            paths[f'{name}_{label}_analytical_Y'] = Y
    return rows, paths


def replace_tariff_rows(text, rows, include_variants):
    lines = text.splitlines(keepends=True)
    active = False
    name = None
    used = set()
    for i, line in enumerate(lines):
        if r'\textit{Tariff}' in line:
            active = True
            continue
        if active and r'\textit{' in line:
            active = False
        if not active or '&' not in line or line.count('&') != 7:
            continue
        cells = line.rstrip('\r\n').split('&')
        if cells[0].strip() in ('RANK', 'HANK'):
            name = cells[0].strip()
        if name is None:
            continue
        variant = cells[1]
        if 'Baseline' in variant:
            label = 'Baseline'
        elif not include_variants:
            continue
        elif 'eta=1.3' in variant:
            label = 'BB, eta=1.3' if ('BB' in variant or 'd}B' in variant) else 'Delayed, eta=1.3'
        elif 'eta=0.5' in variant:
            label = 'BB, eta=0.5' if ('BB' in variant or 'd}B' in variant) else 'Delayed, eta=0.5'
        else:
            continue
        row = next(r for r in rows if r['Model'] == name and r['Variant'] == label)
        values = [f"{row['Total (% of Y)']:.2f}",
                  str(row['Price pass-through (% of total)']),
                  str(row['Wage pass-through (% of total)']),
                  str(row['Multiplier (% of total)']),
                  str(row['Direct (% of total)']),
                  f"{row['NPV_analytical_pct']:.2f}"]
        for j, value in enumerate(values, 2):
            bold = r'\bfseries ' if r'\bfseries' in cells[j] else ''
            cells[j] = ' ' + bold + value + (' \\\\' if j == 7 else ' ')
        ending = '\r\n' if line.endswith('\r\n') else '\n'
        lines[i] = '&'.join(cells) + ending
        used.add((name, label))
    assert len(used) == (10 if include_variants else 2), used
    return ''.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--T', type=int, default=1300)
    parser.add_argument('--update-tables', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        rows, paths = calculate(args.T)
    output = HERE / 'tables'
    output.mkdir(exist_ok=True)
    (output / 'tariff_checks.json').write_text(json.dumps(
        {'horizon': args.T, 'rows': rows}, indent=2) + '\n', encoding='utf-8')
    np.savez_compressed(output / 'tariff_checked_paths.npz', **paths)
    if args.update_tables:
        for file, variants in [
            (HERE / 'tables/summary_table.tex', True),
            (HERE / 'tables/tariff_decomposition.tex', True),
        ]:
            text = file.read_text(encoding='utf-8')
            file.write_text(replace_tariff_rows(text, rows, variants), encoding='utf-8')
    print('All tariff integration checks passed.', flush=True)


if __name__ == '__main__':
    main()
