"""Reproduce the baseline cost-push source attribution used in Section 5.2.

Run from any directory with the project's scientific Python environment:
    python code/model/costpush_attribution.py

The two Proposition 4 terms use the SAME baseline equilibrium operator. They
are additive source contributions, not counterfactual models with different
household incidence or multipliers. No existing notebook outputs are rewritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

import model as sc

HERE = Path(__file__).resolve().parent
X0_HA = np.array([1e-4, 0.854688435, 1.0, 0.25, 1.170017, 0.42,
                  0.804997166, 6.62662441])


def scalar(value):
    return float(np.asarray(value).squeeze())


def baseline_models(T):
    """Match main.ipynb's baseline calibration and RANK wealth target."""
    pars = sc.setup_default_parameters(kind='HA', T=T)
    pars.update(calib_HA=True, eis=1.0, n_e=9, vartheta=15.0)
    ha, hit = sc.get_cached_HA_model(
        pars, x0=X0_HA, T=T, cache_dir=HERE / '.cache' / 'baseline_hank')
    print(f'HANK baseline: cache {"hit" if hit else "miss"}', flush=True)
    ra = sc.get_RA_model(T=T)
    wealth_ratio = scalar(ha.ss.A) / scalar(ha.ss.Y)
    assets = wealth_ratio * scalar(ra.ss.Y)
    for _ in range(10):
        ra = sc.get_RA_model(newpars={'ss_A_RA': assets}, T=T)
        updated = wealth_ratio * scalar(ra.ss.Y)
        if np.isclose(updated, assets, rtol=1e-10, atol=1e-10):
            break
        assets = updated
    else:
        raise RuntimeError('RANK wealth calibration did not converge')
    assert np.isclose(scalar(ra.ss.A) / scalar(ra.ss.Y), wealth_ratio)
    rho = sc.calibrated_fiscal_feedback(ha._ss_dict)
    for model in (ha, ra):
        model.par.rho_B = rho
        assert scalar(model.par.omega) == 0
        assert scalar(model.par.nu) == 0
        assert scalar(model.par.phi_pi) == 1
    return {'RANK': ra, 'HANK': ha}


def source_contributions(model, shock):
    """Solve both RHS terms jointly with the unchanged baseline multiplier."""
    p = model.par
    T = len(shock)
    eye = np.eye(T)
    # Match the forward-looking Phillips curves used by the simulation and
    # derived in the paper: bold kappa = scalar kappa * U * Psi. The older
    # notebook helper uses only U and therefore omits expected inflation.
    dates = np.arange(T)
    distance = dates[None, :] - dates[:, None]
    psi = np.where(distance >= 0, scalar(model.ss.beta)**np.maximum(distance,0),0)
    integrated = np.tril(np.ones((T,T))) @ psi
    kP = p.kappa_p * integrated
    kW = p.kappa_w * integrated
    aL, alpha, W = scalar(p.alpha_L), scalar(p.alpha), scalar(model.ss.W)
    gap = np.asarray(p.M_Z) - np.asarray(p.M_Pi)
    pass_lhs = eye + kW + aL * W * kP
    # Apply price pass-through to the shock without constructing its inverse.
    theta_price_shock = np.linalg.solve(pass_lhs, W * (kP @ shock))
    theta_wage = np.linalg.solve(pass_lhs, W * aL / scalar(p.frisch) * kW)
    mu = scalar(p.markup)
    lhs = (eye / (1-alpha) - aL * np.asarray(p.M_Z)
           - gap @ (theta_wage - (mu-1)/mu * eye))
    domestic_rhs = -(1-aL) * (gap @ theta_price_shock)
    foreign_rhs = -(1-aL)/aL * (np.asarray(p.M_Pi) @ shock)
    domestic, foreign = np.linalg.solve(
        lhs, np.column_stack([domestic_rhs, foreign_rhs])).T
    total = domestic + foreign
    rhs_residual = lhs @ total - domestic_rhs - foreign_rhs
    assert np.max(np.abs(rhs_residual)) < 1e-9
    mechanisms = {
        'price': (1-alpha)*domestic_rhs,
        'wage': (1-alpha)*(gap @ (theta_wage @ total)),
        'multiplier': (1-alpha)*(aL*np.asarray(p.M_Z) @ total
                         - (mu-1)/mu*(gap @ total)),
        'direct': (1-alpha)*foreign_rhs,
    }
    assert np.allclose(sum(mechanisms.values()),total,rtol=1e-10,atol=1e-10)
    return {'domestic': domestic, 'foreign': foreign, 'total': total}, mechanisms


def calculate(T):
    models = baseline_models(T)
    raw_shock = 0.16 * sc.AGGREGATE_SHOCK_PERSISTENCE ** np.arange(T)
    raw_irfs = {}
    for name, model in models.items():
        identity = hashlib.sha256(Path(sc.__file__).read_bytes() + pickle.dumps(
            (model.par.__dict__, model._ss_dict, raw_shock), protocol=5)).hexdigest()
        cache = HERE/'.cache'/'costpush_attribution'/f'{name}_{identity}.npz'
        if cache.exists():
            print(f'Loading verified-input {name} simulation cache',flush=True)
            with np.load(cache) as data:
                raw_irfs[name]={key:data[key].copy() for key in data.files}
        else:
            print(f'Solving {name} cost-push IRF (T={T})', flush=True)
            raw_irfs[name] = sc.IRF_lin(model, sc.UNKNOWN_FULL,
                                      {'PMX_F': raw_shock}, scale=1, do_lvl=False)
            cache.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(cache,**raw_irfs[name])
    # Use the same 16% input-price shock as the quantitative summary table.
    # The earlier RANK--HANK IRF comparison instead rescales this shock to
    # one percentage point of RANK inflation. Shares are invariant to scaling.
    inflation_normalizing_scale = 0.01 / raw_irfs['RANK']['pi'][0]
    common_scale = 1.0
    shock = common_scale * raw_shock
    summary = {'horizon': T, 'persistence': sc.AGGREGATE_SHOCK_PERSISTENCE,
               'normalization': '16% impact foreign material-price increase, matching the quantitative summary table; same shock in RANK and HANK',
               'raw_shock_impact': float(raw_shock[0]),
               'common_scale': float(common_scale),
               'one_pp_RANK_inflation_scale': float(inflation_normalizing_scale),
               'shock_impact': float(shock[0]), 'models': {}}
    paths = {}
    for name, model in models.items():
        parts, mechanisms = source_contributions(model, shock)
        simulated = common_scale * raw_irfs[name]['Y']
        error = float(np.max(np.abs(parts['total'] - simulated)))
        relative_error = error / max(float(np.max(np.abs(simulated))), 1e-15)
        print(f'{name}: source-sum vs simulated max error={error:.3e}, relative={relative_error:.3e}', flush=True)
        r, Y = scalar(model.ss.r), scalar(model.ss.Y)
        q = (1+r)**(-np.arange(T))
        means = {key: float(100*np.mean(value[:4])/Y) for key,value in parts.items()}
        npvs = {key: float(100*(q@value)/(4*Y)) for key,value in parts.items()}
        shares = {key: float(100*means[key]/means['total']) for key in ['domestic','foreign']}
        pv_formula = -(1-scalar(model.par.alpha_L))/scalar(model.par.alpha_L)
        pv_formula /= 1/(1-scalar(model.par.alpha)) - scalar(model.par.alpha_L)
        pv_formula *= 100*(q@shock)/(4*Y)
        # The open-economy PV result is an infinite-horizon benchmark; report
        # finite-horizon discrepancies rather than replacing them with zeros.
        row = dict(first_year_pct_Y=means, first_year_shares_pct=shares,
                   raw_shock_first_year_pct_Y={key:value/common_scale for key,value in means.items()},
                   mechanism_shares_pct={key:float(100*np.mean(value[:4])/np.mean(parts['total'][:4])) for key,value in mechanisms.items()},
                   npv_pct_annual_Y=npvs, analytical_total_npv_pct_annual_Y=float(pv_formula),
                   npv_formula_error=float(npvs['total']-pv_formula),
                   source_sum_max_abs_error=error, source_sum_relative_error=relative_error,
                   impact_inflation_pp=float(100*common_scale*raw_irfs[name]['pi'][0]),
                   Y=Y, interest_rate=r, alpha_L=scalar(model.par.alpha_L),
                   alpha=scalar(model.par.alpha), rho_B=scalar(model.par.rho_B))
        if name=='RANK':
            assert np.max(np.abs(parts['domestic'])) < 1e-10
        assert np.isclose(shares['domestic']+shares['foreign'],100,atol=1e-8)
        print(name, json.dumps(row, indent=2), flush=True)
        summary['models'][name] = row
        paths[name] = {key:100*value/Y for key,value in parts.items()}
        paths[name]['simulated'] = 100*simulated/Y
    (HERE/'tables').mkdir(exist_ok=True)
    diagnostic = HERE/'tables'/'costpush_attribution_diagnostics.json'
    diagnostic.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    for name,row in summary['models'].items():
        # The full SJ solver uses numerical block derivatives, whereas this
        # decomposition uses closed-form derivatives. Require their paths to
        # agree within 0.02% of the peak response and 0.001 percentage point.
        if row['source_sum_relative_error'] > 2e-4 or 100*row['source_sum_max_abs_error']/row['Y'] > 0.001:
            raise RuntimeError(f'{name} attribution does not reproduce simulated output; see {diagnostic}')
    return summary,paths


def save(summary, paths, plot_quarters):
    data_dir = HERE/'tables'
    figure_dir = HERE/'figs'/'positive'
    data_dir.mkdir(exist_ok=True)
    figure_dir.mkdir(parents=True,exist_ok=True)
    (data_dir/'costpush_attribution.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    with (data_dir/'costpush_attribution.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['model','quarter','total_pct_Y','domestic_pct_Y','foreign_pct_Y','simulated_pct_Y'])
        for name,series in paths.items():
            for t in range(summary['horizon']):
                writer.writerow([name,t]+[series[key][t] for key in ['total','domestic','foreign','simulated']])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig, axes=plt.subplots(1,2,figsize=(10.4,3.8),sharex=True,sharey=False)
    for ax,name,panel in zip(axes,['RANK','HANK'],['(a)','(b)']):
        series=paths[name]
        t=np.arange(min(plot_quarters,summary['horizon']))
        ax.axhline(0,color='#555555',linewidth=.7,zorder=1)
        ax.plot(t,series['total'][:len(t)],color='#1b4075',linewidth=2.5,label='Total output',zorder=4)
        ax.plot(t,series['domestic'][:len(t)],color='#b22425',linewidth=2.1,linestyle='--',label='Domestic redistribution',zorder=3)
        ax.plot(t,series['foreign'][:len(t)],color='#6B7B8D',linewidth=2.1,linestyle=':',label='Foreign leakage',zorder=5)
        ax.set_title(f'{panel} {name}',fontsize=12,pad=10)
        ax.set_xlabel('Quarters after shock')
        ax.set_ylabel('Output (% of steady state)')
        ax.set_xlim(0,len(t)-1)
        ax.set_xticks(np.arange(0,len(t),8))
        ax.grid(True,linestyle=':',alpha=.5)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False,fontsize=10.5,
               bbox_to_anchor=(.5,-.005))
    fig.tight_layout(rect=(0,.11,1,1),w_pad=2)
    target=figure_dir/'costpush_source_attribution.pdf'
    fig.savefig(target,bbox_inches='tight')
    fig.savefig(target.with_suffix('.png'),dpi=180,bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {target}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--T',type=int,default=1300)
    parser.add_argument('--plot-quarters',type=int,default=41)
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        summary,paths=calculate(args.T)
        save(summary,paths,args.plot_quarters)


if __name__=='__main__':
    main()
