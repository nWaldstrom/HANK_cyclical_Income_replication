"""
mpc_income_scatter.py
=====================
Tests: "profits tend to be distributed towards low-MPC households more so
than labor earnings."

Method (Patterson 2023 two-step)
---------------------------------
Step 1 — FKZ regression:
    Regress MPC_i (500-dollar loss treatment) on indicator dummies for
    income bracket, age group, education, homeownership, race, net worth,
    and gender. Weighted by population weight (rim_4_original).

Step 2 — SCF prediction:
    Apply the estimated coefficients to SCF 2013 respondents (who have
    individual-level wage and capital income) to obtain predicted MPCs.
    Then compute income-type-weighted average MPCs:
        MPC_wage = sum(wageinc_i * MPC_hat_i) / sum(wageinc_i)
        MPC_cap  = sum(capinc_i  * MPC_hat_i) / sum(capinc_i)
    If MPC_cap < MPC_wage the paper's claim is supported.

Figures
-------
Panel 1 — scatter: mean predicted MPC vs log(income) by bracket,
          with horizontal lines for wage- and capital-weighted MPCs.
Panel 2 — income composition + MPC overlay (stacked bar + line).
"""

import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Project style ──────────────────────────────────────────────────────────────
MODEL_DIR = Path(__file__).resolve().parents[1] / 'model'
sys.path.insert(0, str(MODEL_DIR))

from global_fig_settings import colors, fs, lw
from mpc_uncertainty import fit_with_uncertainty

DATA_DIR = Path(os.environ.get('MPC_DATA_DIR', Path(__file__).resolve().parents[2] / 'data')).resolve()
for filename in ('FKZdata.dta', 'rscfp2013.dta', 'scf2013rw1s.zip'):
    if not (DATA_DIR / filename).is_file():
        raise FileNotFoundError(f'Missing {DATA_DIR / filename}. Run python data/prepare_data.py from the replication package root.')
OUT_DIR  = os.path.join(os.path.dirname(__file__), 'output')
os.makedirs(OUT_DIR, exist_ok=True)

# ── Income bracket definitions (NY Fed SCE standard) ──────────────────────────
INC_BREAKS = [0, 10_000, 20_000, 30_000, 40_000, 50_000, 60_000,
              75_000, 100_000, 150_000, 200_000, np.inf]
INC_LABS   = list(range(1, 12))
MIDPOINTS_K = [5, 15, 25, 35, 45, 55, 67.5, 87.5, 125, 175, 250]
TICK_LABELS = ['<10', '10-20', '20-30', '30-40', '40-50', '50-60',
               '60-75', '75-100', '100-150', '150-200', '200+']


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1 — Prepare FKZ regressors and run OLS
# ═══════════════════════════════════════════════════════════════════════════════
print('Loading and preparing FKZ data...')
df_fkz = pd.read_stata(os.path.join(DATA_DIR, 'FKZdata.dta'),
                        convert_categoricals=False)

# $500 loss treatment (Block 4/12); drop Block 11 per FKZ convention
df_loss = df_fkz[df_fkz['Block'].isin([4, 12])].copy()
df_loss = df_loss.dropna(subset=['mpc_', 'hh_income', 'rim_4_original'])

# -- Income bracket dummies (bracket 1 = <$10k is reference) --
df_loss['inc_br'] = df_loss['hh_income'].astype(int)
for b in range(2, 12):
    df_loss[f'inc{b}'] = (df_loss['inc_br'] == b).astype(float)

# -- Age: three categories (<=40 ref, 41-59, 60+) --
df_loss['age_4159'] = ((df_loss['age'] >= 41) & (df_loss['age'] <= 59)).astype(float)
df_loss['age_60p']  = (df_loss['age'] >= 60).astype(float)

# -- Education: BA or higher --
df_loss['ba'] = df_loss['ba'].astype(float)

# -- Homeownership --
df_loss['homeowner'] = (df_loss['own_rent'] == 1).astype(float)

# -- Race: white non-hispanic --
df_loss['white'] = df_loss['white_nonhisp'].astype(float)

# -- Net worth > $200k --
df_loss['nw_hi'] = df_loss['tot_med'].astype(float)

# -- Gender --
df_loss['female'] = df_loss['female'].astype(float)

# Drop rows with any NaN in regressors
regs = ['inc_br'] + [f'inc{b}' for b in range(2, 12)] + \
       ['age_4159', 'age_60p', 'ba', 'homeowner', 'white', 'nw_hi', 'female']
df_reg = df_loss.dropna(subset=regs + ['mpc_', 'rim_4_original']).copy()

print(f'  Regression sample: n = {len(df_reg)}')

# OLS formula: income dummies + other observables (inc1 = reference)
inc_terms = ' + '.join([f'inc{b}' for b in range(2, 12)])
formula   = f'mpc_ ~ {inc_terms} + age_4159 + age_60p + ba + homeowner + white + nw_hi + female'

model  = smf.wls(formula, data=df_reg, weights=df_reg['rim_4_original']).fit()
# The survey design and first-stage prediction uncertainty are not available
# for valid standard errors here, so report coefficients without WLS p-values.
print(model.params.to_string())

r2 = model.rsquared
print(f'\n  R^2 = {r2:.3f}')


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2 — Prepare SCF regressors and predict MPCs
# ═══════════════════════════════════════════════════════════════════════════════
print('\nLoading and preparing SCF data...')
df_scf = pd.read_stata(os.path.join(DATA_DIR, 'rscfp2013.dta'),
                        convert_categoricals=False).copy()

# -- Income bracket --
df_scf['income_pos'] = df_scf['income'].clip(lower=0)
df_scf['inc_br'] = pd.cut(df_scf['income_pos'], bins=INC_BREAKS,
                           labels=INC_LABS, right=False).astype(float)
for b in range(2, 12):
    df_scf[f'inc{b}'] = (df_scf['inc_br'] == b).astype(float)

# -- Age (same bins: <=40 ref, 41-59, 60+) --
df_scf['age_4159'] = ((df_scf['age'] >= 41) & (df_scf['age'] <= 59)).astype(float)
df_scf['age_60p']  = (df_scf['age'] >= 60).astype(float)

# -- Education: college degree = edcl 4 --
df_scf['ba'] = (df_scf['edcl'] == 4).astype(float)

# -- Homeownership --
df_scf['homeowner'] = df_scf['own'].astype(float)

# -- Race: white non-hispanic = racecl 1 --
df_scf['white'] = (df_scf['racecl'] == 1).astype(float)

# -- Net worth > $200k --
df_scf['nw_hi'] = (df_scf['networth'] > 200_000).astype(float)

# -- Gender: female = hhsex 2 --
df_scf['female'] = (df_scf['hhsex'] == 2).astype(float)

# -- Capital and wage income --
df_scf['wageinc_pos'] = df_scf['wageinc'].clip(lower=0)
df_scf['capinc'] = (df_scf['bussefarminc'].clip(lower=0)
                    + df_scf['intdivinc'].clip(lower=0)
                    + df_scf['kginc'].clip(lower=0))

# Predict MPC for each SCF household
pred_vars = [f'inc{b}' for b in range(2, 12)] + \
            ['age_4159', 'age_60p', 'ba', 'homeowner', 'white', 'nw_hi', 'female']
df_scf_pred = df_scf.dropna(subset=pred_vars + ['wgt', 'wageinc_pos', 'capinc']).copy()

df_scf_pred['mpc_hat'] = model.predict(df_scf_pred)
# Clip to [0, 1] — linear model can predict outside bounds
df_scf_pred['mpc_hat'] = df_scf_pred['mpc_hat'].clip(0, 1)

print(f'  SCF prediction sample: n = {len(df_scf_pred)}')
print(f'  Predicted MPC range: [{df_scf_pred["mpc_hat"].min():.3f}, '
      f'{df_scf_pred["mpc_hat"].max():.3f}]')
print(f'  Mean predicted MPC: {np.average(df_scf_pred["mpc_hat"], weights=df_scf_pred["wgt"]):.3f}')


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3 — Income-type-weighted MPCs (key test)
# ═══════════════════════════════════════════════════════════════════════════════
w   = df_scf_pred['wgt'].values
mpc = df_scf_pred['mpc_hat'].values
wag = df_scf_pred['wageinc_pos'].values
cap = df_scf_pred['capinc'].values

# Aggregate-income-weighted MPCs: how much spending does $1 of each income type generate?
mpc_wage_wt = np.sum(wag * w * mpc) / np.sum(wag * w)
mpc_cap_wt  = np.sum(cap * w * mpc) / np.sum(cap * w)

# Overall population-weighted mean MPC
mpc_overall = np.average(mpc, weights=w)

# Income totals (for shares)
tot_wage = np.sum(wag * w)
tot_cap  = np.sum(cap * w)
tot_inc  = np.sum(df_scf_pred['income_pos'].values * w)

print('\n-- Key statistics --')
print(f'  Overall mean predicted MPC:    {mpc_overall:.3f}')
print(f'  Wage-income-weighted MPC:      {mpc_wage_wt:.3f}  '
      f'(wage = {tot_wage/tot_inc*100:.0f}% of total income)')
print(f'  Capital-income-weighted MPC:   {mpc_cap_wt:.3f}  '
      f'(capital = {tot_cap/tot_inc*100:.0f}% of total income)')
print(f'  Difference (wage - cap):       {(mpc_wage_wt - mpc_cap_wt)*100:.1f} pp')
print(f'  Claim {"SUPPORTED" if mpc_cap_wt < mpc_wage_wt else "NOT supported"}: '
      f'capital income goes more to low-MPC households')


# ═══════════════════════════════════════════════════════════════════════════════
# Step 4 — Bracket-level summaries for plotting
# ═══════════════════════════════════════════════════════════════════════════════
brk = (df_scf_pred
       .dropna(subset=['inc_br'])
       .groupby('inc_br')
       .apply(lambda g: pd.Series({
           'mpc_mean':      np.average(g['mpc_hat'],      weights=g['wgt']),
           'wageinc_total': np.sum(g['wageinc_pos'] * g['wgt']),
           'capinc_total':  np.sum(g['capinc']      * g['wgt']),
           'income_total':  np.sum(g['income_pos']  * g['wgt']),
       }), include_groups=False)
       .reset_index())
brk['inc_br'] = brk['inc_br'].astype(int)
brk['wage_share'] = brk['wageinc_total'] / brk['income_total']
brk['cap_share']  = brk['capinc_total']  / brk['income_total']
brk['logmid']     = np.log(MIDPOINTS_K)

corr_inc = np.corrcoef(brk['logmid'], brk['mpc_mean'] * 100)[0, 1]


# ═══════════════════════════════════════════════════════════════════════════════
# Step 5 — Plot
# ═══════════════════════════════════════════════════════════════════════════════
col_wage = colors[0]
col_cap  = colors[1]
col_mpc  = '#333333'

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# ── Panel 1: predicted MPC vs log(income) ─────────────────────────────────────
ax = axes[0]
x = brk['logmid'].values
y = brk['mpc_mean'].values * 100

ax.scatter(x, y, color=col_mpc, s=60, zorder=4, label='Mean predicted MPC')

coeffs = np.polyfit(x, y, 1)
x_fit  = np.linspace(x.min() - 0.1, x.max() + 0.1, 200)
ax.plot(x_fit, np.polyval(coeffs, x_fit), '--', color=col_mpc, lw=1.8, alpha=0.6)

ax.axhline(mpc_wage_wt * 100, color=col_wage, lw=1.8,
           label=f'Wage-wtd. MPC = {mpc_wage_wt*100:.1f}%')
ax.axhline(mpc_cap_wt  * 100, color=col_cap,  lw=1.8,
           label=f'Capital-wtd. MPC = {mpc_cap_wt*100:.1f}%')

ax.set_xticks(x)
ax.set_xticklabels(TICK_LABELS, rotation=45, ha='right', fontsize=fs - 6)
ax.set_xlabel(r'Household Income (\$k, log scale)', fontsize=fs - 2)
ax.set_ylabel(r'Predicted MPC (\%)', fontsize=fs - 2)
ax.set_title('Predicted MPC vs. Income', fontsize=fs)
ax.text(0.97, 0.97, f'$\\rho$ = {corr_inc:.2f}',
        transform=ax.transAxes, ha='right', va='top', fontsize=fs - 5,
        bbox=dict(fc='white', ec='none', alpha=0.85))
ax.legend(fontsize=fs - 7, loc='upper right')

# ── Panel 2: income composition + predicted MPC overlay ───────────────────────
ax2 = axes[1]
x_pos = np.arange(len(brk))
w_bar = 0.6

wage_sh = brk['wage_share'].values * 100
cap_sh  = brk['cap_share'].values  * 100

ax2.bar(x_pos, wage_sh,            width=w_bar, color=col_wage, alpha=0.75,
        label='Wage income share')
ax2.bar(x_pos, cap_sh, bottom=wage_sh, width=w_bar, color=col_cap, alpha=0.75,
        label='Capital income share')
ax2.set_ylabel(r'Share of bracket income (\%)', fontsize=fs - 2)
ax2.set_ylim(0, 115)

ax2r = ax2.twinx()
ax2r.plot(x_pos, y, 'o-', color=col_mpc, lw=2, ms=6, zorder=5,
          label='Predicted MPC (right)')
ax2r.set_ylabel(r'Predicted MPC (\%)', fontsize=fs - 2)
ax2r.set_ylim(0, 70)
ax2r.spines['right'].set_visible(True)
ax2r.spines['top'].set_visible(False)

ax2.set_xticks(x_pos)
ax2.set_xticklabels(TICK_LABELS, rotation=45, ha='right', fontsize=fs - 6)
ax2.set_xlabel(r'Household Income (\$k, log scale)', fontsize=fs - 2)
ax2.set_title('Income Composition vs. Predicted MPC', fontsize=fs)

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, fontsize=fs - 7, loc='upper right')

fig.tight_layout()
out_path = os.path.join(OUT_DIR, 'MPC_income_scatter.pdf')
# fig.savefig(out_path, bbox_inches='tight')



# ═══════════════════════════════════════════════════════════════════════════════
# Step 6 — Alternative figure: concentration curves + income share by MPC decile
#
# Idea: sort households by predicted MPC (ascending). Plot cumulative income
# share as a function of cumulative population share. A curve above the 45-deg
# diagonal means income is concentrated among LOW-MPC households. If capital
# income sits above wage income, capital is more tilted toward low-MPC earners.
#
# Companion panel: bar chart showing share of each income type received by each
# MPC decile — the direct visual of how income "loads" across the MPC distribution.
# ═══════════════════════════════════════════════════════════════════════════════

# Sort SCF prediction sample by predicted MPC (low → high)
df_conc = df_scf_pred.sort_values('mpc_hat').reset_index(drop=True)

df_conc = df_conc.dropna(subset=['wageinc_pos', 'capinc', 'mpc_hat'])

w_c   = df_conc['wgt'].values
wag_c = df_conc['wageinc_pos'].values
cap_c = df_conc['capinc'].values
mpc_c = df_conc['mpc_hat'].values

income_pair = wag_c + cap_c
wage_share = np.divide(wag_c, income_pair, out=np.full_like(wag_c, np.nan),
                       where=income_pair > 0)
cap_share = np.divide(cap_c, income_pair, out=np.full_like(cap_c, np.nan),
                      where=income_pair > 0)

df_conc['wage_share'] = wage_share
df_conc['cap_share']  = cap_share


def weighted_binned_scatter(x, y, w, n_bins=70):

    bins = np.quantile(x, np.linspace(0, 1, n_bins+1))
    bins = np.unique(bins)

    bin_ids = np.digitize(x, bins) - 1

    x_bin, y_bin = [], []

    for b in range(len(bins)-1):
        idx = bin_ids == b
        if idx.sum() == 0:
            continue

        w_bin = w[idx]
        x_bin.append(np.average(x[idx], weights=w_bin))
        y_bin.append(np.average(y[idx], weights=w_bin))

    return np.array(x_bin), np.array(y_bin)


def plot_binscatter_with_fit(x, y, w, ax, coefficients, covariance, j=0):
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    x = x[mask]
    y = y[mask]
    w = w[mask]

    # binscatter
    xb, yb = weighted_binned_scatter(x, y, w)

    ax.scatter(xb, yb, alpha=0.5, color=colors[j], s=50)

    # prediction grid
    x_grid = np.linspace(np.nanmin(x), np.nanmax(x), 200)
    grid = np.column_stack((np.ones_like(x_grid), x_grid))
    fitted = grid @ coefficients
    se = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', grid, covariance, grid), 0))
    ax.plot(x_grid, fitted, color=colors[j], lw=lw)
    for confidence, opacity in ((0.90, 0.14), (0.68, 0.24)):
        margin = norm.ppf((1 + confidence) / 2) * se
        ax.fill_between(x_grid, np.clip(fitted - margin, 0, 1),
                        np.clip(fitted + margin, 0, 1),
                        alpha=opacity, color=colors[j])


# fig, ax = plt.subplots(figsize=(7,5))

# plot_binscatter_with_fit(wage_share, mpc_c, w_c, ax, j=0)
# plot_binscatter_with_fit(cap_share,  mpc_c, w_c, ax, j=1)

# ax.set_xlabel("Income Share")
# ax.set_ylabel("MPC")
# # ax.set_title(title)

# plt.tight_layout()
# out_path3 = os.path.join(OUT_DIR, 'MPC_scatter.pdf')
# fig.savefig(out_path3, bbox_inches='tight')
# plt.show()


fig, ax1 = plt.subplots(figsize=(10,7))
ax2 = ax1.twinx()   # right axis

# On households with positive wage-plus-capital income, the two shares sum to
# one. Estimate one fit and reflect it for capital to preserve that identity.
wage_fit, wage_cov, variance_parts = fit_with_uncertainty(
    df_conc, wage_share, model, DATA_DIR)
cap_fit = np.array([1 - wage_fit[0], -wage_fit[1]])
reflection = np.diag([1, -1])
cap_cov = reflection @ wage_cov @ reflection
print('  Share-fit covariance components:')
for source, covariance in variance_parts.items():
    print(f'    {source}: {np.diag(covariance)}')

plot_binscatter_with_fit(mpc_c, wage_share, w_c, ax1, wage_fit, wage_cov, j=0)
plot_binscatter_with_fit(mpc_c, cap_share, w_c, ax2, cap_fit, cap_cov, j=1)

ax1.set_xlabel("Marginal propensity to consume", fontsize=fs+1)
# ax1.set_title('Approx. pointwise bands: 90% (dark), 95% (light)\n'
#               'SCF sampling and imputation; FKZ first stage',
#               fontsize=fs - 6)

ax1.set_ylabel("Labor income share", color=colors[0], fontsize=fs+1)
ax1.tick_params(axis='y', colors=colors[0], labelsize=fs+1)
ax1.set_ylim(0.4, 1.)

ax2.set_ylabel("Capital income share", color=colors[1], fontsize=fs+1)
ax2.tick_params(axis='y', colors=colors[1], labelsize=fs+1)
ax2.set_ylim(0, 0.5)
ax1.grid(True)
ax2.grid(False)
# ax.set_title(title)

ax1.tick_params(axis='x', labelsize=fs+1)

ax1.set_xlim(0, 0.55)

fig.tight_layout()
out_path3 = os.path.join(OUT_DIR, 'MPC_scatter_twin.pdf')
fig.savefig(out_path3, bbox_inches='tight')
plt.show()



# Cumulative shares (population and income), sorted by MPC ascending
cum_pop  = np.cumsum(w_c)   / np.sum(w_c)
cum_wage = np.cumsum(wag_c * w_c) / np.sum(wag_c * w_c)
cum_cap  = np.cumsum(cap_c * w_c) / np.sum(cap_c * w_c)

# MPC deciles: share of each income type received by households in that decile
N_DEC = 10
df_conc['mpc_decile'] = pd.qcut(df_conc['mpc_hat'], q=N_DEC,
                                 labels=range(1, N_DEC + 1))
tot_wage_all = np.sum(wag_c * w_c)
tot_cap_all  = np.sum(cap_c * w_c)

dec = (df_conc.groupby('mpc_decile', observed=True)
       .apply(lambda g: pd.Series({
           'wage_share': np.sum(g['wageinc_pos'] * g['wgt']) / tot_wage_all * 100,
           'cap_share':  np.sum(g['capinc']      * g['wgt']) / tot_cap_all  * 100,
           'mpc_mean':   np.average(g['mpc_hat'],  weights=g['wgt']) * 100,
       }), include_groups=False)
       .reset_index())



# ── Figure 2 ──────────────────────────────────────────────────────────────────
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5.5))

import numpy as np
from matplotlib.path import Path
import matplotlib.patches as patches

def add_curly_brace(ax, x, y1, y2, w=0.03, color='k', lw=1.8):
    """
    Draw a vertical curly brace '}' at x from y1 to y2 (data coords).
    w controls how far the brace bulges in x (in data coords).
    """
    if y2 < y1:
        y1, y2 = y2, y1

    ym = 0.5 * (y1 + y2)
    dy = y2 - y1

    # Shape parameters (tweak if you want a tighter/looser brace)
    a = 0.18 * dy   # how quickly it bends near ends
    b = 0.06 * dy   # small inner bend

    verts = [
        (x,     y2),            # start (top)
        (x + w, y2 - a),         # ctrl1
        (x + w, ym + b),         # ctrl2
        (x,     ym),             # mid cusp
        (x + w, ym - b),         # ctrl1
        (x + w, y1 + a),         # ctrl2
        (x,     y1),             # end (bottom)
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE3, Path.CURVE3,
        Path.CURVE3,
        Path.CURVE3, Path.CURVE3,
        Path.LINETO
    ]

    patch = patches.PathPatch(Path(verts, codes), fill=False, color=color, lw=lw,
                              capstyle='round', joinstyle='round')
    ax.add_patch(patch)
    return patch

# --- Panel 1: Concentration curves ---
fig2, ax = plt.subplots(figsize=(10,7))

step = max(1, len(cum_pop) // 2000)
ax.plot(cum_pop[::step], cum_wage[::step], color=col_wage, lw=lw, label='Wage income')
ax.plot(cum_pop[::step], cum_cap[::step],  color=col_cap,  lw=lw, label='Capital income')
ax.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.45, label='Uniform (45°)')

ax.fill_between(
    cum_pop[::step],
    cum_cap[::step], cum_pop[::step],
    where=(cum_cap[::step] >= cum_pop[::step]),
    color=col_cap, alpha=0.12
)

ax.set_xlabel('Cumulative population share (sorted by MPC, low to high)', fontsize=fs+1)
ax.set_ylabel('Cumulative income share', fontsize=fs +1)
ax.set_xlim(0, 1); ax.set_ylim(0, 1)

ax.legend(
    fontsize=fs+3,
    loc='lower right',
    labelcolor='linecolor'
)


ax.tick_params(axis='x', labelsize=fs+1)
ax.tick_params(axis='y', labelsize=fs+1)


fig2.tight_layout()
out_path2 = os.path.join(OUT_DIR, 'MPC_income_concentration.pdf')
fig2.savefig(out_path2, bbox_inches='tight')
print(f'Saved: {out_path2}')


# # --- Median gap: interpolate cap curve at x=0.5 exactly ---
# x_gap = 0.5
# y_diag = x_gap
# y_cap = float(np.interp(x_gap, cum_pop, cum_cap))   # <-- ensures it hits the blue line at x=0.5
# gap = y_cap - y_diag

# # Place the curly brace slightly to the right so it doesn’t sit on top of the lines
# x_brace = 0.53
# add_curly_brace(ax, x_brace, y_diag, y_cap, w=0.025, color=col_cap, lw=1.8)

# # Arrow points to the middle of the brace
# y_mid = 0.5 * (y_diag + y_cap)

# ax.annotate(
#     f'Gap at median:\n+{gap*100:.1f} pp (capital)',
#     xy=(x_brace, y_mid),            # arrow tip → brace midpoint
#     xytext=(0.70, y_mid - 0.10),    # move text as you like
#     fontsize=fs - 7,
#     color=col_cap,
#     arrowprops=dict(
#         arrowstyle='->',
#         color=col_cap,
#         lw=1.2,
#         connectionstyle='arc3,rad=-0.2'
#     )
# )

# # ── Panel 2: Income share by MPC decile ───────────────────────────────────────
# ax2 = axes2[1]
# x_dec = np.arange(1, N_DEC + 1)
# bar_w = 0.35

# bars_w = ax2.bar(x_dec - bar_w / 2, dec['wage_share'].values,
#                  width=bar_w, color=col_wage, alpha=0.75, label='Wage income')
# bars_c = ax2.bar(x_dec + bar_w / 2, dec['cap_share'].values,
#                  width=bar_w, color=col_cap,  alpha=0.75, label='Capital income')

# # Uniform benchmark
# # ax2.axhline(100 / N_DEC, color='k', lw=1.2, ls='--', alpha=0.45,
# #             label=f'Uniform ({100/N_DEC:.0f}%)')

# ax2.set_xticks(x_dec)
# ax2.set_xticklabels([f'D{i}' for i in x_dec], fontsize=fs - 5)
# ax2.set_xlabel('MPC decile  (D1 = lowest MPC,  D10 = highest)',
#                fontsize=fs - 4)
# ax2.set_ylabel('Share of total income type received (%)', fontsize=fs - 4)
# ax2.set_title('Income Share per MPC Decile', fontsize=fs - 2)
# ax2.legend(fontsize=fs - 6)

# # Secondary axis: mean MPC per decile
# ax2r = ax2.twinx()
# ax2r.plot(x_dec, dec['mpc_mean'].values, 'o--',
#           color=col_mpc, lw=1.6, ms=5, zorder=5, label='Mean MPC')
# ax2r.set_ylabel('Mean MPC (%)', fontsize=fs - 4)
# ax2r.spines['right'].set_visible(True)
# ax2r.spines['top'].set_visible(False)
# h1, l1 = ax2.get_legend_handles_labels()
# h2, l2 = ax2r.get_legend_handles_labels()
# ax2.legend(h1 + h2, l1 + l2, fontsize=fs - 7, loc='center right', framealpha=0.9)
