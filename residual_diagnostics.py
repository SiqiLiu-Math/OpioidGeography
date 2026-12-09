#!/usr/bin/env python3
"""Randomized quantile residual diagnostics for the M1 fit (Supplementary Section S3.1, Figure S7).

Run from the root of the opioid-research-v1 archive:
    python code/residual_diagnostics.py
It uses results/execution/primary/M1.json when present; otherwise it refits M1
with the archived fitting code (50 deterministic starts) and checks that the
log likelihood matches the published value, -4650.928975.
Outputs go to results/execution/residuals/.
"""
from pathlib import Path
import json, sys
import numpy as np, pandas as pd
from scipy.stats import betabinom, norm, kstest, skew, kurtosis

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from fit_models import ModelData, fit_model, predict

OUT = ROOT / 'results/execution/residuals'; OUT.mkdir(parents=True, exist_ok=True)
frame = pd.read_csv(ROOT / 'cdc_acquisition/share_panel.csv', dtype={'state_fips': str})
train = frame[frame.year <= 2021].sort_values(['state', 'year']).reset_index(drop=True)

fit_path = ROOT / 'results/execution/primary/M1.json'
if fit_path.exists():
    res = json.loads(fit_path.read_text())
else:
    res = fit_model(ModelData.from_frame(train), 'M1', n_starts=50, seed=20261021)
if abs(res['loglik'] - (-4650.928975)) > 1e-3:
    raise RuntimeError(f"M1 log likelihood {res['loglik']} does not match the published fit")

mu = predict(res, train); phi = res['phi']
N = train.deaths_all_overdose.to_numpy(int); a, b = mu * phi, (1 - mu) * phi
st = train.status_synthetic.to_numpy(); y = train.deaths_synthetic.to_numpy()
sup = st == 'suppressed'
lo = np.where(sup, 1, y).astype(float); hi = np.where(sup, np.minimum(9, N), y).astype(float)
Flo = np.where(lo > 0, betabinom.cdf(lo - 1, N, a, b), 0.0); Fhi = betabinom.cdf(hi, N, a, b)

R = 200; rng = np.random.default_rng(20261209)
U = np.clip(Flo[None, :] + rng.uniform(size=(R, len(N))) * (Fhi - Flo)[None, :], 1e-12, 1 - 1e-12)
Q = norm.ppf(U); q = Q[0]; qmed = np.median(Q, axis=0)
var = N * mu * (1 - mu) * (N + phi) / (1 + phi)
pear = np.where(~sup, (np.nan_to_num(y) - N * mu) / np.sqrt(var), np.nan)
sid = pd.Categorical(train.state, categories=res['states']).codes
train = train.assign(mu=mu, q=q, qmed=qmed, pear=pear, rel=train.year.to_numpy(float) - np.asarray(res['tau'])[sid])

def summ(v):
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), skew=float(skew(v)), exkurt=float(kurtosis(v)),
                frac_abs_gt2=float((abs(v) > 2).mean()), frac_abs_gt3=float((abs(v) > 3).mean()),
                ks_p=float(kstest(v, 'norm').pvalue))
reps = [summ(Q[r]) for r in range(R)]
out = {'M1_loglik': float(res['loglik']), 'quantile_residuals': summ(q),
       'range_over_randomizations': {k: [float(np.quantile([d[k] for d in reps], .025)),
                                         float(np.quantile([d[k] for d in reps], .975))] for k in reps[0]}}
obs = ~sup
out['pearson_dispersion'] = float(np.nansum(pear ** 2) / (obs.sum() - res['parameter_count']))
train['Nq'] = pd.qcut(train.deaths_all_overdose, 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
out['pearson_dispersion_by_total_quartile'] = {str(k): float(np.mean(g.pear.dropna() ** 2)) for k, g in train.groupby('Nq', observed=True)}
ym = train.groupby('year').qmed.mean(); J = train.state.nunique(); grand = train.qmed.mean()
msb = J * np.sum((ym - grand) ** 2) / (len(ym) - 1)
msw = np.sum((train.qmed - train.year.map(ym)) ** 2) / (len(train) - len(ym))
sb = max(0.0, (msb - msw) / J); out['year_intraclass_correlation'] = float(sb / (sb + msw))
def lag1(col):
    xs, ys = [], []
    for _, g in train.sort_values('year').groupby('state'):
        v = g[col].to_numpy(); xs += list(v[:-1]); ys += list(v[1:])
    return float(np.corrcoef(xs, ys)[0, 1])
train['q_year_removed'] = train.qmed - train.year.map(ym)
out['lag1_pooled'] = lag1('qmed'); out['lag1_pooled_year_means_removed'] = lag1('q_year_removed')
per = [np.corrcoef(g.qmed.to_numpy()[:-1], g.qmed.to_numpy()[1:])[0, 1]
       for _, g in train.sort_values('year').groupby('state')]
out['lag1_by_jurisdiction_quartiles'] = [float(x) for x in np.quantile(per, [.25, .5, .75])]
out['jurisdictions_lag1_above_2_over_sqrt_T'] = int(np.sum(np.array(per) > 2 / np.sqrt(23)))
(OUT / 'residual_summary.json').write_text(json.dumps(out, indent=1))
train[['state', 'year', 'deaths_all_overdose', 'status_synthetic', 'deaths_synthetic', 'mu', 'rel', 'q', 'qmed', 'pear']].to_csv(OUT / 'residuals_M1_training.csv', index=False)

import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'pdf.fonttype': 42, 'font.size': 11, 'axes.labelsize': 12, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 10.5,
    'axes.linewidth': 1.0, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.minor.visible': True, 'ytick.minor.visible': True, 'xtick.major.size': 5, 'ytick.major.size': 5,
    'xtick.minor.size': 2.5, 'ytick.minor.size': 2.5, 'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
    'xtick.minor.width': 0.8, 'ytick.minor.width': 0.8})
fig, ax = plt.subplots(2, 2, figsize=(7.2, 6.4))
qs = np.sort(q); th = norm.ppf((np.arange(1, len(qs) + 1) - 0.5) / len(qs))
ax[0, 0].plot(th, qs, '.', ms=3, color='#2c6fbb'); ax[0, 0].plot([-4, 4], [-4, 4], 'k--', lw=1)
ax[0, 0].set(xlabel='Standard normal quantile', ylabel='Quantile residual', xlim=(-4, 4), ylim=(-4, 4))
ax[0, 1].plot(train.rel, train.qmed, '.', ms=2.5, color='0.65')
edges = np.arange(-14, 9, 2); mids, m, se = [], [], []
for l, h in zip(edges[:-1], edges[1:]):
    g = train.qmed[(train.rel > l) & (train.rel <= h)]
    if len(g) >= 10: mids.append((l + h) / 2); m.append(g.mean()); se.append(g.std(ddof=1) / np.sqrt(len(g)))
ax[0, 1].errorbar(mids, m, yerr=2 * np.array(se), fmt='o-', color='#c0392b', ms=4, lw=1.2, capsize=2)
ax[0, 1].axhline(0, color='k', lw=0.8); ax[0, 1].set(xlabel='Years from fitted midpoint', ylabel='Quantile residual', ylim=(-4, 4))
yy = train.groupby('year').qmed.agg(['mean', 'std', 'count'])
ax[1, 0].errorbar(yy.index, yy['mean'], yerr=2 * yy['std'] / np.sqrt(yy['count']), fmt='o-', color='#2c6fbb', ms=4, lw=1.2, capsize=2)
ax[1, 0].axhline(0, color='k', lw=0.8); ax[1, 0].set(xlabel='Year', ylabel='Mean quantile residual', xticks=[2000, 2005, 2010, 2015, 2020])
ax[1, 1].hist(per, bins=np.arange(-0.4, 1.01, 0.1), color='#7f8c8d', edgecolor='white')
for r, ls in ((0.3, ':'), (0.6, '--')): ax[1, 1].axvline(r, color='#c0392b', ls=ls, lw=1.3, label=f'\u03c1 = {r} scenario')
ax[1, 1].set(xlabel='Lag one autocorrelation of residuals', ylabel='Jurisdictions', ylim=(0, 14)); ax[1, 1].legend(frameon=False, loc='upper left')
for a_, lab in zip(ax.ravel(), ['(a)', '(b)', '(c)', '(d)']):
    a_.text(-0.22, 1.03, lab, transform=a_.transAxes, fontsize=14, va='bottom')
fig.tight_layout(); fig.savefig(OUT / 'S7_residual_diagnostics.pdf')
print(json.dumps(out, indent=1))
