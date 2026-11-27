"""Paired comparison of SAM, LSAM, decoder-only SAM and MedSAM (per-case result CSVs).
Usage: python stats/compare_models.py SAM.csv LSAM.csv DECODER.csv MEDSAM.csv"""
import sys, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
files = dict(zip(['SAM', 'LSAM', 'Decoder-only', 'MedSAM'], sys.argv[1:5]))
D = {k: pd.read_csv(v).set_index('file') for k, v in files.items()}
common = sorted(set.intersection(*[set(d.index) for d in D.values()])); print('n =', len(common))
for k, d in D.items():
    d = d.loc[common].copy(); d['IoU'] = d.DSC / (2 - d.DSC); D[k] = d
mets = ['DSC', 'IoU', 'HD', 'HD95', 'ASD']
print('mean'); print(pd.DataFrame({k: [D[k][m].mean() for m in mets] for k in D}, index=mets).round(4).to_string())
print('SD (ddof=0)'); print(pd.DataFrame({k: [D[k][m].std(ddof=0) for m in mets] for k in D}, index=mets).round(3).to_string())
rng = np.random.default_rng(0)
for a, b in [('LSAM', 'Decoder-only'), ('LSAM', 'MedSAM'), ('Decoder-only', 'SAM'), ('MedSAM', 'SAM'), ('LSAM', 'SAM')]:
    rows = []
    for m in mets:
        x = D[a][m].values - D[b][m].values
        bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(5000)]
        rows.append([m, x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), wilcoxon(D[a][m], D[b][m]).pvalue])
    r = pd.DataFrame(rows, columns=['metric', 'mean_diff', 'ci_low', 'ci_high', 'p'])
    r['p_holm'] = multipletests(r.p, method='holm')[1]
    print(f'\n{a} - {b}'); print(r.to_string(float_format=lambda v: f'{v:.4g}'))
