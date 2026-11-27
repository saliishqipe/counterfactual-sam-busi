"""Counterfactual disagreement vs. distance-to-boundary baseline for error localization.
Run compute_disagreement_boundary_baseline.py first. Usage: python stats/boundary_baseline_summary.py"""
import os, pandas as pd
from scipy.stats import wilcoxon
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
d = pd.read_csv('results/disagreement_boundary_baseline.csv'); print('n =', len(d))
for k in (5, 10, 20):
    u = d[f'error_overlap_at_{k}pct']; b = d[f'bnd_overlap_at_{k}pct']
    eu = u / d.base_rate; eb = b / d.base_rate
    print(f'top-{k}%: overlap disagreement {u.mean():.4f}, boundary {b.mean():.4f} | enrichment disagreement mean {eu.mean():.2f} '
          f'median {eu.median():.2f}, boundary mean {eb.mean():.2f} median {eb.median():.2f} | disagreement higher in {(u > b).sum()}/{len(d)}, p={wilcoxon(u, b).pvalue:.3g}')
print(f'AUC disagreement {d.auc_U.mean():.4f}, boundary {d.auc_B.mean():.4f}, disagreement higher in {(d.auc_U > d.auc_B).sum()}, p={wilcoxon(d.auc_U, d.auc_B).pvalue:.3g}')
x = d.dropna(subset=['u_err_near', 'u_cor_near'])
print(f'within 3 px of boundary: disagreement error {x.u_err_near.mean():.4f} vs correct {x.u_cor_near.mean():.4f}, p={wilcoxon(x.u_err_near, x.u_cor_near).pvalue:.3g}')
