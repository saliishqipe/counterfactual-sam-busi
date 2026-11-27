"""Image-level and patient-level paired Wilcoxon tests (Holm) for BUS-BRA.
Usage: python stats/busbra_patient_level.py SAM.csv LSAM.csv bus_data.csv"""
import sys, re, numpy as np, pandas as pd
from scipy.stats import wilcoxon, ttest_rel
from statsmodels.stats.multitest import multipletests
s = pd.read_csv(sys.argv[1]); l = pd.read_csv(sys.argv[2]); meta = pd.read_csv(sys.argv[3])
m = s.merge(l, on='file', suffixes=('_s', '_l'))
key = lambda f: re.sub(r'\.png$', '', str(f))
meta['k'] = meta['ID'].map(key)
m['k'] = m['file'].map(lambda f: re.sub(r'^(benign|malignant)_', 'bus_', key(f)))
m = m.merge(meta[['k', 'Case']], on='k', how='left')
print('images', len(m), 'matched to patients', m.Case.notna().sum())
m['IoU_s'] = m.DSC_s / (2 - m.DSC_s); m['IoU_l'] = m.DSC_l / (2 - m.DSC_l)
rows = []
for met in ['DSC', 'IoU', 'HD', 'HD95', 'ASD']:
    d = m[met + '_l'] - m[met + '_s']
    g = m.groupby('Case')[[met + '_l', met + '_s']].mean()
    rows.append([met, d.mean(), d.median(), (d > 0).mean(), wilcoxon(m[met + '_l'], m[met + '_s']).pvalue,
                 ttest_rel(m[met + '_l'], m[met + '_s']).pvalue, len(g), wilcoxon(g[met + '_l'], g[met + '_s']).pvalue])
r = pd.DataFrame(rows, columns=['metric', 'mean_d', 'median_d', 'frac_LSAM_higher', 'p_img', 'p_t', 'n_patients', 'p_patient'])
r['p_img_holm'] = multipletests(r.p_img, method='holm')[1]; r['p_patient_holm'] = multipletests(r.p_patient, method='holm')[1]
pd.set_option('display.width', 250); print(r.to_string(float_format=lambda x: f'{x:.4g}'))
