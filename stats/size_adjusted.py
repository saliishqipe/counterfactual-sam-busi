"""Is the malignancy-dominance association explained by lesion size or shape?
Logistic regression: shrinkage-dominant (1) vs prompt-dominant (0) ~ malignant [+ log area] [+ irregularity]."""
import os, re, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
import statsmodels.api as sm
os.chdir(os.path.expanduser('~/Desktop/conterfactual_lsam'))

def dominant(cf):
    fr = [c for c in cf.columns if c.endswith('_fragility')]
    groups = {}
    for c in fr:
        o = c[:-len('_fragility')]
        k = 'prompt' if ('prompt' in o or 'shift' in o or 'displac' in o) else ('shrink' if ('shrink' in o or 'size' in o) else o)
        groups.setdefault(k, []).append(c)
    ops = list(groups)
    F = np.column_stack([cf[groups[o]].fillna(0).max(axis=1).values for o in ops])
    return np.where(F.max(1) > 0, np.array(ops, dtype=object)[F.argmax(1)], 'none')

def mask_features(path):
    m = np.array(Image.open(path).convert('L')) > 0
    area = m.sum()
    if area == 0: return np.nan, np.nan
    perim = (m ^ ndi.binary_erosion(m)).sum()
    return area / m.size, perim ** 2 / (4 * np.pi * area)

def fit(d, cols, cluster=None):
    X = sm.add_constant(d[cols].astype(float)); y = d['y'].astype(float)
    mod = sm.Logit(y, X)
    r = mod.fit(disp=0, cov_type='cluster', cov_kwds={'groups': d[cluster]}) if cluster else mod.fit(disp=0)
    ci = r.conf_int().loc['malignant']
    return np.exp(r.params['malignant']), np.exp(ci[0]), np.exp(ci[1]), r.pvalues['malignant'], r

def analyze(name, cf_path, mask_dir, meta=None):
    print(f'\n===== {name} ({cf_path})')
    if not os.path.exists(cf_path): print('  file not found'); return
    cf = pd.read_csv(cf_path); cf['dom'] = dominant(cf)
    feats = [mask_features(os.path.join(mask_dir, f)) if os.path.exists(os.path.join(mask_dir, f)) else (np.nan, np.nan) for f in cf['file']]
    cf['area'] = [a for a, _ in feats]; cf['irreg'] = [b for _, b in feats]
    print('  cases', len(cf), '| masks found', cf.area.notna().sum())
    d = cf[cf.dom.isin(['shrink', 'prompt'])].dropna(subset=['area']).copy()
    d['y'] = (d.dom == 'shrink').astype(int); d['malignant'] = (d['class'].str.lower() == 'malignant').astype(int)
    d['log_area'] = np.log(d.area); d['z_log_area'] = (d.log_area - d.log_area.mean()) / d.log_area.std()
    d['z_irreg'] = (d.irreg - d.irreg.mean()) / d.irreg.std()
    cluster = None
    if meta is not None:
        key = d['file'].map(lambda f: re.sub(r'^(benign|malignant)_', 'bus_', re.sub(r'\.png$', '', f)))
        d['patient'] = key.map(dict(zip(meta['ID'], meta['Case'])))
        d = d.dropna(subset=['patient']); cluster = 'patient'
    print('  shrink- or prompt-dominant cases used:', len(d), '| malignant', d.malignant.sum())
    print('  median lesion area fraction: benign %.3f, malignant %.3f' % (d[d.malignant == 0].area.median(), d[d.malignant == 1].area.median()))
    print('  median irregularity: benign %.2f, malignant %.2f' % (d[d.malignant == 0].irreg.median(), d[d.malignant == 1].irreg.median()))
    for label, cols in [('unadjusted', ['malignant']), ('+ lesion size', ['malignant', 'z_log_area']), ('+ size + irregularity', ['malignant', 'z_log_area', 'z_irreg'])]:
        try:
            orr, lo, hi, p, r = fit(d, cols, cluster)
            extra = '  '.join(f'{c}: OR {np.exp(r.params[c]):.2f} (p={r.pvalues[c]:.2g})' for c in cols[1:])
            print(f'  {label:22s} malignant OR {orr:6.2f} [95% CI {lo:.2f}, {hi:.2f}] p={p:.2g}   {extra}')
        except Exception as e:
            print(f'  {label:22s} failed: {e}')

meta = pd.read_csv('BUS_BRA/BUSBRA/bus_data.csv') if os.path.exists('BUS_BRA/BUSBRA/bus_data.csv') else None
analyze('Curated BUSI, LSAM', 'results/counterfactual_batch_results.csv', 'data/Curated_BUSI_prepared/masks')
analyze('Curated BUSI, decoder-only SAM', 'results/decoderonly_counterfactual_batch_results.csv', 'data/Curated_BUSI_prepared/masks')
analyze('BUS-BRA, LSAM (patient-clustered SEs)', 'results/counterfactual_batch_busbra.csv', 'data/BUSBRA_prepared/masks', meta)
print('\nNote: OR here is for shrinkage- vs prompt-dominance in malignant vs benign lesions (OR > 1 = malignant more often shrinkage-dominant; the paper reports the inverse, 0.054 = 1/18.5).')
