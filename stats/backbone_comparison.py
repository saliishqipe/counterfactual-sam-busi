"""Counterfactual findings with the LSAM and decoder-only backbones (Curated BUSI test set).
Usage: python stats/backbone_comparison.py"""
import pandas as pd, numpy as np, glob, os
from scipy.stats import fisher_exact, chi2_contingency, spearmanr
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
def ops_of(cf):
    fr=[c for c in cf.columns if c.endswith('_fragility')]
    groups={}
    for c in fr:
        o=c[:-len('_fragility')]
        key='prompt_displacement' if ('prompt' in o or 'shift' in o or 'displac' in o) else o
        groups.setdefault(key,[]).append(c)
    return groups
def summarize(name, path, dpath):
    print(f'\n===== {name}: {path}')
    cf=pd.read_csv(path); g=ops_of(cf); ops=list(g)
    F=np.column_stack([cf[g[o]].fillna(0).max(axis=1).values for o in ops])
    dom=np.where(F.max(1)>0, np.array(ops,dtype=object)[F.argmax(1)], 'none')
    cf=cf.assign(dominant=dom, mean_frag=F.mean(1), max_frag=F.max(1))
    print('  n =',len(cf))
    for i,o in enumerate(ops):
        print(f'  {o:28s} reached {np.mean(F[:,i]>0)*100:5.1f}%  mean fragility {F[:,i].mean():.3f}  dominant in {np.sum(dom==o)}')
    t=pd.crosstab(cf['class'],cf['dominant']); print(t.to_string())
    sh=[o for o in ops if 'shrink' in o or 'size' in o]
    if sh and 'prompt_displacement' in ops:
        t2=t.reindex(columns=[sh[0],'prompt_displacement'],fill_value=0)
        print('  2x2 (rows',list(t2.index),') =',t2.values.tolist(),' Fisher OR, p =',fisher_exact(t2.values))
        tt=t.loc[:,[c for c in t.columns if c!='none']]; tt=tt.loc[:,tt.sum()>0]
        print('  full chi2, p, df =',chi2_contingency(tt.values)[:3])
    d=pd.read_csv(dpath); m=cf.merge(d[['file','DSC']],on='file'); print('  merged with Dice:',len(m), ' mean DSC %.4f'%m.DSC.mean())
    for c in ['mean_frag','max_frag']:
        r=spearmanr(m[c],m['DSC']); print(f'  Spearman {c} vs DSC: rho={r[0]:.3f} p={r[1]:.2g}')
    for k,gg in m.groupby('class'):
        r=spearmanr(gg['mean_frag'],gg['DSC']); r2=spearmanr(gg['max_frag'],gg['DSC'])
        print(f'   within {k} (n={len(gg)}): mean_frag rho={r[0]:.3f} p={r[1]:.2g}; max_frag rho={r2[0]:.3f} p={r2[1]:.2g}')
summarize('LSAM', 'results/counterfactual_batch_results.csv', 'results/lsam_v2_test_all_results.csv')
summarize('Decoder-only SAM', 'results/decoderonly_counterfactual_batch_results.csv', 'results/decoder_only_CuratedBUSI_test_results.csv')
