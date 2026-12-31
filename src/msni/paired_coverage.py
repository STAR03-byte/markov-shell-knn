"""Statistics for exploratory coverage. Mean differences use candidate minus reference."""
import numpy as np
import pandas as pd
from scipy.stats import t, binom

HIGH = {'accuracy','macro_f1','cs_accuracy','target_recall'}


def holm(frame, keys, col='p_holm'):
    if frame.empty:
        raise ValueError('empty family')
    ordered = frame.sort_values('p_raw').copy()
    grp = ordered.groupby(keys,sort=False,dropna=False)
    ordered['m'] = grp.p_raw.transform('size')
    ordered['_p'] = ordered.p_raw * (ordered.m-grp.cumcount())
    frame[col] = ordered.groupby(keys,sort=False,dropna=False)._p.cummax().clip(upper=1)
    frame[col+'_size'] = ordered.m
    return frame


def calculate(x, y, ratio):
    """Paired t approximation. ratio=0 only for independent simulation draws."""
    x, y = np.asarray(x,float),np.asarray(y,float)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]<2 or ratio<0:
        raise ValueError('invalid pairs')
    d = x-y
    if not np.isfinite(d).all():
        raise ValueError('missing or non-finite paired scores')
    n = d.shape[1]
    mu,sd = d.mean(1),d.std(1,ddof=1)
    factor = 1/n + ratio
    se = np.sqrt(factor)*sd
    constant = sd<1.e-14
    stat = np.divide(mu,se,out=np.zeros_like(mu),where=~constant)
    invalid = constant & (np.abs(mu)>1.e-12)
    stat[invalid] = np.nan
    half = t.ppf(.975,n-1)*se
    half[invalid] = np.nan
    return pd.DataFrame(dict(n=n,mean=x.mean(1),std=x.std(1,ddof=1),ref_mean=y.mean(1),
        ref_std=y.std(1,ddof=1),delta_mean=mu,delta_sd=sd,correction=factor,
        ci_low=mu-half,ci_high=mu+half,t_stat=stat,df=n-1,
        p_raw=2*t.sf(np.abs(stat),n-1),status=np.where(invalid,'constant_nonzero',
        np.where(constant,'tie','ok'))))


def paired_matrix(frame, metrics, pair_list, n=50, ratio=.25, sign=False):
    # Explicit common split IDs, disallow duplicates and missing rows for every comparison.
    if frame.duplicated(['model','repeat','fold']).any():
        raise ValueError('duplicate pairing key')
    wide = frame.pivot(index='model',columns=['repeat','fold'],values=metrics)
    if wide.shape[1]!=len(metrics)*n or wide.isna().any().any():
        raise ValueError('incomplete paired grid')
    left,right = zip(*pair_list)
    parts=[]
    for metric in metrics:
        x = wide[metric].loc[list(left)].to_numpy(float)
        y = wide[metric].loc[list(right)].to_numpy(float)
        part = calculate(x,y,ratio)
        if sign:
            # Conditional on the observed dataset: only sensitivity to random splits.
            pos = ((x-y)>1e-12).sum(1)
            neg = ((x-y)<-1e-12).sum(1)
            part['non_ties'] = pos+neg
            part['p_raw'] = np.minimum(1,2*binom.cdf(np.minimum(pos,neg),pos+neg,.5))
            part['status'] = np.where(pos+neg==0,'tie','split_sign_only')
            part = part.drop(columns=['correction','ci_low','ci_high','t_stat','df'])
        part['metric'] = metric
        part['better'] = 'higher' if metric in HIGH else 'lower'
        part['candidate'],part['reference'] = list(left),list(right)
        parts.append(part)
    return pd.concat(parts,ignore_index=True)
