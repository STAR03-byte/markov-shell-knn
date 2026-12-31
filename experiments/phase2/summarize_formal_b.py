"""Read-only validation from raw predictions and trials. No fitting or data writes."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

RESULT=Path(__file__).resolve().parents[2]/'results/phase2'
Z=RESULT/'table2_replay'
F=RESULT/'shell_five_formal'


def check(actual,expected):
    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=1e-11)


def holm(df):
    for name,g in df.groupby('family'):
        h=g.sort_values('p_raw')
        assert len(h)==24
        check(h.p_holm,np.minimum(1.,np.maximum.accumulate(h.p_raw.to_numpy()*np.arange(len(h),0,-1))))
        print(name,'significant',int((h.p_holm<.05).sum()),'of',len(h))


def pair(r,d,ratio):
    d=np.array(d)
    avg=d.mean()
    se=d.std(ddof=1)*np.sqrt(1/len(d)+ratio)
    half=se*t.isf(.025,len(d)-1)
    p=2*t.cdf(-abs(avg/se),len(d)-1) if se else float(avg==0)
    check([r.delta_mean,r.delta_sd,r.ci_low,r.ci_high,r.p_raw],[avg,d.std(ddof=1),avg-half,avg+half,p])


def check_trials():
    trials=pd.read_csv(Z/'trials_table2.csv')
    assert len(trials)==8080 and not trials.duplicated(['dataset','missing_rate','trial_id']).any()
    table=pd.read_csv(Z/'summary_table2.csv')
    for r in table.itertuples():
        a=trials[(trials.dataset==r.dataset)&(trials.missing_rate==r.missing_rate)]
        assert len(a)==r.n_trials
        for name in ['euc_lcc','euc_sni','orig_sni','orig_knni','euc_knn']:
            check([a[name].mean(),a[name].std()],[getattr(r,name),getattr(r,name+'_std')])
        for x in a.itertuples():
            seed=42+1009*x.trial_id+round(x.missing_rate*1000)
            perm=np.random.default_rng(seed).permutation(x.n_test+x.n_train)
            key=np.r_[x.n_train,perm[x.n_test:],perm[:x.n_test]].astype('<i8')
            assert x.split_sha256==hashlib.sha256(key.tobytes()).hexdigest()
    stats=pd.read_csv(Z/'paired_tests_table2.csv')
    for r in stats.itertuples():
        a=trials[(trials.dataset==r.dataset)&(trials.missing_rate==r.missing_rate)]
        pair(r,a.euc_lcc-a[r.reference],a.n_test.iloc[0]/a.n_train.iloc[0])
    holm(stats)
    checks=pd.read_csv(Z/'table2_diagnostics.csv')
    assert len(checks)==96 and checks.error.abs().max()<1.e-9


def check_five():
    raw=pd.read_csv(F/'folds_shell_five.csv')
    assert len(raw)==10800
    stats=pd.read_csv(F/'paired_tests_shell_five.csv')
    meta=json.loads((F/'run_meta.json').read_text())
    summary=pd.read_csv(F/'summary_shell_five.csv')
    keys=['dataset','model','variant']
    for c in ('accuracy','macro_f1','log_loss','brier'):
        check(raw.groupby(keys)[c].mean(),summary.set_index(keys).sort_index()[c])
        check(raw.groupby(keys)[c].std(),summary.set_index(keys).sort_index()[c+'_std'])
    for unit in meta['units']:
        name=unit['dataset']
        path=F/(name+'_predictions.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==unit['cache_sha256']
        with np.load(path) as z:
            a={k:z[k] for k in z.files}
        q=a['query_id']
        y=a['truth']
        d=a['cand_dist']
        candidates=a['cand_idx']
        perm=np.argsort(q[a['repeat']==0])
        labels=y[a['repeat']==0][perm]
        for rep in range(10):
            ids=a['repeat']==rep
            assert np.array_equal(np.sort(q[ids]),np.arange(unit['n']))
            check(y[ids],labels[q[ids]])
            for fold in range(5):
                use=ids&(a['fold']==fold)
                assert not np.intersect1d(candidates[use],q[use]).size
        support=a['support']
        near=np.arange(d.shape[1])<support.sum(1)[:,None]
        check(a['W_norm'].sum(1),1.)
        for model,mask,inverse in [('M1',near,False),('M2',near,True),('M3',support,False),
                                   ('M4',support,True),('M5',support,False)]:
            # Scalar reference independent of the batched prediction routine.
            for j,selected in enumerate(mask):
                pos=np.flatnonzero(selected)
                if model=='M5':
                    w=a['W_norm'][j,pos]
                elif inverse:
                    zero=[i for i in pos if d[j,i]==0.]
                    if zero:
                        pos=zero
                        w=np.ones(len(pos))
                    else:
                        w=1/d[j,pos]
                else:
                    w=np.ones(len(pos))
                expected=np.bincount(labels[candidates[j,pos]],weights=w,minlength=a[model+'_prob'].shape[1])
                if not np.allclose(expected/w.sum(),a[model+'_prob'][j],atol=1.e-12,rtol=0):
                    raise AssertionError((name,model,j))
        for model,sub in raw[(raw.dataset==name)&(raw.variant=='raw')].groupby('model'):
            acc=100.*(a[model+'_pred']==y)
            prob=a[model+'_prob']
            brier=((prob-np.eye(prob.shape[1])[y])**2).sum(1)
            for row in sub.itertuples():
                where=(a['repeat']==row.repeat)&(a['fold']==row.fold)
                check([row.accuracy,row.brier],[acc[where].mean(),brier[where].mean()])
    for r in stats.itertuples():
        a=raw[(raw.dataset==r.dataset)&(raw.variant=='raw')].pivot(
            index=['repeat','fold'],columns='model',values=r.metric)
        left,right=r.contrast.split('-')
        pair(r,(a[left]-a[right])*(1 if r.metric=='accuracy' else -1),.25)
    holm(stats)
    checks=pd.read_csv(F/'historical_checks.csv')
    assert len(checks)==324 and checks.error.abs().max()<1.e-9


if __name__=='__main__':
    check_trials()
    check_five()
    print('All trial, prediction, split and reporting checks passed.')
