"""Compute and archive K=20 paired ablations, with no changes to the frozen solver."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import sys
from pathlib import Path
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from msni import datasets,splits,metrics,prob_calibration as pc,baselines,lcc_shell,preprocessing
from msni import formal_b as fb, shell_five as sf
from sni.experiment_logger import log_experiment_run

RESULT=ROOT/'results/phase2'
DATA=ROOT/'data/phase2'
PRIMARY=(('M3','M1'),('M4','M2'),('M5','M4'))
OTHER=(('M5','M3'),('M2','M1'),('M4','M3'),('M1','kNN'),('M2','DW-kNN'),
       ('M5','SNI-Multi'),('M5','DW-kNN'),('M5','kNN'))


def score_dataset(key, pool, out, limit, meta):
    stamp=time.time()
    scene='F3' if key=='heart' else 'F2'
    ds=datasets.load_verified_dataset(key,DATA)
    fa,info=splits.load_verified_splits(key,DATA)
    n=len(ds.y)
    jobs=[(key,ds.X,ds.y,len(ds.class_names),r,f,tr,te)
          for _,r,f,tr,te in splits.iter_folds(fa,repeats_limit=limit)]
    blocks=list(pool.map(sf.fold_predict,jobs))
    fold_rows,repeat_rows,diag_rows=[],[],[]
    assert len(blocks)==5*(limit or 10)
    cache={}
    for field in blocks[0][-1]:
        cache[field]=np.concatenate([x[-1][field] for x in blocks])
    cache['repeat']=np.concatenate([np.full(len(x[-1]['query_id']),x[0]) for x in blocks])
    cache['fold']=np.concatenate([np.full(len(x[-1]['query_id']),x[1]) for x in blocks])
    cache['truth']=ds.y[cache['query_id']]
    np.savez_compressed(out/(key+'_predictions.npz'),**cache)
    common=dict(scene=scene,dataset=key,k=sf.K)
    for r,f,sha,solve,v in blocks:
        support=v['support']
        m=support.sum(1)
        near=np.arange(sf.K)<m[:,None]
        overlap=(near & support).sum(1)/m
        mask=(cache['repeat']==r)&(cache['fold']==f)
        ind=cache['query_id'][mask]
        assert np.array_equal(ind,v['query_id'])
        y=ds.y[ind]
        diag_rows.append(dict(**common,repeat=r,fold=f,n=len(ind),split_sha256=sha,
            **solve,m=m.mean(),fraction=m.mean()/sf.K,overlap=overlap.mean(),
            equal_support=(overlap==1).mean(),one=(m==1).mean(),full=(m==sf.K).mean(),
            fallback=int((v['W_raw'].max(1)<=sf.CONFIG.active_tau).sum()),
            **{model+'_ess':v[model+'_ess'].mean() for model in sf.MODELS}))
    for model in sf.MODELS:
        yp=cache[model+'_pred']
        for variant,pr in sf.probability_views(cache[model+'_prob'],cache[model+'_ess']).items():
            assert np.all(pr[np.arange(len(yp)),yp]>=pr.max(1)-1e-11)
            rec=dict(**common,model=model,variant=variant)
            for r in range(limit or 10):
                m=cache['repeat']==r
                assert np.array_equal(np.sort(cache['query_id'][m]),np.arange(n))
                y=cache['truth']
                repeat_rows.append(dict(**rec,repeat=r,**metrics.evaluate_predictions(y[m],yp[m],pr[m]),
                    ece_10bin=pc.compute_ece(y[m],yp[m],pr[m],n_bins=10)))
                for f in range(5):
                    w=m & (cache['fold']==f)
                    assert w.any()
                    fold_rows.append(dict(**rec,repeat=r,fold=f,n_test=w.sum(),
                        **metrics.evaluate_predictions(y[w],yp[w],pr[w]),
                        zero_ptrue_pct=pc.compute_zero_ptrue_rate(y[w],pr[w])))
    meta['units'].append(dict(**common,seconds=time.time()-stamp,n=n,
        data_sha256=fb.digest(ds.X.tobytes()+ds.y.tobytes()),
        split_sha256=info['assignment_sha256'],random_state=info.get('random_state'),
        cache_sha256=fb.digest((out/(key+'_predictions.npz')).read_bytes())))
    print(key,len(blocks),round(time.time()-stamp,2),flush=True)
    return fold_rows,repeat_rows,diag_rows


def summarize(folds,repeats):
    by=['scene','dataset','k','model','variant']
    cols=['accuracy','macro_f1','brier','log_loss','zero_ptrue_pct']
    fm=folds.groupby(by)[cols]
    ece=repeats.groupby(by)[['ece_10bin']]
    return pd.concat([fm.mean(),fm.std().add_suffix('_std'),ece.mean(),
                      ece.std().add_suffix('_std')],axis=1).reset_index()


def compare(folds):
    pairs=[]
    desc=[]
    for (scene,key,variant),block in folds.groupby(['scene','dataset','variant']):
        for score in (['accuracy','macro_f1','brier','log_loss'] if variant=='raw' else ['brier','log_loss']):
            utility=block.pivot(index=['repeat','fold'],columns='model',values=score)
            assert utility.notna().all().all()
            if score in ('brier','log_loss'):
                utility=-utility
            for a,b in PRIMARY+OTHER:
                delta=utility[a]-utility[b]
                common=dict(scene=scene,dataset=key,variant=variant,metric=score,contrast=a+'-'+b)
                if (a,b) in PRIMARY and variant=='raw' and score in ('accuracy','brier') and scene=='F2':
                    pairs.append(dict(**common,family=score,**fb.paired(delta,.25)))
                desc.append(dict(**common,delta_mean=delta.mean(),delta_sd=delta.std()))
            interaction=utility.M4-utility.M2-utility.M3+utility.M1
            desc.append(dict(scene=scene,dataset=key,variant=variant,metric=score,
                             contrast='interaction',delta_mean=interaction.mean(),delta_sd=interaction.std()))
    return fb.adjust(pd.DataFrame(pairs)),pd.DataFrame(desc)


def check_history(summary):
    checks=[]
    for name,path,mapping in [
        ('stage2','lcc_shell_stage2_prob/stage2_prob_summary.csv',
            {'M3':'LCC-Set_Raw','M5':'LCC-W_Raw','kNN':'kNN_Raw',
             'DW-kNN':'DW-kNN_Raw','SNI-Multi':'SNI-Multi_Raw'}),
        ('stage2b','lcc_shell_stage2b_weak_prior/stage2b_weak_prior_summary.csv',
            {'M5':'LCC-W_Lap0.25'})]:
        old=pd.read_csv(RESULT/path)
        variant='raw' if name=='stage2' else 'lap025'
        for row in summary[summary.variant==variant].itertuples():
            if row.model not in mapping:
                continue
            ref=old[(old.dataset==row.dataset)&(old.k==sf.K)&(old.model==mapping[row.model])]
            assert len(ref)==1
            for metric in ['accuracy','macro_f1','brier','log_loss','zero_ptrue_pct','ece_10bin']:
                val=float(getattr(row,metric))
                historic=float(ref.iloc[0][metric])
                checks.append(dict(source=name,dataset=row.dataset,model=row.model,
                    metric=metric,history=historic,actual=val,error=val-historic))
    return pd.DataFrame(checks)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--out',type=Path,default=RESULT/'shell_five_formal')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--log',action='store_true')
    ap.add_argument('--note',default='')
    args=ap.parse_args()
    assert not (args.log and args.smoke)
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    paths=[__file__,sf.__file__,datasets.__file__,splits.__file__,preprocessing.__file__,
           lcc_shell.__file__,baselines.__file__,metrics.__file__,pc.__file__]
    meta=fb.environment(ROOT,paths)
    meta.update(k=sf.K,solver=asdict(sf.CONFIG),alpha=.25,fixed=.05,smoke=args.smoke,
                workers=args.workers,note=args.note,seed='frozen splits only',
                NB=.27,holm='F2: accuracy and raw Brier separately',
                manifest_sha256=fb.digest((DATA/'manifest.json').read_bytes()))
    rows=[[],[],[]]
    keys=['iris'] if args.smoke else json.loads((DATA/'manifest.json').read_text())['dataset_order']
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            for key in keys:
                for target,part in zip(rows,score_dataset(key,pool,out,1 if args.smoke else None,meta)):
                    target.extend(part)
        folds,repeats,diag=map(pd.DataFrame,rows)
        summary=summarize(folds,repeats)
        pairs,desc=compare(folds)
        for name,frame in [('folds_shell_five',folds),('oof_repeats_shell_five',repeats),
                           ('shell_five_diagnostics',diag),('summary_shell_five',summary),
                           ('paired_tests_shell_five',pairs),('descriptive_contrasts',desc)]:
            frame.to_csv(out/(name+'.csv'),index=False)
        if not args.smoke:
            assert len(diag)==450 and len(pairs)==48 and len(folds)==10800
            assert (pairs.groupby('family').size()==24).all()
            checks=check_history(summary)
            checks.to_csv(out/'historical_checks.csv',index=False)
            meta['max_abs_error']=float(checks.error.abs().max())
            print('Historical checks:',len(checks),'max error',meta['max_abs_error'],flush=True)
            assert len(checks)==324 and meta['max_abs_error']<1e-9
        if args.log:
            table=[[x.scene,x.dataset,x.model,f'{x.accuracy:.3f} ± {x.accuracy_std:.3f}',
                    f'{x.brier:.5f} ± {x.brier_std:.5f}'] for x in summary.itertuples()
                    if x.variant=='raw' and x.model in ('M3','M4','M5')]
            log_experiment_run(ROOT,'K=20 formal ablation',Path(__file__).name,
                dict(k=sf.K,solver=sf.CONFIG.max_iter,nb=.27,holm='24 per task'),
                [dict(subtitle='summary_shell_five.csv (raw)',headers=['group','data','model',
                       'accuracy %','Brier'],rows=table)],note=args.note)
    except Exception as exc:
        meta.update(exceptions=1,error=repr(exc))
        raise
    finally:
        fb.metadata(out,meta)


if __name__=='__main__':
    main()
