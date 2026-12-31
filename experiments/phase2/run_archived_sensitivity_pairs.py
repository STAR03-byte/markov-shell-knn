"""Rebuild archived threshold sensitivity, matched-neighbour and second-order records."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np
import pandas as pd
import run_recover_folds as rec
import audit_lcc_shell_full9 as au
from archive_exploratory import run_second_order_pilot as so
from msni import paired_coverage as pc
from msni.formal_b import environment,metadata,digest,split_hash
from sni.experiment_logger import log_experiment_run


def worker(job):
    name,fold,base=job
    audit=au._audit_fold_worker(base)['by_k']
    rows=[]
    for k,data in audit.items():
        for gam,v in data['gamma'].items():
            head=dict(dataset=name,k=k,gamma=gam,repeat=base[1],fold=fold)
            for tau,t in v['tau_res'].items():
                rows.append(dict(**head,model='tau_'+str(tau),**t))
            for model in ['w','s','sm','smdw']:
                rows.append(dict(**head,model=model,accuracy=v['acc_'+model],
                                brier=v['brier_'+model],log_loss=v['ll_'+model]))
    second={}
    if name in so.PILOT_DATASETS:
        second={k:(d['oof'],{}) for k,d in so._eval_fold_worker(base)['by_k'].items()}
    return rows,(base[1],fold,base[2],second)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--log',action='store_true')
    ap.add_argument('--note',default='')
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    out=rec.RES/('archived_pairs_smoke' if args.smoke else 'archived_pairs')
    out.mkdir(exist_ok=False)
    meta=environment(rec.ROOT,[__file__,rec.__file__,au.__file__,so.__file__])
    meta.update(seed=2026,thresholds=au.TAU_SWEEP,gamma=au.GAMMAS,second_k=so.ALL_K_VALUES)
    rows,folds,oof=[],[],[]
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            for name in (['wine'] if args.smoke else rec.s3.DATASET_ORDER):
                t0=time.monotonic()
                ds=rec.datasets.load_verified_dataset(name,rec.DATA)
                fa,_=rec.splits.load_verified_splits(name,rec.DATA)
                jobs=[]
                for g,rep,fold,tr,te in rec.splits.iter_folds(fa,repeats_limit=1 if args.smoke else None):
                    split_hash(tr,te,len(ds.y))
                    X,B,_=rec.preprocessing.preprocess_fold(ds.X[tr],ds.X[te],
                                    norm_mode='minmax_01',drop_zero_variance=True)
                    jobs.append((name,fold,(g,rep,te,X,ds.y[tr],B,ds.y[te],len(ds.class_names))))
                b=[]
                for raw,(rep,fold,te,chunk) in pool.map(worker,jobs):
                    rows.extend(raw)
                    if chunk:
                        b.append((fold,te,chunk))
                        folds.extend(rec.collect(b[-1:],ds,name,0,'formal',rep,fold))
                        if len(b)==5:
                            oof.extend(rec.collect(b,ds,name,0,'formal',rep,-1))
                            b.clear()
                assert not b
                meta['units'].append(dict(dataset=name,seconds=time.monotonic()-t0,
                    data_sha256=digest(ds.X.tobytes()+ds.y.tobytes()),split_sha256=digest(fa.tobytes())))
                print(name,round(time.monotonic()-t0,1),flush=True)
        audit=pd.DataFrame(rows)
        audit.to_csv(out/'folds_audit.csv',index=False)
        second=pd.DataFrame(folds)
        second.to_csv(out/'folds_second.csv',index=False)
        repeats=pd.DataFrame(oof)
        repeats.to_csv(out/'oof_repeats_second.csv',index=False)
        if args.smoke:
            return
        stats=[]
        for (ds,k,gamma),g in audit.groupby(['dataset','k','gamma']):
            for typ,cols,pairs in [
                ('tau',['acc_w','ll_w','acc_s'],[('tau_'+str(t),'tau_0.001') for t in au.TAU_SWEEP if t!=.001]),
                ('match',['accuracy','brier','log_loss'],[('w','smdw'),('s','sm'),('w','s'),('w','sm')])]:
                a=pc.paired_matrix(g[g.model.isin({m for p in pairs for m in p})],cols,pairs)
                a['better']=np.where(a.metric.isin(['acc_s','acc_w','accuracy']),'higher','lower')
                stats.append(a.assign(dataset=ds,k=k,gamma=gamma,group=typ,scene='F3' if ds=='heart' else 'F2'))
        stats=pc.holm(pd.concat(stats,ignore_index=True),['scene','group','metric'])
        stats.to_csv(out/'paired_tests_audit.csv',index=False)
        checks=[]
        def verify(tag,base,new,keys,pairs):
            a=base.merge(new,on=keys,suffixes=('_old','_new'),how='left',validate='one_to_one')
            for m,n in pairs:
                x=a[m+'_old' if m in new else m]
                y=a[n+'_new' if n in base else n]
                assert x.notna().all() and y.notna().all()
                checks.append(dict(source=tag,metric=m,n=len(a),max_error=(x-y).abs().max()))
        src=rec.RES/'shell_selection_full9_audit'
        keys=['dataset','k','gamma']
        tau=audit[audit.model.str.startswith('tau_')].copy()
        tau['tau']=tau.model.str[4:].astype(float)
        verify('tau',pd.read_csv(src/'audit_tau_sensitivity.csv'),
               tau.groupby(keys+['tau'],as_index=False).mean(numeric_only=True),keys+['tau'],
               [(m,m) for m in ['acc_w','acc_s','ll_w','s_uniq']])
        verify('match',pd.read_csv(src/'audit_matched_size_decomp.csv'),
            stats[(stats.candidate=='w')&(stats.reference=='smdw')&(stats.metric=='log_loss')],
            keys,[('dLL_W_vs_SM_DW','delta_mean')])
        keys=['dataset','k','model']
        hist=pd.concat([pd.read_csv(file) for file in (rec.RES/'second_order_pilot').glob('*summary*.csv')])
        avg=second.groupby(keys,as_index=False).mean(numeric_only=True).drop(columns='ece_10bin')
        avg=avg.merge(repeats.groupby(keys,as_index=False).ece_10bin.mean(),on=keys)
        verify('second',hist,avg,keys,[(m,m) for m in ['accuracy','macro_f1','brier','log_loss','ece_10bin']])
        diag=pd.DataFrame(checks)
        diag.to_csv(out/'audit_diagnostics.csv',index=False)
        assert diag.max_error.max()<1.e-8,diag
        if args.log:
            log_experiment_run(rec.ROOT,'Archived sensitivity pairs',__file__.split('/')[-1],
                dict(seed=2026),[dict(subtitle='audit',headers=['rows','max_error'],
                rows=[[len(stats),diag.max_error.max()]])],note=args.note)
    except Exception as exc:
        meta.update(exceptions=1,error=repr(exc))
        raise
    finally:
        metadata(out,meta)


if __name__=='__main__':
    main()
