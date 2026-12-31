"""Replay the frozen Zhang regression protocol and persist paired trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import run_zhang2011_original_protocol_showdown as z
from msni.formal_b import digest, split_hash, paired, adjust, environment, metadata
from sni.experiment_logger import log_experiment_run

ROOT=z.ROOT
OLD=ROOT/'results/phase2/zhang2011_original_protocol/zhang2011_fig4_reg_showdown.csv'
MODELS=['orig_knni','orig_sni','euc_knn','euc_sni','euc_lcc']


def block(job):
    X,y,cont,binary,cat,r,ids,k,cap,seed=job
    rows=[]
    for i in ids:
        value=seed+i*1009+int(round(r*1000))
        ind=np.random.default_rng(value).permutation(len(y))
        m=max(1,int(round(r*len(y))))
        rows.append(dict(trial_id=i,seed=value,n_train=len(y)-m,n_test=m,
                         split_sha256=split_hash(ind[m:],ind[:m],len(y))))
    values=z._reg_trial_batch_worker(job)
    return pd.concat([pd.DataFrame(rows),pd.DataFrame(values)],axis=1)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=ROOT/'results/phase2/fig4_replay')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--limit',type=int,help='smoke only: first dataset and rate, specified trial count')
    ap.add_argument('--log',action='store_true')
    ap.add_argument('--note',default='')
    args=ap.parse_args()
    if args.limit is not None and args.limit<2:
        ap.error('need at least two trials')
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    meta=environment(ROOT,[__file__,z.__file__,z.sni_ds.__file__,z.lcc_shell.__file__,
                            z.preprocessing.__file__,z.baselines.__file__])
    meta.update(delta='reference RMSE minus LCC RMSE',seed=42,k=20,loocv_cap=800,workers=args.workers,limit=args.limit,
                source=digest(OLD.read_bytes()),note=args.note)
    hist=pd.read_csv(OLD)
    trials=[]
    stats=[]
    summary=[]
    checks=[]
    try:
        for key in (['bodyfat'] if args.limit else ['bodyfat','auto-mpg','housing','stock','abalone','delta']):
            ds=z.sni_ds.load_regression_dataset(key,ROOT/'data')
            name,X,y=ds.name,ds.X,ds.y
            n=20 if key in ('abalone','delta') else 1000
            if args.limit:
                n=min(n,args.limit)
            for rate in (z.MISSING_RATES[:1] if args.limit else z.MISSING_RATES):
                start=time.time()
                old=hist[(hist.dataset==name)&(hist.missing_rate==rate)].iloc[0]
                assert len(X)==old.N and (args.limit or n==old.n_trials)
                jobs=[(X,y,ds.cont_cols,ds.bin_cols,ds.cat_cols,rate,ids,20,800,42)
                      for ids in z._split_trial_batches(n,args.workers)]
                with ProcessPoolExecutor(args.workers) as pool:
                    a=pd.concat(pool.map(block,jobs),ignore_index=True)
                assert np.array_equal(a.trial_id,np.arange(n)) and a.notna().all().all()
                keys=dict(dataset=name,missing_rate=rate)
                a=a.assign(**keys)
                trials.append(a)
                a.to_csv(out/'trials_fig4.csv',mode='a',index=False,header=len(trials)==1)
                row=dict(**keys,n_trials=n,n_train=a.n_train.iloc[0],n_test=a.n_test.iloc[0])
                for col in MODELS+['s_opt','sz_sni','sz_lcc']:
                    row[col]=a[col].mean()
                    row[col+'_std']=a[col].std()
                    field={'s_opt':'mean_loocv_s','sz_sni':'shell_size_sni',
                           'sz_lcc':'shell_size_lcc'}.get(col,col)
                    checks.append(dict(**keys,model=col,history=old[field],actual=row[col],
                                       error=row[col]-old[field]))
                summary.append(row)
                for ref in MODELS[:-1]:
                    fam='sni' if ref.endswith('sni') else 'knn_secondary'
                    stats.append(dict(**keys,reference=ref,family=fam,
                                      **paired(a[ref]-a.euc_lcc,row['n_test']/row['n_train'])))
                meta['units'].append(dict(**keys,n=n,seconds=time.time()-start,
                    arrays_sha256=digest(X.tobytes()+y.tobytes()),
                    splits_sha256=digest(''.join(a.split_sha256).encode())))
                metadata(out,meta)
                print(name,rate,n,round(time.time()-start,1),max(abs(x['error']) for x in checks[-8:]),flush=True)
        check=pd.DataFrame(checks)
        check.to_csv(out/'fig4_diagnostics.csv',index=False)
        pd.DataFrame(summary).to_csv(out/'summary_fig4.csv',index=False)
        table=adjust(pd.DataFrame(stats))
        table.to_csv(out/'paired_tests_fig4.csv',index=False)
        meta['max_abs_error']=float(check.error.abs().max())
        if not args.limit:
            assert len(trials)==24 and len(table)==96 and sum(map(len,trials))==16160
            assert meta['max_abs_error']<1e-9, 'Historical mismatch: inspect diagnostics before reporting'
        if args.log:
            assert not args.limit
            data=[[x['dataset'],x['missing_rate'],x['n_trials'],
                  f"{x['euc_lcc']:.4f} ± {x['euc_lcc_std']:.4f}"] for x in summary]
            log_experiment_run(ROOT,'Zhang Fig 4 paired replay',Path(__file__).name,
                dict(seed=42,k=20,cap=800,holm='48 SNI + 48 kNN secondary'),
                [dict(subtitle='summary_fig4.csv',headers=['dataset','rate','T','LCC RMSE'],rows=data)],
                note=args.note)
    except Exception as exc:
        meta.update(exceptions=1,error=repr(exc))
        raise
    finally:
        metadata(out,meta)


if __name__=='__main__':
    main()
