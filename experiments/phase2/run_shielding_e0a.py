"""Generate E0A outputs. All paths are relative to the repository by default."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import subprocess

import numpy as np
import scipy
import sklearn

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from msni import shielding_e0a as a
from sni.experiment_logger import log_experiment_run


def write_tables(out, cfg):
    with ExitStack() as stack:
        writers={}
        def emit(name,row):
            if name not in writers:
                stream=stack.enter_context((out/(name+'.csv')).open('x',newline=''))
                writers[name]=csv.DictWriter(stream,fieldnames=list(row))
                writers[name].writeheader()
            writers[name].writerow(row)
        for idx, (n,case,q,target,p) in enumerate(cfg['cells']):
            common=dict(cell=idx,n=n,case=case,q=q,target=target,p=p)
            with np.load(out/f'cell{idx:02d}.npz') as raw:
                m={k:raw[k] for k in raw.files}
            reps=len(m['fold'])
            assert np.isfinite(m['oof']).all() and np.isfinite(m['pop']).all()
            for k, row in enumerate(m['pop']):
                emit('reference_gains',dict(**common,ref=k,prop=row[0],near=row[1]))
            for i in range(reps):
                for r in range(10):
                    folds=m['fold'][i,r]
                    keys=dict(**common,rep=i,repeat=r)
                    emit('oof_repeats_e0a',dict(**keys,prop=folds[:,0].mean(),near=folds[:,1].mean()))
                    for f in range(5):
                        core,prop,near=m['lam'][i,r,f]
                        act=m['activity'][i,r,f]
                        emit('folds_e0a',dict(**keys,fold=f,core_lambda=core,prop_lambda=prop,
                                near_lambda=near,prop=folds[f,0],near=folds[f,1],
                                prop_change=act[0],near_change=act[1]))
            for method, paired, joint in a.intervals(m):
                base=dict(**common,method=method)
                for i in range(reps):
                    emit('e0a_diagnostics',dict(**base,rep=i,**{k:int(v[i]) for k,v in joint.items()}))
                    for j,label in enumerate(a.NAMES):
                        emit('paired_tests_e0a',dict(**base,rep=i,view=label,
                              **{k:v[i,j] for k,v in paired.items()}))
                hits={k:v.mean() for k,v in joint.items()}
                for key in ['detected','guarded']:
                    hits[key+'_lo'],hits[key+'_hi']=a.wilson(hits[key],reps)
                for j,label in enumerate(a.NAMES):
                    truth=m['theory'][j]
                    ref=m['pop'][:,j]
                    avg=truth if method=='Oracle' else ref.mean()
                    err=0. if method=='Oracle' else ref.std(ddof=1)/np.sqrt(len(ref))
                    est=paired['delta_mean'][:,j]
                    lo,hi=paired['lo95'][:,j],paired['hi95'][:,j]
                    def coverage(value):
                        return ((lo<=value)&(value<=hi)).mean()
                    emit('summary_e0a',dict(**base,view=label,reps=reps,truth=truth,ref=avg,ref_se=err,
                         retained=avg/truth if truth else '',mean=est.mean(),std=est.std(ddof=1),
                         bias=est.mean()-avg,coverage=coverage(avg),cov_minus=coverage(avg-1.96*err),
                         cov_plus=coverage(avg+1.96*err),width=(hi-lo).mean(),
                         holm_rate=(paired['p_holm'][:,j]<.05).mean(),
                         upper_rate=(paired['upper95'][:,j]<a.EPS).mean(),
                         wrong_rate=hits['guarded'] if target>=a.EPS else '',**hits))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results/phase2/shielding_e0a')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--reps',type=int,default=200)
    parser.add_argument('--refs',type=int,default=2000)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--log',action='store_true')
    parser.add_argument('--note',default='')
    args=parser.parse_args()
    if min(args.reps,args.refs)<2 or (args.limit is not None and args.limit<1):
        parser.error('at least two datasets, two references and one cell required')
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    start=time.time()
    cells=list(a.cells())[:args.limit]
    cfg=dict(seed=a.SEED,cells=cells,reps=args.reps,refs=args.refs,workers=args.workers,
             grid=a.GRID.tolist(),cv='10x5 stratified outer, 5 stratified inner',nb=.27,
             eps=a.EPS,activity=[0,.001,.005],alpha=.05,adjust='Holm 2 one-sided',
             versions=dict(python=platform.python_version(),numpy=np.__version__,
                scipy=scipy.__version__,sklearn=sklearn.__version__),
             git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
             hashes={Path(f).name:hashlib.sha256(Path(f).read_bytes()).hexdigest()
                     for f in [__file__,a.__file__]},note=args.note,exceptions=0)
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            cfg['units']=list(pool.map(a.run_cell,[(i,c,args.reps,args.refs,out)
                                                  for i,c in enumerate(cells)]))
        write_tables(out,cfg)
    except Exception as exc:
        cfg.update(exceptions=1,error=repr(exc))
        raise
    finally:
        cfg['elapsed_s']=time.time()-start
        (out/'run_meta.json').write_text(json.dumps(cfg,indent=2,ensure_ascii=False)+'\n')
    if args.log:
        with (out/'summary_e0a.csv').open() as f:
            rows=[[r['cell'], r['case'], r['n'], r['q'], r['target'],
                  f"{float(r['mean']):.6f} ± {float(r['std']):.6f}",r['detected'],r['guarded']]
                  for r in csv.DictReader(f) if r['method']=='NB' and r['view']=='prop']
        log_experiment_run(ROOT,'E0A synthetic CV calibration',Path(__file__).name,
            {k:cfg[k] for k in ['seed','reps','refs','grid','cv','adjust','eps']},
            [dict(subtitle='NB · synthetic only · summary_e0a.csv',
              headers=['ID','case','N','q','target','prop Δ ± SD','Holm any','guarded both'],rows=rows)],
              note=args.note)


if __name__=='__main__':
    main()
