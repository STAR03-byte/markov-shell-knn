"""Replay v1b test predictions from saved penalties and exact original random streams."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'experiments/shielding_e0'))
import run_e0 as base
from sni.experiment_logger import log_experiment_run


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--log',action='store_true')
    p.add_argument('--note',default='')
    args=p.parse_args()
    root=ROOT/'results/shielding_e0_v1b'
    out=ROOT/'results/phase2/shielding_v1b_replay'
    settings=json.loads((root/'config.json').read_text())
    assert hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()==settings['code_sha256']
    source=root/'replicates.csv'
    data=pd.read_csv(source)
    data=data[(data.train==600)&(data.perm==0)&(data.q==.15)&(data.param!=.605)]
    results=[]
    trace=[]
    for i,(name,q,param) in enumerate(base.cases()):
        if q!=.15 or name not in ('S2','S3') or param==.605:
            continue
        start=time.time()
        joint=base.law(name,q,param)
        mask=joint.sum(-1)>0
        raw=base.draw(joint,600,settings['reps'],np.random.default_rng([settings['seed'],i,600]))
        train=raw[:,:5,mask,:].sum(1)
        test=raw[:,5,mask,:]
        chosen=1 if name=='S2' else 2
        vals=[]
        for level in [0,chosen]:
            model=['flex_core','flex_prop','flex_near'][level]
            part=data[(data['case']==name)&(data.model==model)].sort_values('rep')
            assert np.array_equal(part.rep.to_numpy(),np.arange(len(raw)))
            x=base.design(np.argwhere(mask),level,True)
            lam=part.lam.to_numpy()
            loss=base.losses(base.solve(x,train,lam),x)
            vals.append((loss,lam))
        (core,lc),(ext,le)=vals
        d=core-ext
        m=test.sum((1,2))
        avg=(d*test).sum((1,2))/m
        sd=np.sqrt(((d-avg[:,None,None])**2*test).sum((1,2))/(m-1))
        pop=(d*joint[mask]).sum((1,2))
        change=(abs(np.exp(-core[:,:,1])-np.exp(-ext[:,:,1]))*test.sum(-1)).sum(1)/m
        half=t.ppf(.95,m-1)*sd/np.sqrt(m)
        for observed,saved in [(avg,part.test_gain),(pop,part.pop_gain),(avg-half,part.lower95)]:
            np.testing.assert_allclose(observed,saved,atol=1e-11,rtol=0)
        results.append(pd.DataFrame(dict(case=name,rep=part.rep.to_numpy(),mean=avg,sd=sd,
            upper95=avg+half,core=lc,ext=le,pop=pop,change=change,flag=(avg+half<.005).astype(int),
            pop_negative=(pop<0).astype(int),upper_negative=(avg+half<0).astype(int))))
        trace.append(dict(case=name,elapsed_s=time.time()-start,sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
    out.mkdir(exist_ok=False)
    frame=pd.concat(results)
    frame.to_csv(out/'replay_diagnostics.csv',index=False)
    flagged=frame[frame.flag==1]
    flagged.to_csv(out/'audit57.csv',index=False)
    settings.update(units=trace,exceptions=0,python=platform.python_version(),numpy=np.__version__,
        scipy=scipy.__version__,sklearn=sklearn.__version__,source=hashlib.sha256(source.read_bytes()).hexdigest(),
        training=600,test=150,activity_threshold=.001,epsilon=.005,note=args.note)
    (out/'run_meta.json').write_text(json.dumps(settings,indent=2))
    summary=flagged.groupby('case').change.agg(['count','min','median','max'])
    print(summary)
    if args.log:
        log_experiment_run(ROOT,'E0 v1b test probability replay',Path(__file__).name,
            {'seed':settings['seed'],'reps':settings['reps'],'train':settings['training']},
            [dict(subtitle='replay_diagnostics.csv, flagged test probability change',
                  headers=['case',*summary.columns],rows=summary.reset_index().values.tolist())],
            note=args.note)


if __name__=='__main__':
    main()
