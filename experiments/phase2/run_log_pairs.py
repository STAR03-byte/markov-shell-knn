"""Recover Phase 1 comparisons that were only saved in run_history.jsonl."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from run_phase1_pairs import cls,draw_block,ROOT
from msni.formal_b import paired,adjust,split_hash,environment,metadata,digest
from sni.experiment_logger import log_experiment_run


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--log',action='store_true')
    ap.add_argument('--note',default='')
    args=ap.parse_args()
    out=ROOT/'results/phase2/phase1_log_pairs'
    out.mkdir(exist_ok=False)
    meta=environment(ROOT,[__file__,cls.__file__])
    meta.update(seed=42,folds=10,k=[5,10,20],norm='minmax_01')
    results,folds,checks,extra=[],[],[],[]
    for line in (ROOT/'results/run_history.jsonl').read_text().splitlines():
        run=json.loads(line)
        if not run.get('script','').endswith(('run_table2_iris_wine.py','run_table2_all.py')):
            continue
        distance=run['config']['metric']
        for table in run['tables']:
            name=table['subtitle'].split()[0]
            if '10-Fold' not in table['subtitle']:
                if distance=='euclidean':
                    rows,_=draw_block((name.lower(),distance,100,0,400,True))
                    extra.extend(rows)
                    for row,(rate,a) in zip(table['rows'],pd.DataFrame(rows).groupby('rate')):
                        assert row[0]==f'{rate:.0%}'
                        for j,m in enumerate(['sni','knni'],1):
                            checks.append(dict(dataset=name,metric=distance,setting=row[0],model=m,
                                error=a[m].mean()-float(row[j]),tolerance=.00005001))
                        results.append(dict(dataset=name,distance=distance,setting=row[0],
                            metric='accuracy',family='holdout',sni=a.sni.mean(),sni_std=a.sni.std(),
                            knni=a.knni.mean(),knni_std=a.knni.std(),
                            **paired(a.sni-a.knni,a.n_test.iloc[0]/a.n_train.iloc[0])))
                continue
            start=time.monotonic()
            _,X,y=cls.load_classification_dataset(name.lower(),ROOT/'data')
            obs=[]
            for i,(tr,te) in enumerate(cls.StratifiedKFold(10,shuffle=True,random_state=42).split(X,y)):
                h=split_hash(tr,te,len(y))
                sc=cls.SNIScaler(mode='minmax_01')
                A,B=sc.fit_transform(X[tr]),sc.transform(X[te])
                nbr=cls.find_k_neighbors_batch(A,B,k=20,metric=distance)
                for k in [5,10,20]:
                    opt=dict(task='classification',distance_metric=distance)
                    for m,obj in [('knni',cls.OriginalKNNI(k=k,**opt)),('sni',cls.OriginalSNI(s=k,deduplicate=False,**opt))]:
                        yp=obj.fit(A,y[tr]).predict_batch(B,precomputed_neighbors=nbr)
                        obs.append((k,m,y[te],yp))
                        folds.append(dict(dataset=name,distance=distance,k=k,model=m,fold=i,split_sha256=h,
                          accuracy=100*cls.accuracy_score(y[te],yp),macro_f1=100*cls.f1_score(y[te],yp,average='macro')))
            task=pd.DataFrame(folds[-60:])
            for row in table['rows']:
                k=int(row[0])
                for j,metric in enumerate(['accuracy','macro_f1']):
                    a=task[task.k==k].pivot(index='fold',columns='model',values=metric)
                    assert a.shape==(10,2)
                    for b,m in enumerate(['knni','sni']):
                        yt,yp=[np.concatenate([v[z] for v in obs if v[:2]==(k,m)]) for z in (2,3)]
                        score=100*(cls.accuracy_score(yt,yp) if j==0 else cls.f1_score(yt,yp,average='macro'))
                        checks.append(dict(dataset=name,metric=distance,setting=str(k)+'/'+metric,model=m,
                            error=score-float(row[1+2*j+b].strip('%')),tolerance=.005001))
                    results.append(dict(dataset=name,distance=distance,setting=str(k),metric=metric,
                        family='cv_'+metric,sni=a.sni.mean(),sni_std=a.sni.std(),knni=a.knni.mean(),
                        knni_std=a.knni.std(),**paired(a.sni-a.knni,1/9)))
            meta['units'].append(dict(dataset=name,distance=distance,data_sha256=digest(X.tobytes()+y.tobytes()),
                               seconds=time.monotonic()-start))
    check=pd.DataFrame(checks)
    check.to_csv(out/'log_diagnostics.csv',index=False)
    pd.DataFrame(extra).to_csv(out/'trials_log.csv',index=False)
    pd.DataFrame(folds).to_csv(out/'folds_log.csv',index=False)
    meta['unmatched']=int((check.error.abs()>check.tolerance).sum())
    metadata(out,meta)
    frame=adjust(pd.DataFrame(results))
    frame.to_csv(out/'paired_tests_log.csv',index=False)
    print('rows, unmatched',len(frame),meta['unmatched'])
    if args.log:
        log_experiment_run(ROOT,'Phase 1 log-only pairs',Path(__file__).name,dict(seed=42),
          [dict(subtitle='Original logs',headers=['rows','unmatched'],rows=[[len(frame),meta['unmatched']]])],
          note=args.note)


if __name__=='__main__':
    main()
