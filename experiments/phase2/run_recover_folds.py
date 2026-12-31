"""Recover historical paired observations in a fresh directory, without tuning."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import run_stage2_prob_calibration as s2
import run_stage2b_weak_prior as s2b
import run_stage3_cost_sensitive as s3
from msni import baselines, chained_filter as cf, shell_selection_pilot as pilot
from msni import datasets, splits, metrics, preprocessing, prob_calibration as pc, cost_sensitive as cs
from msni.formal_b import digest, environment, metadata, split_hash
from sni.experiment_logger import log_experiment_run

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/'data/phase2'
RES = ROOT/'results/phase2'


def formal(job):
    name, fold, base, target = job
    g, rep, te, X, y, B, labels, nc = base
    evals = [m._eval_fold_worker(base)['by_k'] for m in (s2,s2b)]
    chunks = {}
    for k in s3.K_VALUES:
        pred = dict(evals[0][k]['oof'])
        pred.update(evals[1][k]['oof'])
        prob = cs.compute_all_9_stage3_probabilities_on_fold(X,y,B,n_classes=nc,k=k)
        costs = {}
        for m,p in prob['probas'].items():
            for r in (2,5,10):
                M = cs.build_cost_matrix(nc,target,r)
                costs[r,m] = cs.bayes_minimum_risk_predict(p,M,prob['train_counts'])[0]
            if m.endswith('_Lap0.25'):
                key = m.split('-CS')[0]
                model = {'LCC':'LCC-W','SNI':'SNI-Multi'}.get(key,key)+'_Lap0.25'
                if model in pred:
                    np.testing.assert_allclose(pred[model][1],p,rtol=0,atol=1e-12)
                else:
                    pred[model] = prob['step21_ref_preds'][m],p
        chunks[k] = pred,costs
    return rep,fold,te,chunks


def legacy(job):
    name, fold, base, _ = job
    g, rep, te, X, y, B, labels, nc = base
    chunks = {}
    for k in s3.K_VALUES:
        result = pilot.evaluate_shell_selection_pilot_on_fold(X,y,B,n_classes=nc,k=k)
        chunks[k] = {m:(v.y_pred,v.proba) for m,v in result['models'].items()},{}
    return rep,fold,te,chunks


def chain(job):
    name, fold, base, _ = job
    g, rep, te, X, y, B, labels, nc = base
    heart = name=='heart'
    cand,dist = baselines.find_exact_k_neighbors(X,B,k=20 if heart else 30,metric='euclidean')
    diffs = X[cand]-B[:,None,:]
    orders = {'orig':np.arange(X.shape[1])} if heart else cf.generate_unique_feature_orders(
        name,X.shape[1],base_seed=cf.BASE_SEED)
    keys = [('nearest_1d','tie_cut','fixed_half')] if heart else cf.VALID_CONFIGS
    grid = [(20,5)] if heart else cf.K_KMIN_GRID
    chunks = {}
    for sel,tp,sch in keys:
        for k,km in grid:
            pred = chunks.setdefault(k, ({},{}))[0]
            for order,idx in orders.items():
                res = cf.run_chained_filter_fold(X_train=X,y_train=y,X_query=B,n_classes=nc,
                    k=k,k_min=km,feature_order=idx,selector=sel,tie_policy=tp,schedule=sch,
                    precomputed_neighbors=(cand,dist),precomputed_cand_diffs=diffs,return_trace=False)
                label = '__'.join((sel,tp,sch))+'|'+str(km)+'|'+order
                pred['chain|'+label] = (res.y_pred,res.proba)
                pred['matched|'+label] = (res.size_matched_y_pred,res.size_matched_proba)
    return rep,fold,te,chunks


def scores(y,pred,p):
    nc = p.shape[1]
    mat = np.bincount(y.astype(int)*nc+pred.astype(int),minlength=nc*nc).reshape(nc,nc)
    den = mat.sum(0)+mat.sum(1)
    active = den>0
    q = np.clip(p,1e-6,1-1e-6)
    q /= q.sum(1,keepdims=True)
    return dict(accuracy=100*np.mean(y==pred),macro_f1=200*np.mean(mat.diagonal()[active]/den[active]),
        brier=np.mean(np.sum((p-np.eye(nc)[y])**2,axis=1)),
        log_loss=-np.log(q[np.arange(len(y)),y]).mean())


def collect(output, ds, name, target, mode, rep, fold):
    indices = np.concatenate([te for _,te,_ in output])
    if fold<0:
        np.testing.assert_array_equal(np.sort(indices),np.arange(len(ds.y)))
    y = ds.y[indices]
    for k in output[0][2]:
        header = dict(dataset=name,k=k,repeat=rep,fold=fold)
        predictions = [chunks[k][0] for _,_,chunks in output]
        for m in predictions[0]:
            yp,pr = [np.concatenate([d[m][j] for d in predictions]) for j in (0,1)]
            row = scores(y,yp,pr)
            if mode=='formal':
                row.update(ece_10bin=pc.compute_ece(y,yp,pr,n_bins=10),
                           zero_ptrue_pct=pc.compute_zero_ptrue_rate(y,pr))
            yield dict(**header,model=m,**row)
        costs = [chunks[k][1] for _,_,chunks in output]
        for r,m in costs[0]:
            yp = np.concatenate([d[r,m] for d in costs])
            M = cs.build_cost_matrix(len(ds.class_names),target,r)
            row = cs.evaluate_cost_sensitive_predictions(y,yp,M,target)
            yield dict(**header,model=m,cost_ratio=r,**row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['formal','chain','legacy'],required=True)
    ap.add_argument('--workers',type=int,default=5)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--log',action='store_true')
    ap.add_argument('--note',default='')
    args = ap.parse_args()
    mode = args.mode
    worker = dict(formal=formal,legacy=legacy,chain=chain)[mode]
    out = RES/('recovered_'+mode+('_smoke' if args.smoke else ''))
    out.mkdir(exist_ok=False)
    meta = environment(ROOT,[__file__,s2.__file__,s2b.__file__,cs.__file__,cf.__file__,
                            pilot.__file__,s2.lcc_shell.__file__])
    meta.update(mode=mode,seed=2026,smoke=args.smoke,workers=args.workers,
                k=list(s3.K_VALUES),config='verified phase2 splits, original locked settings',
                chain_seed=cf.BASE_SEED)
    diag = []
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            for name in (['iris'] if args.smoke else s3.DATASET_ORDER):
                start = time.monotonic()
                ds = datasets.load_verified_dataset(name,DATA)
                fa,_ = splits.load_verified_splits(name,DATA)
                target = cs.verify_dataset_target_spec(name,ds.class_names,ds.y).target_class_id
                jobs = []
                for g,rep,fold,tr,te in splits.iter_folds(fa,repeats_limit=1 if args.smoke else None):
                    split = split_hash(tr,te,len(ds.y))
                    diag.append(dict(dataset=name,repeat=rep,fold=fold,split_sha256=split))
                    X,B,_ = preprocessing.preprocess_fold(ds.X[tr],ds.X[te],
                        norm_mode='minmax_01',drop_zero_variance=True)
                    jobs.append((name,fold,(g,rep,te,X,ds.y[tr],B,ds.y[te],len(ds.class_names)),target))
                folds, oof = [], []
                buf = []
                for rep,fold,te,chunks in pool.map(worker,jobs):
                    buf.append((fold,te,chunks))
                    folds.extend(collect(buf[-1:],ds,name,target,mode,rep,fold))
                    if len(buf)==5:
                        oof.extend(collect(buf,ds,name,target,mode,rep,-1))
                        buf.clear()
                assert not buf and len(folds)==5*len(oof)
                for prefix,rows in [('folds',folds),('oof_repeats',oof)]:
                    frame = pd.DataFrame(rows)
                    sections = {mode:frame}
                    if mode=='formal':
                        sections = {'cost':frame[frame.cost_ratio.notna()].dropna(axis=1,how='all'),
                                    mode:frame[frame.cost_ratio.isna()].dropna(axis=1,how='all')}
                    for key,part in sections.items():
                        target_file = out/f'{prefix}_{key}.csv'
                        part.to_csv(target_file,mode='a',header=not target_file.exists(),index=False)
                meta['units'].append(dict(dataset=name,seconds=time.monotonic()-start,
                    data_sha256=digest(ds.X.tobytes()+ds.y.tobytes()),folds=len(jobs),
                    split_sha256=digest(fa.tobytes())))
                print(mode,name,len(folds),round(time.monotonic()-start,1),flush=True)
                metadata(out,meta)
        pd.DataFrame(diag).to_csv(out/'split_diagnostics.csv',index=False)
        if args.log and not args.smoke:
            log_experiment_run(ROOT,'Recover paired folds '+mode,Path(__file__).name,
                dict(mode=mode,seed=2026),[dict(subtitle='Verified partitions',
                headers=['dataset','folds'],rows=[[u['dataset'],u['folds']] for u in meta['units']])],
                note=args.note)
    except Exception as exc:
        meta.update(exceptions=1,error=repr(exc))
        raise
    finally:
        metadata(out,meta)


if __name__=='__main__':
    main()
