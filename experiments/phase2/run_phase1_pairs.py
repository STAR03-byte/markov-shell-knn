"""Replay every archived Phase 1 CSV using the original continuous RNG streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'experiments/phase1')]
import run_table2_all as cls
import run_fig4_regression as reg
from msni.formal_b import digest, environment, metadata, split_hash, paired, adjust
from sni.experiment_logger import log_experiment_run


def draw_block(job):
    key, metric, n, start, stop, is_cls = job
    if is_cls:
        name, X, y = cls.load_classification_dataset(key, ROOT/'data')
    else:
        ds = reg.load_regression_dataset(key, ROOT/'data')
        name, X, y = ds.name, ds.X, ds.y
        opts = dict(cont_cols=ds.cont_cols, bin_cols=ds.bin_cols, cat_cols=ds.cat_cols,
                    cont_metric=metric, combine_mode='per_attribute')
    rng = np.random.default_rng(42)
    rows = []
    for t in range(stop):
        idx = rng.permutation(len(y))
        if t < start:
            continue
        rate = (.05, .10, .20, .40)[t//n]
        m = max(1, round(len(y)*rate))
        te, tr = idx[:m], idx[m:]
        split = split_hash(tr, te, len(y))
        seed = 42 + t%n + 1
        scaler = cls.SNIScaler(mode='minmax_01') if is_cls else reg.MixedSNIScaler(
            cont_cols=ds.cont_cols, mode='minmax_01')
        A = scaler.fit_transform(X[tr])
        B = scaler.transform(X[te])
        if is_cls:
            opts_c = dict(task='classification', distance_metric=metric)
            s = cls.select_s_by_loocv(A, y[tr], range(1,31), **opts_c,
                    max_eval_samples=2000 if len(y)>2500 else None, seed=seed)
            nbr = cls.find_k_neighbors_batch(A, B, k=s, metric=metric)
            models = [cls.OriginalSNI(s=s, deduplicate=False, **opts_c), cls.OriginalKNNI(k=s, **opts_c)]
        else:
            s = reg.select_s_mixed_loocv(A, y[tr], range(1,31), **opts,
                    max_eval_samples=1200 if len(y)>1500 else None, seed=seed)
            nbr = reg.find_mixed_k_neighbors_batch(A, B, k=s, **opts)
            models = [reg.MixedOriginalSNI(s=s, discrete_shell_mode='nearest_match',
                      deduplicate=False, **opts), reg.MixedOriginalKNNI(k=s, **opts)]
        pred = [model.fit(A,y[tr]).predict_batch(B,precomputed_neighbors=nbr) for model in models]
        scores = [100*np.mean(y[te]==v) if is_cls else np.sqrt(np.mean((y[te]-v)**2)) for v in pred]
        rows.append(dict(dataset=name,rate=rate,trial_id=t%n,n_train=len(tr),n_test=m,
                         s=s,sni=scores[0],knni=scores[1],split_sha256=split))
    return rows, digest(X.tobytes()+y.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, default=ROOT/'results/phase2/phase1_pairs')
    ap.add_argument('--log', action='store_true')
    ap.add_argument('--note', default='')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    meta = environment(ROOT,[__file__,cls.__file__,reg.__file__])
    meta.update(seed=42,cap_cls=2000,cap_reg=1200,workers=args.workers,smoke=args.smoke,
                selection='1..30',norm='minmax_01',deduplicate=False)
    results, checks = [], []
    try:
        with ProcessPoolExecutor(args.workers) as pool:
            for file in sorted((ROOT/'results/phase1').glob('*.csv')):
                old = pd.read_csv(file)
                is_cls = file.stem.startswith('table2')
                n = int(file.stem.rsplit('_r',1)[1])
                metric = 'centered_euclidean' if 'centered' in file.stem else 'euclidean'
                for name, hist in old.groupby('Dataset',sort=False):
                    if args.smoke and name not in ('Iris','BodyFat'):
                        continue
                    start = time.monotonic()
                    step = max(1, (4*n+args.workers*2-1)//(args.workers*2))
                    count = 2 if args.smoke else 4*n
                    jobs = [(name.lower(),metric,n,i,min(i+step,count),is_cls)
                            for i in range(0,count,step)]
                    blocks = list(pool.map(draw_block,jobs))
                    a = pd.DataFrame([d for rows,_ in blocks for d in rows])
                    assert len(a)==count and not a.duplicated(['rate','trial_id']).any()
                    a['source'] = file.stem
                    a.to_csv(out/'trials_phase1.csv',mode='a',index=False,header=not results)
                    for rate,b in a.groupby('rate'):
                        record = hist[hist.Missing==f'{rate:.0%}'].iloc[0]
                        label = 'CA(%)' if is_cls else 'RMSE'
                        err = max(abs(b[m].mean()-record[c+'_'+label]) for m,c in
                                  [('sni','SNI'),('knni','kNNI')])
                        tolerance = 5.001e-7 if name=='Delta' else 5.001e-5
                        verified = err < tolerance and abs(b.s.mean()-record.Mean_s)<.005001
                        checks.append(dict(source=file.stem,dataset=name,rate=rate,
                                     max_error=err,s_error=b.s.mean()-record.Mean_s,verified=verified))
                        diff = (b.sni-b.knni)*(1 if is_cls else -1)
                        results.append(dict(source=file.stem,dataset=name,rate=rate,metric=label,
                            family='phase1_'+label,verified=verified,
                            sni=b.sni.mean(),sni_std=b.sni.std(),knni=b.knni.mean(),knni_std=b.knni.std(),
                            **paired(diff,b.n_test.iloc[0]/b.n_train.iloc[0])))
                    meta['units'].append(dict(source=file.stem,dataset=name,seconds=time.monotonic()-start,
                        data_sha256=blocks[0][1],source_sha256=digest(file.read_bytes()),
                        splits_sha256=digest(''.join(a.split_sha256).encode())))
                    print(file.stem,name,len(a),round(time.monotonic()-start,1),checks[-1]['verified'],flush=True)
                    metadata(out,meta)
        checks = pd.DataFrame(checks)
        checks.to_csv(out/'phase1_diagnostics.csv',index=False)
        frame = adjust(pd.DataFrame(results))
        frame.to_csv(out/'paired_tests_phase1.csv',index=False)
        frame.iloc[:,:10].to_csv(out/'summary_phase1.csv',index=False)
        meta['unmatched'] = int((~checks.verified).sum())
        if args.log and not args.smoke:
            log_experiment_run(ROOT,'Phase 1 archived CSV pairs',Path(__file__).name,
                dict(seed=42,holm='per task, all archived CSV settings'),
                [dict(subtitle='paired_tests_phase1.csv',headers=['task','rows','verified'],
                    rows=[[k,len(g),int(g.verified.sum())] for k,g in frame.groupby('metric')])],note=args.note)
    except Exception as exc:
        meta.update(exceptions=1,error=repr(exc))
        raise
    finally:
        metadata(out,meta)


if __name__=='__main__':
    main()
