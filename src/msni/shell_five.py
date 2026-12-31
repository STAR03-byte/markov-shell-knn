"""Paired selector and weighting controls on the same frozen LCC candidate pool."""
import numpy as np
from msni import baselines, lcc_shell, prob_calibration as pc, preprocessing
from msni.formal_b import split_hash

K=20
MODELS=('M1','M2','M3','M4','M5','kNN','DW-kNN','SNI-Multi')
CONFIG=lcc_shell.LCCShellConfig()


def inverse(dist, active):
    if not np.all(active.any(axis=1)):
        raise ValueError('Empty neighbour set')
    zeros=active & (dist==0)
    used=np.where(zeros.any(axis=1,keepdims=True),zeros,active)
    w=np.divide(1.,dist,out=np.zeros_like(dist,dtype=float),where=used & (dist>0))
    w[zeros]=1.
    return w


def variants(d, support, weights, slots):
    if not np.all(support.any(1)):
        raise ValueError('Empty LCC support')
    size=support.sum(1)
    near=np.arange(d.shape[1])[None,:]<size[:,None]
    all_points=np.ones_like(support)
    assert np.all(np.diff(d,axis=1)>=-1e-12) and (d>=0).all()
    w={'M1':near.astype(float),'M2':inverse(d,near),'M3':support.astype(float),
       'M4':inverse(d,support),'M5':weights,'kNN':all_points.astype(float),
       'DW-kNN':inverse(d,all_points),'SNI-Multi':slots.astype(float)}
    assert np.all(slots.sum(1)>0)
    np.testing.assert_allclose(weights.sum(1),1.,rtol=0,atol=1e-12)
    assert ((weights>0)==support).all()
    eq=(near==support).all(1)
    assert np.array_equal(w['M2'][eq],w['M4'][eq])
    return w


def fold_predict(job):
    key, X, y, nclass, rep, f, train, test=job
    split=split_hash(train,test,len(y))
    prep=preprocessing.FoldPreprocessor(norm_mode='minmax_01',drop_zero_variance=True)
    x=prep.fit_transform(X[train])
    xq=prep.transform(X[test])
    yt=y[train].astype(np.int64)
    counts=np.bincount(yt,minlength=nclass)
    idx,d=baselines.find_exact_k_neighbors(x,xq,k=K,metric='euclidean')
    original=train[idx]
    assert not np.intersect1d(original,test).size and idx.shape==(len(test),K)
    l=lcc_shell.evaluate_lcc_shell_on_fold(x,yt,xq,nclass,K,config=CONFIG,
                                          precomputed_neighbors=(idx,d))
    slots,_=baselines.compute_shell_slots_by_index(x,xq,idx)
    support=l['active_mask']
    w=variants(d,support,l['W_norm'],slots)
    data=dict(query_id=test,cand_idx=original,cand_dist=d,support=support,
              W_norm=l['W_norm'],W_raw=l['W_raw'],slots=slots)
    cy=yt[idx]
    for name,weights in w.items():
        use=weights>0
        if name in ('M3','M5'):
            yp,p=l['predictions']['LCC-W' if name=='M5' else 'LCC-Set']
        else:
            yp,p=baselines._predict_from_weights(weights,use,cy,d,nclass,counts)
        data[name+'_pred']=yp
        data[name+'_prob']=p
        data[name+'_ess']=pc.compute_kish_ess(weights,use)
        assert np.isfinite(p).all() and np.allclose(p.sum(1),1.)
    return rep,f,split,l['solve_diag'],data


def probability_views(raw,ess):
    return {'raw':raw,'lap025':pc.smooth_probabilities(raw,ess,method='laplace',alpha=.25),
            'fixed05':.95*raw+.05/raw.shape[1]}
