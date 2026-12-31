"""Scalar, leakage, grouping and integration gates for the two formal runs."""
import sys
import subprocess
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from msni import shell_five as sf, formal_b as fb


def test_inverse_scalar_and_zero_ties():
    rng=np.random.default_rng(19)
    d=np.sort(rng.random((71,20)),axis=1)
    d[:15,:3]=0.
    active=rng.random(d.shape)>.3
    active[:,7]=True
    weights=sf.inverse(d,active)
    for row,mask,actual in zip(d,active,weights):
        use_zero=any(ok and dist==0. for ok,dist in zip(mask,row))
        expected=[float(ok and dist==0.) if use_zero else (1./dist if ok else 0.)
                  for ok,dist in zip(mask,row)]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-12)
    with pytest.raises(ValueError):
        sf.inverse(d,np.zeros_like(active))


def test_support_controls():
    d=np.array([[1.,2.,3.],[0.,0.,3.],[1.,2.,3.]])
    mask=np.array([[True,False,True],[True,True,False],[True,True,True]])
    weights=mask/mask.sum(1,keepdims=True)
    w=sf.variants(d,mask,weights,mask)
    assert np.all(w['M1'].sum(1)==mask.sum(1))
    np.testing.assert_allclose(w['M4'][0],[1.,0.,1/3],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(w['M2'][1:],w['M4'][1:])
    with pytest.raises(ValueError):
        sf.variants(d,mask & False,weights,mask)
    active,wn=sf.lcc_shell.extract_lcc_shell_and_weights(np.zeros((1,3))+.0001)
    assert active.sum()==1 and wn.sum()==1


def test_smoothing():
    p=np.array([[1.,0.],[1.,0.]])
    v=sf.probability_views(p,np.array([1.,3.]))
    np.testing.assert_array_equal(v['raw'][0],v['raw'][1])
    np.testing.assert_allclose(v['fixed05'],[[.975,.025]]*2,atol=1e-12,rtol=0)
    assert v['lap025'][0,0]<v['lap025'][1,0]


def test_outer_test_labels_are_not_used():
    rng=np.random.default_rng(2026)
    X=rng.normal(size=(42,4))
    y=np.arange(len(X))%3
    def run(train,test):
        return sf.fold_predict(('mock',X,y,3,0,0,train,test))[-1]
    tr=np.arange(32)
    te=np.arange(32,42)
    a=run(tr,te)
    y[te]=(y[te]+1)%3
    b=run(tr,te)
    assert not np.intersect1d(a['cand_idx'],te).size
    for k in a:
        np.testing.assert_array_equal(a[k],b[k])
    with pytest.raises(AssertionError):
        run(tr,np.arange(31,41))


def test_corrected_t_holm_and_constant():
    d=[-1,2,3,4,6]
    result=fb.paired(d,.25)
    mean=sum(d)/len(d)
    se=(sum((x-mean)**2 for x in d)/(len(d)-1)*(.2+.25))**.5
    assert abs(result['p_raw']-2*t.sf(abs(mean/se),4))<1e-12
    assert fb.paired([0.]*50,.25)['p_raw']==1.
    adjusted=fb.adjust(pd.DataFrame({'family':['a','b','a'],'p_raw':[.02,.05,.001]}))
    np.testing.assert_allclose(adjusted.p_holm,[.02,.05,.002],atol=1e-12)
    assert np.isclose(fb.paired(d,8/142)['correction'],.2+8/142)


@pytest.mark.parametrize('script,flags,file,rows',[
    ('run_table2_replay',['--limit','3'],'trials_table2.csv',3),
    ('run_shell_five',['--smoke'],'folds_shell_five.csv',120)])
def test_pipeline(tmp_path,script,flags,file,rows):
    out=tmp_path/script
    subprocess.run([sys.executable,'-B',str(ROOT/'experiments/phase2'/(script+'.py')),
                    '--out',str(out),'--workers','1',*flags],check=True)
    assert len(pd.read_csv(out/file))==rows
    assert json.loads((out/'run_meta.json').read_text())['exceptions']==0
    table=pd.read_csv(next(out.glob('paired_tests*.csv')))
    assert set(['delta_mean','delta_sd','p_holm','p_raw','ci_low','ci_high'])<=set(table.columns)
    if script=='run_shell_five':
        cache=np.load(out/'iris_predictions.npz')
        assert len(np.unique(cache['query_id']))==150
        assert (cache['cand_idx']!=cache['query_id'][:,None]).all()
    else:
        assert pd.read_csv(out/file).split_sha256.nunique()==rows
