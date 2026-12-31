from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
from scipy.stats import t
from msni import metrics
from msni.formal_b import split_hash, paired
from msni.paired_coverage import calculate, paired_matrix, holm

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments/phase2'))
import run_recover_folds as recovery
import run_fig4_replay as regression
import run_paired_coverage as coverage


@pytest.mark.parametrize('ratio',[.25,1/9,0.0,.5])
def test_nb_reference(ratio):
    rng=np.random.default_rng(129)
    x,y=rng.normal(size=(2,5,50))
    result=calculate(x,y,ratio)
    for j,(a,b) in enumerate(zip(x,y)):
        if ratio:
            for k,v in paired(a-b,ratio).items():
                np.testing.assert_allclose(result.loc[j,k],v,rtol=0,atol=1e-12)
        else:
            d=a-b
            ts=d.mean()*np.sqrt(len(d))/d.std(ddof=1)
            assert abs(result.loc[j,'p_raw']-2*t.sf(abs(ts),49))<1e-12


def test_no_pairs_or_invalid_variance():
    a=np.array([[1.,1.],[0.,0.]])
    d=calculate(a,np.zeros_like(a),.25)
    assert pd.isna(d.loc[0,'p_raw']) and d.loc[1,'p_raw']==1
    with pytest.raises(ValueError):
        calculate(a[:,:1],a[:,:1],.25)
    with pytest.raises(ValueError):
        calculate(a,a*np.nan,.25)


def test_holm_separate_scenes():
    f=pd.DataFrame(dict(scene=['F2','F3','F2','F2'],p_raw=[.03,.03,.01,.02]))
    np.testing.assert_allclose(holm(f,['scene']).p_holm,[.04,.03,.03,.04],rtol=0,atol=1e-12)


def test_paired_keys_order_and_rejection():
    f=pd.DataFrame([dict(model=m,repeat=i//5,fold=i%5,accuracy=i*(m=='x'))
                   for i in range(50) for m in ('x','y')])
    def run(a):
        return paired_matrix(a,['accuracy'],[('x','y')])
    assert run(f.sample(frac=1,random_state=6)).delta_mean.iloc[0]==24.5
    for bad in [f.iloc[:-1],pd.concat([f,f.iloc[:1]])]:
        with pytest.raises(ValueError):
            run(bad)


def test_fold_leakage_guard():
    with pytest.raises(AssertionError):
        split_hash(np.array([0,1]),np.array([1,2]),4)


def test_fold_vector_scores():
    rng=np.random.default_rng(4)
    for n,c in [(19,4),(15,7),(2,5)]:
        y=rng.integers(0,c,n)
        p=rng.dirichlet(np.ones(c),size=n)
        p[0]=np.eye(c)[0]
        pred=p.argmax(1)
        expected=metrics.evaluate_predictions(y,pred,p)
        for k,v in recovery.scores(y,pred,p).items():
            assert abs(v-expected[k])<1e-12


def test_fig4_smoke_io(tmp_path,monkeypatch):
    out=tmp_path/'replay'
    monkeypatch.setattr(sys,'argv',['rerun','--limit','3','--workers','1','--out',str(out)])
    regression.main()
    raw=out/'trials_fig4.csv'
    table=coverage.trial_pairs(raw,'rmse')
    assert len(table)==10 and (table.n==3).all()
    assert len(pd.read_csv(out/'paired_tests_fig4.csv'))==4
    assert (out/'run_meta.json').is_file()
    with pytest.raises(FileExistsError):
        regression.main()
