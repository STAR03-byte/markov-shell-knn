import numpy as np
from scipy.stats import t
import csv
import json
import sys
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from msni.shielding_e0a import law, prepare, stratified, nested, cells, entropy, sample, evaluate
from msni.shielding_e0a import fit, design, inference, wilson


def test_strength():
    assert len(list(cells()))==22
    for n, case, q, target, p in cells():
        j=law(case,q,p)
        assert abs(entropy(j,0)-entropy(j,2)-target)<1e-11
        assert abs(entropy(j,0)-entropy(j,1)-(0 if case=='S3' else target))<1e-11


def test_split():
    for n in [200,750,160,600]:
        rng=np.random.default_rng(8)
        y=rng.integers(2,size=(31,n))
        bins=stratified(y,rng)
        assert np.all(np.sort(bins.reshape(31,-1),axis=1)==np.arange(n))
        assert (np.ptp(y[np.arange(31)[:,None,None],bins].sum(2),axis=1)<=1).all()


def test_loss_against_ungrouped():
    rng=np.random.default_rng(9)
    j=law('S3',.15,2/3)
    mass, designs, truep=prepare(j)
    sample_ids=sample(mass,rng,1,200)
    tr,te=sample_ids[:,:160],sample_ids[:,160:]
    change,active,best=evaluate(tr,te,designs,np.random.default_rng(89))
    parts=stratified(tr%2,np.random.default_rng(89))[0]
    flat=tr[0,parts]
    counts=np.stack([np.bincount(row,minlength=mass.size) for row in flat])
    losses=[]
    for k in range(3):
        x=design(np.argwhere(j.sum(-1)>0),k,True)
        loss,lam=fit(x,counts.reshape(1,5,-1,2))
        assert lam[0]==best[0,k]
        losses.append(loss[0,te[0]//2,te[0]%2])
    np.testing.assert_allclose(change[0],losses[0]-np.array(losses[1:]),atol=1e-9)
    changed=evaluate(tr,te^1,designs,np.random.default_rng(89))
    np.testing.assert_allclose(changed[1],active)
    assert np.array_equal(changed[2],best)


def test_t_value():
    assert abs(t.ppf(.95,149)-1.6551445337501005)<1.e-6


def test_holm_scalar_reference():
    u=np.array([[0.,0.],[.016,-.002],[.02,.03],[-.02,-.005]])
    se=np.ones_like(u)*.005
    se[0]=0.
    table,joint=inference(u,se,49,np.ones_like(u))
    assert not joint['detected'][0]
    for i in range(1,len(u)):
        p=[t.sf(x/.005,49) for x in u[i]]
        order=sorted(range(2),key=p.__getitem__)
        acc=0.
        for k,idx in enumerate(order):
            acc=max(acc,(2-k)*p[idx])
            assert abs(min(1,acc)-table['p_holm'][i,idx])<1.e-12
    assert joint['negative'][-1] and not joint['guarded'][-1]
    assert np.isclose(wilson(0.,200)[0],0.)


def test_io(tmp_path):
    out=tmp_path/'trial'
    subprocess.run([sys.executable,'-B',str(ROOT/'experiments/phase2/run_shielding_e0a.py'),
          '--out',str(out),'--workers','1','--limit','2','--refs','3','--reps','2'],check=True)
    cfg=json.loads((out/'run_meta.json').read_text())
    assert cfg['exceptions']==0 and len(cfg['units'])==2
    for key,n in [('folds_e0a',200),('paired_tests_e0a',24),('oof_repeats_e0a',40),
                  ('summary_e0a',12),('e0a_diagnostics',12)]:
        with (out/(key+'.csv')).open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==n and 'cell' in rows[0]
        if key=='paired_tests_e0a':
            assert {'p_holm','p_raw','lo95','hi95','delta_mean'}<=set(rows[0])
    with np.load(out/'cell01.npz') as d:
        np.testing.assert_allclose(d['fold'].mean((1,2)),d['oof'].mean(1),atol=1.e-12)
        for rep in d['assignments']:
            for ids in rep:
                assert (np.bincount(ids)==40).all()
