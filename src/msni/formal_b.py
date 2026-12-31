"""Reusable paired reporting and reproducibility utilities for the formal B analysis."""
import hashlib
import json
import platform
import subprocess
from pathlib import Path
import numpy as np
import scipy
import sklearn
from scipy.stats import t
from msni.stats import holm_bonferroni_adjust


def digest(x):
    return hashlib.sha256(x).hexdigest()


def environment(root, files):
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, git=subprocess.check_output(
                    ['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
                code={Path(f).name:digest(Path(f).read_bytes()) for f in [*files,__file__]},
                exceptions=0, units=[])


def metadata(out, meta):
    (out/'run_meta.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False,
                                               default=str)+'\n', encoding='utf8')


def split_hash(train, test, n):
    ids=np.concatenate([train,test])
    assert len(train)>0 and len(test)>0 and len(ids)==n
    assert not np.intersect1d(train,test).size and np.array_equal(np.sort(ids),np.arange(n))
    return digest(np.asarray([len(train),*ids],dtype='<i8').tobytes())


def paired(diff, ratio):
    d=np.asarray(diff,dtype=float)
    assert d.ndim==1 and len(d)>1 and np.isfinite(d).all() and ratio>0
    df=len(d)-1
    mult=1/len(d)+ratio
    avg=float(d.mean())
    sd=float(d.std(ddof=1))
    se=sd*np.sqrt(mult)
    stat=avg/se if se else (0. if avg==0 else np.copysign(np.inf,avg))
    half=t.ppf(.975,df)*se
    return dict(n=len(d), delta_mean=avg,delta_sd=sd,correction=mult,ci_low=avg-half,
                ci_high=avg+half,t_stat=stat,df=df,p_raw=2*t.sf(abs(stat),df))


def adjust(frame):
    frame['p_holm']=np.nan
    for _, rows in frame.dropna(subset=['family']).groupby('family'):
        frame.loc[rows.index,'p_holm']=holm_bonferroni_adjust(rows.p_raw.to_numpy())
    return frame
