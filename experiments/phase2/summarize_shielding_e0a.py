"""Read-only checks of E0A CSVs. Print exploratory results on stdout."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import t


def check(root):
    summary=pd.read_csv(root/'summary_e0a.csv')
    pairs=pd.read_csv(root/'paired_tests_e0a.csv')
    repeats=pd.read_csv(root/'oof_repeats_e0a.csv')
    folds=pd.read_csv(root/'folds_e0a.csv')
    flags=pd.read_csv(root/'e0a_diagnostics.csv')
    ref=pd.read_csv(root/'reference_gains.csv')
    keys=['cell','rep','repeat']
    views=['prop','near']
    assert not folds.duplicated(keys+['fold']).any()
    assert (folds.groupby(keys).size()==5).all()
    assert (repeats.groupby(keys[:2]).size()==10).all()
    np.testing.assert_allclose(folds.groupby(keys)[views].mean(),
        repeats.set_index(keys)[views].sort_index(),atol=1e-12)
    byrep=repeats.groupby(keys[:2])[views].mean()
    for method in ('NB','OOF'):
        actual=pairs[pairs.method==method].pivot(index=keys[:2],columns='view',values='delta_mean')
        np.testing.assert_allclose(actual[views],byrep,atol=1e-12)
    for row in summary.itertuples():
        m=pairs[(pairs.cell==row.cell)&(pairs.method==row.method)&(pairs.view==row.view)]
        v=flags[(flags.cell==row.cell)&(flags.method==row.method)]
        assert len(m)==len(v)==row.reps
        if row.method!='Oracle':
            assert np.isclose(ref[ref.cell==row.cell][row.view].mean(),row.ref,atol=1e-12)
        cover=((m.lo95<=row.ref)&(row.ref<=m.hi95)).mean()
        z=pairs[(pairs.cell==row.cell)&(pairs.method==row.method)]
        reject=z.groupby('rep').p_raw.min()<.025
        np.testing.assert_allclose([cover,m.delta_mean.mean(),m.delta_mean.std(),reject.mean(),
            v.guarded.mean()],[row.coverage,row.mean,row.std,row.detected,row.guarded],atol=1e-12)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    data=check(parser.parse_args().root)
    print('Verified rows:',len(data))
    print(data[(data.method=='NB')&(data.view=='prop')][
        ['cell','n','case','q','target','retained','mean','std','coverage','detected','raw','guarded']
    ].round(5).to_string(index=False))
