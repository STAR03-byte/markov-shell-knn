"""Post-hoc paired coverage, retaining the original tests separately. No fitting."""
import argparse
import time
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from msni import paired_coverage as pc
from msni.formal_b import environment,metadata,digest
from sni.experiment_logger import log_experiment_run

R = ROOT/'results/phase2'
MAIN = ['accuracy','macro_f1','brier','log_loss']
FILES = {
    'second':'archived_pairs/folds_second.csv',
    'track_a':'track_a_paper_configured/folds_r10_full.csv',
    'track_b':'track_b_modern_classification/folds_r10_full.csv',
    'dimcap':'step2_2a1_dimcap/folds_r10_full.csv',
    'decay':'step2_2a2_distance_decay/folds_r10_full.csv',
    'mi':'step2_2b1a_mi/f2_folds_r10_full.csv',
    'geom':'step2_3_geom_shield/f2_folds_r10_full.csv',
    'five':'shell_five_formal/folds_shell_five.csv',
    'formal':'recovered_formal/folds_formal.csv',
    'cost':'recovered_formal/folds_cost.csv',
    'chain':'recovered_chain/folds_chain.csv',
    'legacy':'recovered_legacy/folds_legacy.csv',
}


def pair_order(mode,names):
    # Each unordered pair appears once, using the focal model on the left.
    if mode=='chain':
        return [(m,'matched|'+m[6:]) for m in names if m.startswith('chain|')]
    priority=['LCC-W_Lap0.25','LCC-W_Raw','LCC-CS_Lap0.25','LCC-CS_Raw',
              'M5','M4','M3','M2','M1','LCC-W_g0.01','SNI-Multi']
    return list(combinations(sorted(names,key=lambda m:(
        priority.index(m) if m in priority else 99,m)),2))


def calc(mode,frame,sign=False):
    frame = frame.rename(columns={'K':'k','algo':'model','repeat_idx':'repeat','fold_idx':'fold'}).copy()
    if sign:
        frame['fold']=-1
    if mode=='cost':
        metrics = ['mean_cost','cs_accuracy','target_recall','non_target_fpr']
    elif sign:
        metrics = ['ece_10bin']
    else:
        metrics = MAIN
    if mode=='five':
        frame['model']=frame.model+'|'+frame.variant
    keys = ['dataset','k']+(['cost_ratio'] if mode=='cost' else [])
    out=[]
    for key,g in frame.groupby(keys):
        names = g.model.unique()
        pairs = pair_order(mode,names)
        if mode=='five':
            pairs = [(a+'|'+v,b+'|'+v) for v in ['raw','lap025','fixed05']
                     for a,b in pair_order(mode,g.model.str.split('|',regex=False).str[0].unique())]
            pairs += [(m+'|'+a,m+'|'+b) for m in g.model.str.split('|',regex=False).str[0].unique()
                      for a,b in [('lap025','raw'),('fixed05','raw'),('lap025','fixed05')]]
        if not sign:
            if set(g.repeat)!=set(range(10)) or set(g.fold)!=set(range(5)):
                raise ValueError(('split keys',mode,key,g.repeat.unique(),g.fold.unique()))
        scores = pc.paired_matrix(g,metrics,pairs,n=10 if sign else 50,sign=sign)
        for col,val in zip(keys,key):
            scores[col]=val
        out.append(scores)
    res=pd.concat(out,ignore_index=True)
    res['scene']=np.where(res.dataset.eq('heart'),'F3','F2')
    res['source']=mode
    group=['scene','metric']+(['cost_ratio'] if mode=='cost' else [])
    pc.holm(res,group+(['candidate','reference'] if mode!='chain' else []))
    pc.holm(res,['scene','metric'],'p_holm_all_pairs')
    res['view']='conditional_oof_sign' if sign else 'fold_NB'
    front=['source','scene','dataset','k']+(['cost_ratio'] if mode=='cost' else [])+[
        'metric','candidate','reference','view','better']
    return res[front+[x for x in res.columns if x not in front]]


def check_history(out):
    errors=[]
    def compare(name,base,new,keys,columns):
        joint=base.merge(new,how='left',on=keys,validate='one_to_one',suffixes=('_old','_new'))
        assert len(joint)==len(base)
        for a,b in columns.items():
            x=joint[a+'_old' if a in new else a]
            y=joint[b+'_new' if b in base else b]
            assert np.isfinite(x).all() and np.isfinite(y).all(), (name,a,b)
            errors.append(dict(source=name,metric=a,n=len(x),max_abs_error=(x-y).abs().max()))
    keys=['dataset','k','model']
    def means(path,cols=keys):
        return pd.read_csv(R/path).groupby(cols,as_index=False).mean(numeric_only=True)
    form=means(FILES['formal']).drop(columns='ece_10bin')
    oof=means('recovered_formal/oof_repeats_formal.csv')
    form=form.merge(oof[keys+['ece_10bin']],on=keys)
    for name in ['stage2_prob','stage2b_weak_prior']:
        hist=pd.read_csv(R/f'lcc_shell_{name}/{name}_summary.csv')
        compare(name,hist,form,keys,{m:m for m in MAIN+['ece_10bin','zero_ptrue_pct']})
    costkeys=keys+['cost_ratio']
    cost=pd.read_csv(R/'lcc_shell_stage3_cost_sensitive/stage3_cs_summary.csv')
    for view,file in [('fold',FILES['cost']),('oof','recovered_formal/oof_repeats_cost.csv')]:
        mets=['mean_cost','non_target_fpr','target_recall']+(['cs_accuracy'] if view=='fold' else [])
        compare('cost_'+view,cost,means(file,costkeys),costkeys,{m+'_'+view:m for m in mets})
    legacy=means(FILES['legacy']).drop(columns='macro_f1')
    legacy=legacy.merge(means('recovered_legacy/oof_repeats_legacy.csv')[keys+['macro_f1']],on=keys)
    for sub in ['shell_selection_full9/f2_summary','shell_selection_full9/f3_heart_summary','shell_selection_pilot/pilot_summary']:
        hist=pd.read_csv(R/(sub+'.csv'))
        compare(sub,hist,legacy,keys,{m:m for m in MAIN})
    chain=means('recovered_chain/oof_repeats_chain.csv')
    base=R/'step2_2c_chained_proto'
    hist=pd.read_csv(base/'core_f2_size_matched_comparison.csv').rename(columns={'K':'k'})
    for s in ['matched','chained']:
        hist['model']=('chain' if s=='chained' else 'matched')+'|'+hist.algo+'|'+hist.k_min.astype(str)+'|'+hist.order_name
        compare('chain_'+s,hist,chain,keys,{s+'_'+m+'_mean':m for m in MAIN})
    heart=pd.read_csv(base/'boundary_heart_observation.csv').iloc[:2].copy().rename(columns={'K':'k'})
    heart['model']=[a+'|'+heart.algo.iloc[0]+'|5|orig' for a in ['chain','matched']]
    compare('chain_heart',heart,chain,keys,{m+'_mean':m for m in MAIN})
    check=pd.DataFrame(errors)
    check.to_csv(out/'history_diagnostics.csv',index=False)
    bad=check[check.max_abs_error>1e-8]
    print('historical deviations',bad.to_string(index=False),flush=True)
    return len(bad)

def simulation(file):
    df=pd.read_csv(file)
    keys=['case','q','param','train','perm']
    out=[]
    for col in ['pop_gain','test_gain']:
        w=df.pivot(index=keys+['model'],columns='rep',values=col)
        assert w.shape==(432,200) and not w.isna().any().any()
        w=w[~w.index.get_level_values('model').str.endswith('_core')]
        res=pc.calculate(w.to_numpy(),np.zeros_like(w.to_numpy()),0)
        block=pd.concat([w.index.to_frame(index=False),res],axis=1)
        block['metric']=col
        out.append(block)
    return pc.holm(pd.concat(out,ignore_index=True),['metric'])


def trial_pairs(file,task):
    data=pd.read_csv(file)
    out=[]
    for (name,rate),a in data.groupby(['dataset','missing_rate']):
        assert a.trial_id.is_unique and len(a)==int(a.trial_id.max())+1
        names=['euc_lcc','orig_sni','euc_sni','orig_knni','euc_knn']
        left,right=zip(*combinations(names,2))
        res=pc.calculate(a[list(left)].to_numpy().T,a[list(right)].to_numpy().T,
                         a.n_test.iloc[0]/a.n_train.iloc[0])
        res['candidate'],res['reference']=list(left),list(right)
        res['dataset'],res['missing_rate']=name,rate
        res['metric']=task
        res['better']='lower' if task=='rmse' else 'higher'
        out.append(res)
    res=pd.concat(out,ignore_index=True)
    pc.holm(res,['candidate','reference'])
    return pc.holm(res,['metric'],'p_holm_all_pairs')



def across_k(frame):
    core=frame[frame.model.isin(['LCC-W_Raw','SNI-Multi_Raw','DW-kNN_Raw','kNN_Raw'])]
    blocks=[]
    for ds,g in core.groupby('dataset'):
        label=g.model+'@'+g.k.astype(str)
        a=g.assign(model=label)
        pairs=[(m+'@'+str(k),m+'@'+str(j)) for m in g.model.unique()
               for j,k in combinations([5,10,20,30],2)]
        scores=pc.paired_matrix(a,MAIN,pairs)
        scores['dataset']=ds
        scores['scene']='F3' if ds=='heart' else 'F2'
        scores['model']=scores.candidate.str.split('@').str[0]
        blocks.append(scores)
    frame=pd.concat(blocks,ignore_index=True)
    pc.holm(frame,['scene','model','metric'])
    return pc.holm(frame,['scene','metric'],'p_holm_all_pairs')


def validate_p(out):
    checks=[]
    for name,histfile in [
            ('formal','lcc_shell_stage2_prob/stage2_prob_paired_holm.csv'),
            ('formal','lcc_shell_stage2b_weak_prior/stage2b_weak_prior_paired_holm.csv'),
            ('cost','lcc_shell_stage3_cost_sensitive/stage3_cs_paired_holm.csv'),
            ('five','shell_five_formal/paired_tests_shell_five.csv'),
            ('second','second_order_pilot/pilot_primary_paired_tests_holm.csv'),
            ('second','second_order_pilot/pilot_diag_k10_paired_tests.csv')]:
        old=pd.read_csv(R/histfile)
        cur=pd.read_csv(out/f'paired_tests_{name}.csv')
        if name=='five':
            old['k']=20
            old['cand_model']=old.contrast.str[:2]+'|raw'
            old['ref_model']=old.contrast.str[-2:]+'|raw'
        if name=='cost':
            old['metric']='mean_cost'
        for data,left,right in [(old,'cand_model','ref_model'),(cur,'candidate','reference')]:
            data['pair']=['/'.join(sorted([a,b])) for a,b in zip(data[left],data[right])]
        keys=['dataset','k','pair','metric']+(['cost_ratio'] if name=='cost' else [])
        df=old.merge(cur,on=keys,how='left',validate='one_to_one')
        assert df.p_raw_y.notna().all()
        checks.append(dict(source=histfile,n=len(df),max_abs_p_error=(df.p_raw_x-df.p_raw_y).abs().max()))
    a=pd.DataFrame(checks)
    a.to_csv(out/'p_diagnostics.csv',index=False)
    assert a.max_abs_p_error.max()<1e-7,a


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=R/'paired_coverage')
    ap.add_argument('--e0',type=Path,help='Folder containing the archived e0-v1b-replicates.csv')
    ap.add_argument('--log',action='store_true')
    ap.add_argument('--note',default='')
    args=ap.parse_args()
    out=args.out
    out.mkdir(exist_ok=False)
    meta=environment(ROOT,[__file__,pc.__file__])
    meta.update(protocol='post hoc, fold NB 0.27 and optional split-only sign; see specification',
        seed='no RNG, archived folds and trials',inputs={})
    counts=[]
    def load(file):
        meta['inputs'][str(file.relative_to(R)) if file.is_relative_to(R) else file.name]=digest(file.read_bytes())
        return file
    def save(mode,values,begin):
        assert not values.empty
        values.to_csv(out/f'paired_tests_{mode}.csv',index=False)
        count=dict(source=mode,tests=len(values),valid=int(values.p_raw.notna().sum()),
                   nonzero_constant=int(values.p_raw.isna().sum()))
        counts.append(count)
        print(count,flush=True)
        meta['units'].append(dict(**count,seconds=time.monotonic()-begin))
        metadata(out,meta)
    try:
        for key,metric in [('table2','accuracy'),('fig4','rmse')]:
            start=time.monotonic()
            file=load(R/(key+'_replay')/('trials_'+key+'.csv'))
            frame=trial_pairs(file,metric)
            old=pd.read_csv(R/(key+'_replay')/('paired_tests_'+key+'.csv'))
            joined=frame[frame.candidate=='euc_lcc'].merge(old,on=['dataset','missing_rate','reference'])
            assert len(joined)==len(old)
            np.testing.assert_allclose(joined.p_raw_x,joined.p_raw_y,atol=1.e-10,rtol=0)
            save(key,frame,start)
        if args.e0:
            start=time.monotonic()
            save('e0_v1b',simulation(load(args.e0/'e0-v1b-replicates.csv')),start)
        for key,path in FILES.items():
            start=time.monotonic()
            frame=pd.read_csv(load(R/path))
            save(key,calc(key,frame),start)
            if key=='formal':
                start=time.monotonic()
                save('across_k',across_k(frame),start)
            if key in ['formal','five','cost','second']:
                start=time.monotonic()
                file=load(R/path.replace('folds_', 'oof_repeats_'))
                save(key+'_split_sign',calc(key,pd.read_csv(file),True),start)
        meta['history_mismatches']=check_history(out)
        validate_p(out)
        table=pd.DataFrame(counts)
        table.to_csv(out/'summary_coverage.csv',index=False)
        if args.log:
            assert meta['history_mismatches']==0
            log_experiment_run(ROOT,'Paired coverage across archived experiments',Path(__file__).name,
                dict(fold_factor=.27,adjust='Holm',additional='exploratory'),
                [dict(subtitle='summary_coverage.csv',headers=list(table),rows=table.values.tolist())],
                note=args.note)
    except Exception as exc:
        meta.update(exceptions=1,error=repr(exc))
        raise
    finally:
        metadata(out,meta)


if __name__=='__main__':
    main()
