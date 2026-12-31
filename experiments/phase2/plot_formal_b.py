"""Render confidence intervals from the saved paired-test CSVs only."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parents[2]/'results/phase2'
plt.rcParams.update({'font.family':'DejaVu Serif','mathtext.fontset':'stix','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                     'axes.edgecolor':'#cbd5e1','text.color':'#172a41','axes.labelcolor':'#172a41',
                     'xtick.color':'#475569','ytick.color':'#172a41'})


def draw(ax, sets, labels, xlabel):
    y=np.arange(len(labels))
    for k in range(0,len(labels),2):
        ax.axhspan(k-.49,k+.49,color='#f3f6fa',zorder=-2)
    ax.axvline(0,color='#94a3b8',ls='--',lw=1)
    ax.set_yticks(y,labels)
    ax.tick_params(axis='y',length=0,pad=7)
    for j,(data,color,_) in enumerate(sets):
        yy=y+(j-(len(sets)-1)/2)*.235
        ax.hlines(yy,data.ci_low,data.ci_high,color=color,linewidth=1.4)
        sig=data.p_holm.to_numpy()<.05
        ax.scatter(data.delta_mean,yy,facecolors=np.where(sig,color,'white'),
                   edgecolors=color,s=30,zorder=5,linewidths=1.35)
    ax.set_ylim(len(labels)-.44,-.56)
    ax.set_xlabel(xlabel,labelpad=8,fontweight='bold')
    ax.margins(x=.06)


def figure(title,subtitle,groups,labels,xlabel,source,path):
    fig,ax=plt.subplots(figsize=(10,7.6))
    fig.subplots_adjust(left=.204,right=.962,top=.785,bottom=.157)
    fig.text(.045,.935,title,fontsize=17,fontweight='bold')
    fig.text(.045,.891,subtitle,fontsize=10.5,color='#475569')
    fig.legend(handles=[Line2D([],[],color=c,marker='o',lw=1.4,label=label)
                        for _,c,label in groups],loc='upper left',
               bbox_to_anchor=(.034,.865),ncol=len(groups),frameon=False)
    draw(ax,groups,labels,xlabel)
    fig.text(.045,.054,'Points show paired means. Lines show pointwise 95% corrected intervals. Filled marks: Holm p < 0.05.',fontsize=9)
    fig.text(.045,.025,source,fontsize=8,color='#64748b')
    fig.savefig(path,dpi=300,facecolor='white')
    plt.close(fig)


def main():
    out=BASE/'figures/formal_b'
    out.mkdir(parents=True,exist_ok=True)
    z=pd.read_csv(BASE/'table2_replay/paired_tests_table2.csv')
    groups=[(z[z.reference==m].reset_index(drop=True),color,name) for m,color,name in
            [('orig_sni','#176b85','LCC vs. original-rule SNI'),('euc_sni','#be542e','LCC vs. Euclidean SNI')]]
    labels=[f'{r.dataset}   {r.missing_rate:.0%}' for r in groups[0][0].itertuples()]
    figure('Table 2  /  Paired accuracy differences','Local reruns on identical splits. Positive values favor LCC. Published means are not included in the tests.',
        groups,labels,'Accuracy gain (percentage points)',
        'Source: paired_tests_table2.csv  |  corrected resampling t, actual test/train ratio, 24 SNI comparisons',
        out/'table2_intervals.png')
    a=pd.read_csv(BASE/'shell_five_formal/paired_tests_shell_five.csv')
    for metric,tag,xlabel in [('accuracy','Classification','Accuracy gain (percentage points)'),
                              ('brier','Probability estimation','Reduction in raw multiclass Brier score')]:
        cols=[('M3-M1','#146577','Selection: uniform'),('M4-M2','#bc532a','Selection: inverse distance'),
              ('M5-M4','#554298','Weighting: reconstruction vs. IDW')]
        groups=[(a[(a.metric==metric)&(a.contrast==cmp)].sort_values('dataset'),c,name) for cmp,c,name in cols]
        labels=[x.replace('_',' ').title() for x in groups[0][0].dataset]
        figure(tag+'  /  Matched-size contrasts','F2 numerical datasets. Positive values favor LCC selection or reconstruction weighting.',
            groups,labels,xlabel,'Source: paired_tests_shell_five.csv  |  10 repeated 5-fold splits, NB correction, 24 comparisons per outcome',
            out/(metric+'_intervals.png'))


if __name__=='__main__':
    main()
