"""Figure 6. Plot measured grid points only, without fitted curves."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from experiments.plot_sprint2_figs import plt,INK,BLUE,GREEN,RUST,GREY,Line2D,grid,MaxNLocator
from src.models.s3_strict import W,R,KS,PG,BIAS,GB,NN,ROOT

def fig6():
    if (ROOT/'SHA256SUMS_RELEASE').exists() or (ROOT/'SHA256SUMS_SPRINT3').exists():
        raise RuntimeError('Frozen run. Reproduce in a separate working copy without the Sprint 3 manifest.')
    curve=pd.read_csv(R/'sprint3_learning_curve.csv').query("pool=='common80'")
    data=pd.read_csv(R/'sprint3_pareto.csv')
    f=plt.figure(figsize=(7.16,6.25))
    top=f.add_gridspec(1,2,left=.108,right=.974,top=.843,bottom=.595,wspace=.295)
    low=f.add_gridspec(1,2,left=.108,right=.974,top=.376,bottom=.127,wspace=.295)
    f.text(.036,.958,'(a)   Early-site calibration',weight='bold',fontsize=10)
    f.text(.974,.958,'Common test cohort   /   10 sites, 10,463 events',ha='right',color=GREY)
    keys=[('Fixed-Derate','Fixed-Derate + offset',GREY,'^','-.'),(GB,GB,BLUE,'s','--'),
          (BIAS,'GBDT + site offset',RUST,'D','-'),(PG,PG,GREEN,'o','-')]
    for j,(metric,title,unit) in enumerate([('del10_kJ_MAE','Delivered energy, first 10 min','kJ'),
                                            ('aux_peak_def_kW_MAE','Peak auxiliary input','kW')]):
        ax=f.add_subplot(top[j])
        for model,label,c,m,ls in keys:
            sub=curve[curve.model==model].set_index('K').loc[list(KS)]
            ax.plot(range(6),sub[metric],ls=ls,color=c,marker=m,ms=4,mew=1,
                    mfc=c if model==PG else 'white',lw=1.35,label=label)
        ax.set(xticks=range(6),xticklabels=KS,xlabel='Calibration events, $K$',ylabel=f'MAE ({unit})')
        ax.set_title(title,loc='left',pad=6)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(x=.045,y=.1)
        grid(ax)
    f.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.516,.914),ncol=4)
    f.text(.036,.494,'(b)   Consistency and accuracy',fontsize=10,weight='bold')
    f.text(.974,.494,'Fusion weight   $α$ = 0, 0.25, 0.50, 0.75, 1',ha='right',color=GREY)
    for j,(scheme,title) in enumerate([('S1_to_S2','Cross-winter'),('FewShot','New sites, $K$ = 20')]):
        ax=f.add_subplot(low[j])
        d=data[data.scheme==scheme]
        for model,c,m,ls in [(GB,BLUE,'s','-'),(NN,RUST,'o','--')]:
            t=d[(d.source==model)&(d.route=='fusion')].sort_values('alpha')
            x,y=t.impossible_pct,t.del10_kJ_MAE
            ax.plot(x,y,ls,color=c,lw=1.3,marker=m,ms=4,mew=1,mfc='white',label=model+' to PG')
            ax.plot(x.iloc[0],y.iloc[0],m,color=c,ms=4)
        ax.plot(0,y.iloc[-1],'D',color=GREEN,ms=5,label=PG,zorder=5)
        best=d[d.route=='projected_fusion'].del10_kJ_MAE.min()
        ax.plot(0,best,'*',mfc='white',mec=INK,mew=1,ms=9,label='Best projected blend',zorder=5)
        ax.annotate(f'{best:.1f}',(0,best),xytext=(7,-1),textcoords='offset points',va='center',fontsize=7.6)
        ax.annotate(f'{y.iloc[-1]:.1f}',(0,y.iloc[-1]),xytext=(7,5),textcoords='offset points',
                    va='bottom',color=GREEN,fontsize=7.6)
        ax.set(xlim=(-2,39 if not j else 33),xticks=[0,10,20,30],xlabel='Infeasible predictions (%)',
               ylabel='Delivered energy MAE (kJ)')
        ax.set_title(title,loc='left',pad=6)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.margins(y=.12)
        grid(ax)
    f.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.516,.445),ncol=4,fontsize=7.8)
    f.text(.51,.023,'Filled squares and circles mark unblended forecasts. Stars show post-hoc projections on the energy bound.',
           ha='center',color=INK,fontsize=7.6)
    name='Fig6_adaptation_pareto'
    for ext in ('pdf','svg','png'):
        f.savefig(R/'figures'/f'{name}.{ext}',dpi=450,facecolor='white')
    plt.close(f)

if __name__=='__main__':
    fig6()
