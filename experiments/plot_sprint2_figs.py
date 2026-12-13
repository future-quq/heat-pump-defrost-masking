"""Stand-alone vector figures from frozen data and out-of-fold predictions."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from src.models.protocol import R,WORK,MODELS,ABL,load
from src.models.evaluation import gather
INK='#1C3041'
BLUE='#006DA0'
RUST='#C34D18'
GREEN='#007B66'
GREY='#63788B'
mpl.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':8.8,
    'axes.titleweight':'bold','axes.labelsize':8,'axes.linewidth':.6,'axes.edgecolor':INK,
    'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
    'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
    'legend.handlelength':2,'legend.columnspacing':1.6,'axes.unicode_minus':True})
def save(fig,name):
    for ext in ['pdf','svg','png']:
        fig.savefig(R/'figures'/f'{name}.{ext}',dpi=450,facecolor='white')
    plt.close(fig)

def grid(ax,axis='y'):
    ax.set_axisbelow(True)
    ax.grid(axis=axis,color=INK,alpha=.19,lw=.42)

def fig3():
    f=plt.figure(figsize=(7.16,5.08))
    top=f.add_gridspec(1,3,left=.096,right=.976,top=.835,bottom=.577,wspace=.42)
    low=f.add_gridspec(1,2,left=.096,right=.976,top=.438,bottom=.157,wspace=.35)
    pairs=pd.read_csv(R/'sprint2_pairs_weather.csv')
    for j,(key,title,unit) in enumerate([('blower_W','(a)  Blower input','Power (W)'),
            ('massflow_kg_s','(b)  Airflow','Mass flow (kg/s)'),('del_def_kW','(c)  Delivered heat','Heat rate (kW)')]):
        ax=f.add_subplot(top[j])
        v=pairs[['off_'+key,'on_'+key]].to_numpy()
        ax.plot([0,1],v.T,c=GREY,alpha=.13,lw=.4)
        for i,c in enumerate([BLUE,RUST]):
            q=np.percentile(v[:,i],[25,50,75])
            ax.plot([i,i],q[::2],c=c,lw=3)
            ax.scatter(i,q[1],s=26,color=c,edgecolor='white',lw=.6,zorder=3)
        ax.set_title(title,loc='left')
        ax.set_ylabel(unit)
        ax.set_xticks([0,1],['Low','On'])
        ax.set_xlim(-.24,1.24)
        grid(ax)
    data=pd.read_csv(R/'sprint2_lag.csv')
    data=data[(data.site=='all')&(data.window=='defrost')].sort_values('tau_s')
    for j,(key,title,unit,scale,c) in enumerate([
            ('hp_net_kJ','(d)  Net HP residual','Median energy (MJ)',.001,BLUE),
            ('mask_fraction','(e)  Sign reversal','Share of events (%)',100,RUST)]):
        ax=f.add_subplot(low[j])
        x=data.tau_s.to_numpy()
        y=data[key].to_numpy()*scale
        ax.plot(x,y,'o-',lw=1.4,color=c,ms=4)
        pos=x==data.estimated_tau_s.iloc[0]
        ax.axvline(x[pos][0],ls=':',c=INK,lw=1)
        ax.scatter(x[pos],y[pos],s=45,facecolor='white',edgecolor=c,lw=1.5,zorder=4)
        ax.set_xticks(x)
        ax.set_xlabel('Time constant (s)')
        ax.set_ylabel(unit)
        ax.set_title(title,loc='left')
        ax.margins(y=.15)
        grid(ax)
    f.text(.096,.944,f'Site 06    /    {len(pairs)} weather-matched pairs',weight='bold',fontsize=9.3)
    f.text(.096,.900,'Low and On denote mean resistance input ≤ 1 and > 1 kW. Colored marks show medians and IQRs.')
    f.text(.038,.056,'Lower panels use all 11,266 events. Open circles mark the effective lag fitted to isolated power steps.',fontsize=7.45)
    f.text(.038,.024,'Sign reversal means nonnegative mean delivered heat with negative mean HP residual during defrost.',fontsize=7.45)
    save(f,'Fig3_mechanisms')

SCHEMES=['LOSO','S1_to_S2','FewShot']
def fig4():
    data=pd.read_csv(R/'sprint2_main_metrics.csv').set_index(['scheme','model'])
    delta=pd.read_csv(R/'sprint2_paired_deltas.csv').set_index(['scheme','comparator'])
    f=plt.figure(figsize=(7.16,6.46))
    top=f.add_gridspec(1,3,left=.195,right=.976,top=.852,bottom=.452,wspace=.23)
    bot=f.add_gridspec(1,3,left=.195,right=.976,top=.337,bottom=.137,wspace=.23)
    colors=[BLUE,GREEN,RUST]
    for j,scheme in enumerate(SCHEMES):
        ax=f.add_subplot(top[j])
        title=['(a)  Zero-shot','(b)  Cross-winter','(c)  Few-shot'][j]
        ax.set_title(title,loc='left',pad=8)
        for i,m in enumerate(MODELS):
            if i%2==0:
                ax.axhspan(i-.48,i+.48,fc='#EDF3F6',lw=0,zorder=-3)
            for k,metric in enumerate(['del10_kJ_MAE','deficit_kJ_MAE']):
                row=data.loc[(scheme,m)]
                y=i+(k-.5)*.31
                c=BLUE if k==0 else RUST
                ax.plot([row[metric+'_lo'],row[metric+'_hi']],[y,y],lw=1.1,color=c)
                ax.plot(row[metric],y,'o' if k==0 else 'D',ms=3.5,mec=c,mfc=c if k==0 else 'white')
        ax.set_ylim(6.61,-.55)
        ax.set_yticks(range(7),MODELS if j==0 else [])
        if j==0:
            ax.get_yticklabels()[-1].set_weight('bold')
        ax.set_xlim(0,data[['del10_kJ_MAE_hi','deficit_kJ_MAE_hi']].max().max()*1.05)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(axis='y',length=0,pad=6)
        ax.set_xlabel('MAE (kJ)')
        grid(ax,'x')
        a=f.add_subplot(bot[j])
        metric='del10_kJ_MAE'
        for i,name in enumerate(ABL):
            row=delta.loc[(scheme,name)]
            a.plot([row[metric+'_lo'],row[metric+'_hi']],[i,i],lw=1.15,c=GREEN)
            a.plot(row[metric],i,'o',ms=4,c=GREEN)
        a.axvline(0,color=INK,ls=':',lw=1)
        a.set_title(['(d)  Zero-shot','(e)  Cross-winter','(f)  Few-shot'][j],loc='left',pad=7)
        a.set_yticks(range(4),['No decomposition','No coupling / cap','Instant only','No psychrometrics'] if j==0 else [])
        a.set_ylim(3.5,-.5)
        a.tick_params(axis='y',length=0,pad=6)
        a.xaxis.set_major_locator(MaxNLocator(4))
        a.set_xlabel('Δ MAE (kJ)')
        grid(a,'x')
    f.legend(handles=[Line2D([],[],c=BLUE,marker='o',lw=1,ms=4,label='Delivered energy'),
                      Line2D([],[],c=RUST,marker='D',mfc='white',lw=1,ms=4,label='Heat deficit')],
             loc='upper left',bbox_to_anchor=(.172,.99),ncol=2)
    f.text(.688,.957,'95% bootstrap intervals',fontsize=8)
    f.text(.025,.054,'Lower panels show the change in delivered-energy MAE after removing each component of PG-Decomp.',fontsize=7.6)
    f.text(.025,.026,'Positive differences favor the full model. Intervals use paired resampling of sites and events.',fontsize=7.6)
    save(f,'Fig4_models')

def fig5():
    d,z=load()
    g=gather(d)['LOSO']
    obs=d.iloc[g['idx']].reset_index(drop=True)
    # Select on measured responses, without inspecting model error.
    typical=[]
    for site in [8,6]:
        sub=obs[obs.site==site]
        criteria=['del10_kJ','deficit_kJ','duration_s','aux_def_kW']
        v=sub[criteria]
        typical.append(((v-v.median()).abs()/(v.quantile(.75)-v.quantile(.25)).clip(lower=1)).sum(axis=1).idxmin())
    extreme=obs.deficit_kJ.quantile(.995)
    typical.append((obs.deficit_kJ-extreme).abs().idxmin())
    fig,axes=plt.subplots(2,3,figsize=(7.16,4.96),gridspec_kw={'height_ratios':[1.25,1]})
    fig.subplots_adjust(left=.088,right=.979,top=.798,bottom=.166,hspace=.44,wspace=.28)
    t=np.arange(20)*.5
    detail=[]
    for j,i in enumerate(typical):
        ax=axes[0,j]
        event=obs.iloc[i]
        actual=z[g['idx'][i],120:140,0]
        estimate=g['pg_q'][i]
        ax.axhline(0,lw=.65,c=INK)
        ax.axhline(event.pre_kW,ls=':',lw=.85,c=GREY)
        ax.plot(t,actual,lw=1.6,c=BLUE)
        ax.plot(t,estimate,lw=1.4,ls='--',c=RUST)
        ax.set_title(['(a)  High input','(b)  Mixed control','(c)  Large deficit'][j],loc='left',pad=17)
        ax.text(0,1.04,f'Site {event.site:02d}   ·   {event.start:%Y-%m-%d}',transform=ax.transAxes,fontsize=7.4)
        ax.set_xlim(0,10)
        ax.set_xticks(np.arange(0,11,2))
        ax.set_xlabel('Minutes from onset')
        grid(ax)
        if j==0:
            ax.set_ylabel('Delivered heat (kW)')
        b=axes[1,j]
        for k,prefix in enumerate(['true_','pg_']):
            data=[g[prefix+'base'][i]*600,g[prefix+'hp'][i].sum()*30,g[prefix+'aux'][i].sum()*30,
                  g[prefix+'fan'][i].sum()*30,-g[prefix+'storage'][i].sum()]
            data.append(sum(data))
            detail.append(dict(event_id=event.event_id,source=prefix,**dict(zip(['base','delta_hp','aux','fan','minus_dU','total'],data))))
            b.bar(np.arange(6)+(k-.5)*.38,np.array(data)/1000,width=.36,color=[BLUE,RUST][k])
        b.axhline(0,c=INK,lw=.7)
        b.set_xticks(range(6),['Base','ΔHP','Aux','Fan','−ΔU','Net'],rotation=45,ha='right',fontsize=7.5)
        b.yaxis.set_major_locator(MaxNLocator(5))
        b.margins(y=.12)
        grid(b)
        if j==0:
            b.set_ylabel('Energy (MJ)')
    fig.legend(handles=[Line2D([],[],c=BLUE,lw=1.6,label='Observed / reconstructed'),
                        Line2D([],[],c=RUST,lw=1.5,ls='--',label='PG-Decomp (held-out site)'),
                        Line2D([],[],c=GREY,ls=':',lw=1,label='Pre-event reference')],
               ncol=3,loc='upper center',bbox_to_anchor=(.52,.994))
    fig.text(.036,.058,'Bars integrate the first 10 min. ΔHP denotes the change from baseline and ΔU denotes thermal storage.',fontsize=7.45)
    fig.text(.036,.025,'The HP component is an air-side residual. Panel (c) represents the 99.5th percentile of observed deficit.',fontsize=7.45)
    pd.DataFrame(detail).to_csv(R/'sprint2_cases.csv',index=False)
    save(fig,'Fig5_events')
if __name__=='__main__':
    if (Path(__file__).resolve().parents[1]/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    fig3()
    fig4()
    fig5()
