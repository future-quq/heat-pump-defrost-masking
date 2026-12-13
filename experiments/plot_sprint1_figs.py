"""Regenerate both double-column figures from frozen outputs only."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/processed'
RES=ROOT/'results'
FIG=RES/'figures'
INK='#1C3041'
BLUE='#006DA0'
RUST='#C34D18'
GREEN='#007B66'
mpl.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':9,
    'axes.titleweight':'bold','axes.labelsize':8.5,'axes.linewidth':.65,'axes.edgecolor':INK,
    'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
    'xtick.major.size':2.6,'ytick.major.size':2.6,'pdf.fonttype':42,'svg.fonttype':'none',
    'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,
    'legend.handlelength':2.4,'legend.columnspacing':1.6,'axes.unicode_minus':True})

def save(fig,name):
    FIG.mkdir(exist_ok=True)
    for ext in ['pdf','svg','png']:
        fig.savefig(FIG/f'{name}.{ext}',dpi=450,facecolor='white')
    plt.close(fig)

def first(df):
    with np.load(DATA/'event_windows.npz') as pack:
        assert np.array_equal(pack['event_id'],df.event_id)
        t=pack['time_s']/60
        sel=(t>=-10)&(t<=15)
        x=t[sel]
        z=pack['values'][:,sel]
        keys=pack['channels'].tolist()
    fig,axes=plt.subplots(2,2,figsize=(7.16,4.62),sharex=True,sharey='row',
                         gridspec_kw={'height_ratios':[1.2,1]})
    fig.subplots_adjust(left=.093,right=.974,top=.797,bottom=.158,wspace=.105,hspace=.14)
    lines=[('q_del_kW','Delivered heat',BLUE,'-',0),('q_hp_kW','HP residual',RUST,'--',0),
           ('p_system_kW','System input',INK,'-',1),('p_aux_kW','Resistance heat',GREEN,'--',1)]
    traces=[]
    for j,group in enumerate(['low','high']):
        g=df.compensation.eq(group)
        sub=df[g]
        sites=', '.join(f'{s:02d}' for s in sorted(sub.site.unique()))
        title=['(a)  Low median compensation','(b)  High median compensation'][j]
        axes[0,j].set_title(title,loc='left',pad=16)
        noun='Site' if sub.site.nunique()==1 else 'Sites'
        axes[0,j].text(0,1.028,f'{noun} {sites}    ·    {len(sub):,} events',fontsize=7.6,
                       transform=axes[0,j].transAxes)
        for k,label,color,style,i in lines:
            ax=axes[i,j]
            lo,med,hi=np.percentile(z[g.to_numpy(),:,keys.index(k)],[25,50,75],axis=0)
            traces.extend([dict(group=group,channel=k,t_min=u,p25=a,median=b,p75=c)
                           for u,a,b,c in zip(x,lo,med,hi)])
            ax.fill_between(x,lo,hi,color=color,alpha=.145,linewidth=0)
            ax.plot(x,med,color=color,lw=1.55 if style=='-' else 1.25,ls=style,label=label)
        for ax in axes[:,j]:
            ax.set_axisbelow(True)
            ax.grid(axis='y',color=INK,lw=.4,alpha=.21)
            ax.axvline(0,ls=':',color=INK,lw=.9)
            ax.axhline(0,color=INK,lw=.65)
            ax.set_xlim(-10,15)
            ax.set_xticks(np.arange(-10,16,5))
            ax.yaxis.set_major_locator(MaxNLocator(6,steps=[1,2,2.5,5,10]))
        axes[1,j].set_xlabel('Time from defrost onset (min)')
    axes[0,0].set_ylabel('Heat rate (kW)')
    axes[1,0].set_ylabel('Electric power (kW)')
    axes[1,0].set_ylim(bottom=-.6)
    handles=[Line2D([],[],color=c,ls=s,lw=1.55,label=label) for k,label,c,s,i in lines]
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.525,.996))
    fig.text(.093,.023,'Lines show event medians. Shading spans the 25th to 75th percentiles. Dotted lines mark onset.',fontsize=7.4)
    pd.DataFrame(traces).to_csv(RES/'fig1_data.csv',index=False)
    save(fig,'Fig1_masking')

def second(df):
    d=df.copy()
    d['aux_pct']=d.aux_share*100
    d['gap_MJ']=d.deficit_kJ/1000
    d['bin']=np.digitize(d.outdoor_C,[-5,0])*2+(d.rh_fraction>=.8).astype(int)
    fields=['duration_s','gap_MJ','neg_s','aux_pct']
    paired=d.groupby('site').season.nunique().eq(2)
    matched=d[d.site.isin(paired[paired].index)]
    labels=['< −5','−5 to < 0','≥ 0']
    rows=[(f'Site {s:02d}',g) for s,g in d.groupby('site')]
    n=len(rows)
    rows.extend([(labels[b//2]+('    < 80' if b%2==0 else '    ≥ 80'),matched[matched.bin==b]) for b in range(6)])
    stats=[]
    for scope,data,group in [('site',d,['site','season']),('paired climate',matched,['bin','season']),
                             ('site climate',d,['site','bin','season'])]:
        for key,g in data.groupby(group):
            for field in fields:
                lo,med,hi=np.percentile(g[field],[25,50,75])
                stats.append(dict(scope=scope,**dict(zip(group,key)),field=field,n=len(g),q25=lo,median=med,q75=hi))
    pd.DataFrame(stats).to_csv(RES/'fig2_data.csv',index=False)
    fig,axes=plt.subplots(1,4,figsize=(7.16,6.65),sharey=True)
    fig.subplots_adjust(left=.233,right=.978,top=.866,bottom=.13,wspace=.21)
    heads=['(a)  Defrost','(b)  Heat deficit','(c)  Negative heat','(d)  Aux. share']
    units=['Duration (s)','First 10 min (MJ)','Duration (s)','Electricity (%)']
    for j,(field,ax) in enumerate(zip(fields,axes)):
        ax.set_title(heads[j],fontsize=8.4,loc='center',pad=12)
        ax.spines['left'].set_visible(False)
        ax.tick_params(left=False,labelleft=False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=INK,alpha=.18,lw=.4)
        ax.set_xlabel(units[j],fontsize=8)
        ax.set_ylim(len(rows)+.95,-.68)
        ax.xaxis.set_major_locator(MaxNLocator(4,steps=[1,2,2.5,5,10]))
        for k,(label,g) in enumerate(rows):
            y=k+(1.42 if k>=n else 0)
            if k%2==0:
                ax.axhspan(y-.47,y+.47,color='#F0F4F6',lw=0,zorder=-5)
            for season,off,col,marker in [(1,-.15,BLUE,'o'),(2,.15,RUST,'D')]:
                v=g[g.season==season][field]
                if len(v)==0:
                    continue
                lo,mid,hi=np.percentile(v,[25,50,75])
                ax.plot([lo,hi],[y+off]*2,lw=1.1,c=col,solid_capstyle='round')
                ax.plot(mid,y+off,marker=marker,ms=3.55,mfc=col if season==1 else 'white',
                        mec=col,mew=.9,clip_on=False)
            if j==0:
                trans=ax.get_yaxis_transform()
                ax.text(-.66,y,label,transform=trans,ha='right',va='center',fontsize=7.65)
                ns=[str((g.season==s).sum()) if (g.season==s).any() else '–' for s in [1,2]]
                ax.text(-.075,y,' / '.join(ns),transform=trans,ha='right',va='center',fontsize=7.1)
        upper=ax.get_xlim()[1]
        ax.set_xlim(-.04*upper,upper)
    ax=axes[0]
    for ypos,col1,col2 in [(-1.02,'Site','S1 / S2'),(n+.28,'T (°C)    RH (%)','S1 / S2')]:
        for xpos,label in [(-.66,col1),(-.075,col2)]:
            ax.text(xpos,ypos,label,fontsize=7.6,weight='bold',ha='right',va='center',transform=ax.get_yaxis_transform())
    fig.text(.233,fig.transFigure.inverted().transform(ax.transData.transform((0,n+.28)))[1],
             'Outdoor conditions  ·  sites observed in both winters',weight='bold',va='center',
             fontsize=8.2,bbox=dict(facecolor='white',edgecolor='none',pad=2))
    handles=[Line2D([],[],marker='o',color=BLUE,lw=1.1,ms=4,label='Season 1   2021–22'),
             Line2D([],[],marker='D',color=RUST,lw=1.1,mfc='white',ms=4,label='Season 2   2022–23')]
    fig.legend(handles=handles,ncol=2,loc='upper left',bbox_to_anchor=(.023,.99))
    fig.text(.64,.962,'Median and interquartile range',fontsize=8)
    fig.text(.029,.051,'Counts are events per winter. Temperature and relative humidity are pre-event medians.',fontsize=7.45)
    fig.text(.029,.025,'Negative heat and auxiliary electricity share refer to the defrost interval. A dash denotes no observations.',fontsize=7.45)
    save(fig,'Fig2_impacts')

if __name__=='__main__':
    if (ROOT/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    frame=pd.read_csv(DATA/'defrost_events.csv')
    first(frame)
    second(frame)

