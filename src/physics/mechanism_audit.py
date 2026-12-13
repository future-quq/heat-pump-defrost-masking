"""Mechanism checks on the read-only DOE event set. No causal identification assumed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from src.models.protocol import D,R,WORK,load
from src.data.download_and_audit import read_season

def lag(p,tau):
    """Interval-average heat release and end-state storage in kJ per interval."""
    if tau==0:
        return p.copy(),np.zeros_like(p)
    alpha=np.exp(-30/tau)
    state=p[:,0]*tau
    stored=np.empty_like(p,dtype=float)
    for i in range(p.shape[1]):
        new=alpha*state+(1-alpha)*tau*p[:,i]
        stored[:,i]=new-state
        state=new
    return p-stored/30,stored

def step_errors(z):
    # Identify isolated +/- steps inside history. Stable fan and ODU, no defrost.
    p=z[:,:120,1]
    i,j=np.where(abs(np.diff(p,axis=1))>=2)
    j=j+1
    keep=(j>=5)&(j<=114)
    i,j=i[keep],j[keep]
    w=z[i[:,None],j[:,None]+np.arange(-5,6)]
    amp=w[:,7:,1].mean(1)-w[:,:4,1].mean(1)
    ok=((abs(amp)>=2)&(np.ptp(w[:,:4,1],axis=1)<.5)&(np.ptp(w[:,7:,1],axis=1)<.5)
        &(np.ptp(w[:,:,3],axis=1)<.12)&(np.ptp(w[:,:,5],axis=1)<.8)&(w[:,:,8]!=6).all(1)
        &(w[:,:,3].mean(1)>.05))
    w=w[ok]
    base=w[:,:4,0].mean(1)
    scale=amp[ok]
    steps=pd.DataFrame(dict(row=i[ok],offset_s=(j[ok]-120)*30,amplitude=scale))
    for tau in range(0,181,5):
        filt,_=lag(w[:,:,1],tau)
        err=(w[:,:,0]-base[:,None])-(filt-filt[:,:4].mean(1)[:,None])
        steps[f't{tau}']=np.mean(abs(err[:,5:]/scale[:,None]),axis=1)
    return steps

def estimate(steps):
    v=steps.filter(regex=r'^t[0-9]+$').median()
    return int(v.idxmin()[1:]) if len(steps)>=10 else 30

def airflow(d,z):
    flow=np.empty((len(d),40))
    for (site,season),g in d.groupby(['site','season']):
        raw=read_season(site,season)
        pos=raw.index.get_indexer(g.start)
        assert (pos>=120).all()
        ix=pos[:,None]+np.arange(40)
        assert np.allclose(raw.power_blower.to_numpy()[ix],z[g.index,120:160,3],atol=1e-5)
        flow[g.index]=raw.indoor_massflow.to_numpy()[ix]
    return flow

def match(d,load_caliper=None):
    a=d[(d.site==6)&(d.aux_def_kW>1)]
    b=d[(d.site==6)&(d.aux_def_kW<=1)]
    def diff(k):
        return abs(a[k].to_numpy()[:,None]-b[k].to_numpy())
    temp=diff('outdoor_C')
    humidity=100*diff('rh_fraction')
    ok=(diff('season')==0)&(temp<=1)&(humidity<=5)
    cost=temp**2+(humidity/5)**2
    if load_caliper is not None:
        ok&=diff('pre_kW')<=load_caliper
        cost+=(diff('pre_kW')/load_caliper)**2
    row,col=linear_sum_assignment(np.where(ok,cost,1e6))
    valid=ok[row,col]
    return a.index.to_numpy()[row[valid]],b.index.to_numpy()[col[valid]]

def paired(d,hi,lo,label):
    rng=np.random.default_rng(611)
    left,right=d.loc[hi].reset_index(drop=True),d.loc[lo].reset_index(drop=True)
    keys=['outdoor_C','rh_fraction','pre_kW','blower_W','massflow_kg_s','del_def_kW',
          'aux_def_kW','hp_def_kW','del10_kJ','deficit_kJ','rec600_s','recovered600','rec_s']
    pairs=pd.concat([left[['event_id']+keys].add_prefix('on_'),right[['event_id']+keys].add_prefix('off_')],axis=1)
    pairs.to_csv(R/f'sprint2_pairs_{label}.csv',index=False)
    rows=[]
    for k in keys:
        both=(left[k]-right[k]).dropna()
        delta=both.to_numpy()
        boot=rng.choice(delta,(3000,len(delta))).mean(1)
        rows.append(dict(match=label,metric=k,n=len(delta),on_mean=left.loc[both.index,k].mean(),off_mean=right.loc[both.index,k].mean(),
                 mean_diff=delta.mean(),median_diff=np.median(delta),lo=np.percentile(boot,2.5),
                 hi=np.percentile(boot,97.5),mean_abs_diff=abs(delta).mean()))
    return rows

def main():
    d,z=load()
    steps=step_errors(z)
    steps['site']=d.site.to_numpy()[steps.row]
    steps['season']=d.season.to_numpy()[steps.row]
    steps['timestamp']=(d.start.to_numpy()[steps.row]+pd.to_timedelta(steps.offset_s,unit='s'))
    steps=steps.drop_duplicates(['site','timestamp'])
    steps.to_csv(R/'sprint2_steps.csv',index=False)
    tau=estimate(steps)
    print('isolated steps',len(steps),'effective tau',tau,steps.groupby('site').size().to_dict())
    flow=airflow(d,z)
    mask=np.arange(40)*30<d.duration_s.to_numpy()[:,None]
    def integral(x):
        return np.where(mask,x,0).sum(1)*30
    assert np.isfinite(flow[mask]).all()
    d['blower_W']=integral(z[:,120:160,3])*1000/d.duration_s
    d['massflow_kg_s']=integral(flow)/d.duration_s
    d['near_stop']=integral(flow<.05)/d.duration_s
    d['recovered600']=(d.rec_onset_s<=600).astype(float)
    d['rec600_s']=d.rec_onset_s.fillna(600).clip(upper=600)
    d['stratum']=d.rated_aux_kW.astype(str)+'kW_'+d.stages.fillna(-1).astype(int).astype(str)+'stage'
    d['state']=np.where(d.aux_def_kW<=1,'low','on')
    rows=[]
    for key,g in list(d.groupby('site'))+list(d.groupby(['site','state']))+list(d.groupby('stratum')):
        row=dict(subset=str(key),n=len(g),sites=g.site.nunique())
        for col in ['blower_W','massflow_kg_s','near_stop','del_def_kW','aux_def_kW','hp_def_kW',
                    'del10_kJ','deficit_kJ','recovered600','rec600_s']:
            row[col]=g[col].median()
            row[col+'_mean']=g[col].mean()
        rows.append(row)
    gas=pd.read_csv(D/'gas_reference.csv',parse_dates=['start'])
    with np.load(D/'gas_reference.npz') as f:
        gz=f['values']
        assert np.array_equal(gas.event_id,f['event_id'])
    # Reference archive has different channels. Align the fan to the audit schema.
    flow_g=airflow(gas,gz[:,:,[0,0,0,1]])
    gm=np.arange(40)*30<gas.duration_s.to_numpy()[:,None]
    rows.append(dict(subset='03_gas',n=len(gas),sites=1,
             blower_W=np.median((gz[:,120:160,1]*gm).sum(1)/gm.sum(1)*1000),
             massflow_kg_s=np.median((flow_g*gm).sum(1)/gm.sum(1)),
             **gas[['del_def_kW','del10_kJ','deficit_kJ']].median().to_dict()))
    pd.DataFrame(rows).to_csv(R/'mechanism_audit.csv',index=False)
    paired_rows=[]
    for label,cap in [('weather',None),('weather_load',1)]:
        hi,lo=match(d,cap)
        paired_rows.extend(paired(d,hi,lo,label))
    summary=pd.DataFrame(paired_rows)
    summary.to_csv(R/'sprint2_paired.csv',index=False)
    print(summary[summary.match=='weather'].round(3).to_string(index=False))
    sensitivity=[]
    for t in sorted(set([0,30,60,90,tau])):
        heat,storage=lag(z[:,:,1],t)
        q=z[:,120:160,0]
        hp=q-heat[:,120:160]
        net=integral(hp)
        for group,sub in [('all',d),*d.groupby('site')]:
            idx=sub.index
            for scope in ('defrost','20min'):
                hp_E=net if scope=='defrost' else hp.sum(1)*30
                del_E=integral(q) if scope=='defrost' else q.sum(1)*30
                def total(a):
                    return (integral(a)/30 if scope=='defrost' else a.sum(1))[idx]
                delta=total(storage[:,120:160])
                error=hp_E[idx]+total(z[:,120:160,1])*30-delta-del_E[idx]
                sensitivity.append(dict(site=group,window=scope,tau_s=t,n=len(sub),estimated_tau_s=tau,
                  mask_fraction=((hp_E[idx]<0)&(del_E[idx]>=0)).mean(),
                  hp_net_kJ=np.median(hp_E[idx]),absorption_kJ=np.median(np.maximum(0,-hp_E[idx])),
                  mean_absorption_kJ=np.maximum(0,-hp_E[idx]).mean(),
                  storage_kJ=np.median(delta),max_closure_kJ=max(abs(error))))
    tab=pd.DataFrame(sensitivity)
    tab.to_csv(R/'sprint2_lag.csv',index=False)
    print(tab[tab.site=='all'].round(4).to_string(index=False))
    d[['event_id','site','state','blower_W','massflow_kg_s','near_stop','del_def_kW','aux_def_kW']].to_csv(R/'sprint2_airflow.csv',index=False)

if __name__=='__main__':
    if (Path(__file__).resolve().parents[2]/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    main()

