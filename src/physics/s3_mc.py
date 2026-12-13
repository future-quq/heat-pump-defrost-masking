"""Conditional measurement propagation. Preserve samples, matching and out-of-fold predictions."""
import numpy as np
import pandas as pd
from src.models.protocol import R,load
from src.models.s3_strict import W,PG,GB,NN
from src.models.s3_eval import gather
from src.data.download_and_audit import read_season
from src.physics.mechanism_audit import lag

DRAWS=256
SEED=133704
def fields(d,z):
    # Retain 10 reference bins and the actual 40 post bins used for integration.
    sel=np.column_stack([110-d.ref_age_s.to_numpy()[:,None]//30+np.arange(10),
                         np.broadcast_to(120+np.arange(40),(len(d),40))]).astype(int)
    q=z[np.arange(len(d))[:,None],sel,0]
    assert np.allclose(np.median(q[:,:10],axis=1),d.pre_kW,atol=1e-5)
    slope=np.empty_like(q)
    labels=np.empty_like(sel,dtype=np.int64)
    for (site,season),g in d.groupby(['site','season']):
        a=read_season(site,season)
        loc=a.index.get_indexer(g.start)
        assert (loc>=120).all()
        ii=loc[:,None]+sel[g.index]-120
        labels[g.index]=(site*10+season)*1000000+ii
        slope[g.index]=(a.indoor_massflow.to_numpy()[ii]*a.Cp_supply.to_numpy()[ii])/1000
    assert np.isfinite(slope).all()
    unique,inv=np.unique(labels,return_inverse=True)
    return q,slope,inv.reshape(q.shape),len(unique)

def power_bounds(d,z):
    meta=pd.read_csv(R/'site_audit.csv').set_index('site').loc[d.site]
    bins=np.arange(40)*30<d.duration_s.to_numpy()[:,None]
    power=z[:,:,9]-z[:,:,3]
    result={}
    for key in ('lo','median','hi'):
        aux=np.maximum(0,power-meta[f'standby_{key}_kW'].to_numpy()[:,None])
        f,_=lag(aux,20)
        a=(aux[:,120:160]*bins).sum(1)*30
        b=(f[:,120:160]*bins).sum(1)*30
        peak=(aux[:,120:160]*bins).max(1)
        result[key]=(a,b,peak)
    return bins,result

def disturb(q,slope,rng,kind,site,inv,n_unique,flow,temperature):
    if kind=='systematic':
        e=rng.uniform(-1,1,(2,site.max()+1))
        f,t=e[:,site,None]
    elif kind=='random':
        e=rng.uniform(-1,1,(2,n_unique))
        f,t=e[:,inv]
    else:
        raise ValueError(kind)
    return (q+temperature*t*slope)*(1+flow*f)

def outcomes(x,bins):
    ref=np.median(x[:,:10],axis=1)
    future=x[:,10:]
    nominal=future[:,:20]
    dur=(future*bins).sum(1)*30
    delivered=nominal.sum(1)*30
    deficit=np.maximum(0,ref[:,None]-nominal).sum(1)*30
    return ref,dur,delivered,deficit

def simulate():
    d,z=load()
    models,_=gather(d)
    q,slope,inv,n_unique=fields(d,z)
    bins,aux=power_bounds(d,z)
    pairs=pd.read_csv(R/'sprint2_pairs_weather.csv')
    lookup=pd.Index(d.event_id)
    on,off=[lookup.get_indexer(pairs[k+'_event_id']) for k in ['on','off']]
    assert min(on.min(),off.min())>=0
    site=d.site.to_numpy()
    seconds=d.duration_s.to_numpy()
    def paired(v):
        return (v[on]-v[off]).mean()
    def measure(x):
        ref,net,delivery,deficit=outcomes(x,bins)
        rec=x[:,10:32]>=.9*ref[:,None]
        yes=((rec[:,:21]&rec[:,1:])&(np.arange(21)*30>=seconds[:,None])).any(1)
        stats={'paired_del_kJ':paired(delivery),'paired_gap_kJ':paired(deficit),
               'paired_heat_kW':paired(net/seconds),'paired_recovery_pp':paired(yes.astype(float))*100}
        for scheme in ('S1_to_S2','FewShot','S1_to_S2_paired'):
            g=models[scheme]
            idx=g['idx']
            for j,(label,val) in enumerate([('del',delivery),('gap',deficit)]):
                for m in [PG,GB,NN,'Fixed-Derate']:
                    stats[f'{scheme}_{label}_{m}']=abs(val[idx]-g[m][:,j]).mean()
                for m in [GB,NN,'Fixed-Derate']:
                    stats[f'{scheme}_{label}_gain_vs_{m}']=stats[f'{scheme}_{label}_{m}']-stats[f'{scheme}_{label}_{PG}']
                if scheme=='FewShot':
                    zero=models['LOSO']
                    before=zero[PG][ix0,j]
                    stats[f'{scheme}_{label}_cal_gain']=abs(val[idx]-before).mean()-stats[f'{scheme}_{label}_{PG}']
        return stats,net
    ix0=pd.Index(models['LOSO']['idx']).get_indexer(models['FewShot']['idx'])
    assert (ix0>=0).all()
    def standby(net,side):
        a,b,peak=aux[side]
        out={'flip0_pct':100*((net>=0)&(net<a)).mean(),'flip20_pct':100*((net>=0)&(net<b)).mean(),
             'paired_hp20_kW':paired((net-b)/seconds)}
        for scheme in ('S1_to_S2','FewShot'):
            g=models[scheme]
            for m in [PG,GB,NN]:
                out[f'{scheme}_peak_{m}']=abs(peak[g['idx']]-g[m][:,2]).mean()
        return out
    nominal,en=measure(q)
    nominal.update(standby(en,'median'))
    assert abs(nominal['flip0_pct']-100*7862/11266)<.005
    results=[]
    draws={}
    for kind in ('systematic','random'):
        for flow in (.05,.10):
            for temp in (.3,.5):
                rng=np.random.default_rng(SEED)
                stats_by_side={'lo':[],'hi':[]}
                for rep in range(DRAWS):
                    vals,net=measure(disturb(q,slope,rng,kind,site,inv,n_unique,flow,temp))
                    for side in stats_by_side:
                        stats_by_side[side].append({**vals,**standby(net,side)})
                for side,table in stats_by_side.items():
                    frame=pd.DataFrame(table)
                    draws[f'{kind}_{flow}_{temp}_{side}']=frame.to_numpy()
                    for col,v in frame.items():
                        lo,med,hi=np.percentile(v,[2.5,50,97.5])
                        results.append(dict(error=kind,flow_fraction=flow,deltaT_K=temp,standby=side,
                            draws=DRAWS,metric=col,nominal=nominal[col],q025=lo,median=med,q975=hi,
                            positive_fraction=(v>0).mean(),minimum=v.min(),maximum=v.max()))
                print(kind,flow,temp,'complete',flush=True)
    pd.DataFrame(results).to_csv(R/'sprint3_uncertainty.csv',index=False)
    np.savez_compressed(W/'mc.npz',columns=np.array(frame.columns),**draws)

