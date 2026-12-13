"""Frozen v1. All timestamps are labels on the DOE 30-second grid."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.data.download_and_audit import ROOT, RES, SPEC, SECOND, read_season
import numpy as np
import pandas as pd
from CoolProp.HumidAirProp import HAPropsSI

OUT=ROOT/'data/processed'
DT=30
OFFSETS=np.arange(-120,41)
CHANNELS=['q_del_kW','p_aux_kW','q_hp_kW','p_blower_kW','p_system_kW','p_odu_kW',
          'outdoor_C','rh_fraction','mode','p_indoor_kW']
def air(temp_c,rh,pressure):
    args=('T',temp_c+273.15,'P',pressure,'R',rh)
    dew=HAPropsSI('D',*args)-273.15
    return dew,temp_c-dew,HAPropsSI('W',*args)

def aux(indoor,blower,standby):
    return np.maximum(0,indoor-blower-standby)

def energy(kW):
    return float(np.sum(kW)*DT)

def runs(mode):
    """Half-open intervals. Bridge at most two valid non-6 samples, never NaNs."""
    ix=np.flatnonzero(mode==6)
    if not len(ix):
        return
    start=last=ix[0]
    for i in ix[1:]:
        if i-last>3 or (i-last>1 and not np.isfinite(mode[last+1:i]).all()):
            yield start,last+1
            start=i
        last=i
    yield start,last+1

def complete(x,i):
    return i>=120 and i+40<len(x) and np.isfinite(x[i-120:i+41]).all()

def recovery(q,baseline,end):
    # First pair of consecutive qualifying labels after exit. Right censor at +20 min.
    good=q[end:]>=.9*baseline
    hits=np.flatnonzero(good[:-1]&good[1:])
    return int(hits[0]*DT) if len(hits) else np.nan

def steady(q,m):
    """Only information strictly before onset. Trailing 5 min, last endpoint <=30 min old."""
    v=np.lib.stride_tricks.sliding_window_view(q[-70:],10)
    u=np.lib.stride_tricks.sliding_window_view(m[-70:],10)
    mask=(u==3).all(1)&(v>0).all(1)&(v.std(1)<=.15*v.mean(1))
    ok=np.flatnonzero(mask)
    if not len(ok):
        return None
    return np.median(v[ok[-1]]),60-ok[-1]

def extract(a,meta,season):
    site=int(meta.site)
    gas=site==3
    height,rated,stages,_=SPEC[site]
    pressure=101325*(1-2.25577e-5*height*.3048)**5.25588
    m=a.operating_mode.to_numpy()
    ind=a.power_indoor_total.to_numpy()
    fan=a.power_blower.to_numpy()
    q=a.capacity_sens.to_numpy()/1000
    p=aux(ind,fan,meta.standby_median_kW) if not gas else np.zeros_like(q)
    od=a.power_total.to_numpy()
    sys_power=a.power_system_tot.to_numpy()
    x=np.column_stack([q,p,q-p,fan,sys_power,od,a.DB_outdoor,a.RH_outdoor,m,ind])
    # All secondary statistics use the aligned raw grid. No forward fill.
    events=[]
    tensors=[]
    log=[]
    prev=None
    for i,j in runs(m):
        n=j-i
        active=int((m[i:j]==6).sum())
        stamp=a.index[i]
        key=f'{site:02d}_{stamp:%Y%m%dT%H%M%S}'
        entry=dict(event_id=key,site=site,season=season,start=stamp,span_s=n*DT,active_s=active*DT)
        log.append(entry)
        if active<3:
            entry['reason']='short'
            continue
        previous=prev
        prev=(i,j)
        if n>40 or i<120 or i+40>=len(a):
            entry['reason']='truncated'
            continue
        if not complete(x,i):
            entry['reason']='missing'
            continue
        w=x[i-120:i+41]
        if np.any(m[j:i+41]==6):
            entry['reason']='new_defrost'
            continue
        if (not np.isin(w[:,8],[1,2,3,4,5,6]).all() or (w[:,4]<0).any()
                or (w[:,3]<0).any() or (w[:,9]<0).any() or (abs(w[:,0])>60).any()):
            entry['reason']='invalid_signal'
            continue
        pre=steady(q[i-120:i],m[i-120:i])
        if pre is None:
            entry['reason']='no_stable_pre'
            continue
        base,age=pre
        if base < .1:
            entry['reason']='near_zero_reference'
            continue
        history=slice(i-120,i)
        ref=slice(i-age-10,i-age)
        t,rh=np.median(w[:120,6:8],axis=0)
        dew,spread,moist=air(t,rh,pressure)
        z=slice(i,i+20)
        d=slice(i,j)
        tau=recovery(q[i:i+41],base,n)
        valid_prev=previous is not None and np.isfinite(m[previous[0]:i]).all()
        total=energy(sys_power[d])
        if total<=0:
            entry['reason']='zero_input'
            continue
        e=dict(event_id=key,site=site,season=season,start=stamp,end=a.index[j],
               duration_s=n*DT,active_s=active*DT,pre_kW=base,ref_age_s=age*DT,
               nrel_ss_fraction=float(a.steady_state_heating.iloc[ref].mean()),
               outdoor_C=t,rh_fraction=rh,pressure_Pa=pressure,dew_C=dew,
               dew_spread_K=spread,humidity_ratio_kgkg=moist,
               p_odu_pre_kW=np.median(od[ref]),
               p_compressor_proxy_kW=np.median(od[ref]),
               prev_start_gap_s=(i-previous[0])*DT if valid_prev else np.nan,
               since_exit_s=(i-previous[1])*DT if valid_prev else np.nan,
               heat_60_s=np.isin(m[history],[3,5]).sum()*DT,
               heat_since_s=np.isin(m[previous[1]:i],[3,5]).sum()*DT if valid_prev else np.nan,
               rated_aux_kW=rated,stages=stages,
               del10_kJ=energy(q[z]),deficit_kJ=energy(np.maximum(0,base-q[z])),
               net_gap10_kJ=base*600-energy(q[z]),neg10_s=(q[z]<0).sum()*DT,
               neg_s=(q[d]<0).sum()*DT,del_def_kW=np.mean(q[d]),
               rec_s=tau,rec_onset_s=tau+n*DT,censored=int(np.isnan(tau)),
               observable_rec_s=(40-n)*DT,sys_def_kJ=total,
               indoor_below_fan_frac=np.mean(ind[d]+.05<fan[d]))
        if not gas:
            e.update(hp_def_kW=np.mean(q[d]-p[d]),aux_def_kW=np.mean(p[d]),
                     hp_neg_s=((q[d]-p[d])<0).sum()*DT,aux_peak_kW=p[z].max(),
                     aux_peak_def_kW=p[d].max(),aux_def_kJ=energy(p[d]),
                     aux_share=energy(p[d])/total,
                     aux_def_lo_kW=aux(ind[d],fan[d],meta.standby_hi_kW).mean(),
                     aux_def_hi_kW=aux(ind[d],fan[d],meta.standby_lo_kW).mean())
        entry['reason']='gas_separate' if gas else 'included'
        events.append(e)
        if not gas:
            tensors.append(w.astype('float32'))
    return events,tensors,log


def main():
    audit=pd.read_csv(RES/'site_audit.csv')
    events,gas,windows,trace=[],[],[],[]
    flagged,flagged_z,gas_z=[],[],[]
    for idx,r in audit.iterrows():
        if r.status!='ok':
            continue
        for season in ([1,2] if r.site in SECOND else [1]):
            a=read_season(r.site,season)
            e,z,l=extract(a,r,season)
            print(r.site,season,len(e),flush=True)
            if r.eligibility=='gas':
                for record in e:
                    pos=a.index.get_loc(record['start'])
                    sample=a.iloc[pos-120:pos+41]
                    gas_z.append(sample[['capacity_sens','power_blower','power_system_tot','power_total',
                                         'DB_outdoor','RH_outdoor','operating_mode','power_indoor_total']].to_numpy('float32'))
            if r.eligibility=='meter_review':
                flagged.extend(e)
                flagged_z.extend(z)
                for record in l:
                    if record['reason']=='included':
                        record['reason']='meter_review'
                z=[]
            else:
                (gas if r.site==3 else events).extend(e)
                windows.extend(z)
            trace.extend(l)
            audit.loc[idx,f's{season}_valid']=len(e)
            audit.loc[idx,f's{season}_included']=len(z)
    log=pd.DataFrame(trace)
    log.to_csv(RES/'candidate_log.csv',index=False)
    log.groupby(['site','season','reason']).size().unstack(fill_value=0).to_csv(RES/'attrition.csv')
    pd.DataFrame(gas).to_csv(OUT/'gas_reference.csv',index=False)
    if gas_z:
        np.savez_compressed(OUT/'gas_reference.npz',event_id=np.array([r['event_id'] for r in gas]),
                            time_s=OFFSETS*DT,channels=np.array(['q_del_W',*CHANNELS[3:]]),values=np.stack(gas_z))
    if flagged:
        pd.DataFrame(flagged).to_csv(OUT/'meter_review.csv',index=False)
        np.savez_compressed(OUT/'meter_review.npz',event_id=np.array([r['event_id'] for r in flagged]),
                            time_s=OFFSETS*DT,channels=np.array(CHANNELS),values=np.stack(flagged_z))
    df=pd.DataFrame(events)
    site_med=df.groupby('site').aux_def_kW.median()
    group=pd.Series(np.select([site_med<=1,site_med>=3],['low','high'],default='middle'),index=site_med.index)
    audit['median_aux_def_kW']=audit.site.map(site_med)
    audit['compensation']=audit.site.map(group)
    audit['included']=audit[['s1_included','s2_included']].sum(axis=1,min_count=1)
    audit.to_csv(RES/'site_audit.csv',index=False)
    df['compensation']=df.site.map(group)
    df.to_csv(OUT/'defrost_events.csv',index=False)
    np.savez_compressed(OUT/'event_windows.npz',event_id=np.array(df.event_id.tolist()),
                        time_s=OFFSETS*DT,channels=np.array(CHANNELS),values=np.stack(windows))
    cols=['duration_s','del_def_kW','hp_def_kW','aux_def_kW','neg_s','hp_neg_s','deficit_kJ',
          'rec_s','rec_onset_s','del10_kJ','aux_share','aux_peak_kW','pre_kW','outdoor_C','rh_fraction']
    for field in ['site','compensation']:
        g=df.groupby(field)
        summary=g[cols].median().join(g.size().rename('n')).join(g.censored.mean().rename('censor_fraction'))
        summary.to_csv(RES/f'{field}_medians.csv')
        print(summary.round(3).to_string())
    df.groupby('site')[cols].median().groupby(group.rename('compensation')).median().to_csv(RES/'equal_site_medians.csv')

if __name__=='__main__':
    if (ROOT/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    main()


