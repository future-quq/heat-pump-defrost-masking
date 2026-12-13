"""Read-only interface to the Sprint 1 cohort. All indices refer to frozen row order."""
from pathlib import Path
import os,hashlib,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.baselines.physical_baselines import splits
D=ROOT/'data/processed'
R=ROOT/'results'
from src.paths import CACHE_ROOT
WORK=CACHE_ROOT/'sprint2'
WORK.mkdir(exist_ok=True,parents=True)
MODELS=['Fixed-Derate','Reverse-Step','Physics-RC','Ridge-GAM','GBDT-Direct','Seq-NN-Direct','PG-Decomp']
ABL=['NoDecomp','NoBoundsCoupling','InstantOnly','NoPsychro']
TARGETS=['del10_kJ','deficit_kJ','aux_peak_def_kW','rec_s']
def check_frozen():
    if (ROOT/'SHA256SUMS_RELEASE').exists():
        raise RuntimeError('This operation needs local tensors. See REPRODUCIBILITY.md and reproduce.py.')
    for line in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest,file=line.split('  ')
        with (ROOT/file).open('rb') as fp:
            assert hashlib.file_digest(fp,'sha256').hexdigest()==digest,file

def load():
    check_frozen()
    d=pd.read_csv(D/'defrost_events.csv',parse_dates=['start','end'])
    spec=pd.read_csv(R/'site_audit.csv').set_index('site')
    d['nominal_cooling_kBtuh']=d.site.map(spec.nominal_cooling_kBtuh)
    with np.load(D/'event_windows.npz') as pack:
        assert np.array_equal(pack['event_id'],d.event_id)
        assert np.array_equal(pack['time_s'],np.arange(-3600,1201,30))
        return d,pack['values'].astype(float)

def folds(d):
    for scheme,key,tr,te in splits(d):
        yield key,scheme,tr.index.to_numpy(),te.sort_values('start').index.to_numpy()
    paired=d.loc[d.season==2,'site'].unique()
    yield 'matched','S1_to_S2_paired',d.index[(d.season==1)&d.site.isin(paired)].to_numpy(),d.index[d.season==2].to_numpy()

def early(d,indices):
    cal=indices[:20]
    cutoff=d.start.iloc[cal].max()+pd.Timedelta(minutes=80)
    test=indices[d.start.iloc[indices].to_numpy()>cutoff.to_datetime64()]
    assert len(cal)==20 and len(test)>0
    return cal,test

def responses(d):
    y=d[TARGETS].to_numpy(copy=True)
    # Auxiliary labels for recovery rank and classification. A censored case has not
    # reached the two-reading criterion by 600 s from onset.
    y[:,3]=np.where(d.censored==1,np.maximum(0,d.observable_rec_s),y[:,3])
    return np.column_stack((y,(d.rec_onset_s<=600).astype(float)))

STATIC=['rated_aux_kW','stages','nominal_cooling_kBtuh']
WEATHER=['dew_C','dew_spread_K','humidity_ratio_kgkg']
PAST=['pre_kW','ref_age_s','p_odu_pre_kW','prev_start_gap_s','since_exit_s','heat_60_s','heat_since_s',
      'outdoor_C','rh_fraction']
def features(d,z):
    # Do not use whole-season standby calibration, site ID, or output-derived groups.
    seq=z[:,:121,[0,3,4,5,6,7,9]].copy()
    seq=np.dstack([seq,np.maximum(seq[:,:,6]-seq[:,:,1],0)])
    names=['sens','fan','system','odu','dry','rh','indoor','strip_proxy']
    vals={k:d[k].to_numpy() for k in STATIC+PAST+WEATHER}
    for j,name in enumerate(names):
        s=seq[:,:,j]
        vals[name+'_0']=s[:,-1]
        for n in (4,20,120):
            v=s[:,-n-1:-1]
            vals[f'{name}_avg{n}']=v.mean(1)
            vals[f'{name}_sd{n}']=v.std(1)
            vals[f'{name}_change{n}']=s[:,-1]-v[:,0]
    X=pd.DataFrame(vals).fillna(-1)
    return X,seq

def prepare():
    d,z=load()
    X,s=features(d,z)
    pd.DataFrame({'feature':X.columns,'latest_s':[None if c in STATIC else
                 (0 if ('change' in c or c.endswith('_0')) else -30) for c in X]}).to_csv(R/'sprint2_features.csv',index=False)
    arrays={'x':X.to_numpy('float32'),'s':s.astype('float32'),'y':responses(d).astype('float32')}
    for key,_,tr,te in folds(d):
        arrays[key+'_train']=tr
        arrays[key+'_test']=te
    np.savez(WORK/'cnn_inputs.npz',**arrays)

if __name__=='__main__':
    prepare()
