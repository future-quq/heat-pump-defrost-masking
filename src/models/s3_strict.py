"""Sprint 3. Only the 120 strictly preceding grid points may reach the predictors."""
from pathlib import Path
import os,sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import pandas as pd
from src.models.protocol import ROOT,R,STATIC,PAST,WEATHER,MODELS,load,folds,responses
from src.paths import S3_CACHE as W
W.mkdir(exist_ok=True,parents=True)
KS=(0,5,10,20,40,80)
PG='PG-Decomp'
GB='GBDT-Direct'
NN='Seq-NN-Direct'
DUR='PG-Duration'
BIAS='GBDT + Site-Bias-Offset'
PBIAS='PG + Site-Bias-Offset'
CURVES=['Fixed-Derate',GB,BIAS,PG,PBIAS,'Fixed uncalibrated']
def locked():
    if (ROOT/'SHA256SUMS_RELEASE').exists():
        raise RuntimeError('This operation needs local tensors. See REPRODUCIBILITY.md and reproduce.py.')
    for line in (ROOT/'SHA256SUMS_SPRINT2').read_text().splitlines():
        digest,file=line.split('  ')
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest,file

def inputs(d,z):
    s=z[:,:120,[0,3,4,5,6,7,9]].copy()
    s=np.dstack([s,np.maximum(s[:,:,6]-s[:,:,1],0)])
    vals={k:d[k].to_numpy() for k in STATIC+PAST+WEATHER}
    for j,k in enumerate(['sens','fan','system','odu','dry','rh','indoor','strip_proxy']):
        for n in (4,20,120):
            vals[f'{k}_avg{n}']=s[:,-n:,j].mean(1)
            vals[f'{k}_sd{n}']=s[:,-n:,j].std(1)
    return pd.DataFrame(vals).fillna(-1),s

def split_k(d,ix,k):
    assert d.start.iloc[ix].is_monotonic_increasing
    if not k:
        return ix[:0],ix
    assert len(ix)>k
    cutoff=d.start.iloc[ix[k-1]]+pd.Timedelta(minutes=80)
    return ix[:k],ix[d.start.iloc[ix].to_numpy()>cutoff.to_datetime64()]

def prepare():
    locked()
    d,z=load()
    X,s=inputs(d,z)
    pd.DataFrame({'feature':X.columns,'latest_s':[np.nan if k in STATIC else -30 for k in X]}).to_csv(R/'sprint3_features.csv',index=False)
    arrays={'x':X.to_numpy('float32'),'s':s.astype('float32'),'y':responses(d).astype('float32')}
    for key,_,tr,te in folds(d):
        arrays[key+'_train']=tr
        arrays[key+'_test']=te
    np.savez(W/'cnn_inputs.npz',**arrays)

if __name__=='__main__':
    prepare()

