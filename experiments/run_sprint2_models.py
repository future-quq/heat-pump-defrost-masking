"""Run with --train to refresh all folds, --cnn for local torch inference/training."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key]='1'
from pathlib import Path
import sys,subprocess,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
from src.models.protocol import (MODELS,ABL,R,ROOT,WORK,load,features,responses,folds,early,prepare)
from src.physics.mechanism_audit import estimate
from src.models.dynamics import pg,physical,direct,latent,valid,calibrate

def fit_one(fold,d,X,y,s,z,steps):
    key,scheme,tr,te=fold
    x=X.to_numpy()
    tsteps=steps[steps.row.isin(tr)]
    tau=estimate(tsteps)
    L=latent(d,z,tau)
    prior=s[:,:120,-1]
    info=dict(fold=key,scheme=scheme,n_train=len(tr),n_test=len(te),tau=tau,
              n_steps=len(tsteps),n_cal=0,n_purge=0)
    if scheme=='LOSO':
        cal,test=early(d,te)
        info.update(n_cal=len(cal),n_purge=len(te)-len(test)-len(cal),
                    cal_last=str(d.start.iloc[cal].max()),test_first=str(d.start.iloc[test].min()))
    forecasts=physical(d.iloc[tr],d.iloc[te],y[tr],tau)
    for name in ('GBDT-Direct','Ridge-GAM','NoDecomp'):
        forecasts[name]=direct(name,x[tr],y[tr],x[te])
    with np.load(WORK/f'cnn_{key}.npz') as cnn:
        assert np.array_equal(te,cnn['test']) and np.array_equal(tr,cnn['train'])
        forecasts['Seq-NN-Direct']=cnn['pred'].astype(float)
    packed={'idx':te}
    for model in MODELS+ABL:
        bundle=None
        pred=forecasts.get(model)
        if pred is None:
            pred,bundle=pg(X,y,tr,te,L,prior,tau,model)
        packed[model]=valid(pred)
        if model=='PG-Decomp':
            for k,v in bundle[0].items():
                packed['pg_'+k]=v
            for k in ('base','hp','fan','aux','storage'):
                packed['true_'+k]=L[k][te]
        if scheme=='LOSO':
            keep=np.flatnonzero(np.isin(te,test))
            packed['few_idx']=te[keep]
            adj,extra=calibrate(pred,y[te],bundle,{k:v[te] for k,v in L.items()},np.arange(20),
                                d.rated_aux_kW.to_numpy()[te],tau)
            packed['few_'+model]=valid(adj)[keep]
            if model=='PG-Decomp':
                for k,v in extra.items():
                    packed['few_pg_'+k]=v[keep]
    np.savez(WORK/f'models_{key}.npz',**packed)
    print(key,len(te),'tau',tau,flush=True)
    return info

def train():
    d,z=load()
    X,s=features(d,z)
    y=responses(d)
    steps=pd.read_csv(R/'sprint2_steps.csv')
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(lambda f:fit_one(f,d,X,y,s,z,steps),list(folds(d))))
    pd.DataFrame(rows).to_csv(R/'sprint2_folds.csv',index=False)

if __name__=='__main__':
    if (Path(__file__).resolve().parents[1]/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    p=argparse.ArgumentParser()
    p.add_argument('--train',action='store_true')
    p.add_argument('--cnn',action='store_true')
    p.add_argument('--only-fit',action='store_true')
    args=p.parse_args()
    if args.cnn:
        prepare()
        subprocess.run([os.getenv('HP_TORCH_PY') or sys.executable,
                        str(ROOT/'src/models/seq_cnn.py')],check=True)
    if args.train or args.cnn or args.only_fit:
        train()
    if not args.only_fit:
        from src.models.evaluation import evaluate
        evaluate()
