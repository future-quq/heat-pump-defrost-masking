"""Fold-specific strict training and time-isolated calibration."""
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor
from src.models.s3_strict import W,KS,PG,GB,NN,DUR,BIAS,PBIAS,CURVES,inputs,split_k
from src.models.protocol import R,MODELS,load,folds,responses
from src.models.dynamics import pg,physical,direct,latent,valid,calibrate
from src.physics.mechanism_audit import estimate

def duration_feature(x,groups,duration,tr,te):
    # No measured duration enters the added feature, even for the training rows.
    pred=np.full(len(x),np.nan)
    def learn(a,b):
        model=ExtraTreesRegressor(n_estimators=60,min_samples_leaf=8,max_features=.6,
                                  max_depth=15,n_jobs=1,random_state=3301)
        pred[b]=model.fit(x[a],duration[a]).predict(x[b])
    for i,j in GroupKFold(4).split(x[tr],groups=groups[tr]):
        learn(tr[i],tr[j])
    learn(tr,te)
    return pred

def fit_one(fold,d,X,y,s,z,steps):
    key,scheme,tr,te=fold
    tau=estimate(steps[steps.row.isin(tr)])
    L=latent(d,z,tau)
    x=X.to_numpy()
    prior=s[:,:,-1]
    sub=d.iloc[te]
    predictions=physical(d.iloc[tr],sub[['pre_kW','rated_aux_kW','stages']],y[tr],tau)
    for name in ('Ridge-GAM',GB):
        predictions[name]=direct(name,x[tr],y[tr],x[te])
    with np.load(W/f'cnn_{key}.npz') as cnn:
        assert np.array_equal(te,cnn['test']) and np.array_equal(tr,cnn['train'])
        predictions[NN]=cnn['pred'].astype(float)
    dt=duration_feature(x,d.site.to_numpy(),d.duration_s.to_numpy(),tr,te)
    bundles={k:None for k in MODELS}
    predictions[PG],bundles[PG]=pg(X,y,tr,te,L,prior,tau,PG)
    predictions[DUR],bundles[DUR]=pg(X.assign(pred_duration_s=dt),y,tr,te,L,prior,tau,PG)
    packed={'idx':te,'duration':dt[te],'tau':tau,'train':tr}
    for name,p in predictions.items():
        packed[name]=valid(p)
        if bundles[name] is not None:
            for k in ['q','aux','excess']:
                packed[name+'_'+k]=bundles[name][0][k]
    if scheme=='LOSO':
        for K in KS:
            cal,test=split_k(d,te,K)
            loc=np.flatnonzero(np.isin(te,test))
            packed[f'test{K}']=test
            for name in MODELS+[DUR,PBIAS]:
                if K!=20 and name not in ['Fixed-Derate',GB,PG,PBIAS]:
                    continue
                p=predictions[PG if name==PBIAS else name]
                bundle=bundles.get(name)
                if K:
                    adj,ext=calibrate(p,y[te],bundle,{k:v[te] for k,v in L.items()},np.arange(K),
                                      sub.rated_aux_kW.to_numpy(),tau)
                else:
                    adj,ext=p,None
                packed[f'K{K}_'+name]=valid(adj)
                if ext is not None:
                    for k in ['q','aux','excess']:
                        packed[f'K{K}_'+name+'_'+k]=ext[k]
    np.savez_compressed(W/f'fit_{key}.npz',**packed)
    print(key,len(te),tau,flush=True)

def train():
    d,z=load()
    X,s=inputs(d,z)
    y=responses(d)
    steps=pd.read_csv(R/'sprint2_steps.csv')
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda f:fit_one(f,d,X,y,s,z,steps),list(folds(d))))
