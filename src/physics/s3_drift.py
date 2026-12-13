"""Worst-envelope deployment sensitivity. Recompute test features, labels, calibration.
The training population stays unchanged. Draw 0 is an exact replay check."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from concurrent.futures import ThreadPoolExecutor
from src.models.s3_strict import W,PG,GB,split_k,inputs
from src.models.protocol import R,load,folds,responses
from src.models.dynamics import latent,compose
from src.data.download_and_audit import read_season
from src.physics.s3_mc import SEED

def slope_matrix(d):
    mat=np.empty((len(d),140))
    for (s,w),a in d.groupby(['site','season']):
        raw=read_season(s,w)
        idx=raw.index.get_indexer(a.start)[:,None]+np.arange(-120,20)
        mat[a.index]=(raw.indoor_massflow*raw.Cp_supply).to_numpy()[idx]/1000
    assert np.isfinite(mat).all()
    return mat

def forest(x,y,seed):
    mean,sd=y.mean(0),y.std(0).clip(.001)
    model=ExtraTreesRegressor(n_estimators=72,min_samples_leaf=6,max_features=.5,
                     max_depth=17,n_jobs=1,random_state=seed).fit(x,(y-mean)/sd)
    return lambda v:model.predict(v)*sd+mean

def one(fold,d,X,y,prior,z,slope,draw):
    key,scheme,tr,te=fold
    with np.load(W/f'fit_{key}.npz') as npz:
        tau=int(npz['tau'])
        prefix='K20_' if scheme=='LOSO' else ''
        pgref=npz[prefix+PG][:,:2]
        gbref=npz[prefix+GB][:,:2]
    x=X.to_numpy()
    train=x[tr]
    L=latent(d,z,tau)
    rated=d.rated_aux_kW.to_numpy()
    response=np.column_stack([L['aux'][tr]/rated[tr,None],L['fan'][tr],L['peak'][tr]/rated[tr],y[tr,3:]])
    hp=forest(train,L['hp'][tr],730)
    strip=forest(train,response,731)
    gb=[HistGradientBoostingRegressor(max_iter=140,learning_rate=.065,max_leaf_nodes=23,
         min_samples_leaf=25,l2_regularization=1,early_stopping=False,random_state=730).fit(train,y[tr,j])
         for j in [0,1]]
    site=d.site.to_numpy()[te]
    q=z[te,:140,0]
    bidx=110-d.ref_age_s.to_numpy()[te,None]//30+np.arange(10)
    keep=np.arange(len(te))
    if scheme=='LOSO':
        keep=np.where(np.isin(te,split_k(d,te,20)[1]))[0]
    rows=[]
    for offset in range(0,len(draw),8):
        chunk=draw[offset:offset+8]
        B=len(chunk)
        a=chunk[:,0,site,None]
        t=chunk[:,1,site,None]
        measured=(q+t*slope[te])*(1+a)
        base=np.median(np.take_along_axis(measured,bidx[None],axis=2),axis=2)
        if offset==0:
            base[0]=L["base"][te]
        v=np.tile(x[te],(B,1))
        v[:,X.columns.get_loc('pre_kW')]=base.ravel()
        for n in (4,20,120):
            part=measured[:,:,120-n:120]
            v[:,X.columns.get_loc(f'sens_avg{n}')]=part.mean(2).ravel()
            v[:,X.columns.get_loc(f'sens_sd{n}')]=part.std(2).ravel()
        if offset==0:
            v[:len(te)]=x[te]
        post=measured[:,:,120:]
        target=np.stack([post.sum(2),np.maximum(0,base[:,:,None]-post).sum(2)],axis=2)*30
        p=np.stack([m.predict(v) for m in gb],1).reshape(B,len(te),2)
        u=strip(v)
        h=hp(v).reshape(B,len(te),20)
        aux=(u[:,:20]*np.tile(rated[te],B)[:,None]).reshape(h.shape)
        fan=u[:,20:40].reshape(h.shape)
        def synthesise():
            parts=dict(hp=h.reshape(-1,20),aux=aux.reshape(-1,20),fan=fan.reshape(-1,20),
                       peak=np.zeros(len(v)),recovery=np.zeros((len(v),2)),base=base.ravel())
            return compose(parts,np.tile(rated[te],B),np.tile(prior[te],(B,1)),tau)[0][:,:2].reshape(p.shape)
        initial=synthesise()
        if scheme=='LOSO':
            p+=.8*(target[:,:20]-p[:,:20]).mean(1,keepdims=True)
            actual=L['hp'][te[:20]]+post[:,:20]-q[:20,120:]-(base[:,:20,None]-L['base'][te[:20],None])
            h+=.8*(actual-h[:,:20]).mean(1,keepdims=True)
            aux+=.8*(L['aux'][te[:20]]-aux[:,:20]).mean(1,keepdims=True)
            fan+=.8*(L['fan'][te[:20]]-fan[:,:20]).mean(1,keepdims=True)
            final=synthesise()
        else:
            final=initial
        p[:,:,1]=p[:,:,1].clip(0)
        if offset==0:
            np.testing.assert_allclose(final[0],pgref,atol=.01)
            np.testing.assert_allclose(p[0],gbref,atol=.01)
        rows.append(np.stack([abs(f[:,keep]-target[:,keep]).sum(1) for f in [initial,final,p]],1))
    print('drift',key,len(keep),flush=True)
    return scheme,np.concatenate(rows),len(keep)

def deployment():
    d,z=load()
    X,s=inputs(d,z)
    slope=slope_matrix(d)
    rng=np.random.default_rng(SEED)
    draw=rng.uniform(-1,1,(201,2,13))*np.array([.1,.5])[None,:,None]
    draw[0]=0
    y=responses(d)
    cases=[f for f in folds(d) if f[1]!='S1_to_S2_paired']
    with ThreadPoolExecutor(3) as pool:
        scores=list(pool.map(lambda f:one(f,d,X,y,s[:,:,-1],z,slope,draw),cases))
    rows=[]
    for scheme in ('LOSO','S1_to_S2'):
        sub=[(scores,n) for k,scores,n in scores if k==scheme]
        a=sum(x for x,n in sub)/sum(n for x,n in sub)
        for j,target in enumerate(['del10_kJ','deficit_kJ']):
            for name,v in [('PG',a[:,1,j]),('GBDT',a[:,2,j]),('gain_vs_GBDT',a[:,2,j]-a[:,1,j]),
                           ('gain_calibration',a[:,0,j]-a[:,1,j])]:
                if scheme!='LOSO' and name=='gain_calibration': continue
                lo,med,hi=np.percentile(v[1:],[2.5,50,97.5])
                rows.append(dict(scheme='FewShot' if scheme=='LOSO' else scheme,target=target,
                      quantity=name,draws=len(v)-1,nominal=v[0],lo=lo,median=med,hi=hi,
                      positive_fraction=(v[1:]>0).mean()))
    pd.DataFrame(rows).to_csv(R/'sprint3_deployment_drift.csv',index=False)

