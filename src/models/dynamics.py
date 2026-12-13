"""Forecasting models. Future arrays are used exclusively to construct supervised labels."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.linear_model import Ridge
from src.baselines import physical_baselines as old
from src.physics.mechanism_audit import lag
from src.models.protocol import STATIC,WEATHER

def trees(x,y,test,seed=730):
    model=ExtraTreesRegressor(n_estimators=72,min_samples_leaf=6,max_features=.5,
            max_depth=17,n_jobs=2,random_state=seed)
    mean=y.mean(0)
    sd=y.std(0).clip(.001)
    target=(y-mean)/sd
    if y.shape[1]==1:
        target=target.ravel()
    return model.fit(x,target).predict(test).reshape(len(test),-1)*sd+mean

def direct(model,x,y,test):
    if model=='GBDT-Direct':
        return np.column_stack([HistGradientBoostingRegressor(max_iter=140,learning_rate=.065,
            max_leaf_nodes=23,min_samples_leaf=25,l2_regularization=1,early_stopping=False,
            random_state=730).fit(x,v).predict(test) for v in y.T])
    if model=='Ridge-GAM':
        gam=make_pipeline(SplineTransformer(n_knots=5,degree=2,include_bias=False,extrapolation='constant'),
                          StandardScaler(),Ridge(alpha=300))
        return gam.fit(x,y).predict(test)
    return trees(x,y,test)

def physical(train,test,y,tau):
    par=old.fit(train)
    predictions={}
    for key,name in [('fixed','Fixed-Derate'),('reverse_step','Reverse-Step')]:
        a=old.predict(test[old.FEATURES],par,key).to_numpy()
        predictions[name]=np.column_stack([a,np.full(len(test),np.median(y[:,3])),
                                         np.full(len(test),y[:,4].mean())])
    # RC: first-order relaxation of the HP air-side contribution, separately lagged strips.
    b=test.pre_kW.to_numpy()
    peak=predictions['Reverse-Step'][:,2]
    t=np.arange(40)*30+15
    cooling=t<par['duration_s']
    aux=peak[:,None]*cooling
    released,_=lag(np.column_stack([np.zeros(len(test)),aux]),tau)
    command=np.where(cooling,-b[:,None]*par['reverse_ratio'],b[:,None])
    # A first-order approach from -ratio to 90% of the baseline.
    rc=max(30,par['ramp_s']*.9/np.log(10*(1+par['reverse_ratio'])))
    hp,_=lag(np.column_stack([np.repeat(b[:,None],1,axis=1),command]),rc)
    q=hp[:,1:]+released[:,1:]
    rec=np.full(len(b),1200.)
    for i in range(38,-1,-1):
        if not cooling[i]:
            rec[(q[:,i:i+2]>=.9*b[:,None]).all(1)]=max(0,i*30-par['duration_s'])
    predictions['Physics-RC']=np.column_stack([q[:,:20].sum(1)*30,
        np.maximum(0,b[:,None]-q[:,:20]).sum(1)*30,peak,rec,
        1/(1+np.exp((rec+par['duration_s']-600)/100))])
    return predictions

def latent(d,z,tau):
    aux=z[:,:,1]
    emitted,du=lag(aux,tau)
    s=slice(120,140)
    fan=z[:,s,3]
    hp=z[:,s,0]-fan-emitted[:,s]-d.pre_kW.to_numpy()[:,None]
    return dict(hp=hp,fan=fan,aux=aux[:,s],storage=du[:,s],
                peak=d.aux_peak_def_kW.to_numpy(),base=d.pre_kW.to_numpy())

def compose(parts,rated,prior,tau):
    """Hard interval bounds; fan already removed from HP. Preserve positive-part deficit."""
    a=np.clip(parts['aux'],0,rated[:,None])
    peak=np.clip(parts['peak'],0,rated)
    fan=np.maximum(0,parts['fan'])
    emit,du=lag(np.column_stack([np.clip(prior,0,rated[:,None]),a]),tau)
    b=parts['base'][:,None]
    q=b+parts['hp']+fan+emit[:,-20:]
    net=q.sum(1)*30
    gap=np.maximum(0,b-q).sum(1)*30
    extras=dict(base=parts['base'],hp=parts['hp'],aux=a,fan=fan,storage=du[:,-20:],
                q=q,excess=np.maximum(0,q-b).sum(1)*30)
    return np.column_stack([net,gap,peak,parts['recovery']]),extras

def pg(X,y,tr,te,L,prior,tau,variant):
    cols=list(X.columns)
    if variant=='InstantOnly':
        cols=STATIC+[k for k in cols if k.endswith('_0')]
    if variant=='NoPsychro':
        cols=[k for k in cols if k not in WEATHER]
    x=X[cols].to_numpy()
    rated=X.rated_aux_kW.to_numpy()
    normalized=L['aux'][tr]/rated[tr,None]
    response=np.column_stack([normalized,L['fan'][tr],L['peak'][tr]/rated[tr],y[tr,3:]])
    if variant=='NoBoundsCoupling':
        # Shared auxiliary supervision, but unconstrained output heads replace physical synthesis.
        both=np.column_stack([L['hp'][tr],response,y[tr,:2]])
        raw=trees(x[tr],both,x[te])
        return np.column_stack([raw[:,-2:],raw[:,60]*rated[te],raw[:,61:63]]),None
    hp=trees(x[tr],L['hp'][tr],x[te])
    a=trees(x[tr],response,x[te],731)
    base=X.pre_kW.to_numpy()[te]
    pre=prior[te]
    if variant=='InstantOnly':
        base=trees(x[tr],L['base'][tr,None],x[te])[:,0]
        pre=np.zeros((len(te),1))
    parts=dict(hp=hp,aux=a[:,:20]*rated[te,None],fan=a[:,20:40],peak=a[:,40]*rated[te],
               base=base,recovery=a[:,41:])
    pred,extra=compose(parts,rated[te],pre,tau)
    return pred,(extra,parts,pre)

def calibrate(pred,truth,parts,L,cal,rated,tau):
    """20 earlier observations only. Same shrinkage ratio for all estimators."""
    def offset(actual,forecast):
        return .8*np.mean(actual[cal]-forecast[cal],axis=0)
    adjusted=pred+offset(truth,pred)
    if parts is None:
        return adjusted,None
    _,raw,pre=parts
    p={k:v.copy() for k,v in raw.items()}
    for k in ('hp','fan','aux','peak'):
        p[k]+=offset(L[k],p[k])
    p['recovery']=adjusted[:,3:]
    return compose(p,rated,pre,tau)

def valid(pred):
    a=pred.copy()
    a[:,1:4]=np.maximum(0,a[:,1:4])
    a[:,4]=a[:,4].clip(0,1)
    assert np.isfinite(a).all()
    return a

