"""Sensitivity only: drop the complete zero bin and all features depending on it."""
from run_sprint2_models import *
from src.models.evaluation import gather
from src.models.protocol import TARGETS

def one(fold,d,X,y,z,prior,steps):
    key,scheme,tr,te=fold
    tau=estimate(steps[steps.row.isin(tr)])
    L=latent(d,z,tau)
    x=X.to_numpy()
    pg0,bundle=pg(X,y,tr,te,L,prior,tau,'PG-Decomp')
    gb=direct('GBDT-Direct',x[tr],y[tr],x[te])
    out=[]
    for m,p,b in [('GBDT-Direct',gb,None),('PG-Decomp',pg0,bundle)]:
        out.append((scheme,m,te,valid(p)))
        if scheme=='LOSO':
            cal,test=early(d,te)
            adj,_=calibrate(p,y[te],b,{k:v[te] for k,v in L.items()},np.arange(20),
                            d.rated_aux_kW.to_numpy()[te],tau)
            out.append(('FewShot',m,test,valid(adj)[np.isin(te,test)]))
    print(key,flush=True)
    return out

if __name__=='__main__':
    if (Path(__file__).resolve().parents[1]/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    d,z=load()
    X,s=features(d,z)
    X=X[[c for c in X if not ('change' in c or c.endswith('_0'))]]
    y=responses(d)
    steps=pd.read_csv(R/'sprint2_steps.csv')
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(lambda f:one(f,d,X,y,z,s[:,:120,-1],steps),list(folds(d))))
    result=[]
    for scheme,g in gather(d).items():
        for model in ['PG-Decomp','GBDT-Direct']:
            vals=[(te,p) for row in rows for k,m,te,p in row if k==scheme and m==model]
            idx=np.concatenate([a for a,b in vals])
            assert np.array_equal(idx,g['idx'])
            pred=np.concatenate([b for a,b in vals])
            truth=d.iloc[idx][TARGETS].to_numpy()
            for i,t in enumerate(TARGETS):
                result.append(dict(scheme=scheme,model=model,target=t,n=np.isfinite(truth[:,i]).sum(),
                            MAE_before=np.nanmean(abs(truth[:,i]-pred[:,i])),
                            MAE_at_zero=np.nanmean(abs(truth[:,i]-g[model][:,i]))))
    pd.DataFrame(result).to_csv(R/'sprint2_trigger_sensitivity.csv',index=False)

