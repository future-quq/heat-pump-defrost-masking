"""Paired, hierarchical site -> event bootstrap. No independent time-step draws."""
import numpy as np
import pandas as pd
from src.models.protocol import R,WORK,load,folds,MODELS,ABL,TARGETS
from sklearn.metrics import roc_auc_score

def weights(sites,repeats=1000):
    rng=np.random.default_rng(123)
    groups=[np.where(sites==s)[0] for s in np.unique(sites)]
    mult=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=repeats)
    w=np.zeros((repeats+1,len(sites)),np.int32)
    w[0]=1
    for j,g in enumerate(groups):
        # Independent inner resamples for repeated sites, equivalently a pooled multinomial.
        for k in np.unique(mult[:,j]):
            if k:
                rows=np.where(mult[:,j]==k)[0]+1
                w[np.ix_(rows,g)]=rng.multinomial(len(g)*int(k),np.full(len(g),1/len(g)),size=len(rows))
    return w

def score(y,p,w):
    outputs={}
    for j,t in enumerate(TARGETS):
        valid=np.isfinite(y[:,j])
        a=abs(y[valid,j]-p[valid,j])
        ix=np.argsort(a)
        sw=w[:,np.flatnonzero(valid)[ix]].copy(order='C')
        total=sw.sum(1)
        outputs[t+'_MAE']=(sw@a[ix])/total
        outputs[t+'_RMSE']=np.sqrt((sw@(a[ix]**2))/total)
        np.cumsum(sw,axis=1,out=sw)
        rank=.95*(total-1)
        lo=(sw<=np.floor(rank)[:,None]).sum(1)
        hi=(sw<=np.ceil(rank)[:,None]).sum(1)
        outputs[t+'_P95']=a[ix[lo]]+(rank%1)*(a[ix[hi]]-a[ix[lo]])
    labels=y[:,4].astype(bool)
    hard=(p[:,4]>=.5)
    a=w@np.column_stack([labels&hard,labels,hard]).astype(float)
    outputs['F1']=2*a[:,0]/(a[:,1]+a[:,2])
    # Weighted Mann-Whitney statistic with half credit for ties
    ix=np.argsort(p[:,4])
    _,starts=np.unique(p[ix,4],return_index=True)
    vals=[]
    for chunk in np.array_split(w,12):
        v=chunk[:,ix]
        n=np.add.reduceat(v*(~labels[ix]),starts,axis=1)
        pos=np.add.reduceat(v*labels[ix],starts,axis=1)
        vals.extend((pos*(np.cumsum(n,axis=1)-.5*n)).sum(1)/(pos.sum(1)*n.sum(1)))
    outputs['AUROC']=np.asarray(vals)
    assert np.isclose(outputs['AUROC'][0],roc_auc_score(labels,p[:,4]))
    return outputs

def metrics(result):
    d={}
    for k,x in result.items():
        d[k]=x[0]
        d[k+'_lo'],d[k+'_hi']=np.percentile(x[1:],[2.5,97.5])
    return d

def gather(d):
    groups={}
    for key,scheme,_,te in folds(d):
        with np.load(WORK/f'models_{key}.npz') as pack:
            assert np.array_equal(pack['idx'],te)
            groups.setdefault(scheme,[]).append({k:pack[k] for k in pack.files if not k.startswith('few_')})
            if scheme=='LOSO':
                groups.setdefault('FewShot',[]).append({k[4:]:pack[k] for k in pack.files if k.startswith('few_')})
    return {s:{k:np.concatenate([part[k] for part in items]) for k in items[0]} for s,items in groups.items()}

def evaluate():
    d,_=load()
    matrix=gather(d)
    results,local,check,comparisons=[],[],[],[]
    outputs=[]
    for scheme,g in matrix.items():
        idx=g['idx']
        obs=d.iloc[idx]
        sites=obs.site.to_numpy()
        base=obs.pre_kW.to_numpy()*600
        truth=np.column_stack([obs[TARGETS].to_numpy(),(obs.rec_onset_s<=600).astype(float)])
        w=weights(sites)
        scores={}
        for name in MODELS+ABL:
            p=g[name]
            scores[name]=score(truth,p,w)
            results.append(dict(scheme=scheme,model=name,n=len(obs),n_rec=obs.rec_s.count(),
                                **metrics(scores[name])))
            out=pd.DataFrame(p,columns=[*TARGETS,'prob600'])
            out['model']=name
            out['scheme']=scheme
            out['event_id']=obs.event_id.to_numpy()
            outputs.append(out)
            for site in np.unique(sites):
                m=sites==site
                row=dict(scheme=scheme,site=site,model=name,n=int(m.sum()))
                for j,k in enumerate(TARGETS):
                    row[k+'_MAE']=np.nanmean(abs(truth[m,j]-p[m,j]))
                if scheme=='FewShot':
                    ix=pd.Index(matrix['LOSO']['idx']).get_indexer(idx[m])
                    assert (ix>=0).all()
                    for j,k in enumerate(TARGETS):
                        row[k+'_zero_same_test']=np.nanmean(abs(truth[m,j]-matrix['LOSO'][name][ix,j]))
                local.append(row)
            for group,mask in [('all',np.ones(len(obs),bool)),('low',obs.compensation.to_numpy()=='low'),
                              ('high',obs.compensation.to_numpy()=='high')]:
                delta=p[:,0]+p[:,1]-base
                e=truth[:,0]+truth[:,1]-base
                residual=delta-g['pg_excess'] if name=='PG-Decomp' else np.full(len(p),np.nan)
                check.append(dict(scheme=scheme,model=name,group=group,n=int(mask.sum()),
                    abs_sum_minus_base_kJ=abs(delta[mask]).mean(),
                    observed_excess_kJ=e[mask].mean(),excess_MAE_kJ=abs(delta[mask]-e[mask]).mean(),
                    impossible_pct=100*(delta[mask]<-1e-6).mean(),
                    impossible_shortfall_kJ=np.maximum(0,-delta[mask]).mean(),
                    exact_balance_max_kJ=abs(residual[mask]).max(),
                    **{t+'_MAE':np.nanmean(abs(truth[mask,j]-p[mask,j])) for j,t in enumerate(TARGETS)}))
        for name in MODELS[:-1]+ABL:
            delta={k:v-scores['PG-Decomp'][k] for k,v in scores[name].items()}
            comparisons.append(dict(scheme=scheme,comparator=name,**metrics(delta)))
        print('scored',scheme,len(obs),flush=True)
    table=pd.DataFrame(results)
    core=table[table.scheme!='S1_to_S2_paired']
    core[core.model.isin(MODELS)].to_csv(R/'sprint2_main_metrics.csv',index=False)
    core[core.model.isin(['PG-Decomp',*ABL])].to_csv(R/'sprint2_ablation.csv',index=False)
    table[table.scheme=='S1_to_S2_paired'].to_csv(R/'sprint2_paired_winter.csv',index=False)
    pd.DataFrame(local).to_csv(R/'sprint2_by_site.csv',index=False)
    pd.DataFrame(comparisons).to_csv(R/'sprint2_paired_deltas.csv',index=False)
    pd.DataFrame(check).to_csv(R/'sprint2_consistency.csv',index=False)
    pd.concat(outputs).to_csv(R/'sprint2_predictions.csv.gz',index=False,float_format='%.8g')
    print(core[['scheme','model','del10_kJ_MAE','deficit_kJ_MAE','aux_peak_def_kW_MAE','rec_s_MAE','AUROC']].round(3).to_string(index=False))
