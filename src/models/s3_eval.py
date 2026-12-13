"""Matched evaluations using primary frozen definitions. Shared event-level bootstrap draws."""
import numpy as np
import pandas as pd
from src.models.s3_strict import W,KS,PG,GB,NN,DUR,BIAS,PBIAS,CURVES,split_k
from src.models.protocol import R,MODELS,TARGETS,load,folds
from src.models.evaluation import weights,score,metrics

def gather(d):
    loso=[]
    result={}
    ledger=[]
    for key,scheme,tr,te in folds(d):
        with np.load(W/f'fit_{key}.npz') as a:
            np.testing.assert_array_equal(a['idx'],te)
            np.testing.assert_array_equal(a['train'],tr)
            pack={k:a[k] for k in a.files if k not in ('train','tau') and not k.startswith('test')}
        if scheme!='LOSO':
            result[scheme]=pack
            continue
        loso.append(pack)
        for k in KS:
            cal,test=split_k(d,te,k)
            ledger.append(dict(site=d.site.iloc[te[0]],K=k,n=len(te),test_n=len(test),
               purged=len(te)-k-len(test),last_cal_start=d.start.iloc[cal[-1]] if k else None,
               first_test_start=d.start.iloc[test[0]] if len(test) else None))
    g={k:np.concatenate([s[k] for s in loso]) for k in loso[0]}
    result['LOSO']=g
    ix=indices(d,g,20)
    result['FewShot']={k[4:]:v[ix] for k,v in g.items() if k.startswith('K20_')}
    result['FewShot'].update(idx=g['idx'][ix],duration=g['duration'][ix])
    return result,pd.DataFrame(ledger)

def indices(d,g,k):
    ix=g['idx']
    sites=d.site.to_numpy()[ix]
    retained=np.concatenate([split_k(d,ix[sites==s],k)[1] for s in np.unique(sites)])
    return np.flatnonzero(np.isin(ix,retained))

def learning(d,g):
    rows,by_site,contrasts=[],[],[]
    sites=d.site.to_numpy()[g['idx']]
    signal=d.iloc[g['idx']][TARGETS[:3]].to_numpy()
    for pool in ('common80','available'):
        for k in KS:
            loc=indices(d,g,80 if pool=='common80' else k)
            site=sites[loc]
            truth=signal[loc]
            w=weights(site)
            w=w/w.sum(1,keepdims=True)
            pred={'Fixed-Derate':g[f'K{k}_Fixed-Derate'],GB:g[GB],BIAS:g[f'K{k}_'+GB],
                  PG:g[f'K{k}_'+PG],PBIAS:g[f'K{k}_'+PBIAS],'Fixed uncalibrated':g['Fixed-Derate']}
            stats={}
            for model in CURVES:
                err=abs(pred[model][loc,:3]-truth)
                boot=w@err
                stats[model]=boot
                row=dict(pool=pool,K=k,model=model,n=len(loc))
                rows.append(dict(row,**metrics({t+'_MAE':boot[:,j] for j,t in enumerate(TARGETS[:3])})))
                for s in np.unique(site):
                    by_site.append(dict(row,site=s,n_test=(site==s).sum(),
                            **dict(zip(TARGETS[:3],err[site==s].mean(0)))))
            for m1,m2 in [(GB,BIAS),(PBIAS,PG),(BIAS,PG),('Fixed-Derate',PG)]:
                contrasts.append(dict(pool=pool,K=k,before=m1,after=m2,
                            **metrics({t+'_MAE':(stats[m1]-stats[m2])[:,j] for j,t in enumerate(TARGETS[:3])})))
    for name,table in [('learning_curve',rows),('learning_by_site',by_site),('attribution',contrasts)]:
        pd.DataFrame(table).to_csv(R/f'sprint3_{name}.csv',index=False)

def project(p,b):
    # Orthogonal projection on E + deficit >= Ebase. Deficit is already nonnegative.
    out=p.copy()
    out[:,:2]+=np.maximum(0,b-p[:,0]-p[:,1])[:,None]/2
    return out

def tradeoff(scheme,obs,g):
    base=obs.pre_kW.to_numpy()*600
    rows=[]
    for name in [GB,NN]:
        for method,endpoint in [('fusion',g[PG]),('projection',project(g[name],base)),('projected_fusion',g[PG])]:
            for a in [0,.25,.5,.75,1]:
                p=(1-a)*g[name]+a*endpoint
                if method=='projected_fusion':
                    p=project(p,base)
                gap=np.maximum(0,base-p[:,0]-p[:,1])
                rows.append(dict(scheme=scheme,source=name,route=method,alpha=a,n=len(obs),
                    endpoint=PG if method=='fusion' else 'halfspace',
                    impossible_pct=(gap>1e-6).mean()*100,mean_violation_kJ=gap.mean(),
                    del10_kJ_MAE=np.mean(abs(p[:,0]-obs.del10_kJ.to_numpy())),
                    deficit_kJ_MAE=np.mean(abs(p[:,1]-obs.deficit_kJ.to_numpy()))))
    coords=np.array([[r['impossible_pct'],r['del10_kJ_MAE']] for r in rows])
    for row,xy in zip(rows,coords):
        family=np.array([r['route']!='projected_fusion' for r in rows])
        row['front_before_projected_fusion']=row['route']!='projected_fusion' and not np.any(family & (coords<=xy+1e-8).all(1)&(coords<xy-1e-8).any(1))
        row['nondominated']=not np.any((coords<=xy+1e-8).all(1)&(coords<xy-1e-8).any(1))
    return rows

def extremes(scheme,obs,g,windows):
    rec=[]
    for name in [PG,DUR,GB,NN]:
        for q in (0,.9,.95):
            th=obs.deficit_kJ.quantile(q)
            ix=(obs.deficit_kJ>=th).to_numpy()
            y=obs.del10_kJ.to_numpy()[ix]
            neg=y<0
            p=g[name][ix]
            hit=(p[:,0]<0)&neg
            extra={}
            if name in (PG,DUR):
                forecast=(g[name+'_q'][ix]<0).any(1)
                # No observed duration mask on the prediction. Also test a common 10-min horizon.
                for key,label in [('defrost',obs.neg_s.to_numpy()[ix]>0),
                                  ('10min',(windows[ix,120:140,0]<0).any(1))]:
                    matches=(forecast & label).sum()
                    extra.update({key+'_any_true':label.sum(),key+'_any_pred':forecast.sum(),
                                  key+'_any_hits':matches,key+'_any_recall':matches/max(1,label.sum()),
                                  key+'_any_precision':matches/forecast.sum() if forecast.any() else np.nan})
            dur=g['duration'][ix]
            dg=obs.duration_s.to_numpy()[ix]
            rec.append(dict(**extra,scheme=scheme,model=name,quantile=q,threshold_kJ=th,n=len(y),
               true_negative_heat=neg.sum(),pred_negative_heat=(p[:,0]<0).sum(),hits=hit.sum(),
               negative_recall=hit.sum()/neg.sum() if neg.any() else np.nan,
               negative_precision=hit.sum()/(p[:,0]<0).sum() if (p[:,0]<0).any() else np.nan,
               del10_kJ_MAE=abs(p[:,0]-y).mean(),
               deficit_kJ_MAE=abs(p[:,1]-obs.deficit_kJ.to_numpy()[ix]).mean(),
               duration_MAE_s=abs(dur-dg).mean() if name==DUR else np.nan,
               mean_true_duration_s=dg.mean(),mean_pred_duration_s=dur.mean() if name==DUR else np.nan))
    return rec

def evaluate():
    d,z=load()
    packs,ledger=gather(d)
    ledger.to_csv(R/'sprint3_temporal_ledger.csv',index=False)
    learning(d,packs['LOSO'])
    print('learning curves complete',flush=True)
    rows,trade,ext,records,changes=[],[],[],[],[]
    for scheme,g in packs.items():
        idx=g['idx']
        obs=d.iloc[idx]
        trade.extend(tradeoff(scheme,obs,g))
        ext.extend(extremes(scheme,obs,g,z[idx]))
        truth=np.column_stack([obs[TARGETS].to_numpy(),(obs.rec_onset_s<=600).astype(float)])
        w=weights(obs.site.to_numpy())
        scores={}
        for name in MODELS+[DUR]:
            p=g[name]
            scores[name]=score(truth,p,w)
            rows.append(dict(scheme=scheme,model=name,n=len(idx),n_rec=obs.rec_s.count(),
                             **metrics(scores[name])))
            out=pd.DataFrame(p,columns=TARGETS+['prob600'])
            out['event_id']=obs.event_id.to_numpy()
            out['model']=name
            out['scheme']=scheme
            if name==DUR: out['duration_hat_s']=g['duration']
            records.append(out)
        for name in [GB,NN,'Fixed-Derate',DUR]:
            changes.append(dict(scheme=scheme,comparator=name,
                **metrics({k:v-scores[PG][k] for k,v in scores[name].items()})))
        print('scored',scheme,flush=True)
    pd.DataFrame(rows).to_csv(R/'sprint3_strict_pretrigger.csv',index=False)
    pd.DataFrame(changes).to_csv(R/'sprint3_paired_deltas.csv',index=False)
    pd.DataFrame(trade).to_csv(R/'sprint3_pareto.csv',index=False)
    pd.DataFrame(ext).to_csv(R/'sprint3_duration.csv',index=False)
    pd.concat(records).to_csv(R/'sprint3_predictions.csv.gz',index=False,float_format='%.10g')



