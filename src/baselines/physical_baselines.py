"""Predict post-onset 10 min from pre-onset capacity and nameplate only."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
RES=ROOT/'results'
TARGETS=['del10_kJ','deficit_kJ','aux_peak_kW']
FEATURES=['pre_kW','rated_aux_kW','stages']

def splits(df):
    for site in sorted(df.site.unique()):
        train=df[df.site!=site]
        test=df[df.site==site]
        assert set(train.site).isdisjoint(test.site)
        yield 'LOSO',f'hold_{site:02d}',train,test
    train=df[df.season==1]
    test=df[df.season==2]
    assert pd.to_datetime(train.start).max()+pd.Timedelta(minutes=20)<pd.to_datetime(test.start).min()-pd.Timedelta(hours=1)
    yield 'S1_to_S2','winter',train,test

def fit(train):
    def typical(v):
        return v.groupby(train.site).median().median()
    return dict(retention=np.clip(typical(train.del10_kJ/(600*train.pre_kW)),0,1),
                duration_s=typical(train.duration_s),
                reverse_ratio=max(0,-typical(train.hp_def_kW/train.pre_kW)),
                aux_fraction=np.clip(typical(train.aux_def_kW/train.rated_aux_kW),0,1),
                ramp_s=max(30,typical(train.rec_s)/.9),
                fallback_stages=round(typical(train.stages)))

def predict(x,par,model):
    assert list(x.columns)==FEATURES
    base=x.pre_kW.to_numpy()[:,None]
    if model=='fixed':
        heat=base*par['retention']*np.ones((1,20))
        peak=np.zeros(len(x))
    elif model=='reverse_step':
        # 30 s interval midpoints. Normalized reverse draw + staged heater until exit.
        dt=np.arange(15,600,30)-par['duration_s']
        stages=x.stages.fillna(par['fallback_stages']).to_numpy()
        step_count=np.floor(stages*par['aux_fraction']+.5)
        peak=step_count*x.rated_aux_kW.to_numpy()/stages
        heat=np.where(dt<0,peak[:,None]-base*par['reverse_ratio'],
                      base*np.clip(dt/par['ramp_s'],0,1))
    else:
        raise ValueError(model)
    return pd.DataFrame(dict(del10_kJ=heat.sum(1)*30,
                     deficit_kJ=np.maximum(base-heat,0).sum(1)*30,aux_peak_kW=peak),
                     index=x.index)

def scores(g):
    result={'n':len(g),'sites':g.site.nunique()}
    for t in TARGETS:
        err=np.abs(g[t]-g['pred_'+t])
        result.update({t+'_MAE':err.mean(),t+'_RMSE':np.sqrt((err**2).mean()),
                       t+'_P95':err.quantile(.95)})
    return result

def main():
    df=pd.read_csv(ROOT/'data/processed/defrost_events.csv')
    preds=[]
    params=[]
    for scheme,fold,tr,te in splits(df):
        par=fit(tr)
        params.append(dict(scheme=scheme,fold=fold,n_train=len(tr),n_test=len(te),
                        training_sites=' '.join(map(str,sorted(tr.site.unique()))),
                        test_sites=' '.join(map(str,sorted(te.site.unique()))),**par))
        for model in ['fixed','reverse_step']:
            out=te[['event_id','site','season',*TARGETS]].copy()
            out['model'],out['scheme'],out['fold']=model,scheme,fold
            preds.append(out.join(predict(te[FEATURES],par,model).add_prefix('pred_')))
    z=pd.concat(preds,ignore_index=True)
    z.to_csv(RES/'predictions.csv',index=False)
    pd.DataFrame(params).to_csv(RES/'folds.csv',index=False)
    for names,label in [(['scheme','model'],'metrics'),(['scheme','model','site'],'metrics_by_site')]:
        table=pd.DataFrame([dict(zip(names,k),**scores(g)) for k,g in z.groupby(names)])
        table.to_csv(RES/f'{label}.csv',index=False)
        if label=='metrics':
            print(table.round(3).to_string(index=False))

if __name__=='__main__':
    if (ROOT/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    main()
