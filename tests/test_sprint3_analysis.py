"""Non-destructive regression checks on the actual locally fitted folds."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest
from src.models.s3_strict import (W, R, KS, PG, GB, DUR, NN, BIAS, MODELS, STATIC, WEATHER,
                                  PAST, locked, inputs, split_k, load, folds)
from src.models.protocol import TARGETS, early
from src.models.s3_fit import duration_feature
from src.models.s3_eval import project,gather
from src.physics.s3_mc import SEED,disturb,power_bounds,outcomes

@pytest.fixture(scope='module')
def cohort():
    locked()
    return load()

def read(name):
    return pd.read_csv(R/f'sprint3_{name}.csv')

def test_remove_trigger_and_labels(cohort):
    d,z=cohort
    assert len(d)==11266
    s=d.iloc[::11]
    a=z[::11].copy()
    x,v=inputs(s,a)
    a[:,120:]=np.nan
    a[:,:120,[1,2,8]]=np.nan
    xx,vv=inputs(s[STATIC+PAST+WEATHER],a)
    pd.testing.assert_frame_equal(x,xx)
    np.testing.assert_array_equal(v,vv)
    assert v.shape[1:]==(120,8) and np.isfinite(v).all()
    assert read('features').latest_s.dropna().max()==-30
    assert list(x)==read('features').feature.tolist()

def test_cnn_and_reference_provenance(cohort):
    d,z=cohort
    x,s=inputs(d,z)
    with np.load(W/'cnn_inputs.npz') as a:
        np.testing.assert_array_equal(x.to_numpy('float32'),a['x'])
        np.testing.assert_array_equal(s.astype('float32'),a['s'])
    ref=110-d.ref_age_s.to_numpy()[:,None]//30+np.arange(10)
    assert ref.min()>=0 and ref.max()<120
    for j,k in [(0,'pre_kW'),(5,'p_odu_pre_kW')]:
        np.testing.assert_allclose(np.median(z[np.arange(len(d))[:,None],ref,j],1),d[k],atol=1e-5)
    np.testing.assert_allclose(np.median(z[:,:120,6:8],1),d[['outdoor_C','rh_fraction']],atol=1e-5)

def test_isolated_prefixes_and_frozen_folds(cohort):
    d,_=cohort
    for key,scheme,tr,te in folds(d):
        if scheme!='LOSO':
            assert d.iloc[tr].start.max()<d.iloc[te].start.min()
            continue
        assert set(d.site.iloc[tr]).isdisjoint(d.site.iloc[te])
        last=te
        with np.load(W/f'fit_{key}.npz') as a:
            for k in KS:
                c,t=split_k(d,te,k)
                np.testing.assert_array_equal(c,te[:k])
                assert len(t)>0 and set(t)<=set(last)
                np.testing.assert_array_equal(t,a[f'test{k}'])
                if k:
                    assert d.start.iloc[c].max()+pd.Timedelta(minutes=20)<d.start.iloc[t].min()-pd.Timedelta(minutes=60)
                if k==20:
                    for first,second in zip(early(d,te),(c,t)):
                        np.testing.assert_array_equal(first,second)
                last=t

def test_duration_never_consumes_held_out_duration():
    x=np.random.default_rng(6).normal(size=(120,3))
    group=np.repeat(np.arange(6),20)
    y=np.arange(120,dtype=float)
    def fit():
        return duration_feature(x,group,y,np.arange(100),np.arange(100,120))
    a=fit()
    y[100:]=np.nan
    np.testing.assert_array_equal(a,fit())
    y[:20]+=1e5
    np.testing.assert_array_equal(a[:20],fit()[:20])

def test_projection_is_minimal_and_idempotent():
    p=np.array([[-3.,2.,2.],[3.,2.,4.],[2.,1.,1.]])
    b=np.array([3.,3.,3.])
    pp=project(p,b)
    np.testing.assert_array_equal(pp[0],[-1,4,2])
    np.testing.assert_array_equal(pp[1:],p[1:])
    np.testing.assert_array_equal(project(pp,b),pp)
    assert np.all(pp[:,:2].sum(1)>=b)

def test_dynamic_budget_and_capacity(cohort):
    d,_=cohort
    packs,ledger=gather(d)
    assert ledger.test_n.min()>0
    for pack in packs.values():
        obs=d.iloc[pack['idx']]
        b=obs.pre_kW.to_numpy()
        r=obs.rated_aux_kW.to_numpy()
        for m in [PG,DUR]:
            p=pack[m]
            np.testing.assert_allclose(p[:,0]+p[:,1]-pack[m+'_excess'],600*b,atol=1e-7)
            np.testing.assert_allclose(p[:,0],30*pack[m+'_q'].sum(1),atol=1e-7)
            assert np.all((p[:,2]>=0)&(p[:,2]<=r))
            assert np.all((pack[m+'_aux']>=0)&(pack[m+'_aux']<=r[:,None]))

def test_grid_and_feasibility():
    p=read('pareto')
    for _,f in p.groupby(['scheme','source','route']):
        assert f.alpha.tolist()==[0,.25,.5,.75,1]
    assert p.loc[(p.alpha==1)|(p.route=='projected_fusion'),'impossible_pct'].eq(0).all()
    assert p.loc[p.alpha.eq(1),'mean_violation_kJ'].max()<1e-7
    assert p.groupby('scheme').nondominated.any().all()

@pytest.mark.parametrize('kind',['random','systematic'])
def test_uncertainty_reproducible(kind):
    def simulate(seed):
        q=np.ones((2,3))
        return disturb(q,q,np.random.default_rng(seed),kind,np.array([1,1]),
                       np.array([[0,1,2],[2,3,4]]),5,.10,.5)
    a=simulate(SEED)
    np.testing.assert_array_equal(a,simulate(SEED))
    assert not np.array_equal(a,simulate(SEED+1))
    assert a[0,-1]==a[1,0]
    assert (np.unique(a).size==1)==(kind=='systematic')

def test_flip_and_paired_reference(cohort):
    d,z=cohort
    bins,power=power_bounds(d,z)
    _,q,deliv,gap=outcomes(np.column_stack([np.tile(d.pre_kW,(10,1)).T,z[:,120:160,0]]),bins)
    np.testing.assert_allclose(deliv,d.del10_kJ,atol=.005)
    np.testing.assert_allclose(gap,d.deficit_kJ,atol=.005)
    m=read('uncertainty')
    assert m.draws.min()>=200 and len(m.groupby(['error','flow_fraction','deltaT_K','standby']))==16
    for a,name in zip(power['median'],['flip0_pct','flip20_pct']):
        sub=m.loc[m.metric==name]
        np.testing.assert_allclose(sub.nominal,100*((q>=0)&(q<a)).mean())
    assert len(pd.read_csv(R/'sprint2_pairs_weather.csv'))==154
    assert read('deployment_drift').draws.min()>=200

def test_strict_matches_previous_independent_run():
    current=read('strict_pretrigger').set_index(['scheme','model'])
    old=pd.read_csv(R/'sprint2_trigger_sensitivity.csv')
    for r in old.itertuples():
        if r.scheme=='FewShot': continue
        assert current.loc[(r.scheme,r.model),r.target+'_MAE']==pytest.approx(r.MAE_before,abs=.0001)
    for scheme in ['S1_to_S2','FewShot']:
        assert set(current.loc[scheme].index)==set(MODELS+[DUR])

def test_common_support_learning():
    f=read('learning_curve')
    same=f.query("pool=='common80'")
    assert same.n.unique().tolist()==[10463]
    assert same[same.model==GB].del10_kJ_MAE.nunique()==1
    assert same[(same.model==BIAS)&(same.K==0)].del10_kJ_MAE.iloc[0]==same[same.model==GB].del10_kJ_MAE.iloc[0]
    raw=f.query("pool=='available' and K==20")
    main=read('strict_pretrigger').query("scheme=='FewShot'").set_index('model')
    for k in (PG,BIAS,'Fixed-Derate'):
        for t in TARGETS[:3]:
            col=t+'_MAE'
            np.testing.assert_allclose(raw[raw.model==k][col],main.loc[GB if k==BIAS else k,col])


def test_tail_recall_uses_unmasked_forecasts(cohort):
    d,z=cohort
    g=gather(d)[0]['FewShot']
    obs=d.iloc[g['idx']]
    ix=obs.deficit_kJ.to_numpy()>=obs.deficit_kJ.quantile(.95)
    rows=read('duration')
    for m in (PG,DUR):
        r=rows[(rows.scheme=='FewShot')&(rows.model==m)&rows['quantile'].eq(.95)].iloc[0]
        pred=(g[m+'_q'][ix]<0).any(1)
        label=obs.neg_s.to_numpy()[ix]>0
        assert r.defrost_any_pred==pred.sum()
        assert r.defrost_any_recall==pytest.approx(pred[label].mean())
        assert r['10min_any_true']==(z[g['idx'][ix],120:140,0]<0).any(1).sum()

def test_full_zero_grid_comparison():
    paired=read('trigger_comparison')
    assert len(paired)==21
    assert not paired.duplicated(['scheme','model']).any()
    for target in TARGETS:
        np.testing.assert_allclose(paired[target+'_MAE_zero']-paired[target+'_MAE_strict'],
                                    paired[target+'_MAE_change_on_adding_zero'],atol=1e-9)

def test_figure_deliverables():
    from PIL import Image
    import xml.etree.ElementTree as ET
    name=R/'figures/Fig6_adaptation_pareto'
    assert name.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
    assert ET.parse(name.with_suffix('.svg')).getroot().tag.endswith('svg')
    with Image.open(name.with_suffix('.png')) as im:
        np.testing.assert_allclose(im.info['dpi'],[450,450],atol=.1)
        assert im.width>3200

