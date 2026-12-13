import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import numpy as np
import pytest
from src.models.protocol import load,features,folds,early,MODELS,ABL,R,WORK,check_frozen,TARGETS
from src.physics.mechanism_audit import lag,match,estimate
from src.models.dynamics import compose,calibrate
from src.models.evaluation import gather,weights

@pytest.fixture(scope='module')
def data():
    return load()

@pytest.fixture(scope='module')
def packed(data):
    return gather(data[0])

def test_sprint1_immutable():
    check_frozen()

def test_no_future_features(data):
    d,z=data
    x,s=features(d,z)
    assert s.shape==(11266,121,8)
    xx=z.copy()
    xx[:,121:]=1e5
    xx[:,:,[1,2,8]]=-1e5
    copy=d.copy()
    for c in [*TARGETS,'end','duration_s','rec_onset_s','aux_def_kW','aux_peak_kW',
              'censored','hp_def_kW','aux_share','compensation','site','season','nrel_ss_fraction']:
        copy[c]=-777
    x2,s2=features(copy,xx)
    np.testing.assert_array_equal(s,s2)
    pd.testing.assert_frame_equal(x,x2)
    log=pd.read_csv(R/'sprint2_features.csv')
    assert list(log.feature)==list(x.columns)
    assert (log.latest_s.dropna()<=0).all()
    assert np.allclose(np.median(s[:,:120,4],axis=1),x.outdoor_C,atol=2e-5)
    with np.load(WORK/'cnn_inputs.npz') as z0:
        np.testing.assert_array_equal(z0['s'],s.astype('float32'))
        np.testing.assert_array_equal(z0['x'],x.to_numpy('float32'))

def test_cv_original(data):
    d,_=data
    oof=[]
    for key,mode,tr,te in folds(d):
        assert not set(tr)&set(te)
        if mode=='LOSO':
            assert set(d.site.iloc[te]).isdisjoint(d.site.iloc[tr])
            oof.extend(te)
        else:
            assert d.start.iloc[tr].max()+pd.Timedelta('80min')<d.start.iloc[te].min()
            assert len(te)==3883
            if key=='winter':
                assert len(tr)==7383
            else:
                assert set(d.site.iloc[tr])==set(d.site.iloc[te])
    assert sorted(oof)==list(range(len(d)))

def test_calibration_order(data,packed):
    d,_=data
    expected=[]
    for key,mode,tr,te in folds(d):
        if mode!='LOSO':continue
        cal,ev=early(d,te)
        assert len(cal)==20
        np.testing.assert_array_equal(cal,d.iloc[te].sort_values('start').index[:20])
        assert d.start.iloc[cal].max()+pd.Timedelta('20min')<d.start.iloc[ev].min()-pd.Timedelta('60min')
        expected.extend(ev)
    np.testing.assert_array_equal(packed['FewShot']['idx'],expected)

def test_training_only_tau(data):
    steps=pd.read_csv(R/'sprint2_steps.csv')
    assert steps.offset_s.max()<=-180
    params=pd.read_csv(R/'sprint2_folds.csv').set_index('fold')
    for key,_,tr,te in folds(data[0]):
        sub=steps[steps.row.isin(tr)]
        assert not set(sub.row)&set(te)
        assert estimate(sub)==params.loc[key,'tau']

def test_same_weather_pairs(data):
    d,_=data
    a,b=match(d)
    assert len(a)==len(set(a))==len(set(b)) and not set(a)&set(b)
    assert (d.site.iloc[a]==6).all() and (d.site.iloc[b]==6).all()
    assert (d.aux_def_kW.iloc[a]>1).all() and (d.aux_def_kW.iloc[b]<=1).all()
    for k,lim in [('season',0),('rh_fraction',.05),('outdoor_C',1)]:
        assert np.max(abs(d[k].to_numpy()[a]-d[k].to_numpy()[b]))<=lim

@pytest.mark.parametrize('tau',[0,20,30,60,90])
def test_storage(tau):
    p=np.zeros((1,60))
    p[0,10:20]=8
    q,u=lag(p,tau)
    np.testing.assert_allclose(q*30+u,p*30,atol=1e-10)
    if tau:
        assert 0<q[0,10]<8 and q[0,20]>0
    assert abs(q.sum()*30-2400)<.003

def test_hard_bounds():
    raw=np.tile(np.array([-1.,80.]),(2,10))
    p=dict(aux=raw,peak=np.array([50,-2]),hp=raw*0,fan=raw*0,base=np.ones(2),
           recovery=np.zeros((2,2)))
    y,extra=compose(p,np.array([10,5]),np.zeros((2,120)),30)
    np.testing.assert_allclose(y[:,2],[10,0])
    np.testing.assert_allclose(extra['aux'].max(1),[10,5])
    assert extra['aux'].min()==0

def test_identity_and_cap(data,packed):
    d,_=data
    for scheme,g in packed.items():
        rated=d.rated_aux_kW.to_numpy()[g['idx']]
        p=g['PG-Decomp']
        assert (p[:,2]<=rated).all() and (p[:,2]>=0).all()
        assert (g['pg_aux']<=rated[:,None]).all() and g['pg_aux'].min()>=0
        assert (30*g['pg_aux'].sum(1)<=600*rated+1e-8).all()
        b=g['pg_base']*600
        calculated=b+30*(g['pg_hp']+g['pg_aux']+g['pg_fan']).sum(1)-g['pg_storage'].sum(1)
        np.testing.assert_allclose(calculated,p[:,0],atol=1e-8)
        np.testing.assert_allclose(p[:,0]+p[:,1]-g['pg_excess'],b,atol=1e-8)
        np.testing.assert_allclose(np.maximum(0,g['pg_base'][:,None]-g['pg_q']).sum(1)*30,p[:,1])
        assert g['pg_excess'].max()>0

def test_no_fewshot_test_labels():
    rng=np.random.default_rng(3)
    pred=rng.normal(size=(40,5))
    true=rng.normal(size=(40,5))
    a=calibrate(pred,true,None,{},np.arange(20),None,None)[0]
    true[20:]+=50000
    b=calibrate(pred,true,None,{},np.arange(20),None,None)[0]
    np.testing.assert_array_equal(a,b)

def test_bootstrap():
    w=weights(np.repeat([1,2],[30,90]),200)
    assert np.array_equal(w[0],np.ones(120))
    assert set(w[1:].sum(1))=={60,120,180}
    assert w.max()>2

def test_full_metrics(data,packed):
    frame=pd.read_csv(R/'sprint2_main_metrics.csv')
    assert len(frame)==21 and set(frame.model)==set(MODELS)
    assert len(pd.read_csv(R/'sprint2_ablation.csv'))==15
    for row in frame.to_dict('records'):
        g=packed[row['scheme']]
        d=data[0].iloc[g['idx']]
        p=g[row['model']]
        assert row['n_rec']==d.rec_s.count()
        for j,k in enumerate(TARGETS):
            a=np.abs(d[k].to_numpy()-p[:,j])
            assert row[k+'_MAE']==pytest.approx(np.nanmean(a))
            assert row[k+'_RMSE']==pytest.approx(np.sqrt(np.nanmean(a*a)))
            assert row[k+'_P95']==pytest.approx(np.nanpercentile(a,95))
            assert row[k+'_MAE_hi']>=row[k+'_MAE_lo']
        assert 0<=row['AUROC']<=1 and 0<=row['F1']<=1

def test_legacy_baselines():
    old=pd.read_csv(R/'metrics.csv')
    new=pd.read_csv(R/'sprint2_main_metrics.csv')
    for r in old.itertuples():
        name={'fixed':'Fixed-Derate','reverse_step':'Reverse-Step'}[r.model]
        row=new[(new.model==name)&(new.scheme==r.scheme)].iloc[0]
        assert row.del10_kJ_MAE==pytest.approx(r.del10_kJ_MAE)
        assert row.deficit_kJ_MAE==pytest.approx(r.deficit_kJ_MAE)

def test_figures():
    import pymupdf
    from PIL import Image
    from xml.etree import ElementTree
    for name in ['Fig3_mechanisms','Fig4_models','Fig5_events']:
        file=R/'figures'/name
        with pymupdf.open(file.with_suffix('.pdf')) as doc:
            page=doc[0]
            assert len(page.get_drawings())>20 and not page.get_images()
            assert all(page.rect.contains(pymupdf.Rect(*w[:4])) for w in page.get_text('words'))
            assert '\ufffd' not in page.get_text()
        with Image.open(file.with_suffix('.png')) as image:
            assert image.info['dpi'][0]==pytest.approx(450,abs=.05)
        assert ElementTree.parse(file.with_suffix('.svg')).getroot().tag.endswith('svg')

