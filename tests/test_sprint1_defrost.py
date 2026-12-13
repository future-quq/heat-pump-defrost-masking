from pathlib import Path
import sys,hashlib
import pytest
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data.download_and_audit import ROOT,RAW,RES,bounds,SPEC,SECOND
from src.data.extract_events import (air,aux,energy,runs,complete,recovery,steady,extract,OUT)
from src.baselines.physical_baselines import splits,fit,predict,FEATURES

def test_energy():
    assert energy(np.full(20,2.5))==1500
    assert energy([-1,0,1])==0

def test_air():
    d,s,w=air(20,.5,101325)
    assert d==pytest.approx(9.27,abs=.05)
    assert s==pytest.approx(20-d)
    assert w==pytest.approx(.00729,abs=.00005)

def test_air_cold():
    assert air(-5,.8,99000)[0]==pytest.approx(-7.59,abs=.05)
    assert air(0,1,101325)[1]==pytest.approx(0,abs=.01)

@pytest.mark.parametrize('gap,count',[(0,1),(1,1),(2,1),(3,2)])
def test_bridge(gap,count):
    assert len(list(runs(np.array([6]*3+[3]*gap+[6]*3))))==count

def test_nan_no_bridge():
    assert list(runs(np.array([6,6,np.nan,6])))==[(0,2),(3,4)]

def test_edges():
    a=np.ones((161,4))
    assert complete(a,120) and not complete(a,119) and not complete(a,121)
    a[160,2]=np.nan
    assert not complete(a,120)

def test_aux():
    np.testing.assert_allclose(aux(np.array([1,3]),np.array([1,1]),.1),[0,1.9])

def test_rec():
    assert recovery(np.array([11,9,1,9,10]),10,1)==60
    assert np.isnan(recovery(np.array([9,10,1,10]),10,1))

def test_steady():
    assert steady(np.full(120,4),np.full(120,3))==(4,0)
    assert steady(np.ones(120),np.full(120,5)) is None

def example(n=3):
    a=pd.DataFrame(dict(operating_mode=3,power_indoor_total=.2,power_blower=.2,
         capacity_sens=5000,power_total=2,power_system_tot=2.2,
         DB_outdoor=1,RH_outdoor=.8,steady_state_heating=1),
         index=pd.date_range('2021-12-01',periods=161,freq='30s'))
    a.iloc[120:120+n,:5]=[6,3.2,.2,-1000,2]
    a.iloc[120:120+n,5]=5.2
    r=pd.Series(dict(site=1,standby_median_kW=0,standby_hi_kW=.01,standby_lo_kW=0))
    return a,r

def test_short():
    assert extract(*example(2),1)[2][0]['reason']=='short'

def test_one_event():
    e,z,_=extract(*example(),1)
    assert len(e)==1 and z[0].shape==(161,10)
    assert e[0]['del10_kJ']==2460 and e[0]['deficit_kJ']==540
    assert e[0]['neg_s']==90 and e[0]['rec_s']==0
    assert e[0]['hp_def_kW']==-4
    assert e[0]['aux_peak_kW']==3

def test_missing_or_second_onset():
    a,r=example()
    a.iloc[22,7]=np.nan
    assert not extract(a,r,1)[0]
    a,r=example()
    a.iloc[139,0]=6
    assert extract(a,r,1)[2][0]['reason']=='new_defrost'

@pytest.fixture(scope='module')
def events():
    return pd.read_csv(OUT/'defrost_events.csv',parse_dates=['start','end'])

def test_manifest():
    files=pd.read_csv(ROOT/'data/raw_manifest.csv')
    assert len(files)==12 and set(files.status)=={'ok'}
    for r in files.itertuples():
        with (RAW/r.file).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==r.sha256

def test_sites(events):
    assert set(events.site)==set(SPEC)-{3,13}
    assert set(events[events.season==2].site)==SECOND-{3}
    assert events.event_id.is_unique
    a=pd.read_csv(RES/'site_audit.csv')
    assert len(a)==12 and (a.dt_s==30).all()
    assert a.included.sum()==len(events)

def test_dates(events):
    for season,g in events.groupby('season'):
        a,b=bounds(season)
        assert g.start.min()-pd.Timedelta('60min')>=a
        assert g.start.max()+pd.Timedelta('20min')<b
        assert (g.active_s>=90).all()

def test_tensor(events):
    with np.load(OUT/'event_windows.npz') as f:
        np.testing.assert_array_equal(events.event_id,f['event_id'])
        np.testing.assert_array_equal(f['time_s'],np.arange(-3600,1201,30))
        x=f['values']
        assert x.shape==(len(events),161,10) and np.isfinite(x).all()
        assert (x[:,:,1]>=0).all() and (x[:,120,8]==6).all()
        np.testing.assert_allclose(x[:,:,0]-x[:,:,1],x[:,:,2],atol=5e-6)
        np.testing.assert_allclose(x[:,120:140,0].sum(1)*30,events.del10_kJ,atol=.005)
        np.testing.assert_allclose(np.maximum(events.pre_kW.to_numpy()[:,None]-x[:,120:140,0],0).sum(1)*30,
                                   events.deficit_kJ,atol=.005)
        np.testing.assert_allclose(x[:,120:140,1].max(1),events.aux_peak_kW,atol=2e-6)

def test_splits(events):
    ids=[]
    for scheme,_,tr,te in splits(events):
        assert not set(tr.event_id)&set(te.event_id)
        if scheme=='LOSO':
            ids.extend(te.event_id)
            assert not set(tr.site)&set(te.site)
            assert te.site.nunique()==1
        else:
            assert set(tr.season)=={1} and set(te.season)=={2}
            assert tr.start.max()+pd.Timedelta('80min')<te.start.min()
    assert sorted(ids)==sorted(events.event_id)

def test_heldout_labels_do_not_affect_prediction(events):
    _,_,tr,te=next(splits(events))
    p=fit(tr)
    a=predict(te[FEATURES],p,'reverse_step')
    changed=te.assign(duration_s=999,del10_kJ=0,aux_peak_kW=1,rec_s=22,compensation='test')
    pd.testing.assert_frame_equal(a,predict(changed[FEATURES],p,'reverse_step'))

def test_metrics(events):
    z=pd.read_csv(RES/'predictions.csv')
    for s,g in z.groupby(['scheme','model']):
        assert len(g)==(len(events) if s[0]=='LOSO' else (events.season==2).sum())
        assert g.event_id.is_unique and g.notna().all().all()
        err=(g.del10_kJ-g.pred_del10_kJ).abs()
        r=pd.read_csv(RES/'metrics.csv').set_index(['scheme','model']).loc[s]
        assert r.del10_kJ_MAE==pytest.approx(err.mean())
        assert r.del10_kJ_P95==pytest.approx(err.quantile(.95))



def test_exclude_near_zero_reference():
    a,r=example()
    a.iloc[:120,3]=20
    assert extract(a,r,1)[2][0]['reason']=='near_zero_reference'

def test_censoring():
    from experiments.check_sensitivity import km_median
    assert km_median([0,30,60,120],[0,1,0,1])==60
    assert np.isnan(km_median([0,1,2],[1,1,1]))

def test_reference_archives():
    for name,site,width in [('meter_review',13,10),('gas_reference',3,8)]:
        d=pd.read_csv(OUT/f'{name}.csv')
        with np.load(OUT/f'{name}.npz') as z:
            assert z['values'].shape==(len(d),161,width)
            assert len(z['channels'])==width and set(d.site)=={site}
            np.testing.assert_array_equal(z['event_id'],d.event_id)

def test_audit_balance(events):
    a=pd.read_csv(RES/'candidate_log.csv')
    assert set(a[a.reason=='included'].event_id)==set(events.event_id)
    assert a.reason.notna().all()
    assert (events.pre_kW>=.1).all()
    assert events.aux_share.between(0,1).all()
    assert (events.aux_def_lo_kW<=events.aux_def_kW+1e-8).all()
    assert (events.aux_def_hi_kW>=events.aux_def_kW-1e-8).all()
    assert np.array_equal(events.rec_s.isna().astype(int),events.censored)

def test_figure_exports():
    import pymupdf
    from PIL import Image
    import xml.etree.ElementTree as ET
    for name in ['Fig1_masking','Fig2_impacts']:
        base=RES/'figures'/name
        with pymupdf.open(base.with_suffix('.pdf')) as doc:
            page=doc[0]
            assert len(doc)==1 and len(page.get_drawings())>20
            assert not page.get_images() and '\ufffd' not in page.get_text()
            assert all(page.rect.contains(pymupdf.Rect(*w[:4])) for w in page.get_text('words'))
        assert ET.parse(base.with_suffix('.svg')).getroot().tag.endswith('svg')
        with Image.open(base.with_suffix('.png')) as img:
            assert img.info['dpi'][0]==pytest.approx(450,abs=.1)
            assert img.size[0]>=3200

