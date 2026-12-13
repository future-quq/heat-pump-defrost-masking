"""Additional descriptive checks, without changing the frozen cohort or fitting predictors."""
from pathlib import Path
import numpy as np
import pandas as pd
import hashlib
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
D=ROOT/'data/processed'

def km_median(times,censored):
    """Product-limit median. Count recoveries before tied censoring."""
    tab=pd.DataFrame({'t':times,'observed':1-np.asarray(censored,dtype=int)})
    group=tab.groupby('t')['observed'].agg(['size','sum'])
    risk=len(tab)-group['size'].cumsum()+group['size']
    survival=(1-group['sum']/risk).cumprod()
    hits=survival[survival<=.5]
    return hits.index[0] if len(hits) else np.nan

def summarize(name,g):
    t=g.rec_s.fillna((g.observable_rec_s-30).clip(lower=0))
    mask=(g.del_def_kW>=0)&(g.hp_def_kW<0)
    return dict(subset=name,n=len(g),sites=g.site.nunique(),censored=g.censored.sum(),
                km_exit_s=km_median(t,g.censored),km_onset_s=km_median(t+g.duration_s,g.censored),
                sign_flip_n=mask.sum(),sign_flip_frac=mask.mean(),
                flip_at_0p5kW=((g.del_def_kW>=.5)&(g.hp_def_kW<=-.5)).mean(),
                flip_standby_low=((g.del_def_kW>=0)&(g.del_def_kW<g.aux_def_hi_kW)).mean(),
                flip_standby_high=((g.del_def_kW>=0)&(g.del_def_kW<g.aux_def_lo_kW)).mean(),
                **g[['aux_def_kW','del_def_kW','hp_def_kW','deficit_kJ','neg_s','neg_below_0p5_s',
                     'outdoor_C','pre_kW','ref_age_s','rh_fraction']].median().to_dict())

def main():
    d=pd.read_csv(D/'defrost_events.csv')
    with np.load(D/'event_windows.npz') as z:
        assert np.array_equal(z['event_id'],d.event_id)
        q=z['values'][:,120:160,0]
        d['neg_below_0p5_s']=(((np.arange(40)*30)<d.duration_s.to_numpy()[:,None])&(q<-.5)).sum(1)*30
    rows=[summarize('all',d)]
    for group,g in d.groupby('compensation'):
        rows.append(summarize(group,g))
        rows.append(summarize(group+'_recent_ref',g[(g.ref_age_s<=600)&(g.pre_kW>=1)]))
        rows.append(summarize(group+'_no_bridge',g[g.duration_s==g.active_s]))
    for site,g in d.groupby('site'):
        rows.append(summarize(f'site_{site}',g))
    s=d[d.site==6]
    for label,g in [('aux_le_1',s[s.aux_def_kW<=1]),('aux_gt_1',s[s.aux_def_kW>1])]:
        rows.append(summarize('06_'+label,g))
    meter=pd.read_csv(D/'meter_review.csv')
    rows.append(summarize('low_plus_13_as_recorded',pd.concat([d[d.compensation=='low'],meter],ignore_index=True).assign(neg_below_0p5_s=np.nan)))
    result=pd.DataFrame(rows)
    result.to_csv(R/'sensitivity.csv',index=False)
    print(result.round(3).to_string(index=False))
    files=[*sorted(D.glob('*.*')),ROOT/'data/raw_manifest.csv',*sorted(R.glob('*.csv')),
           *sorted((R/'figures').glob('*.*')),*sorted(ROOT.glob('src/*/*.py')),
           *sorted(ROOT.glob('experiments/*.py')),*sorted(ROOT.glob('tests/*.py'))]
    with (ROOT/'SHA256SUMS').open('w',encoding='utf-8') as out:
        for file in files:
            with file.open('rb') as fp:
                out.write(f"{hashlib.file_digest(fp,'sha256').hexdigest()}  {file.relative_to(ROOT).as_posix()}\n")

if __name__=='__main__':
    if (ROOT/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    main()

