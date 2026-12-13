"""DOE original 30 s release. Stream to local disk only."""
from pathlib import Path
import hashlib, os, zipfile, time, csv
from concurrent.futures import ThreadPoolExecutor
import requests
ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT))
from src.paths import CACHE_ROOT
RAW = CACHE_ROOT/'raw'
HOST = 'https://heatpumpdata.energy.gov'
def fetch(item):
    key,url=item
    dest=RAW/key
    part=dest.with_suffix(dest.suffix+'.part')
    for attempt in range(36):
        try:
            if not dest.exists():
                offset=part.stat().st_size if part.exists() else 0
                with requests.get(url,stream=True,headers={'Range':f'bytes={offset}-'} if offset else {},timeout=(12,18)) as r:
                    r.raise_for_status()
                    if r.status_code==206:
                        assert r.headers['Content-Range'].startswith(f'bytes {offset}-')
                    with part.open('ab' if r.status_code==206 else 'wb') as out:
                        start=time.monotonic()
                        for block in r.iter_content(65536):
                            out.write(block)
                            elapsed=time.monotonic()-start
                            if elapsed>14 and (out.tell()-(offset if r.status_code==206 else 0))/elapsed<85000 and attempt<29:
                                raise TimeoutError(f"slow transfer, resume at {out.tell()}")
                if key.endswith('.zip') and not zipfile.is_zipfile(part):
                    raise ValueError('incomplete ZIP')
                if key.endswith('.pdf') and part.open('rb').read(4)!=b'%PDF':
                    raise ValueError('invalid PDF')
                part.replace(dest)
            with dest.open('rb') as f:
                digest=hashlib.file_digest(f,'sha256').hexdigest()
            print(key,dest.stat().st_size,digest,flush=True)
            return [key,url,dest.stat().st_size,digest,'ok']
        except Exception as exc:
            print(key,attempt,repr(exc),flush=True)
            error=str(exc)
            time.sleep(min(8,1+attempt))
    return [key,url,0,'',error]

def download():
    RAW.mkdir(parents=True,exist_ok=True)
    files=[(f'site_{s}_hp_data_all.zip',HOST+f'/system/files/data/{'2024-12' if s==13 else '2024-09'}/site_{s}_hp_data_all.zip') for s in [*range(1,9),10,11,12,13]]
    with ThreadPoolExecutor(10) as pool:
        rows=list(pool.map(fetch,files))
    with (ROOT/'data/raw_manifest.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['file','url','bytes','sha256','status'])
        w.writerows(rows)

    return rows

import pandas as pd
import numpy as np
import json
from concurrent.futures import ProcessPoolExecutor
CACHE = RAW.parent/'clean'
RES = ROOT/'results'
# Tables 1, 4 and 5, NREL/TP-5500-84745. ft, resistance kW, stages, nominal cooling kBtu/h.
SPEC = {1:(380,15,3,58.5),2:(666,20,4,48),3:(5597,0,2,32.6),
        4:(499,15,3,46.5),5:(1648,20,4,34.8),6:(2002,15,1,46),
        7:(1876,20,4,46),8:(2487,20,3,47),10:(3570,10,2,34.8),
        11:(1843,20,2,45),12:(1843,9,None,47.5),13:(1900,10,2,36)}
SECOND = {2,3,5,6,8,10}
COLS = ('operating_mode steady_state_heating DB_outdoor RH_outdoor power_total '
        'power_indoor_total power_blower power_system_tot capacity_sens '
        'indoor_massflow DB_supply_AVG DB_return Cp_supply current_compressor').split()
def bounds(season):
    y = 2020+season
    return pd.Timestamp(y,10,1), pd.Timestamp(y+1,3,31)

def read_season(site,season):
    with np.load(CACHE/f'v2_{site}_{season}.npz') as z:
        return pd.DataFrame({k:z[k] for k in z.files if k!='time'},
                            index=pd.to_datetime(z['time'],unit='s'))

def audit(item):
    name,url,size,digest,status=item
    site=int(name.split('_')[1])
    elev,kw,stages,heat=SPEC[site]
    row=dict(site=site, equipment='variable-speed ducted ASHP',
             auxiliary='natural gas 90 kBtu/h' if site==3 else 'electric resistance',
             elevation_ft=elev,rated_aux_kW=kw,stages=stages,nominal_cooling_kBtuh=heat,
             s2_scheduled=site in SECOND,status=status)
    if status!='ok':
        return row, []
    tag=CACHE/f'{digest}_v2.json'
    if tag.exists() and all((CACHE/f'v2_{site}_{i}.npz').exists() for i in ([1,2] if site in SECOND else [1])):
        cached,fields=json.loads(tag.read_text())
        return {**cached,**row},fields
    print('scan',site,flush=True)
    path=RAW/name
    with zipfile.ZipFile(path) as archive:
        members=[m for m in archive.namelist() if m.endswith('.csv')]
        assert len(members)==1 and f'site_{site}_' in members[0],members
        row['csv_bytes']=archive.getinfo(members[0]).file_size
    blocks=[]
    missing=[]
    for part in pd.read_csv(path,chunksize=80000,low_memory=False):
        t=pd.to_datetime(part.pop('timestamp'),errors='raise',format='mixed')
        part.index=t
        missing.append(pd.DataFrame({'na':part.isna().sum(), 'sentinel':part.eq(-99).sum()}))
        blocks.append(part[COLS].replace(-99,np.nan).astype('float64'))
    table=pd.concat(blocks)
    del blocks
    miss=pd.concat(missing).groupby(level=0).sum()
    detail=[dict(site=site,field=k,rows=len(table),nan_count=int(v.na),minus99=int(v.sentinel),
                 missing_fraction=(v.na+v.sentinel)/len(table)) for k,v in miss.iterrows()]
    dt=table.index.to_series().diff().dt.total_seconds()
    row.update(raw_rows=len(table),fields=1+len(miss),first=str(table.index.min()),last=str(table.index.max()),
               dt_s=float(dt.mode().iloc[0]),irregular=int(dt.dropna().ne(30).sum()),
               duplicates=int(table.index.duplicated(keep=False).sum()),zip_crc='passed full read')
    table=table[~table.index.duplicated(keep=False)].sort_index()
    for season in (1,2):
        p=f's{season}_'
        left,right=bounds(season)
        a=table.loc[(table.index>=left)&(table.index<right)].copy()
        row[p+'rows']=len(a)
        if not len(a) or (season==2 and site not in SECOND):
            continue
        full=pd.date_range(left,right,freq='30s',inclusive='left')
        if not a.index.isin(full).all():
            raise ValueError(f'off grid {site}')
        row[p+'first']=str(a.index.min())
        row[p+'last']=str(a.index.max())
        row[p+'grid_missing']=1-len(a)/len(full)
        a=a.reindex(full)
        a.loc[~a.RH_outdoor.between(.001,1),'RH_outdoor']=np.nan
        a.loc[~a.DB_outdoor.between(-55,50),'DB_outdoor']=np.nan
        for k in COLS:
            row[p+k+'_missing']=float(a[k].isna().mean())
        residual=a.power_indoor_total-a.power_blower
        off=residual[a.operating_mode==1].dropna()
        row[p+'off_n']=len(off)
        row[p+'median_off_total_kW']=float(a.power_indoor_total[a.operating_mode==1].median())
        row[p+'off_signed_kW']=float(off.median())
        row[p+'indoor_below_fan_frac']=float((residual<-.05).mean())
        row[p+'mode6_steps']=int((a.operating_mode==6).sum())
        row[p+'indoor_max_kW']=float(a.power_indoor_total.max())
        calc=a.indoor_massflow*a.Cp_supply*(a.DB_supply_AVG-a.DB_return)
        row[p+'q_check_p99_W']=float((calc-a.capacity_sens).abs().quantile(.99))
        row[p+'system_check_p99_kW']=float((a.power_system_tot-a.power_total-a.power_indoor_total).abs().quantile(.99))
        if season==1:
            for q,key in [(.025,'lo'),(.50,'median'),(.975,'hi')]:
                row['standby_'+key+'_kW']=float(np.maximum(0,off.quantile(q)))
        np.savez(CACHE/f'v2_{site}_{season}.npz',time=full.to_numpy('datetime64[s]').astype('int64'),
                 **{k:a[k].to_numpy() for k in COLS})
    print('scanned',site,len(table),flush=True)
    row['eligibility']='gas' if site==3 else ('meter_review' if row['s1_indoor_below_fan_frac']>.05 else 'primary')
    tag.write_text(json.dumps([row,detail]))
    return row,detail

def safe_audit(item):
    try:
        return audit(item)
    except Exception as e:
        return dict(site=int(item[0].split('_')[1]),status=repr(e)),[]

def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    with (ROOT/'data/raw_manifest.csv').open(encoding='utf-8-sig') as f:
        expected={r['file']:r['sha256'] for r in csv.DictReader(f)}
    rows=download()
    observed={name:sha for name,_,_,sha,status in rows if status=='ok'}
    if observed!=expected:
        bad=sorted(k for k in set(expected)|set(observed) if expected.get(k)!=observed.get(k))
        raise RuntimeError(f'Archive unavailable or SHA-256 changed: {bad}')
    with ProcessPoolExecutor(3) as pool:
        result=list(pool.map(safe_audit,rows))
    df=pd.DataFrame([r for r,_ in result]).sort_values('site')
    df.to_csv(RES/'site_audit.csv',index=False)
    pd.DataFrame([r for _,details in result for r in details]).to_csv(RES/'field_audit.csv',index=False)
    print(df[['site','status']].to_string(index=False))
    if not df.status.eq('ok').all():
        raise RuntimeError('Incomplete audit. Inspect results/site_audit.csv.')

if __name__=='__main__':
    if (ROOT/'SHA256SUMS_RELEASE').exists():
        raise SystemExit('Protected release. Use reproduce.py with an external workspace.')
    main()


