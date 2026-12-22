"""ASR R6 / Major Comment 1. Frozen-model validation against NOAA TAO."""
from pathlib import Path
import os, json, hashlib, re, datetime as dt, xml.etree.ElementTree as ET, shutil, zipfile, getpass
from urllib.parse import urljoin
from collections import defaultdict
from typing import Any
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm.auto import tqdm

REPO = "wuff-mann/ASR-CYGNSS-HGMM-Reproducibility"
ROOT = "diagnostics/R6_independent_TAO_validation_v1"
R4 = "diagnostics/R4_fds_anchored_safe_residual_moe"
MODEL = R4 + "/models/fds_gated_residual_gmr_2021_2023.joblib"
POLICY = R4 + "/selection/frozen_safe_residual_policy_2024.json"
MODEL_SHA = "17e39fe9bdedc8c340b438355bc23c50ce6221abacedc27370d4d2c2717ed63c"
POLICY_SHA = "471e94272dad7cffa77dc250e39fbee735db5b4c61f331c16e595c7a49a512ad"
CAT = "https://dods.ndbc.noaa.gov/thredds/catalog/oceansites-tao/catalog.xml"
HTTP = "https://dods.ndbc.noaa.gov/thredds/fileServer/oceansites-tao/"
START, END = pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")
WINDOWS = [(25,60),(15,30),(50,120)]
EPOCH = pd.Timestamp("2015-01-01")
QC = (1,2)
SEED = 20260805
SESSION = requests.Session()
SESSION.mount("https://", HTTPAdapter(max_retries=Retry(total=4,backoff_factor=1,status_forcelist=[429,500,502,503,504])))
FDS_EXPERT_EDGES = (0.,3.,5.,7.,10.,80.)
POLICY_KNOTS = (0.,5.,10.,15.,20.,30.)
INFERENCE_CHUNK_SIZE = 50000
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False))
def secret(key):
    try:
        from google.colab import userdata
        v=userdata.get(key)
    except Exception: v=None
    return v or os.environ.get(key) or getpass.getpass(key+": ")
def get(url):
    r=SESSION.get(url,timeout=(20,120)); r.raise_for_status(); return r
def ncfile(url, cache):
    p=cache/url.rsplit("/",1)[-1]
    if not p.exists():
        tmp=p.with_suffix(".part")
        with SESSION.get(url,timeout=(20,120),stream=True) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)
        tmp.replace(p)
    return p
def xml(url): return ET.fromstring(get(url).content)
def localname(e): return e.tag.rsplit("}",1)[-1]
def catalogue():
    stations=[]
    for e in xml(CAT).iter():
        if localname(e)=="catalogRef":
            h=e.attrib.get("{http://www.w3.org/1999/xlink}href")
            if h: stations.append(urljoin(CAT,h))
    if not stations: raise RuntimeError("No TAO station catalogs discovered")
    for url in sorted(set(stations)):
        entries=[]
        for e in xml(url).iter():
            if localname(e)!="dataset": continue
            name=e.get("name","")
            m=re.fullmatch(r"OS_(.+?)_(.+?)-(\d{8})_([DR])_(MET|SST|BARO)_(10min|hourly)\.nc",name)
            if not m: continue
            station,dep,date,mode,kind,res=m.groups()
            date=pd.to_datetime(date,format="%Y%m%d")
            if date>=END+pd.Timedelta(days=1) or date<pd.Timestamp("2022-01-01"): continue
            entries.append(dict(station=station,deployment=dep+"-"+date.strftime("%Y%m%d"),mode=mode,kind=kind,resolution=res,url=HTTP+station+"/"+name))
        yield url, entries

def vec(v):
    a=np.ma.asarray(v[:],dtype=float).filled(np.nan).squeeze()
    if a.ndim>1: raise ValueError(f"Expected single sensor, found shape {a.shape} for {v.name}")
    return np.atleast_1d(a)
def scalar(v):
    a=vec(v)
    if len(a)!=1 or not np.isfinite(a[0]): raise ValueError(f"Ambiguous/missing coordinate {v.name}")
    return float(a[0])
def cf_time(v):
    import netCDF4
    a=vec(v)
    dates=netCDF4.num2date(a, v.units, calendar=getattr(v,"calendar","standard"),only_use_cftime_datetimes=False,only_use_python_datetimes=True)
    return pd.to_datetime([d.isoformat() for d in dates],utc=True).tz_localize(None).round("s")
def field(nc,name, valid_min,valid_max, units_check=None):
    v=nc.variables[name]
    if units_check and not units_check(str(v.units).lower(),str(getattr(v,"standard_name","")).lower()):
        raise ValueError(f"Unexpected units/standard_name for {name}: {v.units}")
    a=vec(v)
    q=vec(nc.variables[name+"_QC"])
    if len(q)!=len(a): raise ValueError(f"QC mismatch for {name}")
    a[~(np.isin(q,QC)&np.isfinite(a)&(a>=valid_min)&(a<=valid_max))]=np.nan
    return a,q

def decode_file(entry, cache):
    import netCDF4
    p=ncfile(entry["url"],cache)
    with netCDF4.Dataset(p) as n:
        times=cf_time(n.variables["TIME"])
        mask=(times>=START-pd.Timedelta(hours=3))&(times<END+pd.Timedelta(hours=3))
        if not mask.any(): return pd.DataFrame(),sha(p)
        kind=entry["kind"]
        if kind=="MET":
            w,q=field(n,"WSPD",0,50,lambda u,s:s=="wind_speed" and ("m/s" in u or "meter" in u or "m s" in u))
            air,aq=field(n,"AIRT",-5,45,lambda u,s:"celsius" in u)
            rh,rq=field(n,"RELH",0,100)
            h=scalar(n.variables["HEIGHT_WIND"])
            z=scalar(n.variables["HEIGHT"])
            # OceanSITES nominal fixed site, not a measured GPS track.
            lat=scalar(n.variables["LATITUDE"]);lon=scalar(n.variables["LONGITUDE"])
            frame=pd.DataFrame(dict(time=times,wind_raw=w,wind_qc=q,air=air,air_qc=aq,rh=rh,rh_qc=rq,
                     wind_height=h,air_height=z,lat=lat,lon=lon))
            frame=frame.dropna(subset=["wind_raw","air","rh"])
            frame=frame[(frame.wind_height>0)&(frame.air_height>0)]
        elif kind=="SST":
            a,q=field(n,"SST",0,40,lambda u,s:"celsius" in u)
            frame=pd.DataFrame(dict(time=times,sst=a,sst_qc=q)).dropna(subset=["sst"])
        else:
            name=next((k for k,v in n.variables.items() if getattr(v,"standard_name","") in ("air_pressure","surface_air_pressure","air_pressure_at_mean_sea_level") and not k.endswith("_QC")),None)
            if not name: raise ValueError("No atmospheric pressure variable (subsurface PRES is not allowed)")
            u=str(n.variables[name].units).lower().strip()
            if u in ("pa","pascal","pascals"): a,q=field(n,name,80000,110000);a=a/100
            elif u in ("hpa","mbar","mb","millibar","millibars","hectopascal","hectopascals"): a,q=field(n,name,800,1100)
            else: raise ValueError(f"Pressure units not understood: {u}")
            frame=pd.DataFrame(dict(time=times,pressure=a,pressure_qc=q)).dropna(subset=["pressure"])
        frame=frame[(frame.time>=START-pd.Timedelta(hours=3))&(frame.time<END+pd.Timedelta(hours=3))].copy()
        frame["source_"+kind]=entry["url"];frame["mode_"+kind]=entry["mode"]
        return frame,sha(p)

def prefer(frames,kind):
    if not frames: return pd.DataFrame()
    df=pd.concat(frames,ignore_index=True)
    if df.empty: return df
    return df.sort_values(["time","mode_"+kind,"source_"+kind]).drop_duplicates("time",keep="first").sort_values("time")
def prepare_buoys(cache):
    from pycoare import coare_35
    all_buoys=[]; audit=[]
    for cat, entries in tqdm(catalogue(),desc="TAO stations"):
        grouped=defaultdict(list)
        for e in entries: grouped[e["deployment"]].append(e)
        for dep, files in grouped.items():
            if not any(e["kind"]=="MET" for e in files): continue
            parts=defaultdict(list)
            for e in files:
                try:
                    f,h=decode_file(e,cache)
                    audit.append(dict(**e,sha256=h,n=len(f),status="ok"))
                    if not f.empty: parts[e["kind"]].append(f)
                except Exception as exc:
                    audit.append(dict(**e,status="ERROR",reason=str(exc)[:500]))
            met=prefer(parts["MET"],"MET");sst=prefer(parts["SST"],"SST");p=prefer(parts["BARO"],"BARO")
            if met.empty or sst.empty: continue
            b=pd.merge_asof(met,sst,on="time",direction="nearest",tolerance=pd.Timedelta(minutes=20)).dropna(subset=["sst"])
            if b.empty: continue
            if not p.empty: b=pd.merge_asof(b,p,on="time",direction="nearest",tolerance=pd.Timedelta(minutes=35))
            else: b["pressure"]=np.nan
            b["pressure_measured"]=b.pressure.notna()
            b["pressure_used"]=b.pressure.fillna(1013.25)
            # Primary: COARE neutral wind with measured meteorology, nominal pressure only when unavailable;
            # measured-pressure subset is reported separately; no sea-current correction.
            c=coare_35(u=b.wind_raw.to_numpy(), t=b.air.to_numpy(), rh=b.rh.to_numpy(),
              zu=b.wind_height.to_numpy(),zt=b.air_height.to_numpy(),zq=b.air_height.to_numpy(),
              zrf=10.,ts=b.sst.to_numpy(),p=b.pressure_used.to_numpy(),lat=b.lat.to_numpy(),
              jcool=0)
            b["buoy_u10n"]=np.asarray(c.velocities.u_n_rf)
            b=b[np.isfinite(b.buoy_u10n)&(b.buoy_u10n>=0)&(b.buoy_u10n<=60)].copy()
            b["station"]=files[0]["station"];b["deployment"]=dep;b["array"]="TAO"
            all_buoys.append(b)
    if not all_buoys: raise RuntimeError("No accepted buoy data (check audit/logs and NOAA coverage)")
    buoy=pd.concat(all_buoys,ignore_index=True).sort_values(["station","time","mode_MET","deployment"]).drop_duplicates(["station","time"])
    return buoy.reset_index(drop=True),pd.DataFrame(audit)

def xyz(lat,lon):
    a,b=np.deg2rad(lat),np.deg2rad(lon)
    return np.column_stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])
def match(c,b,km,mins):
    """Select one match per CYGNSS specular point, exact dual thresholds."""
    if b.empty: return np.array([],int),np.array([],int),np.array([]),np.array([])
    radius=2*np.sin(km/(2*6371.0088))
    cb=xyz(b.lat.to_numpy(),b.lon.to_numpy());cc=xyz(c.lat.to_numpy(),c.lon.to_numpy())
    loc=np.unique(cb,axis=0)
    idx=np.flatnonzero(cKDTree(loc).query(cc,k=1)[0]<=radius+1e-12)
    if not len(idx): return idx,idx,np.array([]),np.array([])
    bt=(b.time-EPOCH).dt.total_seconds().to_numpy()
    ct=c.cyg_time_sec.to_numpy()
    base=bt.min()
    scale=mins*60
    tree=cKDTree(np.column_stack([cb/radius,(bt-base)/scale]))
    qq=np.column_stack([cc[idx]/radius,(ct[idx]-base)/scale])
    neighbors=tree.query_ball_point(qq,r=np.sqrt(2)+1e-9)
    ii=[];jj=[];dd=[];tt=[]
    for i,js in zip(idx,neighbors):
        if not len(js): continue
        js=np.asarray(js)
        d=2*6371.0088*np.arcsin(np.minimum(np.linalg.norm(cb[js]-cc[i],axis=1)/2,1))
        delta=np.abs(bt[js]-ct[i])
        ok=(d<=km+1e-8)&(delta<=scale+1e-7)
        if not ok.any(): continue
        js,d,delta=js[ok],d[ok],delta[ok]
        k=np.lexsort((js,delta,d,(d/km)**2+(delta/scale)**2))[0]
        ii.append(i);jj.append(js[k]);dd.append(d[k]);tt.append(delta[k])
    return np.asarray(ii,int),np.asarray(jj,int),np.asarray(dd),np.asarray(tt)

def read_cyg(path):
    from asr_cygnss.io import read_cygnss_l2
    z=read_cygnss_l2(path,min_range_correction_gain_db=3.,latitude_min=-40.,latitude_max=40.)
    df=pd.DataFrame(dict(lat=z["lat"],lon=z["lon"],cyg_time_sec=z["time_sec"],cyg_wind_speed=z["fds_wind"],
        cyg_nbrcs=z["nbrcs"],cyg_les=z["les"],cyg_inc_angle=z["incidence_deg"],cyg_mss=z["mss"],
        cyg_swh=z["swh"],cyg_prn=z["prn"],source_index=z["source_index"],spacecraft=z["spacecraft"]))
    df["granule"]=Path(path).name
    fields=["lat","lon","cyg_time_sec","cyg_wind_speed","cyg_nbrcs","cyg_les","cyg_inc_angle","cyg_mss","cyg_swh"]
    return df[np.isfinite(df[fields]).all(axis=1)&df.cyg_wind_speed.between(0,80)&df.cyg_inc_angle.between(0,90)].reset_index(drop=True)

def fds_expert_label(fds: np.ndarray) -> np.ndarray:
    edges = np.asarray(FDS_EXPERT_EDGES, dtype=float)
    return np.clip(np.digitize(np.asarray(fds), edges[1:-1], right=False), 0, len(edges)-2).astype(np.int8)


def make_x(df: pd.DataFrame) -> np.ndarray:
    return make_features(
        df.cyg_nbrcs.to_numpy(float), df.cyg_les.to_numpy(float),
        df.cyg_inc_angle.to_numpy(float), df.cyg_mss.to_numpy(float),
        df.cyg_swh.to_numpy(float), ratio_epsilon=0.1,
        mss_epsilon=1e-4, zv_clip=500.0,
    )


def make_residual_x(df: pd.DataFrame) -> np.ndarray:
    fds = np.maximum(df.cyg_wind_speed.to_numpy(float), 0.0)
    return np.column_stack([make_x(df), fds, np.log1p(fds)])


def predict_residual(bundle: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    fds = df.cyg_wind_speed.to_numpy(float)
    labels = fds_expert_label(fds)
    x = make_residual_x(df)
    pred = np.zeros(len(df), dtype=np.float64)
    for cls, expert in bundle["experts"].items():
        idx = np.flatnonzero(labels == int(cls))
        if len(idx):
            pred[idx] = expert.predict(x[idx], chunk_size=INFERENCE_CHUNK_SIZE)
    return pred


def interpolate_by_fds(fds: np.ndarray, values: list[float] | tuple[float, ...]) -> np.ndarray:
    return np.interp(np.asarray(fds, float), np.asarray(POLICY_KNOTS, float), np.asarray(values, float))


def apply_safe_policy(fds: np.ndarray, residual_delta: np.ndarray, policy: dict[str, Any], return_aux: bool = False):
    fds = np.asarray(fds, float)
    source_delta = np.asarray(residual_delta, float)
    lam = interpolate_by_fds(fds, policy["lambda_knots"])
    pos_cap = interpolate_by_fds(fds, policy["positive_cap_knots"])
    neg_cap = interpolate_by_fds(fds, policy["negative_cap_knots"])
    clipped = np.clip(source_delta, -neg_cap, pos_cap)
    reliability = np.ones(len(fds), dtype=float)
    large = np.abs(source_delta) > float(policy["disagreement_threshold"])
    reliability[large] = float(policy["disagreement_shrink"])
    effective_lambda = np.clip(lam * reliability, 0.0, 1.0)
    correction = effective_lambda * clipped
    pred = np.maximum(fds + correction, 0.0)
    if return_aux:
        return pred, {
            "effective_lambda": effective_lambda,
            "raw_source_delta": source_delta,
            "clipped_delta": clipped,
            "correction": correction,
            "fallback": effective_lambda < 0.05,
            "large_disagreement": large,
        }
    return pred



def process_granule(path,bundle,policy,b,day):
    c=read_cyg(path)
    s=(day-EPOCH).total_seconds()
    c=c[c.cyg_time_sec.between(s,s+86400,inclusive="left")].reset_index(drop=True)
    if c.empty: return [],0
    frames=[]
    for km,mins in WINDOWS:
        i,j,d,t=match(c,b,km,mins)
        if not len(i): continue
        pairs=c.iloc[i].reset_index(drop=True).copy()
        ref=b.iloc[j].reset_index(drop=True).add_prefix("ref_")
        pairs=pd.concat([pairs,ref],axis=1)
        pairs["distance_km"]=d;pairs["time_difference_sec"]=t
        pairs["window"]=f"{km}km_{mins}min";pairs["day"]=day.strftime("%Y-%m-%d")
        raw=predict_residual(bundle,pairs)
        pred,aux=apply_safe_policy(pairs.cyg_wind_speed.to_numpy(),raw,policy,True)
        pairs["corrected"]=pred
        for k,v in aux.items(): pairs[k]=v
        if np.isfinite(pred).all(): frames.append(pairs)
        else: raise RuntimeError("Nonfinite frozen prediction")
    return frames,len(c)

def metrics(df, seed=SEED):
    if df.empty: return dict(n=0,days=0,stations=0)
    y=df.ref_buoy_u10n.to_numpy(); e0=df.cyg_wind_speed.to_numpy()-y;e1=df.corrected.to_numpy()-y
    rm0=np.sqrt(np.mean(e0**2));rm1=np.sqrt(np.mean(e1**2))
    out=dict(n=len(df),days=df.day.nunique(),stations=df.ref_station.nunique(),rmse_fds=rm0,rmse_model=rm1,
             delta_rmse=rm1-rm0,bias_fds=e0.mean(),bias_model=e1.mean(),delta_bias=(e1-e0).mean(),
             mae_fds=np.abs(e0).mean(),mae_model=np.abs(e1).mean(),
             corr_fds=pd.Series(y).corr(pd.Series(df.cyg_wind_speed.to_numpy())),
             corr_model=pd.Series(y).corr(pd.Series(df.corrected.to_numpy())),
             median_distance_km=df.distance_km.median(),median_time_min=df.time_difference_sec.median()/60,
             measured_pressure_fraction=df.ref_pressure_measured.mean())
    # paired bootstrap resampling UTC day blocks, preserving within-day spatial/dependence.
    g=pd.DataFrame(dict(day=df.day.to_numpy(),s0=e0**2,s1=e1**2,n=np.ones(len(e0)))).groupby("day").sum()
    if len(g)>=10:
        rng=np.random.default_rng(seed);a=g[["s0","s1","n"]].to_numpy()
        ix=rng.integers(0,len(a),size=(2000,len(a)));tot=a[ix].sum(axis=1)
        delta=np.sqrt(tot[:,1]/tot[:,2])-np.sqrt(tot[:,0]/tot[:,2])
        out["delta_ci_low"],out["delta_ci_high"]=np.quantile(delta,[.025,.975])
    return out

def report(data,out,complete_days,expected_days):
    rows=[]
    if data.empty:
        pd.DataFrame([dict(status="NO_MATCHED_PAIRS")]).to_csv(out/"metrics.csv",index=False)
        dump(out/"status.json",dict(complete_days=complete_days,expected_days=expected_days,scientific_status="no pairs"))
        return
    for window,x in data.groupby("window"):
        for subset,xx in [("all",x),("5-15 m/s",x[x.ref_buoy_u10n.between(5,15,inclusive="left")]),
          ("5-15 measured pressure",x[x.ref_buoy_u10n.between(5,15,inclusive="left")&x.ref_pressure_measured]),
          ("5-15 delayed-mode MET",x[x.ref_buoy_u10n.between(5,15,inclusive="left")&(x.ref_mode_MET=="D")])]:
            rows.append(dict(window=window,subset=subset,**metrics(xx)))
        for lo,hi in zip([0,3,5,7,10,13,15,20],[3,5,7,10,13,15,20,60]):
            xx=x[x.ref_buoy_u10n.between(lo,hi,inclusive="left")]
            rows.append(dict(window=window,subset=f"[{lo},{hi})",**metrics(xx)))
        for station,xx in x.groupby("ref_station"):
            rows.append(dict(window=window,subset="station:"+str(station),**metrics(xx)))
    tab=pd.DataFrame(rows);tab.to_csv(out/"metrics.csv",index=False)
    primary=data[(data.window=="25km_60min")&data.ref_buoy_u10n.between(5,15,inclusive="left")]
    # Declared minimum for descriptive evidence (NOT a significance/power guarantee).
    sufficient=len(primary)>=500 and primary.ref_station.nunique()>=5 and primary.day.nunique()>=30
    status=dict(complete_days=complete_days,expected_days=expected_days,primary_pairs=len(primary),
                primary_days=primary.day.nunique(),primary_stations=primary.ref_station.nunique(),
                full_period=(expected_days==365 and complete_days==365),
                sampling_gate_pass=bool(sufficient),scientific_status="report paired effect and CI; never assume positive",
                reference="TAO COARE3.5 10m neutral approximation; nominal fixed station coordinates; no current correction")
    if expected_days!=365 or complete_days!=365: status["scientific_status"]="partial interval, not final experiment"
    dump(out/"status.json",status)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5))
    q=tab[(tab.window=="25km_60min")&tab.subset.str.startswith("[")].dropna(subset=["rmse_fds"])
    if len(q):
        loc=np.arange(len(q));ax.bar(loc-.18,q.rmse_fds,.36,label="FDS");ax.bar(loc+.18,q.rmse_model,.36,label="Frozen correction")
        ax.set_xticks(loc,q.subset);ax.set_xlabel("Buoy U10N bins (m/s)");ax.set_ylabel("RMSE (m/s)");ax.legend()
    fig.tight_layout();fig.savefig(out/"wind_bin_rmse.png",dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    q=tab[(tab.subset=="5-15 m/s")].dropna(subset=["delta_rmse"])
    if len(q):
        ax.bar(q.window,q.delta_rmse);ax.axhline(0,color="k",lw=.8)
        if "delta_ci_low" in q:
            for i,row in enumerate(q.itertuples()):
                if np.isfinite(row.delta_ci_low): ax.vlines(i,row.delta_ci_low,row.delta_ci_high,color="black")
        ax.set_ylabel("Paired ΔRMSE (model − FDS), m/s")
    fig.tight_layout();fig.savefig(out/"window_delta.png",dpi=180);plt.close(fig)
    print(tab[tab.subset.isin(["all","5-15 m/s","5-15 measured pressure","5-15 delayed-mode MET"])].to_string(index=False))
    print(status)

def run(mode="FULL",work="/content/asr_r6"):
    import sys, joblib, earthaccess, sklearn, importlib.metadata
    from huggingface_hub import HfApi,hf_hub_download,CommitOperationAdd
    work=Path(work);work.mkdir(parents=True,exist_ok=True)
    cache=work/"cache";cache.mkdir(exist_ok=True)
    out=work/"results";out.mkdir(exist_ok=True)
    rawcache=work/"raw_granules";rawcache.mkdir(exist_ok=True)
    token=secret("HF_TOKEN");api=HfApi(token=token);api.repo_info(REPO,repo_type="dataset")
    os.environ["EARTHDATA_USERNAME"]=secret("EARTHDATA_USERNAME")
    os.environ["EARTHDATA_PASSWORD"]=secret("EARTHDATA_PASSWORD")
    earthaccess.login(strategy="environment",persist=False)
    def hfget(remote): return Path(hf_hub_download(REPO,remote,repo_type="dataset",token=token,local_dir=str(cache/"hf")))
    def commit(mapping,msg):
        ops=[CommitOperationAdd(path_in_repo=ROOT+"/"+remote,path_or_fileobj=str(p)) for remote,p in mapping.items()]
        return api.create_commit(repo_id=REPO,repo_type="dataset",operations=ops,commit_message=msg)
    def remote(remote): return ROOT+"/"+remote
    existing=set(api.list_repo_files(REPO,repo_type="dataset"))
    support=hfget("code/ASR_CYGNSS_Colab_Support_v1_0.zip")
    support_root=work/"support";support_root.mkdir(exist_ok=True)
    with zipfile.ZipFile(support) as z:z.extractall(support_root)
    sys.path.insert(0,str(support_root))
    global make_features
    from asr_cygnss.features import make_features
    mp,pp=hfget(MODEL),hfget(POLICY)
    assert sha(mp)==MODEL_SHA,"Frozen R4 model hash mismatch"
    meta=json.loads(pp.read_text())
    assert hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()==POLICY_SHA,"Frozen R4 canonical policy hash mismatch"
    bundle=joblib.load(mp);policy=meta["selected_policy"]
    assert bundle["training_years"]==[2021,2022,2023] and meta["selection_year"]==2024
    assert np.allclose(policy["alpha_knots"],1.)
    assert [bundle["experts"][k].n_components for k in sorted(bundle["experts"]) ]==[16,24,32,48,64]
    source_path=Path(__file__); source_hash=sha(source_path)
    provenance=dict(model_sha256=MODEL_SHA,policy_sha256=POLICY_SHA,support_sha256=sha(support),
        policy_raw_sha256=sha(pp),policy_hash_format="canonical sorted JSON",code_sha256=source_hash,training=[2021,2022,2023],selection=2024,reference="NOAA/NDBC TAO winds, no SMAP used",
        date_period=["2025-01-01","2025-12-31"],windows=WINDOWS,quality_flags=list(QC),
        python=sys.version,sklearn=sklearn.__version__,pycoare=importlib.metadata.version("pycoare"),
        buoy_catalog=CAT,baseline="original CYGNSS FDS",source_citation="These data were collected and made freely available by NOAA/NDBC.")
    dump(out/"provenance.json",provenance)
    # Immutable snapshot for consistent resume. Refuse mixing versions of data or code.
    snapshot=remote("buoys/tao_2025_u10n.parquet")
    if snapshot in existing:
        bp=hfget(snapshot);ap=hfget(remote("buoys/source_inventory.csv"))
        old=json.loads(hfget(remote("buoys/provenance.json")).read_text())
        assert old["code_sha256"]==source_hash and old["buoy_sha256"]==sha(bp) and old["support_sha256"]==sha(support),"Snapshot/code mismatch: use new experiment prefix"
        for k in ("python","sklearn","pycoare"):
            if old.get(k)!=provenance.get(k): print("Version difference on resume:",k,old.get(k),provenance.get(k))
        buoy=pd.read_parquet(bp)
    else:
        nc_cache=cache/"noaa";nc_cache.mkdir(exist_ok=True)
        buoy,audit=prepare_buoys(nc_cache)
        bp=out/"tao_2025_u10n.parquet";buoy.to_parquet(bp,index=False)
        ap=out/"source_inventory.csv";audit.to_csv(ap,index=False)
        provenance["buoy_sha256"]=sha(bp)
        dump(out/"provenance.json",provenance)
        commit({"buoys/tao_2025_u10n.parquet":bp,"buoys/source_inventory.csv":ap,
                "buoys/provenance.json":out/"provenance.json","code/r6_buoy_validation.py":source_path},"R6 snapshot NOAA TAO buoy observations and code")
    audit=pd.read_csv(ap);print("Buoy input inventory:",audit.status.value_counts().to_dict())
    bh=sha(bp);print("Buoy records",len(buoy),"stations",buoy.station.nunique(),"snapshot",bh)
    if mode not in ("SMOKE","PILOT","FULL"): raise ValueError("Choose SMOKE, PILOT or FULL")
    finish={"SMOKE":START+pd.Timedelta(days=7),"PILOT":START+pd.Timedelta(days=31),"FULL":END}[mode]
    dates=pd.date_range(START,finish,inclusive="left");frames=[];receipts=[]
    for day in tqdm(dates,desc=f"R6 TAO-CYGNSS {mode}"):
        key=day.strftime("%Y-%m-%d");rfile=f"daily/{key}.json";pfile=f"daily/{key}.parquet"
        if remote(rfile) in existing:
            receipt=json.loads(hfget(remote(rfile)).read_text())
            assert receipt["code_sha256"]==source_hash and receipt["buoy_sha256"]==bh and receipt["model_sha256"]==MODEL_SHA and receipt["policy_sha256"]==POLICY_SHA
            if receipt["n_pairs"]:
                p=hfget(remote(pfile));assert sha(p)==receipt["pairs_sha256"];frames.append(pd.read_parquet(p))
            receipts.append(receipt);continue
        # Include 2h margins in buoy time only; raw granules restricted by actual CYGNSS timestamps.
        b=buoy[(buoy.time>=day-pd.Timedelta(hours=2))&(buoy.time<day+pd.Timedelta(hours=26))].reset_index(drop=True)
        if b.empty:
            raise RuntimeError(f"No reference coverage {key}; cannot claim completed day")
        gs=earthaccess.search_data(short_name="CYGNSS_L2_V3.2",provider="POCLOUD",cloud_hosted=True,downloadable=True,
                                 temporal=(day.isoformat(),(day+pd.Timedelta(days=1)-pd.Timedelta(seconds=1)).isoformat()),count=-1)
        if not gs: raise RuntimeError(f"No CYGNSS granules returned for {key}; cannot mark complete")
        # No remote SMAP call. Each day must have every discovered granule readable.
        paths=earthaccess.download(gs,str(rawcache),threads=4)
        if len(paths)!=len(gs) or any(not Path(p).is_file() for p in paths):
            raise RuntimeError(f"Incomplete CYGNSS download {key}: {len(paths)}/{len(gs)}")
        daily=[];nvalid=0;granules=[]
        for p in paths:
            d,n=process_granule(p,bundle,policy,b,day);daily.extend(d);nvalid+=n
            granules.append(dict(name=Path(p).name,sha256=sha(p),valid_samples=n))
        if nvalid==0: raise RuntimeError(f"No QC-passing CYGNSS samples {key}")
        df=pd.concat(daily,ignore_index=True).drop_duplicates(["window","granule","source_index"]) if daily else pd.DataFrame()
        receipt=dict(day=key,n_pairs=len(df),n_valid_cygnss=nvalid,granules=granules,buoy_sha256=bh,
                     code_sha256=source_hash,model_sha256=MODEL_SHA,policy_sha256=POLICY_SHA,complete=True)
        mapping={}
        if len(df):
            p=out/"day.parquet";df.to_parquet(p,index=False);receipt["pairs_sha256"]=sha(p)
            mapping[pfile]=p;frames.append(df)
        receipt_file=out/"day.json";dump(receipt_file,receipt);mapping[rfile]=receipt_file
        commit(mapping,f"R6 complete paired CYGNSS-TAO {key}")
        receipts.append(receipt)
        for p in paths: Path(p).unlink(missing_ok=True)
    results=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    report(results,out,len(receipts),len(dates))
    status=json.loads((out/"status.json").read_text())
    status["buoy_file_inventory"]=audit.status.value_counts().to_dict()
    status["buoy_file_errors_require_review"]=bool((audit.status=="ERROR").any())
    dump(out/"status.json",status)
    dump(out/"day_receipts.json",receipts)
    if not results.empty: results.to_parquet(out/"matched_pairs.parquet",index=False)
    names=["metrics.csv","status.json","day_receipts.json","wind_bin_rmse.png","window_delta.png","matched_pairs.parquet"]
    commit({f"reports/{mode.lower()}/{k}":out/k for k in names if (out/k).exists()},f"R6 {mode} report; independent TAO validation")
    print("Results:",f"https://huggingface.co/datasets/{REPO}/tree/main/{ROOT}/reports/{mode.lower()}")
