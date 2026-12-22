"""ASR R6 / Major Comment 1. Frozen-model validation against NOAA/PMEL PIRATA and RAMA."""
from pathlib import Path
import os, json, hashlib, re, datetime as dt, xml.etree.ElementTree as ET, shutil, zipfile, getpass, base64, inspect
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
ROOT = "diagnostics/R6_independent_PIRATA_RAMA_validation_v2"
R4 = "diagnostics/R4_fds_anchored_safe_residual_moe"
MODEL = R4 + "/models/fds_gated_residual_gmr_2021_2023.joblib"
POLICY = R4 + "/selection/frozen_safe_residual_policy_2024.json"
MODEL_SHA = "17e39fe9bdedc8c340b438355bc23c50ce6221abacedc27370d4d2c2717ed63c"
POLICY_SHA = "471e94272dad7cffa77dc250e39fbee735db5b4c61f331c16e595c7a49a512ad"
ARRAYS=("PIRATA","RAMA")
CAT = "https://dods.ndbc.noaa.gov/thredds/catalog/oceansites/long_timeseries/{array}/catalog.xml"
HTTP = "https://dods.ndbc.noaa.gov/thredds/fileServer/"
TAO_ADVISORY = "https://www.weather.gov/source/datamgmt/DM092611.txt"
PREPARED_SHA = "a56f09c7ee20260183026d212dfa96304c23f532c3df1fd5aaae9b8da66e6872"
PREPARED_RAW = "https://raw.githubusercontent.com/Mr-wuff/System_of_GMM_clustering_Inversion/main/major_revision/R6_independent_PIRATA_RAMA_validation_v2/reference/"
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
    """Discover hourly mixed-mode OceanSITES records, not daily means or NDBC TAO."""
    for array in ARRAYS:
        url=CAT.format(array=array)
        root=xml(url)
        seen=set()
        for e in root.iter():
            if localname(e)!="dataset": continue
            name=e.get("name","")
            path=e.get("urlPath","")
            m=re.fullmatch(r"OS_(.+?)_(\d{6})_M_([A-Z]*M)_hr\.nc",name)
            if not m or not path or path in seen: continue
            seen.add(path)
            site,dep,typ=m.groups()
            modified=next((x.text for x in e if localname(x)=="date" and x.get("type")=="modified"),"")
            # A catalog modification strictly before the observation period cannot contain it.
            if modified and modified[:10]<"2025-01-01": continue
            yield dict(array=array,site=site,station=array+":"+site,deployment=dep,kind=typ,
                       resolution="hourly",source_modified=modified,url=urljoin(HTTP,path),name=name)

def scalar(v):
    a=np.ma.asarray(v[:],dtype=float).filled(np.nan).reshape(-1)
    if len(a)!=1 or not np.isfinite(a[0]): raise ValueError(f"Ambiguous/missing coordinate {v.name}")
    return float(a[0])

def get_series(n,name,lo,hi,depth_idx=None,dtype=float):
    """Read one physically identified sensor from TIME x height/depth x 1 x 1."""
    v=n.variables[name]
    if not v.dimensions or v.dimensions[0]!="TIME": raise ValueError(f"Incorrect time dimension of {name}: {v.dimensions}")
    key=[slice(lo,hi)]
    for dim,sz in zip(v.dimensions[1:],v.shape[1:]):
        if dim=="DEPTH" and depth_idx is not None: key.append(depth_idx)
        elif sz==1: key.append(0)
        else: raise ValueError(f"Ambiguous sensor dimension {name}: {dim}={sz}")
    if dtype==str:
        # NetCDF OceanSITES mode arrays are char S1. No implicit D/R assumption.
        a=np.ma.asarray(v[tuple(key)]).filled(b" ")
        return np.asarray(a).astype("U1").reshape(-1)
    return np.ma.asarray(v[tuple(key)],dtype=float).filled(np.nan).reshape(-1)

def measured(n,name,lo,hi,minimum,maximum,depth_idx=None):
    a=get_series(n,name,lo,hi,depth_idx)
    q=get_series(n,name+"_QC",lo,hi,depth_idx)
    if len(a)!=len(q): raise ValueError("QC length mismatch "+name)
    ok=np.isin(q,QC)&np.isfinite(a)&(a>=minimum)&(a<=maximum)
    if name+"_DM" in n.variables:
        d=get_series(n,name+"_DM",lo,hi,depth_idx,dtype=str)
    else: d=np.full(len(a),"U")
    d=np.where(np.isin(d,["R","P","D","M"]),d,"U")
    a[~ok]=np.nan
    return a,q,d

def check_units(n,name,standards,units):
    v=n.variables[name]
    sn=str(getattr(v,"standard_name","")).lower();u=str(getattr(v,"units","")).strip().lower()
    if sn not in standards or u not in units:
        raise ValueError(f"{name}: unsupported metadata {sn!r} {u!r}")

def decode_file(entry,path):
    import netCDF4
    from pycoare import coare_35
    stats=dict(**entry,sha256=sha(path),n=0)
    with netCDF4.Dataset(path) as n:
        actual_array=str(getattr(n,"array",getattr(n,"network",""))).upper()
        if actual_array!=entry["array"]: raise ValueError(f"Unexpected array {actual_array!r}")
        wanted=["WSPD","AIRT","RELH","TEMP"]
        missing=[k for k in wanted if k not in n.variables or k+"_QC" not in n.variables]
        if missing: return pd.DataFrame(),dict(**stats,status="NO_REQUIRED_FIELDS",reason=",".join(missing))
        tv=n.variables["TIME"];raw=np.ma.asarray(tv[:],dtype=float).filled(np.nan)
        calendar=getattr(tv,"calendar","standard")
        lower=netCDF4.date2num((START-pd.Timedelta(hours=3)).to_pydatetime(),tv.units,calendar=calendar)
        upper=netCDF4.date2num((END+pd.Timedelta(hours=3)).to_pydatetime(),tv.units,calendar=calendar)
        ii=np.flatnonzero(np.isfinite(raw)&(raw>=lower)&(raw<upper))
        if not len(ii): return pd.DataFrame(),dict(**stats,status="NO_PERIOD_COVERAGE")
        lo,hi=int(ii[0]),int(ii[-1]+1)
        ts=netCDF4.num2date(raw[lo:hi],tv.units,calendar=calendar,only_use_cftime_datetimes=False,only_use_python_datetimes=True)
        times=pd.to_datetime([d.isoformat() for d in ts],utc=True).tz_localize(None).round("s")
        check_units(n,"WSPD",{"wind_speed"},{"m/s","meters/second","m s-1","m s^-1"})
        check_units(n,"AIRT",{"air_temperature"},{"degree_celsius","degrees_celsius","degc"})
        check_units(n,"RELH",{"relative_humidity"},{"%","percent","1"})
        check_units(n,"TEMP",{"sea_water_temperature","sea_surface_temperature"},{"degree_celsius","degrees_celsius","degc"})
        w,wq,wd=measured(n,"WSPD",lo,hi,0,50)
        t,tq,td=measured(n,"AIRT",lo,hi,-5,45)
        rh,rq,rd=measured(n,"RELH",lo,hi,0,100)
        dep=np.ma.asarray(n["DEPTH"][:],dtype=float).filled(np.nan).reshape(-1)
        good=np.flatnonzero(np.isfinite(dep)&(dep>=0)&(dep<=2))
        if not len(good): return pd.DataFrame(),dict(**stats,status="NO_SHALLOW_TEMPERATURE")
        di=int(good[np.argmin(dep[good])])
        s,sq,sd=measured(n,"TEMP",lo,hi,0,40,di)
        zw=scalar(n["HEIGHTWIND"]);za=scalar(n["HEIGHTAIRT"]);zr=scalar(n["HEIGHTRELH"])
        lat=scalar(n["LATITUDE"]);lon=scalar(n["LONGITUDE"])
        if not all(0<h<=20 for h in (zw,za,zr)): raise ValueError("Invalid meteorological sensor height")
        if abs(lat)>40 or abs(lon)>360: raise ValueError("Invalid or out-of-domain coordinate")
        lon=(lon+180)%360-180
        p=np.full(len(w),np.nan);pq=np.full(len(w),np.nan);pd_mode=np.full(len(w),"U")
        pressure_status="not available"
        if "ATMS" in n.variables and "ATMS_QC" in n.variables:
            at=n["ATMS"];sn=str(getattr(at,"standard_name","")).lower()
            unit=str(getattr(at,"units","")).lower().strip()
            if sn in ("air_pressure","surface_air_pressure","air_pressure_at_mean_sea_level","air_pressure_at_sea_level"):
                if unit in ("pa","pascal","pascals"):
                    p,pq,pd_mode=measured(n,"ATMS",lo,hi,80000,110000);p=p/100;pressure_status="measured Pa"
                elif unit in ("hpa","mbar","mb","millibar","millibars","hectopascal","hectopascals"):
                    p,pq,pd_mode=measured(n,"ATMS",lo,hi,800,1100);pressure_status="measured hPa/mbar"
                else: pressure_status="unknown pressure unit: "+unit
        qc_hist={str(int(k)):int((wq==k).sum()) for k in np.unique(wq[np.isfinite(wq)])}
        stats.update(n_period=len(w),n_wind_qc=int(np.isfinite(w).sum()),wind_qc_counts=json.dumps(qc_hist),
                     n_air_qc=int(np.isfinite(t).sum()),n_rh_qc=int(np.isfinite(rh).sum()),n_sst_qc=int(np.isfinite(s).sum()),
                     wind_height=zw,air_height=za,rh_height=zr,sst_depth=dep[di],pressure_status=pressure_status)
        b=pd.DataFrame(dict(time=times,wind_raw=w,wind_qc=wq,air=t,air_qc=tq,rh=rh,rh_qc=rq,sst=s,sst_qc=sq,
                 wind_mode=wd,air_mode=td,rh_mode=rd,sst_mode=sd,pressure=p,pressure_qc=pq,pressure_mode=pd_mode,
                 wind_height=zw,air_height=za,rh_height=zr,sst_depth=dep[di],lat=lat,lon=lon))
        b=b[(b.time>=START-pd.Timedelta(hours=3))&(b.time<END+pd.Timedelta(hours=3))].dropna(subset=["wind_raw","air","rh","sst"]).copy()
        stats["n_joint_qc"]=len(b)
        if b.empty: return b,dict(**stats,status="NO_JOINT_QC")
        b["pressure_measured"]=b.pressure.notna();b["pressure_used"]=b.pressure.fillna(1013.25)
        c=coare_35(u=b.wind_raw.to_numpy(),t=b.air.to_numpy(),rh=b.rh.to_numpy(),zu=b.wind_height.to_numpy(),
                   zt=b.air_height.to_numpy(),zq=b.rh_height.to_numpy(),zrf=10.,ts=b.sst.to_numpy(),
                   p=b.pressure_used.to_numpy(),lat=b.lat.to_numpy(),jcool=0)
        b["buoy_u10n"]=np.asarray(c.velocities.u_n_rf).reshape(-1)
        b=b[np.isfinite(b.buoy_u10n)&b.buoy_u10n.between(0,60)].copy()
        b["mode_MET"]=np.where((b.wind_mode=="D")&(b.air_mode=="D")&(b.rh_mode=="D"),"D",
                     np.where((b.wind_mode=="R")&(b.air_mode=="R")&(b.rh_mode=="R"),"R","M"))
        b["station"]=entry["station"];b["deployment"]=entry["deployment"];b["array"]=entry["array"]
        b["source_MET"]=entry["url"];b["source_SST"]=entry["url"];b["source_BARO"]=entry["url"]
        stats["n"]=len(b);stats["n_5_15"]=int(b.buoy_u10n.between(5,15,inclusive="left").sum())
        stats["n_measured_pressure"]=int(b.pressure_measured.sum())
        return b,dict(**stats,status="OK" if len(b) else "NO_FINITE_COARE")

def prepare_buoys(cache,audit_path):
    from concurrent.futures import ThreadPoolExecutor,as_completed
    cache.mkdir(parents=True,exist_ok=True)
    entries=list(catalogue())
    print("PIRATA/RAMA catalog candidate files:",len(entries),flush=True)
    if not entries: raise RuntimeError("No eligible hourly PIRATA/RAMA catalog entries")
    audit=[];parts=[]
    # Only network I/O is threaded; netCDF4 decoding is serial (C library thread safety).
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(ncfile,e["url"],cache):e for e in entries}
        for job in tqdm(as_completed(jobs),total=len(jobs),desc="PIRATA/RAMA hourly files"):
            e=jobs[job]
            try:
                path=job.result()
                b,row=decode_file(e,path)
                if not b.empty and row["status"]=="OK": parts.append(b)
            except Exception as ex:
                row=dict(**e,n=0,status="ERROR",reason=f"{type(ex).__name__}: {ex}"[:500])
            audit.append(row)
            pd.DataFrame(audit).to_csv(audit_path,index=False)
            print(e["array"],e["site"],row["status"],f"N={row.get('n',0):,}",row.get("reason",""),flush=True)
    if not parts: raise RuntimeError(f"No accepted buoy data. Detailed audit: {audit_path}; QC=3 is never accepted.")
    b=pd.concat(parts,ignore_index=True)
    # Prefer D, then R, then other mode on duplicate station/times; use measured pressure as tie-break.
    b["mode_rank"]=b.mode_MET.map({"D":0,"R":1,"M":2}).fillna(3)
    b=b.sort_values(["station","time","mode_rank","pressure_measured","deployment"],ascending=[True,True,True,False,False]).drop_duplicates(["station","time"]).drop(columns="mode_rank").reset_index(drop=True)
    print(b.groupby("array").agg(records=("buoy_u10n","size"),stations=("station","nunique"),first=("time","min"),last=("time","max")).to_string(),flush=True)
    return b,pd.DataFrame(audit)

def prepared_reference(cache, out, package_path=None):
    """Use the publicly sourced, locally verified 26-file snapshot; SHA-check before use."""
    package=Path(package_path) if package_path else cache/"R6_PIRATA_RAMA_2025_Reference.zip"
    if not package.is_file():
        if package_path: raise FileNotFoundError(f"Prepared snapshot not found at {package}")
        parts=[]
        for i in range(6):
            url=PREPARED_RAW+f"reference_part_{i:02}.b64"
            r=get(url);parts.append(r.text.strip())
        content=base64.b64decode("".join(parts),validate=True)
        package.write_bytes(content)
    if sha(package)!=PREPARED_SHA:
        raise RuntimeError("Prepared reference ZIP SHA256 mismatch; delete cache or upload verified original")
    names=("pirata_rama_2025_u10n.parquet","source_inventory.csv","reference_manifest.json")
    with zipfile.ZipFile(package) as z:
        if set(z.namelist())!=set(names): raise RuntimeError("Unexpected ZIP members")
        for name in names: (out/name).write_bytes(z.read(name))
    m=json.loads((out/"reference_manifest.json").read_text())
    for name,digest in m["sha256"].items():
        if sha(out/name)!=digest: raise RuntimeError("Reference member hash mismatch: "+name)
    if hashlib.sha256(inspect.getsource(decode_file).encode()).hexdigest()!=m["decode_function_sha256"]:
        raise RuntimeError("Reference decode code differs from snapshot protocol")
    b=pd.read_parquet(out/names[0]);a=pd.read_csv(out/names[1])
    if len(b)!=m["rows_with_boundary_buffer"] or not set(b.array).issubset(set(ARRAYS)):
        raise RuntimeError("Invalid reference rows/arrays")
    for k in ("wind_qc","air_qc","rh_qc","sst_qc"):
        if not b[k].isin(QC).all(): raise RuntimeError("Invalid reference QC "+k)
    print("Prepared verified reference:",m["rows_2025"],"2025 rows,",m["stations_2025"],"sites;",m["rows_5_15"],"in 5–15 m/s",flush=True)
    return b,a,m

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
        for array,xx in x.groupby("ref_array"):
            rows.append(dict(window=window,subset="array:"+str(array),**metrics(xx)))
            rows.append(dict(window=window,subset="array:"+str(array)+" 5-15 m/s",**metrics(xx[xx.ref_buoy_u10n.between(5,15,inclusive="left")])))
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
                reference="PIRATA/RAMA hourly COARE3.5 10m neutral approximation; nominal fixed station coordinates; no current correction")
    if expected_days!=365: status["scientific_status"]="pilot interval, not final experiment"
    elif complete_days!=365: status["scientific_status"]="full scheduled year with reference-coverage gaps; report coverage and paired effect"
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

def run(mode="PILOT",work="/content/asr_r6_v2",reference_mode="PREPARED",package_path=None):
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
        policy_raw_sha256=sha(pp),policy_hash_format="canonical sorted JSON",code_sha256=source_hash,training=[2021,2022,2023],selection=2024,reference="NOAA/PMEL PIRATA and RAMA hourly winds, no SMAP used",tao_excluded_advisory=TAO_ADVISORY,
        date_period=["2025-01-01","2025-12-31"],windows=WINDOWS,quality_flags=list(QC),
        python=sys.version,sklearn=sklearn.__version__,pycoare=importlib.metadata.version("pycoare"),
        buoy_catalog=CAT,baseline="original CYGNSS FDS",source_citation="NOAA/PMEL Global Tropical Moored Buoy Array (GTMBA), PIRATA and RAMA; distributed via NOAA/NDBC OceanSITES.")
    dump(out/"provenance.json",provenance)
    # Immutable snapshot for consistent resume. Refuse mixing versions of data or code.
    snapshot=remote("buoys/pirata_rama_2025_u10n.parquet")
    if snapshot in existing:
        bp=hfget(snapshot);ap=hfget(remote("buoys/source_inventory.csv"))
        old=json.loads(hfget(remote("buoys/provenance.json")).read_text())
        assert old["code_sha256"]==source_hash and old["buoy_sha256"]==sha(bp) and old["support_sha256"]==sha(support),"Snapshot/code mismatch: use new experiment prefix"
        for k in ("python","sklearn","pycoare"):
            if old.get(k)!=provenance.get(k): print("Version difference on resume:",k,old.get(k),provenance.get(k))
        buoy=pd.read_parquet(bp)
    else:
        nc_cache=cache/"noaa";nc_cache.mkdir(exist_ok=True)
        ap=out/"source_inventory.csv";bp=out/"pirata_rama_2025_u10n.parquet"
        reference_mode=reference_mode.upper()
        provenance["reference_mode"]=reference_mode
        extra={}
        try:
            if reference_mode=="PREPARED":
                buoy,audit,manifest=prepared_reference(cache,out,package_path)
                provenance["prepared_package_sha256"]=PREPARED_SHA
                provenance["prepared_reference_manifest"]=manifest
                extra={"buoys/reference_manifest.json":out/"reference_manifest.json"}
            elif reference_mode=="DOWNLOAD":
                buoy,audit=prepare_buoys(nc_cache,ap);buoy.to_parquet(bp,index=False)
            else: raise ValueError("Choose PREPARED or DOWNLOAD reference mode")
        except Exception:
            if ap.is_file(): commit({"buoys/failed_source_inventory.csv":ap},"R6 v2 diagnostic: buoy preparation failed")
            raise
        provenance["buoy_sha256"]=sha(bp)
        dump(out/"provenance.json",provenance)
        commit({"buoys/pirata_rama_2025_u10n.parquet":bp,"buoys/source_inventory.csv":ap,
                "buoys/provenance.json":out/"provenance.json","code/r6_buoy_validation.py":source_path,**extra},"R6 v2 snapshot NOAA/PMEL PIRATA and RAMA hourly observations and code")
    audit=pd.read_csv(ap);print("Buoy input inventory:",audit.status.value_counts().to_dict())
    bh=sha(bp);print("Buoy records",len(buoy),"stations",buoy.station.nunique(),"snapshot",bh)
    if mode=="BUOYS_ONLY":
        print("Reference preparation completed, no CYGNSS download requested.")
        return
    if mode not in ("SMOKE","PILOT","FULL"): raise ValueError("Choose BUOYS_ONLY, SMOKE, PILOT or FULL")
    finish={"SMOKE":START+pd.Timedelta(days=7),"PILOT":START+pd.Timedelta(days=31),"FULL":END}[mode]
    dates=pd.date_range(START,finish,inclusive="left");frames=[];receipts=[]
    for day in tqdm(dates,desc=f"R6 PIRATA/RAMA-CYGNSS {mode}"):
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
            receipt=dict(day=key,n_pairs=0,n_valid_cygnss=0,granules=[],buoy_sha256=bh,code_sha256=source_hash,
                model_sha256=MODEL_SHA,policy_sha256=POLICY_SHA,complete=False,reason="no accepted reference coverage")
            receipt_file=out/"day.json";dump(receipt_file,receipt);commit({rfile:receipt_file},f"R6 no reference coverage {key}")
            receipts.append(receipt);continue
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
        commit(mapping,f"R6 complete paired CYGNSS-PIRATA/RAMA {key}")
        receipts.append(receipt)
        for p in paths: Path(p).unlink(missing_ok=True)
    results=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()
    report(results,out,sum(bool(r.get("complete")) for r in receipts),len(dates))
    status=json.loads((out/"status.json").read_text())
    status["calendar_traversal_complete"]=len(receipts)==len(dates)
    status["no_reference_days"]=[r["day"] for r in receipts if r.get("reason")=="no accepted reference coverage"]
    status["buoy_file_inventory"]=audit.status.value_counts().to_dict()
    status["buoy_file_errors_require_review"]=bool((audit.status=="ERROR").any())
    dump(out/"status.json",status)
    dump(out/"day_receipts.json",receipts)
    if not results.empty: results.to_parquet(out/"matched_pairs.parquet",index=False)
    names=["metrics.csv","status.json","day_receipts.json","wind_bin_rmse.png","window_delta.png","matched_pairs.parquet"]
    commit({f"reports/{mode.lower()}/{k}":out/k for k in names if (out/k).exists()},f"R6 {mode} report; independent PIRATA/RAMA validation")
    print("Results:",f"https://huggingface.co/datasets/{REPO}/tree/main/{ROOT}/reports/{mode.lower()}")
