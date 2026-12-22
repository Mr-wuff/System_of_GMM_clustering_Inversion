"""ASR R8. Fixed-pair full confirmation + predeclared 36-date raw window rematching.
No model retraining; no 2025 hyperparameter selection."""
from __future__ import annotations
import os,sys,json,hashlib,zipfile,shutil,time,getpass,math
from pathlib import Path
from datetime import datetime,timedelta,timezone
from email.utils import parsedate_to_datetime
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from tqdm.auto import tqdm
from threadpoolctl import threadpool_limits
import joblib

REPO="wuff-mann/ASR-CYGNSS-HGMM-Reproducibility"
REV="4c3dbe774406628dd2028c072b628a5a96d58655"
R4="diagnostics/R4_fds_anchored_safe_residual_moe"
ROOT="diagnostics/R8_smap_window_sensitivity_v1"
SUPPORT="code/ASR_CYGNSS_Colab_Support_v1_0.zip"
MODEL=R4+"/models/fds_gated_residual_gmr_2021_2023.joblib"
POLICY=R4+"/selection/frozen_safe_residual_policy_2024.json"
HASHES={SUPPORT:"6fbdc0c25fa7a38a6efd773e8e5aa0ec690ee2c7847b673cee13d58aa6f9bc2c",
        MODEL:"17e39fe9bdedc8c340b438355bc23c50ce6221abacedc27370d4d2c2717ed63c",
        POLICY:"629c48e02018d4c95b3fcf919b6fc7312738287908dabf36429a10bdfed93ef8"}
CYG="CYGNSS_L2_V3.2"; SMAP="SMAP_JPL_L2B_SSS_CAP_V5"; PROVIDER="POCLOUD"
WINDOWS={"15km_30min":(15.,30.),"25km_60min":(25.,60.),"50km_120min":(50.,120.)}
STRICT,STANDARD,BROAD=list(WINDOWS)
K=8; SEED=20260805; EPOCH=pd.Timestamp("2015-01-01",tz="UTC")
DAYS_PER_MONTH=(7,15,23)
FEATURE_COLS=["cyg_nbrcs","cyg_les","cyg_inc_angle","cyg_mss","cyg_swh"]
KEY=["cyg_time_sec","cyg_source_index","cyg_sc_num"]
RAW_FIELDS={"cyg_time_sec":"time_sec","cyg_source_index":"source_index","cyg_sc_num":"spacecraft",
            "cyg_wind_speed":"fds_wind","cyg_nbrcs":"nbrcs","cyg_les":"les","cyg_inc_angle":"incidence_deg",
            "cyg_mss":"mss","cyg_swh":"swh","cyg_lat":"lat","cyg_lon":"lon"}
POLICY_KNOTS=[0.,5.,10.,15.,20.,30.]
BINS=[0.,3.,5.,7.,10.,13.,15.,20.,25.,80.]
# Stats: N, paired squared errors, abs errors, signed errors, distances and time
NS=9

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text())
def dump(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+".part")
    t.write_text(json.dumps(o,indent=2,allow_nan=False));t.replace(p)
def canonical(o):return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def secret(k):
    try:
        from google.colab import userdata
        v=userdata.get(k)
    except Exception:v=None
    return v or os.environ.get(k) or getpass.getpass(k+": ")

def retry(fn,label,commit=False,attempts=5):
    for i in range(attempts):
        try:return fn()
        except Exception as e:
            r=getattr(e,"response",None);status=getattr(r,"status_code",None)
            transient=status in (429,408,500,502,503,504) or type(e).__name__ in ("ConnectionError","ConnectError","ReadError","WriteError","ReadTimeout","ConnectTimeout","Timeout","TimeoutError","RemoteProtocolError")
            if not transient or i+1==attempts:raise
            delay=min(120,5*2**i)
            if status==429:
                delay=3615 if commit else 90
                value=getattr(r,"headers",{}).get("Retry-After")
                if value:
                    try:delay=max(1,int(value))+5
                    except Exception:
                        try:delay=max(1,int((parsedate_to_datetime(value)-datetime.now(timezone.utc)).total_seconds()))+5
                        except Exception:pass
            print(f"{label}: temporary error HTTP={status}; retry in {delay} s",flush=True)
            for remaining in range(delay,0,-60):
                if delay>=120:print(f"cooldown {remaining}s",flush=True)
                time.sleep(min(remaining,60))

class Store:
    def __init__(self,work,contract,sync):
        from huggingface_hub import HfApi,hf_hub_download,CommitOperationAdd
        self.hfget=hf_hub_download;self.op=CommitOperationAdd;self.sync=sync
        self.token=secret("HF_TOKEN") if sync else None;self.api=HfApi(token=self.token)
        self.chash=hashlib.sha256(canonical(contract)).hexdigest()
        self.work=Path(work);self.base=self.work/"runs"/self.chash[:12]
        self.base.mkdir(parents=True,exist_ok=True);self.cache=self.work/"sources";self.cache.mkdir(parents=True,exist_ok=True)
        self.prefix=ROOT+"/"+contract["mode"].lower()+"_"+self.chash[:12]
        self.head=None;self.remote=set();self.queue={}
        if sync:
            self.head=retry(lambda:self.api.repo_info(REPO,repo_type="dataset").sha,"HF head")
            self.remote=set(retry(lambda:self.api.list_repo_files(REPO,repo_type="dataset",revision=self.head),"HF inventory"))
        p=self.base/"contract.json"
        if p.exists() and readj(p)!=contract:raise RuntimeError("Local contract mismatch")
        dump(p,contract);self.add("contract.json",p)
    def source(self,key,expected=None):
        p=Path(retry(lambda:self.hfget(REPO,key,repo_type="dataset",revision=REV,token=self.token,local_dir=str(self.cache)),"source "+key))
        exp=expected or HASHES.get(key)
        if exp and sha(p)!=exp:raise RuntimeError("Source hash mismatch "+key)
        return p
    def add(self,key,p):
        if self.sync:self.queue[key]=Path(p)
    def flush(self,label):
        if not self.queue:return
        def f():
            ops=[self.op(path_in_repo=self.prefix+"/"+k,path_or_fileobj=str(p)) for k,p in self.queue.items()]
            return self.api.create_commit(REPO,repo_type="dataset",operations=ops,commit_message="R8 "+label,parent_commit=self.head)
        receipt=retry(f,"HF "+label,commit=True)
        self.head=receipt.oid
        self.remote.update(self.prefix+"/"+k for k in self.queue);self.queue.clear()
    def task(self,name,fn,with_pairs=False):
        jrel="checkpoints/"+name+".json";prel="pairs/"+name+".parquet"
        j=self.base/jrel;p=self.base/prel
        j.parent.mkdir(parents=True,exist_ok=True);p.parent.mkdir(parents=True,exist_ok=True)
        published=self.prefix+"/"+jrel in self.remote
        if published:
            # Read remote receipt and verify the associated paired file before reuse.
            for rel,local in [(jrel,j)]+([(prel,p)] if with_pairs else []):
                if self.prefix+"/"+rel not in self.remote:raise RuntimeError("Incomplete published task "+name)
                file=retry(lambda rel=rel:self.hfget(REPO,self.prefix+"/"+rel,repo_type="dataset",revision=self.head,token=self.token,local_dir=str(self.work/"resume")),"resume "+rel)
                shutil.copy2(file,local)
        if j.exists():
            r=readj(j)
            if r.get("task")!=name or r.get("contract_sha256")!=self.chash:raise RuntimeError("Checkpoint contract mismatch "+name)
            if with_pairs and (not p.is_file() or sha(p)!=r.get("pairs_sha256")):raise RuntimeError("Checkpoint pairs hash mismatch "+name)
            if not published:
                self.add(jrel,j)
                if with_pairs:self.add(prel,p)
            print("Resume",name,flush=True);return r["result"]
        start=time.monotonic();print("Run",name,flush=True)
        result,df=fn()
        rec=dict(task=name,contract_sha256=self.chash,elapsed_seconds=time.monotonic()-start,result=result)
        if with_pairs:
            if df is None:raise RuntimeError("No pair table")
            tmp=p.with_suffix(".parquet.part");df.to_parquet(tmp,index=False,compression="zstd");tmp.replace(p)
            rec["pairs_sha256"]=sha(p);self.add(prel,p)
        dump(j,rec);self.add(jrel,j);return result

def dt_days(t):
    return (EPOCH+pd.to_timedelta(t,unit="s")).strftime("%Y-%m-%d").to_numpy() if isinstance(t,np.ndarray) else (EPOCH+pd.to_timedelta(t,unit="s")).dt.strftime("%Y-%m-%d").to_numpy()

def group_masks(y):
    d={"all":np.ones(len(y),bool),"5-15":(y>=5)&(y<15),"0-10":(y>=0)&(y<10),"10-20":(y>=10)&(y<20)}
    for a,b in zip(BINS[:-1],BINS[1:]):d[f"[{a:g},{b:g})"]=(y>=a)&(y<b)
    return d

def summarize(y,f,p,dist,t):
    a=f-y;b=p-y
    return [int(len(y)),float(np.dot(a,a)),float(np.dot(b,b)),float(np.abs(a).sum()),float(np.abs(b).sum()),float(a.sum()),float(b.sum()),float(dist.sum()),float(t.sum()/60.)]

def add_daily(scope,window,y,f,p,dist,dt,days,base=None,mask=None):
    # Group common samples by the standard-window reference, not a moving wind-bin definition.
    y=np.asarray(y,float);f=np.asarray(f,float);p=np.asarray(p,float);dist=np.asarray(dist,float);dt=np.asarray(dt,float);days=np.asarray(days)
    base=y if base is None else np.asarray(base,float)
    mask=np.ones(len(y),bool) if mask is None else np.asarray(mask,bool)
    groups=group_masks(base)
    out=[]
    valid=mask & np.isfinite(y)&np.isfinite(f)&np.isfinite(p)&np.isfinite(dist)&np.isfinite(dt)
    # No nonfinite matched rows are silently discarded.
    if np.count_nonzero(mask)!=np.count_nonzero(valid):raise RuntimeError("Non-finite values inside evaluation mask")
    for group,mm in groups.items():
        i=np.flatnonzero(valid&mm)
        if not len(i):continue
        # Vectorized day-block sufficient stats, avoiding per-day full-array scans.
        d,ii=np.unique(days[i],return_inverse=True)
        a=f[i]-y[i];b=p[i]-y[i]
        vs=[np.ones(len(i)),a*a,b*b,np.abs(a),np.abs(b),a,b,dist[i],dt[i]/60]
        arr=np.column_stack([np.bincount(ii,weights=v,minlength=len(d)) for v in vs])
        for day,row in zip(d,arr):
            r=row.tolist();r[0]=int(r[0])
            out.append(dict(scope=scope,window=window,group=group,day=str(day),stat=r))
    return out

def metrics(a):
    n,s0,s1,a0,a1,b0,b1,d,t=a
    if n<=0:return dict(n=0)
    q0=math.sqrt(s0/n);q1=math.sqrt(s1/n)
    return dict(n=int(n),rmse_fds=q0,rmse_model=q1,delta_rmse=q1-q0,rmse_improvement_pct=100*(q0-q1)/q0 if q0 else None,
                mae_fds=a0/n,mae_model=a1/n,bias_fds=b0/n,bias_model=b1/n,mean_distance_km=d/n,mean_time_min=t/n)

def aggregate(records):
    a=defaultdict(lambda:np.zeros(NS));days=defaultdict(set)
    for r in records:
        k=(r["scope"],r["window"],r["group"]);a[k]+=r["stat"];days[k].add(r["day"])
    out=[]
    for k,v in sorted(a.items()):
        scope,w,g=k;res=metrics(v)
        standard=metrics(a[(scope,STANDARD,g)]) if (scope,STANDARD,g) in a else {}
        out.append(dict(scope=scope,window=w,group=g,days=len(days[k]),**res,
            fds_rmse_shift_vs_standard=res["rmse_fds"]-standard["rmse_fds"] if standard else None,
            model_rmse_shift_vs_standard=res["rmse_model"]-standard["rmse_model"] if standard else None,
            delta_rmse_shift_vs_standard=res["delta_rmse"]-standard["delta_rmse"] if standard else None,
            n_ratio_vs_standard=res["n"]/standard["n"] if standard else None))
    return pd.DataFrame(out)

def bootstrap(records,rep=2000):
    """Resample synchronized UTC days across windows. Native samples may differ;
    common sample windows have identical CYGNSS IDs. No iid-pair bootstrap."""
    data=defaultdict(lambda:defaultdict(lambda:np.zeros(3)))
    for r in records:
        if r["group"] not in ("all","5-15"):continue
        data[(r["scope"],r["group"])][(r["day"],r["window"])]+=r["stat"][:3]
    rows=[]
    for (scope,group),v in sorted(data.items()):
        dates=sorted({a for a,b in v});ws=[w for w in WINDOWS if any(b==w for a,b in v)]
        if len(dates)<10:continue
        arr=np.stack([np.stack([v[(day,w)] for w in ws]) for day in dates])
        rng=np.random.default_rng(SEED);ix=rng.integers(0,len(dates),size=(rep,len(dates)))
        x=arr[ix].sum(axis=1);x0=arr.sum(axis=0)
        with np.errstate(divide="ignore",invalid="ignore"):
            r=np.sqrt(x[:,:,1:]/x[:,:,0,None]);r0=np.sqrt(x0[:,1:]/x0[:,0,None])
        delta=r[:,:,1]-r[:,:,0];delta0=r0[:,1]-r0[:,0]
        j=ws.index(STANDARD) if STANDARD in ws else None
        def ci(a):
            a=a[np.isfinite(a)]
            return [float(q) for q in np.quantile(a,[.025,.975])] if len(a)>=rep*.95 else [None,None]
        for i,w in enumerate(ws):
            lo,hi=ci(delta[:,i])
            row=dict(scope=scope,group=group,window=w,bootstrap_days=len(dates),delta_rmse=float(delta0[i]),ci_low=lo,ci_high=hi)
            if j is not None:
                shift=delta[:,i]-delta[:,j];slo,shi=ci(shift)
                flo,fhi=ci(r[:,i,0]-r[:,j,0])
                row.update(delta_shift_vs_standard=float(delta0[i]-delta0[j]),shift_ci_low=slo,shift_ci_high=shi,
                           fds_shift=float(r0[i,0]-r0[j,0]),fds_shift_ci_low=flo,fds_shift_ci_high=fhi)
            rows.append(row)
    return pd.DataFrame(rows)

def load_archive(st,month):
    """Recover exactly the original R4 monthly confirmation rows and stored predictions."""
    mm=f"2025-{month:02d}"
    cm=readj(st.source(f"manifests/months/{mm}.json"))
    pm=readj(st.source(R4+f"/confirmation_2025/month={month:02d}/manifest.json"))
    if pm["source"]!=cm["remote_path"] or pm["target_year_calibration"]:raise RuntimeError("Archive protocol changed")
    p=st.source(cm["remote_path"],cm["parquet_sha256"])
    q=st.source(R4+f"/confirmation_2025/month={month:02d}/part-000.parquet",pm["sha256"])
    cols=KEY+FEATURE_COLS+["cyg_wind_speed","cyg_prn","smap_spd","smap_lat","smap_lon","match_dist_km","match_time_diff_sec","cyg_file_id"]
    df=pd.read_parquet(p,columns=cols).sort_values("cyg_time_sec",kind="mergesort").reset_index(drop=True)
    pred=pd.read_parquet(q,columns=["cyg_time_sec","smap_spd","cyg_prn","cyg_inc_angle","fds_raw","r4_safe_residual"])
    cut=int(pm["excluded_first_5pct_rows"])
    assert len(df)==int(cm["rows"])==int(pm["rows_total"]) and 0<cut<len(df)
    cutoff=float(df.iloc[cut-1].cyg_time_sec)
    df=df.iloc[cut:].reset_index(drop=True)
    assert len(df)==len(pred)==int(pm["test_rows"])
    for col in ["cyg_time_sec","smap_spd","cyg_prn","cyg_inc_angle","cyg_wind_speed"]:
        other="fds_raw" if col=="cyg_wind_speed" else col
        if not np.array_equal(df[col].to_numpy(),pred[other].to_numpy()):raise RuntimeError("R4 source row alignment failed "+mm+" "+col)
    df["corrected"]=pred.r4_safe_residual.to_numpy(float)
    if not np.isfinite(df[["cyg_wind_speed","smap_spd","corrected","match_dist_km","match_time_diff_sec"]]).all().all():raise ValueError("Nonfinite archived pair")
    df["day"]=dt_days(df.cyg_time_sec.to_numpy())
    return df,dict(month=mm,rows=len(df),source_sha256=cm["parquet_sha256"],prediction_sha256=pm["sha256"],last_excluded_time=cutoff)

def fixed_month(st,month):
    d,meta=load_archive(st,month)
    y=d.smap_spd.to_numpy(float);f=d.cyg_wind_speed.to_numpy(float);p=d.corrected.to_numpy(float)
    dist=d.match_dist_km.to_numpy(float);dt=d.match_time_diff_sec.to_numpy(float);days=d.day.to_numpy()
    masks={STANDARD:np.ones(len(d),bool),STRICT:(dist<=15)&(dt<=1800)}
    rows=[]
    for w,m in masks.items():rows+=add_daily("published_fixed",w,y,f,p,dist,dt,days,mask=m)
    return dict(records=rows,archive=meta),None

def predict(df,bundle,policy):
    from asr_cygnss.features import make_features
    f=df.cyg_wind_speed.to_numpy(float)
    x=np.column_stack([make_features(*[df[c].to_numpy(float) for c in FEATURE_COLS]),f,np.log1p(f)])
    if not np.isfinite(x).all() or (f<0).any() or (f>80).any():raise RuntimeError("Input outside frozen model domain")
    lab=np.clip(np.digitize(f,[3,5,7,10]),0,4);delta=np.zeros(len(f),float)
    for e,obj in bundle["experts"].items():
        i=np.flatnonzero(lab==int(e))
        if len(i):delta[i]=obj.predict(x[i],chunk_size=50000)
    lam=np.interp(f,POLICY_KNOTS,policy["lambda_knots"])
    pos=np.interp(f,POLICY_KNOTS,policy["positive_cap_knots"]);neg=np.interp(f,POLICY_KNOTS,policy["negative_cap_knots"])
    rel=np.where(np.abs(delta)>float(policy["disagreement_threshold"]),float(policy["disagreement_shrink"]),1.)
    p=np.maximum(f+np.clip(lam*rel,0,1)*np.clip(delta,-neg,pos),0)
    if not np.isfinite(p).all():raise ValueError("Nonfinite frozen prediction")
    return p

def match_windows(cyg,smap,chunk=50000):
    """Exactly the original k=8 spatial-candidate procedure, varying only the two thresholds."""
    from asr_cygnss.collocate import latlon_to_unit,chord_to_km
    n=len(cyg["lat"]);k=min(K,len(smap["lat"]))
    if k<1:raise RuntimeError("Zero QC-passing SMAP data")
    tree=cKDTree(latlon_to_unit(smap["lat"],smap["lon"]))
    out={w:dict(idx=np.full(n,-1,dtype=np.int64),dist=np.full(n,np.nan),dt=np.full(n,np.nan)) for w in WINDOWS}
    for start in range(0,n,chunk):
        stop=min(n,start+chunk)
        chord,candidate=tree.query(latlon_to_unit(cyg["lat"][start:stop],cyg["lon"][start:stop]),k=k)
        if k==1:chord=chord[:,None];candidate=candidate[:,None]
        distance=chord_to_km(chord);td=np.abs(cyg["time_sec"][start:stop,None]-smap["time_sec"][candidate])
        for w,(km,mins) in WINDOWS.items():
            valid=(distance<=km)&(td<=mins*60.)
            score=np.where(valid,np.square(distance/km)+np.square(td/(mins*60)),np.inf)
            col=np.argmin(score,axis=1);ii=np.flatnonzero(np.isfinite(score[np.arange(len(score)),col]))
            sel=col[ii];j=start+ii
            out[w]["idx"][j]=candidate[ii,sel];out[w]["dist"][j]=distance[ii,sel];out[w]["dt"][j]=td[ii,sel]
    strict=out[STRICT]["idx"]>=0;std=out[STANDARD]["idx"]>=0;broad=out[BROAD]["idx"]>=0
    if (strict&~std).any() or (std&~broad).any():raise RuntimeError("Nested window match-set invariant failed")
    return out

def download_set(name,start,end,folder):
    import earthaccess
    from asr_cygnss.io import date_from_filename
    folder.mkdir(parents=True,exist_ok=True)
    temporal=(start.isoformat(),(end-timedelta(seconds=1)).isoformat())
    gs=retry(lambda:earthaccess.search_data(short_name=name,provider=PROVIDER,cloud_hosted=True,downloadable=True,temporal=temporal,count=-1),name+" CMR search")
    if not gs:raise RuntimeError("No CMR records "+name+" "+str(temporal))
    p=earthaccess.download(gs,local_path=str(folder),threads=8,show_progress=True)
    if len(p)!=len(gs) or any(not Path(a).is_file() or Path(a).stat().st_size==0 for a in p):raise RuntimeError(f"Incomplete raw {name} downloads {len(p)}/{len(gs)}")
    files=sorted({Path(a) for a in p})
    if len(files)!=len(gs):raise RuntimeError("Duplicate downloaded granule paths "+name)
    # Original file-date indexing (search may include overlapping neighboring orbits).
    files=sorted([a for a in files if start<=date_from_filename(a)<end],key=lambda a:(date_from_filename(a),str(a)))
    if not files:raise RuntimeError("No granules in filename-date range "+name)
    return files,dict(query_start=temporal[0],query_end=temporal[1],cmr_count=len(gs),used_files=[dict(name=a.name,size=a.stat().st_size,sha256=sha(a)) for a in files])

def raw_pairs(day,rawdir,bundle,policy):
    from asr_cygnss.io import read_cygnss_l2,read_smap_l2b,date_from_filename
    day0=pd.Timestamp(day,tz="UTC").to_pydatetime();end=day0+timedelta(days=1)
    # One UTC day of CYGNSS plus exactly the original three filename-date SMAP pool.
    cf,ca=download_set(CYG,day0,end,rawdir/"cygnss")
    sf,sa=download_set(SMAP,day0-timedelta(days=1),end+timedelta(days=1),rawdir/"smap")
    parts=[];counts=[]
    for p in sf:
        a=read_smap_l2b(p,(0,))
        counts.append(dict(name=p.name,qc_rows=len(a["lat"])))
        parts.append(a)
    smap={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
    sa["qc_rows_by_granule"]=counts
    del parts
    wide=[];qc=0;invalid=0;outside=0;day_start=(pd.Timestamp(day,tz="UTC")-EPOCH).total_seconds()
    for f in cf:
        cyg=read_cygnss_l2(f,min_range_correction_gain_db=3.,latitude_min=-40.,latitude_max=40.)
        # Use absolute CYGNSS UTC day, for aligned comparison to archived timestamps.
        mask=(cyg["time_sec"]>=day_start)&(cyg["time_sec"]<day_start+86400)
        outside+=int((~mask).sum());cyg={k:v[mask] for k,v in cyg.items()};qc+=len(cyg["lat"])
        if not len(cyg["lat"]):continue
        match=match_windows(cyg,smap)
        union=match[BROAD]["idx"]>=0
        fd=cyg["fds_wind"];ok=np.isfinite(fd)&(fd>=0)&(fd<=80)
        invalid+=int((union&~ok).sum());i=np.flatnonzero(union&ok)
        if not len(i):continue
        d=pd.DataFrame({col:cyg[src][i] for col,src in RAW_FIELDS.items()})
        # Reproduce the original archived feature and target precision before prediction.
        for col in d:
            if col=="cyg_time_sec":d[col]=d[col].astype("float64")
            elif col in ("cyg_source_index","cyg_sc_num"):d[col]=d[col].astype("int64")
            else:d[col]=d[col].astype("float32")
        d["granule"]=f.name;d["day"]=day;d["corrected"]=predict(d,bundle,policy)
        for w,m in match.items():
            a=m["idx"][i];valid=a>=0
            d["idx_"+w]=a;d["dist_"+w]=m["dist"][i].astype("float32");d["dt_"+w]=m["dt"][i].astype("float32")
            for name,src in [("ref","wind"),("ref_lat","lat"),("ref_lon","lon"),("ref_time","time_sec")]:
                z=np.full(len(i),np.nan);z[valid]=smap[src][a[valid]]
                d[name+"_"+w]=z if src=="time_sec" else z.astype("float32")
        wide.append(d)
    if not wide:raise RuntimeError(f"No raw rematched pairs for {day}")
    d=pd.concat(wide,ignore_index=True).sort_values("cyg_time_sec",kind="mergesort").reset_index(drop=True)
    if d.duplicated(KEY).any():raise RuntimeError("Duplicate CYGNSS identity")
    audit=dict(day=day,cygnss_qc_rows=qc,union_invalid_fds_excluded=invalid,cygnss_rows_outside_utc_day=outside,
               smap_qc_rows=len(smap["lat"]),cygnss_sources=ca,smap_sources=sa)
    return d,audit

def archive_audit(d,arch,day):
    a=arch[arch.day==day].copy()
    b=d[d["idx_"+STANDARD]>=0].copy()
    if a.duplicated(KEY).any() or b.duplicated(KEY).any():raise RuntimeError("Archive comparison duplicate keys "+day)
    cols=KEY+["cyg_wind_speed","smap_spd","smap_lat","smap_lon","corrected","match_dist_km","match_time_diff_sec"]
    sel=KEY+["cyg_wind_speed","corrected"]+[x+"_"+STANDARD for x in ("ref","ref_lat","ref_lon","dist","dt")]
    j=a[cols].merge(b[sel],on=KEY,how="inner",suffixes=("_arch","_new"),validate="one_to_one")
    n=len(j);den=len(a)+len(b)-n
    if n:
        dr=np.abs(j.smap_spd-j["ref_"+STANDARD]);ds=np.abs(j.smap_lat-j["ref_lat_"+STANDARD]);dl=np.abs(j.smap_lon-j["ref_lon_"+STANDARD])
        dp=np.abs(j.corrected_arch-j.corrected_new);df=np.abs(j.cyg_wind_speed_arch-j.cyg_wind_speed_new)
        dd=np.abs(j.match_dist_km-j["dist_"+STANDARD]);dt=np.abs(j.match_time_diff_sec-j["dt_"+STANDARD])
        same=(dr<=2e-5)&(ds<=2e-5)&(dl<=2e-5)&(df<=2e-5)&(dp<=2e-5)&(dd<=2e-4)&(dt<=2e-3)
        frac=float(np.mean(same));rmax=float(dr.max());pmax=float(dp.max())
    else:frac=0.;rmax=None;pmax=None
    jac=float(n/den) if den else 0.
    return dict(day=day,n_archive=len(a),n_rematched=len(b),n_intersection=n,jaccard=jac,aligned_match_agreement_fraction=frac,
        max_ref_abs_diff=rmax,max_frozen_prediction_abs_diff=pmax,standard_reproduced=bool(jac>=.995 and frac>=.995))

def raw_records(d,day):
    f=d.cyg_wind_speed.to_numpy(float);p=d.corrected.to_numpy(float);days=d.day.to_numpy()
    common=np.logical_and.reduce([d["idx_"+w].to_numpy()>=0 for w in WINDOWS])
    std=d["ref_"+STANDARD].to_numpy(float)
    out=[];coverage=[];change=[]
    for w in WINDOWS:
        idx=d["idx_"+w].to_numpy();native=idx>=0
        y=d["ref_"+w].to_numpy(float);dist=d["dist_"+w].to_numpy(float);dt=d["dt_"+w].to_numpy(float)
        out+=add_daily("rematch_native",w,y,f,p,dist,dt,days,mask=native)
        out+=add_daily("rematch_common",w,y,f,p,dist,dt,days,base=std,mask=common)
        coverage.append(dict(day=day,window=w,n_native=int(native.sum()),n_common=int(common.sum()),n_native_5_15=int((native&(y>=5)&(y<15)).sum()),
                         n_common_5_15=int((common&(std>=5)&(std<15)).sum())))
        n=int(common.sum());changed=int((common&(idx!=d["idx_"+STANDARD].to_numpy())).sum())
        diff=(y-std)[common]
        change.append(dict(day=day,window=w,n_common=n,n_changed_smap=changed,sum_abs_ref_change=float(np.abs(diff).sum()),sum_signed_ref_change=float(diff.sum())))
    return out,coverage,change

def raw_task(st,day,arch,meta,bundle,policy):
    # The sampled dates must fall after the exact original monthly confirmation cutoff.
    start=(pd.Timestamp(day,tz="UTC")-EPOCH).total_seconds()
    if start<=meta["last_excluded_time"]:raise RuntimeError("Fixed sample day touches excluded early-month anchors "+day)
    rawdir=st.work/"raw"/day
    d,a=raw_pairs(day,rawdir,bundle,policy)
    cmp=archive_audit(d,arch,day)
    print("Archive standard audit",cmp,flush=True)
    records,cov,change=raw_records(d,day)
    return dict(records=records,coverage=cov,reference_change=change,raw_source=a,reproduction=cmp),d

def plots(out,m,boot):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    names={STRICT:"15 km / 30 min",STANDARD:"25 km / 60 min",BROAD:"50 km / 120 min"}
    scopes=[("published_fixed","Archived pairs: fixed reference"),("rematch_native","Raw rematch: all matched samples"),("rematch_common","Raw rematch: common CYGNSS IDs")]
    for group in ("all","5-15"):
        fig,ax=plt.subplots(1,3,figsize=(12,4),layout="constrained")
        for a,(scope,title) in zip(ax,scopes):
            d=m[(m.scope==scope)&(m.group==group)].set_index("window")
            ws=[w for w in WINDOWS if w in d.index]
            if not ws:continue
            z=d.loc[ws];v=z.delta_rmse.to_numpy()
            a.bar(range(len(ws)),v,color=["#588bae" if w==STANDARD else "#8da7a1" for w in ws],width=.65)
            q=boot[(boot.scope==scope)&(boot.group==group)].set_index("window") if not boot.empty else pd.DataFrame()
            for i,w in enumerate(ws):
                if w in q.index and pd.notna(q.loc[w,"ci_low"]):
                    a.vlines(i,q.loc[w,"ci_low"],q.loc[w,"ci_high"],color="#222222")
            a.axhline(0,lw=.8,color="0.35");a.set_xticks(range(len(ws)),[names[w] for w in ws],rotation=20,ha="right")
            a.set_ylabel("RMSE(model) − RMSE(FDS) (m/s)");a.set_title(title,fontsize=10)
        for ext in ["png","pdf"]:fig.savefig(out/f"R8_window_delta_{group}.{ext}",dpi=300)
        plt.close(fig)

def run(mode="FULL",work="/content/asr_r8",sync=True,threads=2):
    import sklearn,scipy
    mode=mode.upper()
    if mode not in ("FULL","PILOT"):raise ValueError("Choose FULL or PILOT")
    if sklearn.__version__!="1.6.1":raise RuntimeError("Restart runtime after scikit-learn 1.6.1 install")
    if threads<1:raise ValueError("threads")
    months=list(range(1,13)) if mode=="FULL" else [1]
    days_per_month=list(DAYS_PER_MONTH) if mode=="FULL" else [7]
    dates=[f"2025-{m:02d}-{d:02d}" for m in months for d in days_per_month]
    contract=dict(format="ASR_R8_window_sensitivity_v1",code_sha256=sha(__file__),mode=mode,source_revision=REV,source_hashes=HASHES,months=months,raw_dates=dates,windows=WINDOWS,nearest_candidates=K,
       collection_cygnss=CYG,collection_smap=SMAP,smqf=[0],rcg_db=3.,latitude=[-40.,40.],model_frozen=True,threads=threads,
       versions=dict(numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,sklearn=sklearn.__version__))
    # JSON-equivalent contract (tuples converted to lists), stable across restart.
    contract=json.loads(canonical(contract))
    st=Store(work,contract,sync);print("HF result prefix",st.prefix,flush=True)
    z=st.source(SUPPORT);sup=Path(work)/"support";sup.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(z) as f:f.extractall(sup)
    sys.path.insert(0,str(sup))
    bundle=joblib.load(st.source(MODEL));policy=readj(st.source(POLICY))["selected_policy"]
    assert bundle["components"]==[16,24,32,48,64] and bundle["training_years"]==[2021,2022,2023] and bundle["fds_expert_edges_ms"]==[0.,3.,5.,7.,10.,80.]
    assert np.allclose(policy["alpha_knots"],1.)
    out=st.base/"reports";out.mkdir(exist_ok=True)
    fixed=[];raw=[];coverage=[];changes=[];repro=[];archive_meta=[];raw_source_meta=[]
    with threadpool_limits(limits=threads):
        for month in tqdm(months,desc="A: archived original confirmation"):
            result=st.task(f"fixed/month_{month:02d}",lambda:fixed_month(st,month))
            fixed+=result["records"];archive_meta.append(result["archive"])
            if month%3==0 or month==months[-1]:st.flush(f"archived confirmation through month {month:02d}")
        a=aggregate(fixed)
        a.to_csv(out/"published_fixed_metrics.csv",index=False)
        old=pd.read_csv(st.source(R4+"/confirmation_2025/confirmation_metrics.csv"))
        q=a[(a.window==STANDARD)&(a.group=="all")].iloc[0]
        comparison=[]
        for method,orig in [("fds","FDS raw"),("model","R4 safe residual")]:
            b=old[old.method==orig].iloc[0]
            comparison.append(dict(method=method,n_r8=int(q.n),n_original=int(b.n),rmse_r8=float(q["rmse_"+method]),rmse_original=float(b.rmse),
                rmse_abs_diff=float(abs(q["rmse_"+method]-b.rmse)),mae_abs_diff=float(abs(q["mae_"+method]-b.mae)),bias_abs_diff=float(abs(q["bias_"+method]-b.bias))))
        exact=bool(mode=="FULL" and all(r["n_r8"]==r["n_original"] and max(r["rmse_abs_diff"],r["mae_abs_diff"],r["bias_abs_diff"])<2e-5 for r in comparison))
        pd.DataFrame(comparison).to_csv(out/"published_confirmation_reproduction.csv",index=False)
        if mode=="FULL" and not exact:raise RuntimeError("Original full confirmation reproduction failed; inspect published_confirmation_reproduction.csv")
        for path in ["published_fixed_metrics.csv","published_confirmation_reproduction.csv"]:st.add("reports/"+path,out/path)
        st.flush("archived original confirmation validation")
        # Raw source acquisition begins only after archival reproduction succeeds.
        import earthaccess
        os.environ["EARTHDATA_USERNAME"]=secret("EARTHDATA_USERNAME")
        os.environ["EARTHDATA_PASSWORD"]=secret("EARTHDATA_PASSWORD")
        auth=earthaccess.login(strategy="environment",persist=False)
        for month in tqdm(months,desc="B: raw three-window rematch"):
            d,meta=load_archive(st,month)
            for day_n in days_per_month:
                day=f"2025-{month:02d}-{day_n:02d}"
                r=st.task(f"raw/{day}",lambda day=day:raw_task(st,day,d,meta,bundle,policy),with_pairs=True)
                raw+=r["records"];coverage+=r["coverage"];changes+=r["reference_change"];repro.append(r["reproduction"]);raw_source_meta.append(r["raw_source"])
                # Durable local pair table & receipt exist before removing raw granules.
                # HF monthly batches (3 days); if runtime dies before upload, re-download only that batch.
                shutil.rmtree(st.work/"raw"/day,ignore_errors=True)
            st.flush(f"raw date batch month {month:02d}")
            del d
        allr=fixed+raw;m=aggregate(allr);b=bootstrap(allr)
        m.to_csv(out/"window_sensitivity_metrics.csv",index=False)
        b.to_csv(out/"window_paired_bootstrap.csv",index=False)
        pd.DataFrame(coverage).to_csv(out/"raw_daily_coverage.csv",index=False)
        pd.DataFrame(repro).to_csv(out/"standard_reproduction_daily.csv",index=False)
        ch=pd.DataFrame(changes)
        ch.to_csv(out/"raw_reference_change_daily.csv",index=False)
        g=ch.groupby("window",as_index=False).sum(numeric_only=True)
        g["changed_reference_fraction"]=g.n_changed_smap/g.n_common.replace(0,np.nan)
        g["mean_abs_smap_ref_change_ms"]=g.sum_abs_ref_change/g.n_common.replace(0,np.nan)
        g["mean_signed_smap_ref_change_ms"]=g.sum_signed_ref_change/g.n_common.replace(0,np.nan)
        g.to_csv(out/"raw_reference_change_summary.csv",index=False)
        # Persist day blocks in one CSV, sufficient for reproducible paired inference.
        rows=[]
        for r in allr:rows.append({**{k:r[k] for k in ("scope","window","group","day")},**dict(zip(["n","sse_fds","sse_model","sae_fds","sae_model","sum_error_fds","sum_error_model","sum_distance_km","sum_time_min"],r["stat"]))})
        pd.DataFrame(rows).to_csv(out/"daily_sufficient_statistics.csv",index=False)
        status=dict(mode=mode,contract_sha256=st.chash,source_revision=REV,archived_confirmation_months=len(archive_meta),
            archived_confirmation_rows=int(q.n),archived_full_confirmation_reproduced=exact,raw_dates_planned=len(dates),raw_dates_completed=len(repro),predeclared_raw_dates=dates,
            raw_dates_standard_reproduced=sum(r["standard_reproduced"] for r in repro),all_raw_standard_reproduced=all(r["standard_reproduced"] for r in repro),
            raw_sample_scope="predeclared dates 7, 15, 23 of each 2025 month; not entire raw year",
            native_grouping="each window's SMAP reference",common_grouping="same CYGNSS identities; bins defined by standard SMAP reference",
            candidate_scope="original nearest 8 spatial candidates; NOT exhaustive spatiotemporal search",
            publication_comparison_ready=bool(mode=="FULL" and exact and len(repro)==len(dates) and all(r["standard_reproduced"] for r in repro)),
            limitations="Native window sets differ; common-set reference can change. Archived strict is filtering, not rematching. Standard audit threshold 99.5% Jaccard and match agreement; review all mismatches.")
        dump(out/"status.json",status);dump(out/"archived_source_manifest.json",archive_meta);dump(out/"raw_source_manifest.json",raw_source_meta)
        plots(out,m,b)
        for p in out.iterdir():
            if p.is_file():st.add("reports/"+p.name,p)
        st.add("code/r8_window_sensitivity.py",Path(__file__));st.flush("final window sensitivity reports")
    archive=shutil.make_archive(str(st.base/"ASR_R8_window_sensitivity_results"),"zip",out)
    print(json.dumps(status,indent=2));print("Result ZIP:",archive)
    print("HF:",f"https://huggingface.co/datasets/{REPO}/tree/main/{st.prefix}/reports")
    return out,archive
