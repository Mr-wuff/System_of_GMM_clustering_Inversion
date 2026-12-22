"""ASR R9: frozen-controller attribution. CPU-only. No fitting or target-year calibration."""
from __future__ import annotations
import hashlib, json, math, os, time, zipfile, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

REPO="wuff-mann/ASR-CYGNSS-HGMM-Reproducibility"
REV="4c3dbe774406628dd2028c072b628a5a96d58655"
BASE="diagnostics/R4_fds_anchored_safe_residual_moe"
POLICY_PATH=f"{BASE}/selection/frozen_safe_residual_policy_2024.json"
MONTHLY_PATH=f"{BASE}/selection/policy_exact_monthly_2024.csv"
POLICY_SHA="629c48e02018d4c95b3fcf919b6fc7312738287908dabf36429a10bdfed93ef8"
KNOTS=np.array([0,5,10,15,20,30],float)
EDGES=np.array([0,3,5,7,10,13,15,20,25,30],float)
EXPERT=np.array([0,3,5,7,10],float)
LAT=np.array([-40,-20,0,20,40],float)
MODELS=("fds","raw_gmr","nominal","symmetric_min","symmetric_mid","symmetric_max","swap_caps","no_cap","no_reliability")
STAGES=("raw_delta","clip_effect","lambda_effect","reliability_effect","floor_effect")
CLIP_DIAGNOSTICS=("positive_clip_effect_raw","negative_clip_effect_raw","positive_clip_effect_effective","negative_clip_effect_effective")
ATTR=("fds_error","nominal_error","correction","raw_delta","true_residual","raw_residual_error","asym_mid","asym_min","asym_max")
DAILY=("fds_error","nominal_error","correction","asym_mid","asym_min","asym_max","sq_fds","sq_nominal","sq_symmetric_mid")
HIST_EDGES={
 "reference_wind":np.arange(0,31,1.),"fds_wind":np.arange(0,31,1.),
 "raw_delta":np.arange(-10,10.01,.25),"true_residual":np.arange(-20,20.01,.5),
 "correction":np.arange(-4,4.01,.1),"raw_residual_error":np.arange(-20,20.01,.5),
 "latitude":np.arange(-40,41,5.),"longitude":np.arange(-180,181,15.),
 "incidence":np.arange(0,81,5.),"swh":np.arange(0,15.01,.5),
 "mss":np.arange(0,.101,.005),"nbrcs":np.array([0,1,2,3,5,10,15,20,30,50,100,200,500]),
 "les":np.array([0,.001,.01,.03,.1,.3,1,3,10,30,100,300]),
 "match_dist":np.arange(0,51,2.5),"match_time_abs":np.arange(0,7201,300.),
 "reliability":np.array([0,.75,.875,1,1.01]),"lambda":np.linspace(0,1.001,21),
}
EXPECTED25={"n":10153673,"fds_rmse":3.0913680982033505,"fds_bias":.7732745102224446,"fds_mae":2.0992818397366326,
 "nominal_rmse":3.0723462243095563,"nominal_bias":.7872131602749665,"nominal_mae":2.0661569562385487}
VERSION="R9_bias_mechanism_v1.2"
LEGACY_SCRIPTS={
    "R9_bias_mechanism_v1.1":"71f19df6d5ac9e1ec3c4471fae6e713e9beefff3a110bcf7396b7f3d0227a9dc",
    "R9_bias_mechanism_v1.0":"4e8c08eb7a8355fc246cbf922bed80c974c685ea51f84a15e5d64c48af3f8b4c",
}
CUT_RULE="round(0.05*n), stable ascending cyg_time_sec; 2025 manifest authoritative"
def expected_cut(n):
    return int(round(.05*int(n)))
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def write_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")),encoding="utf8");tmp.replace(p)
def jread(p):return json.loads(Path(p).read_text())
def labels(e):
    def s(x):return f"{x:g}"
    return [f"<{s(e[0])}"]+[f"{s(a)}–<{s(b)}" for a,b in zip(e[:-1],e[1:])]+[f"≥{s(e[-1])}"]
def retry(fn, attempts=5):
    for i in range(attempts):
        try:return fn()
        except Exception as e:
            status=getattr(getattr(e,"response",None),"status_code",None)
            if status in (401,403,404) or i==attempts-1:raise
            delay=min(120,4*2**i)
            if status==429:
                try:delay=max(delay,int(e.response.headers.get("Retry-After","300")))
                except Exception:delay=300
            print(f"Network retry {i+1}/{attempts}: {type(e).__name__}, waiting {delay}s",flush=True);time.sleep(delay)
class Store:
    def __init__(self,mode,work,token,upload=True):
        from huggingface_hub import HfApi
        self.work=Path(work);self.work.mkdir(parents=True,exist_ok=True)
        self.token=token;self.upload=upload;self.api=HfApi(token=token)
        self.contract={"version":VERSION,"source_repo":REPO,"source_revision":REV,
            "policy_sha256":POLICY_SHA,"script_sha256":sha(__file__),"mode":mode,"months":list(range(1,13)) if mode=="FULL" else [1],
            "bootstrap_seed":20261222,"bootstrap_replicates":2000,"wind_edges":EDGES.tolist(),
            "expert_edges":EXPERT.tolist(),"latitude_edges":LAT.tolist(),
            "protocols":["original","matched_5pct"],"cut_rule":CUT_RULE,"counterfactuals":list(MODELS),
            "hist_edges":{k:v.tolist() for k,v in HIST_EDGES.items()}}
        self.cid=hashlib.sha256(json.dumps(self.contract,sort_keys=True).encode()).hexdigest()
        # v1.0 / v1.1 used floor(5%); reuse only receipts with exactly the new rounded cut.
        oldbase={k:v for k,v in self.contract.items() if k!="cut_rule"}
        self.legacy=[]
        for ver,script_sha in LEGACY_SCRIPTS.items():
            con={**oldbase,"version":ver,"script_sha256":script_sha}
            cid=hashlib.sha256(json.dumps(con,sort_keys=True).encode()).hexdigest()
            self.legacy.append({"version":ver,"contract":con,"cid":cid,"root":self.work/cid[:12],
                "prefix":f"diagnostics/{ver}/{mode.lower()}_{cid[:12]}","verified":None})
        self.prefix=f"diagnostics/{VERSION}/{mode.lower()}_{self.cid[:12]}"
        self.root=self.work/self.cid[:12];self.root.mkdir(exist_ok=True)
        write_json(self.root/"contract.json",self.contract)
        if upload:
            if not token:raise RuntimeError("Set HF_TOKEN as a Colab Secret with dataset write access.")
            self.info=retry(lambda:self.api.repo_info(REPO,repo_type="dataset"));print("HF output:",self.prefix,flush=True)
    def get(self,path,revision=REV):
        from huggingface_hub import hf_hub_download
        return Path(retry(lambda:hf_hub_download(REPO,path,repo_type="dataset",revision=revision,token=self.token,cache_dir=str(self.work/"hf_cache"))))
    def read(self,path):return jread(self.get(path))
    def restore(self,name):
        p=self.root/"checkpoints"/name
        if not p.exists() and self.upload:
            from huggingface_hub.errors import EntryNotFoundError
            try:
                remote=self.get(f"{self.prefix}/checkpoints/{name}",revision="main")
                p.parent.mkdir(exist_ok=True);p.write_bytes(remote.read_bytes())
            except EntryNotFoundError:pass
        if p.exists():
            x=jread(p)
            if x["contract_id"]!=self.cid:raise RuntimeError("Checkpoint contract mismatch.")
            return x
        return self.restore_legacy(name,p)
    def restore_legacy(self,name,target):
        from huggingface_hub.errors import EntryNotFoundError
        y,m=map(int,name.removesuffix(".json").split("-"))
        ym=f"{y}-{m:02d}";part=f"month={m:02d}"
        branch=f"{BASE}/predictions/dev_2024" if y==2024 else f"{BASE}/confirmation_2025"
        pred=f"{branch}/{part}/part-000.parquet"
        coll=f"data/collocations/year={y}/{part}/part-000.parquet"
        for legacy in self.legacy:
            if y==2025 and legacy["version"].endswith("v1.0"):continue
            def locate(rel):
                local=legacy["root"]/rel
                if local.exists():return local
                if self.upload:
                    try:return self.get(f"{legacy['prefix']}/{rel}",revision="main")
                    except EntryNotFoundError:return None
                return None
            if legacy["verified"] is None:
                con=locate("contract.json")
                legacy["verified"]=bool(con and jread(con)==legacy["contract"])
                if con and not legacy["verified"]:raise RuntimeError("Legacy run contract differs from the expected settings.")
            if not legacy["verified"]:continue
            old=locate(f"checkpoints/{name}")
            if old is None:continue
            x=jread(old)
            if (x["contract_id"],x["year"],x["month"])!=(legacy["cid"],y,m):
                raise RuntimeError(f"Legacy checkpoint identity mismatch: {name}")
            a=x["audit"];pm=self.read(f"{branch}/{part}/manifest.json");cm=self.read(f"manifests/months/{ym}.json")
            cut=expected_cut(cm["rows"])
            if y==2025:
                if pm["rows_total"]!=cm["rows"] or pm["excluded_first_5pct_rows"]!=cut or pm["test_rows"]!=cm["rows"]-cut:
                    raise RuntimeError(f"Frozen confirmation manifest disagrees with rounded split: {ym}")
                n=pm["test_rows"]
            else:
                n=pm["rows"]
                if n!=cm["rows"]:raise RuntimeError(f"Development manifest mismatch {ym}")
            if not (a["year"]==y and a["month"]==m and a["aligned"] is True and
                    a["prediction_path"]==pred and a["collocation_path"]==coll and
                    a["prediction_sha256"]==pm["sha256"] and a["collocation_sha256"]==cm["parquet_sha256"] and
                    a["n"]==n and a["source_rows"]==cm["rows"]):
                raise RuntimeError(f"Legacy source audit mismatch: {name}")
            if a["excluded_5pct"]!=cut:
                # Deliberate recomputation, not a failed checkpoint and not relaxed alignment.
                print(f"{ym}: old cut {a['excluded_5pct']}, correct cut {cut}; recomputing",flush=True)
                return None
            if y==2025 and a.get("archive_max_abs_difference",math.inf)>2e-5:
                raise RuntimeError(f"Legacy 2025 prediction equivalence failed: {ym}")
            for prot,n_expected in (("original",n),("matched_5pct",n-cut if y==2024 else n)):
                agg=[r for r in x["aggregate"] if r["protocol"]==prot and r["group"]=="all"]
                daily=[r for r in x["daily"] if r["protocol"]==prot and r["group"]=="all"]
                hist=[r for r in x["histograms"] if r["protocol"]==prot]
                if len(agg)!=1 or agg[0]["n"]!=n_expected or sum(r["n"] for r in daily)!=n_expected or len(hist)!=len(HIST_EDGES) or any(r["n"]!=n_expected for r in hist):
                    raise RuntimeError(f"Legacy sufficient statistics count mismatch: {name}, {prot}")
            x["contract_id"]=self.cid
            a["migrated_from_contract"]=legacy["cid"];a["legacy_receipt_sha256"]=sha(old)
            a["split_rule"]=CUT_RULE
            write_json(target,x)
            print(f"Reused verified {legacy['version']} checkpoint {ym}",flush=True)
            return x
        return None
    def commit(self,files,message):
        if not self.upload:return None
        from huggingface_hub import CommitOperationAdd
        ops=[CommitOperationAdd(path_in_repo=f"{self.prefix}/{remote}",path_or_fileobj=str(local)) for remote,local in files.items()]
        # optimistic concurrency; do not overwrite unrelated paths
        return retry(lambda:self.api.create_commit(REPO,repo_type="dataset",operations=ops,commit_message=message,
           parent_commit=self.api.repo_info(REPO,repo_type="dataset").sha))
def frozen_policy(store):
    # The policy source path is selected from the fixed R4 archive, not mutable main.
    p=store.get(POLICY_PATH)
    if sha(p)!=POLICY_SHA:raise RuntimeError("Frozen policy SHA256 mismatch")
    j=jread(p);policy=j["selected_policy"]
    assert j["selection_year"]==2024 and j["training_years"]==[2021,2022,2023] and not j["target_year_information_used"]
    assert policy["policy_id"]=="random_0534" and policy["family"]=="residual" and policy["alpha_knots"]==[1.]*6
    return j,policy
def open_month(store,year,month,policy):
    ym=f"{year}-{month:02d}"; part=f"month={month:02d}"
    # Development and confirmation are archived in different directory trees.
    branch=f"{BASE}/predictions/dev_2024" if year==2024 else f"{BASE}/confirmation_2025"
    pred=f"{branch}/{part}/part-000.parquet"
    pm=store.read(f"{branch}/{part}/manifest.json")
    coll=f"data/collocations/year={year}/{part}/part-000.parquet"
    cm=store.read(f"manifests/months/{ym}.json")
    pp,cp=store.get(pred),store.get(coll)
    if sha(pp)!=pm["sha256"] or sha(cp)!=cm["parquet_sha256"]:raise RuntimeError(f"SHA mismatch {ym}")
    p=pd.read_parquet(pp)
    cn=["cyg_time_sec","cyg_wind_speed","smap_spd","cyg_prn","cyg_inc_angle","cyg_lat","cyg_lon","cyg_swh","cyg_mss","cyg_nbrcs","cyg_les","match_dist_km","match_time_diff_sec"]
    c=pd.read_parquet(cp,columns=cn)
    if not (pm["month"]==cm["month"]==ym and len(c)==cm["rows"]):
        raise RuntimeError(f"Source manifest row/month mismatch {ym}")
    cut=expected_cut(len(c))
    if year==2025:
        archived_cut=int(pm["excluded_first_5pct_rows"])
        if not (pm["rows_total"]==len(c) and archived_cut==cut and pm["test_rows"]==len(p)==len(c)-archived_cut):
            raise RuntimeError(f"Frozen split mismatch {ym}: source={len(c)}, rounded={cut}, archived={archived_cut}, prediction={len(p)}, manifest_test={pm['test_rows']}")
        cut=archived_cut
        if pm["target_year_calibration"] is not False or pm["frozen_policy"]!=policy:
            raise RuntimeError(f"Frozen policy mismatch {ym}")
        c=c.sort_values("cyg_time_sec",kind="stable").iloc[cut:].reset_index(drop=True)
        fcol="fds_raw"
    else:
        assert len(p)==pm["rows"] and pm["model"]==f"{BASE}/models/fds_gated_residual_gmr_2021_2023.joblib"
        fcol="cyg_wind_speed"
    if len(c)!=len(p):raise RuntimeError(f"Row count mismatch {ym}")
    for a,b in [(fcol,"cyg_wind_speed"),("cyg_time_sec","cyg_time_sec"),("smap_spd","smap_spd"),("cyg_prn","cyg_prn"),("cyg_inc_angle","cyg_inc_angle")]:
        if not np.array_equal(p[a].to_numpy(),c[b].to_numpy(),equal_nan=True):raise RuntimeError(f"Row alignment failed {ym}: {a}/{b}")
    f=p[fcol].to_numpy(float);y=p.smap_spd.to_numpy(float);raw=p.residual_gmr_delta.to_numpy(float)
    if not np.isfinite(np.stack([f,y,raw])).all():raise RuntimeError(f"Nonfinite frozen prediction values {ym}")
    t=p.cyg_time_sec.to_numpy(float)
    if not np.isfinite(t).all():raise RuntimeError(f"Bad timestamps {ym}")
    day=np.floor(t/86400).astype(int)
    cpvals={"latitude":c.cyg_lat.to_numpy(float),"longitude":(c.cyg_lon.to_numpy(float)+180)%360-180,
      "incidence":c.cyg_inc_angle.to_numpy(float),"swh":c.cyg_swh.to_numpy(float),"mss":c.cyg_mss.to_numpy(float),
      "nbrcs":c.cyg_nbrcs.to_numpy(float),"les":c.cyg_les.to_numpy(float),"match_dist":c.match_dist_km.to_numpy(float),
      "match_time_abs":np.abs(c.match_time_diff_sec.to_numpy(float))}
    saved=p.r4_safe_residual.to_numpy(float) if year==2025 else None
    audit={"year":year,"month":month,"n":len(p),"source_rows":cm["rows"],"excluded_5pct":cut,"split_rule":CUT_RULE,
           "prediction_path":pred,"collocation_path":coll,"prediction_sha256":pm["sha256"],"collocation_sha256":cm["parquet_sha256"],"aligned":True}
    return f,y,raw,t,day,cpvals,saved,audit
def controller(f,y,r,policy):
    L=np.interp(f,KNOTS,policy["lambda_knots"]);pos=np.interp(f,KNOTS,policy["positive_cap_knots"]);neg=np.interp(f,KNOTS,policy["negative_cap_knots"])
    rho=np.where(np.abs(r)>policy["disagreement_threshold"],policy["disagreement_shrink"],1.)
    clipped=np.clip(r,-neg,pos);pre=f+L*rho*clipped;nom=np.maximum(pre,0.)
    def pred(p,n,reliability=rho):return np.maximum(f+L*reliability*np.clip(r,-n,p),0.)
    mi=np.minimum(pos,neg);md=(pos+neg)/2;mx=np.maximum(pos,neg)
    forecasts={"fds":f,"raw_gmr":np.maximum(f+r,0.),"nominal":nom,"symmetric_min":pred(mi,mi),"symmetric_mid":pred(md,md),
      "symmetric_max":pred(mx,mx),"swap_caps":pred(neg,pos),"no_cap":np.maximum(f+L*rho*r,0.),"no_reliability":pred(pos,neg,1.)}
    stage={"raw_delta":r,"clip_effect":clipped-r,"lambda_effect":(L-1)*clipped,
           "reliability_effect":L*(rho-1)*clipped,"floor_effect":nom-pre}
    err=nom-y; corr=nom-f; checks=np.sum(np.stack(list(stage.values())),axis=0)-corr
    if np.max(np.abs(checks))>1e-10:raise RuntimeError("Stage conservation failed")
    asym={f"asym_{k}":nom-forecasts[f"symmetric_{k}"] for k in ("min","mid","max")}
    if min(float(x.min()) for x in asym.values()) < -1e-10:raise RuntimeError("Asymmetry sign invariant failed")
    v={**stage,**asym,"fds_error":f-y,"nominal_error":err,"correction":corr,"true_residual":y-f,"raw_residual_error":r-(y-f),
       "positive_clip_effect_raw":np.minimum(pos-r,0.),"negative_clip_effect_raw":np.maximum(-neg-r,0.),
       "positive_clip_effect_effective":L*rho*np.minimum(pos-r,0.),"negative_clip_effect_effective":L*rho*np.maximum(-neg-r,0.),
       "pos_clip":(r>pos).astype(float),"neg_clip":(r< -neg).astype(float),"raw_pos":(r>0).astype(float),"raw_neg":(r<0).astype(float),
       "corr_pos":(corr>0).astype(float),"corr_neg":(corr<0).astype(float),"lambda":L,"rho":rho,
       "pos_cap":pos,"neg_cap":neg,"asym_cap_gap":pos-neg,"large_disagreement":(rho<1).astype(float),"floor_active":(pre<0).astype(float)}
    for k,p in forecasts.items():
        e=p-y;v[f"bias_{k}"]=e;v[f"sq_{k}"]=e*e;v[f"abs_{k}"]=np.abs(e)
    return forecasts,v
def grouped(codes,labels_,v,sel,meta):
    ids=codes[sel];n=np.bincount(ids,minlength=len(labels_))
    sums={k:np.bincount(ids,weights=x[sel],minlength=len(labels_)) for k,x in v.items()}
    return [{**meta,"bin_index":i,"bin":label,"n":int(n[i]),**{k:float(x[i]) for k,x in sums.items()}} for i,label in enumerate(labels_) if n[i]]
def daily_group(day,codes,labels_,v,sel,meta):
    ud,dc=np.unique(day[sel],return_inverse=True);nb=len(labels_);ids=dc*nb+codes[sel]
    n=np.bincount(ids,minlength=len(ud)*nb);sums={k:np.bincount(ids,weights=v[k][sel],minlength=len(n)) for k in DAILY}
    return [{**meta,"day":int(ud[i//nb]),"bin_index":int(i%nb),"bin":labels_[i%nb],"n":int(n[i]),**{k:float(x[i]) for k,x in sums.items()}} for i in np.flatnonzero(n)]
def histogram(x,edges,sel,meta):
    z=x[sel]; finite=z[np.isfinite(z)];cnt=np.bincount(np.searchsorted(edges,finite,side="right"),minlength=len(edges)+1)
    return {**meta,"n":len(z),"finite":len(finite),"missing":int(len(z)-len(finite)),"sum":float(finite.sum()),"sum_sq":float(np.dot(finite,finite)),"counts":cnt.tolist()}
def process_month(store,year,month,policy,expected_month=None):
    f,y,r,t,day,cp,saved,a=open_month(store,year,month,policy)
    forecasts,v=controller(f,y,r,policy);n=len(f)
    a["reconstructed_rmse"]=float(np.sqrt(np.mean(v["sq_nominal"])))
    a["reconstructed_bias"]=float(v["nominal_error"].mean());a["fds_rmse"]=float(np.sqrt(v["sq_fds"].mean()))
    if saved is not None:
        e=forecasts["nominal"]-saved
        a["archive_max_abs_difference"]=float(np.max(np.abs(e)));a["archive_rmse"]=float(np.sqrt(np.mean((saved-y)**2)));a["archive_bias"]=float((saved-y).mean())
        if a["archive_max_abs_difference"]>2e-5:raise RuntimeError(f"Archived 2025 output failed equivalence: {a}")
    if expected_month is not None:
        a.update(expected_rmse=float(expected_month["rmse"]),expected_fds_rmse=float(expected_month["fds_rmse"]))
        if abs(a["expected_rmse"]-a["reconstructed_rmse"])>2e-5 or abs(a["expected_fds_rmse"]-a["fds_rmse"])>2e-5:raise RuntimeError(f"2024 monthly reproduction failed: {a}")
    h={"reference_wind":y,"fds_wind":f,"raw_delta":r,"true_residual":y-f,"correction":v["correction"],
       "raw_residual_error":v["raw_residual_error"],"reliability":v["rho"],"lambda":v["lambda"],**cp}
    lc,fc=np.searchsorted(LAT,cp["latitude"],side="right"),np.searchsorted(EDGES,f,side="right")
    # A missing latitude has an explicit separate bin.
    lc=np.where(np.isfinite(cp["latitude"]),lc,len(LAT)+1);ll=labels(LAT)+["missing"]
    groups={"all":(np.zeros(n,dtype=np.int16),["all"]),"reference_wind":(np.searchsorted(EDGES,y,side="right"),labels(EDGES)),
      "fds_wind":(fc,labels(EDGES)),"fds_expert":(np.searchsorted(EXPERT,f,side="right"),labels(EXPERT)),
      "fds_latitude":(fc*len(ll)+lc,[f"{x} | {z}" for x in labels(EDGES) for z in ll])}
    sels={"original":slice(None),"matched_5pct":slice(None)}
    if year==2024:
        order=np.argsort(t,kind="stable"); mask=np.ones(n,bool);mask[order[:a["excluded_5pct"]]]=False;sels["matched_5pct"]=mask
    ag=[];dy=[];hist=[]
    for protocol,sel in sels.items():
        meta={"year":year,"month":month,"protocol":protocol}
        for g,(codes,labs) in groups.items():
            ag.extend(grouped(codes,labs,v,sel,{**meta,"group":g}))
            if g in ("all","reference_wind","fds_wind"):
                dy.extend(daily_group(day,codes,labs,v,sel,{**meta,"group":g}))
        hist.extend(histogram(x,HIST_EDGES[k],sel,{**meta,"variable":k}) for k,x in h.items())
    return {"contract_id":store.cid,"year":year,"month":month,"audit":a,"aggregate":ag,"daily":dy,"histograms":hist}
def merge(df,keys):
    nums=[c for c in df.columns if c not in set(keys)|{"year","month","protocol","group","bin_index","bin","day"}]
    return df.groupby(keys,as_index=False,sort=True)[nums].sum()
def enrich(df):
    out=df.copy();n=out.n
    for k in dict.fromkeys(ATTR+STAGES+CLIP_DIAGNOSTICS+("pos_clip","neg_clip","raw_pos","raw_neg","corr_pos","corr_neg","lambda","rho","pos_cap","neg_cap","asym_cap_gap","large_disagreement","floor_active")):
        if k in out:out[k]=out[k]/n
    for m in MODELS:
        out[f"bias_{m}"]=out[f"bias_{m}"]/n;out[f"rmse_{m}"]=np.sqrt(out.pop(f"sq_{m}")/n);out[f"mae_{m}"]=out.pop(f"abs_{m}")/n
    out["delta_rmse"]=out.rmse_nominal-out.rmse_fds
    out["delta_abs_bias"]=out.bias_nominal.abs()-out.bias_fds.abs()
    return out
def shift_decomp(cells,group,field,protocol):
    s=cells[(cells.group==group)&(cells.protocol==protocol)].copy()
    index=["bin_index","bin"]
    if group=="fds_month":index=["month"]+index
    a=s[s.year==2024].set_index(index);b=s[s.year==2025].set_index(index)
    idx=a.index.union(b.index);na=a.n.reindex(idx,fill_value=0);nb=b.n.reindex(idx,fill_value=0)
    pa=na/na.sum();pb=nb/nb.sum()
    ma=a[field].reindex(idx);mb=b[field].reindex(idx)
    common=(na>0)&(nb>0)
    # Inputs are per-bin means. Explicitly separate nonoverlap rather than impute means.
    comp=((pb-pa)*(ma+mb)/2).where(common,0);within=((pb+pa)*(mb-ma)/2).where(common,0)
    non=(pb*mb.fillna(0)-pa*ma.fillna(0)).where(~common,0)
    delta=float((pb*mb.fillna(0)).sum()-(pa*ma.fillna(0)).sum())
    rows=pd.DataFrame({"n24":na,"n25":nb,"p24":pa,"p25":pb,"mean24":ma,"mean25":mb,"common_support":common,
                       "composition":comp,"within_bin":within,"nonoverlap":non},index=idx).reset_index()
    rows.insert(0,"field",field);rows.insert(0,"group",group);rows.insert(0,"protocol",protocol)
    summary={"protocol":protocol,"group":group,"field":field,"mean24":float((pa*ma.fillna(0)).sum()),
        "mean25":float((pb*mb.fillna(0)).sum()),"difference_25_minus_24":delta,"composition":float(comp.sum()),
        "within_bin":float(within.sum()),"nonoverlap":float(non.sum()),"support_mass24":float(pa[common].sum()),"support_mass25":float(pb[common].sum())}
    summary["identity_error"]=delta-summary["composition"]-summary["within_bin"]-summary["nonoverlap"]
    if abs(summary["identity_error"])>1e-10:raise RuntimeError("Shift identity failed")
    return summary,rows
def histogram_reports(hrs):
    merged={}
    for x in hrs:
        k=(x["protocol"],x["variable"],x["year"])
        if k not in merged:merged[k]={q:0 for q in ("n","finite","missing","sum","sum_sq")}|{"counts":np.zeros(len(x["counts"]),dtype=np.int64)}
        t=merged[k]
        for q in ("n","finite","missing","sum","sum_sq"):t[q]+=x[q]
        t["counts"]+=np.asarray(x["counts"])
    summary=[];counts=[]
    for protocol,var in sorted({k[:2] for k in merged}):
        a,b=(merged[(protocol,var,yr)] for yr in (2024,2025))
        p=a["counts"]/max(a["finite"],1);q=b["counts"]/max(b["finite"],1);m=(p+q)/2
        def kl(x):
            use=x>0;return float(np.sum(x[use]*np.log2(x[use]/m[use])))
        row={"protocol":protocol,"variable":var,"js_divergence_bits":(kl(p)+kl(q))/2 if a["finite"] and b["finite"] else np.nan,
             "total_variation":float(np.abs(p-q).sum()/2) if a["finite"] and b["finite"] else np.nan}
        for yr,t in zip((2024,2025),(a,b)):
            avg=t["sum"]/max(t["finite"],1);sd=np.sqrt(max(0,t["sum_sq"]/max(t["finite"],1)-avg**2))
            row.update({f"n{yr}":t["n"],f"finite{yr}":t["finite"],f"missing_fraction{yr}":t["missing"]/t["n"],
                        f"mean{yr}":avg if t["finite"] else np.nan,f"sd{yr}":sd if t["finite"] else np.nan})
        row["mean_difference"]=row["mean2025"]-row["mean2024"];summary.append(row)
        counts.extend({"protocol":protocol,"variable":var,"bin":lab,"bin_index":i,"n2024":int(a["counts"][i]),"n2025":int(b["counts"][i]),"p2024":p[i],"p2025":q[i]} for i,lab in enumerate(labels(HIST_EDGES[var])))
    return pd.DataFrame(summary),pd.DataFrame(counts)
def bootstrap(daily,nrep=2000):
    rng=np.random.default_rng(20261222);rows=[];replicates={}
    # Draw whole UTC days, including zero-count days for a given bin, to preserve pairing.
    for (year,protocol),year_df in daily.groupby(["year","protocol"]):
        days=np.sort(year_df.day.unique());nd=len(days)
        draws=rng.integers(0,nd,size=(nrep,nd));weights=np.array([np.bincount(d,minlength=nd) for d in draws],dtype=float)
        for (group,bi,lab),g in year_df.groupby(["group","bin_index","bin"]):
            g=g.groupby("day")[["n",*DAILY]].sum().reindex(days,fill_value=0)
            cnt=weights@g.n.to_numpy(float); valid=cnt>0
            denom=np.where(valid,cnt,np.nan)
            means={k:(weights@g[k].to_numpy(float))/denom for k in DAILY}
            means["delta_rmse"]=np.sqrt(means["sq_nominal"])-np.sqrt(means["sq_fds"])
            m={k:g[k].sum()/g.n.sum() for k in DAILY};m["delta_rmse"]=np.sqrt(m["sq_nominal"])-np.sqrt(m["sq_fds"])
            for k in ("fds_error","nominal_error","correction","asym_mid","asym_min","asym_max","delta_rmse"):
                arr=means[k];valid_count=int(np.isfinite(arr).sum());lo,hi=np.nanpercentile(arr,[2.5,97.5])
                rows.append({"year":year,"protocol":protocol,"group":group,"bin":lab,"bin_index":bi,"metric":k,"n":int(g.n.sum()),
                    "n_days_total":nd,"n_days_with_samples":int((g.n>0).sum()),"estimate":m[k],"ci95_low":lo,"ci95_high":hi,"valid_replicates":valid_count})
                replicates[(year,protocol,group,bi,lab,k)]=(arr,m[k])
    contrasts=[]
    for key,(arr,val) in replicates.items():
        yr,*rest=key
        if yr!=2024 or (2025,*rest) not in replicates:continue
        arr2,val2=replicates[(2025,*rest)];diff=arr2-arr
        if not np.isfinite(diff).any():continue
        lo,hi=np.nanpercentile(diff,[2.5,97.5]);protocol,group,bi,lab,k=rest
        contrasts.append({"protocol":protocol,"group":group,"bin":lab,"bin_index":bi,"metric":k,"difference_25_minus_24":val2-val,
                          "ci95_low":lo,"ci95_high":hi,"valid_replicates":int(np.isfinite(diff).sum())})
    return pd.DataFrame(rows),pd.DataFrame(contrasts)
def plot_results(out,bins,stages,cf,ds,hist):
    import matplotlib
    matplotlib.use("Agg",force=True)
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    fig,axs=plt.subplots(2,2,figsize=(13,8),layout="constrained")
    colors={"fds":"#777777","nominal":"#146A91"}
    for ax,yr in zip(axs[0],(2024,2025)):
        t=bins.query("year==@yr and protocol=='original' and group=='reference_wind'").sort_values("bin_index")
        x=np.arange(len(t));w=.36
        ax.bar(x-w/2,t.bias_fds,w,label="FDS",color=colors["fds"]);ax.bar(x+w/2,t.bias_nominal,w,label="Frozen R4",color=colors["nominal"])
        ax.set_xticks(x,t["bin"],rotation=45,ha="right");ax.axhline(0,color="black",lw=.6);ax.set_title(f"{yr}: SMAP reference wind bins");ax.set_ylabel("Signed bias (m/s)");ax.legend(frameon=False)
    a=axs[1,0];t=stages.query("protocol=='original' and group=='all'")
    x=np.arange(len(STAGES))
    for yr,dx,c in [(2024,-.18,"#2B8CBE"),(2025,.18,"#D97732")]:
        z=t[t.year==yr].set_index("stage").reindex(STAGES);a.bar(x+dx,z["mean_effect"],.34,label=str(yr),color=c)
    a.set_xticks(x,["Raw residual","Clipping","Lambda","Reliability","Floor"],rotation=25,ha="right");a.axhline(0,color="black",lw=.6);a.set_ylabel("Mean signed contribution (m/s)");a.legend(frameon=False);a.set_title("Controller stage attribution")
    a=axs[1,1];t=cf.query("year==2025 and protocol=='original' and group=='all'").set_index("method").reindex(["fds","nominal","symmetric_min","symmetric_mid","symmetric_max","no_cap"])
    a.scatter(t.bias,t.rmse,c=["#777777","#146A91","#D97732","#D97732","#D97732","#555555"],s=45)
    for k,row in t.iterrows():a.annotate(k.replace("_"," "),(row.bias,row.rmse),xytext=(4,5),textcoords="offset points",fontsize=8)
    a.set_xlabel("Signed bias (m/s)");a.set_ylabel("RMSE (m/s)");a.set_title("2025: counterfactual diagnostics")
    for ext in ("png","pdf"):fig.savefig(out/f"Fig_R9_bias_controller.{ext}",dpi=250,bbox_inches="tight")
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    a=axs[0]
    for var,ls in [("fds_wind","-"),("reference_wind","--")]:
        t=hist.query("protocol=='matched_5pct' and variable==@var").sort_values("bin_index")
        for yr,c in [(2024,"#2B8CBE"),(2025,"#D97732")]:a.plot(t.bin_index-1,t[f"p{yr}"],ls,c=c,label=f"{yr} {var.replace('_',' ')}")
    a.set_xlabel("Wind-speed bin lower edge (m/s)");a.set_ylabel("Probability");a.legend(frameon=False,fontsize=8);a.set_title("Harmonized protocol: wind distributions")
    a=axs[1];t=ds.query("protocol=='matched_5pct' and group=='fds_wind'").set_index("field").reindex(["fds_error","nominal_error","correction","raw_delta","asym_mid"])
    x=np.arange(len(t));w=.25
    for i,(k,c) in enumerate([("composition","#2B8CBE"),("within_bin","#D97732"),("nonoverlap","#777777")]):a.bar(x+(i-1)*w,t[k],w,label=k.replace("_"," "),color=c)
    a.scatter(x,t.difference_25_minus_24,marker="D",c="black",label="Total",s=22);a.axhline(0,c="black",lw=.6)
    a.set_xticks(x,["FDS bias","R4 bias","Correction","Raw residual","Asymmetry"],rotation=25,ha="right");a.set_ylabel("2025 − 2024 (m/s)");a.set_title("Exact composition / within-bin decomposition");a.legend(frameon=False,fontsize=8)
    for ext in ("png","pdf"):fig.savefig(out/f"Fig_R9_distribution_shift.{ext}",dpi=250,bbox_inches="tight")
    plt.close(fig)
def finalize(store,receipts,policy_doc):
    out=store.root/"results";out.mkdir(exist_ok=True)
    ag=pd.DataFrame([x for r in receipts for x in r["aggregate"]]);daily=pd.DataFrame([x for r in receipts for x in r["daily"]])
    keys=["year","protocol","group","bin_index","bin"]
    s=merge(ag,keys);bins=enrich(s);monthly=enrich(merge(ag.query("group=='all'"),keys+["month"]))
    total=bins.query("group=='all'").set_index(["year","protocol"]).n
    bins["sample_fraction"]=[r.n/total[(r.year,r.protocol)] for r in bins.itertuples()]
    bins["weighted_bias_change"]=bins.sample_fraction*bins.correction
    stages=[];cf=[]
    for r in bins.to_dict("records"):
        meta={k:r[k] for k in keys+["n","sample_fraction"]}
        for st in STAGES:stages.append({**meta,"stage":st,"mean_effect":r[st],"weighted_effect":r[st]*r["sample_fraction"]})
        for m in MODELS:
            cf.append({**meta,"method":m,"bias":r[f"bias_{m}"],"rmse":r[f"rmse_{m}"],"mae":r[f"mae_{m}"],
                       "delta_bias_vs_fds":r[f"bias_{m}"]-r["bias_fds"],"delta_rmse_vs_fds":r[f"rmse_{m}"]-r["rmse_fds"],
                       "delta_bias_vs_nominal":r[f"bias_{m}"]-r["bias_nominal"]})
    stages=pd.DataFrame(stages);cf=pd.DataFrame(cf)
    ac=bins[keys+["n","sample_fraction","pos_clip","neg_clip","pos_cap","neg_cap","asym_cap_gap","raw_pos","raw_neg","corr_pos","corr_neg",
        "correction","asym_min","asym_mid","asym_max",*CLIP_DIAGNOSTICS]].copy()
    ac["weighted_asym_mid"]=ac.sample_fraction*ac.asym_mid
    ac["positive_clip_effect_conditional"]=ac.positive_clip_effect_raw/ac.pos_clip.replace(0,np.nan)
    ac["negative_clip_effect_conditional"]=ac.negative_clip_effect_raw/ac.neg_clip.replace(0,np.nan)
    fmonths=enrich(merge(ag.query("group=='fds_wind'"),keys+["month"]));fmonths["group"]="fds_month"
    cells=pd.concat([bins,fmonths],ignore_index=True);summ=[];details=[]
    for prot in ("original","matched_5pct"):
        for group in ("reference_wind","fds_wind","fds_expert","fds_month","fds_latitude"):
            for field in ATTR:
                sm,de=shift_decomp(cells,group,field,prot);summ.append(sm);details.append(de)
    ds=pd.DataFrame(summ);dc=pd.concat(details,ignore_index=True)
    hist,hcounts=histogram_reports([x for r in receipts for x in r["histograms"]])
    boot,yearboot=bootstrap(daily)
    audit=pd.DataFrame([r["audit"] for r in receipts])
    expected={2025:EXPECTED25,2024:{"n":policy_doc["selection_metrics"]["n"],"nominal_rmse":policy_doc["selection_metrics"]["rmse"],
        "nominal_bias":policy_doc["selection_metrics"]["bias"],"nominal_mae":policy_doc["selection_metrics"]["mae"],"fds_rmse":policy_doc["selection_metrics"]["fds_rmse"]}}
    reproduction=[]
    full=store.contract["mode"]=="FULL"
    for yr,exp in expected.items():
        r=bins.query("year==@yr and group=='all' and protocol=='original'").iloc[0]
        for k,v in exp.items():
            col=k if k=="n" else "_".join(k.split("_")[::-1]);got=float(r[col]);ok=abs(got-v)<(0.5 if k=="n" else 2e-5) if full else None
            reproduction.append({"year":yr,"metric":k,"observed":got,"expected_full_year":v,"passed_full_year":ok})
    reproduction=pd.DataFrame(reproduction);passed=bool(reproduction.passed_full_year.eq(True).all()) if full else None
    for name,df in {"bias_by_wind_bin":bins,"asymmetric_clipping_by_wind_bin":ac,"controller_stage_decomposition":stages,"counterfactual_metrics":cf,"monthly_bias":monthly,
       "shift_decomposition":ds,"shift_cells":dc,"distribution_shift":hist,"distribution_histograms":hcounts,
       "bias_bootstrap":boot,"year_shift_bootstrap":yearboot,"source_audit":audit,"reproduction_check":reproduction,"daily_sufficient_statistics":daily}.items():
        df.to_csv(out/f"{name}.csv",index=False,float_format="%.12g")
    if full and not passed:
        write_json(out/"status.json",{"status":"FAILED_REPRODUCTION","contract_id":store.cid})
        raise RuntimeError("Full-year frozen reproduction failed; inspect reproduction_check.csv. No final publication.")
    plot_results(out,bins,stages,cf,ds,hcounts)
    status={"status":"FULL_COMPLETE" if full else "PILOT_COMPLETE","contract_id":store.cid,"source_revision":REV,"mode":store.contract["mode"],
       "completed_months":len(receipts),"full_year_reproduction_passed":passed,"upload_prefix":store.prefix,
       "note":"Retrospective diagnostics only; no retraining, policy selection or calibration; 2024 selection and 2025 confirmation are not equivalent independent test sets."}
    write_json(out/"status.json",status);write_json(out/"contract.json",store.contract);write_json(out/"frozen_policy.json",policy_doc)
    zipname=store.root/f"ASR_R9_bias_mechanism_{store.contract['mode'].lower()}_results.zip"
    with zipfile.ZipFile(zipname,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):z.write(p,p.name)
    return out,zipname,status
def run(mode="FULL",work="/content/asr_r9",token=None,upload=True):
    if mode not in ("FULL","PILOT"):raise ValueError("MODE must be FULL or PILOT")
    store=Store(mode,work,token,upload);policy_doc,policy=frozen_policy(store)
    monthref=pd.read_csv(store.get(MONTHLY_PATH));monthref=monthref.loc[monthref.policy_id==policy["policy_id"]].set_index("month")
    receipts=[];pending={}
    for year,month in tqdm([(y,m) for y in (2024,2025) for m in store.contract["months"]],desc="Frozen monthly archives"):
        name=f"{year}-{month:02d}.json";p=store.root/"checkpoints"/name
        receipt=store.restore(name)
        if receipt is None:
            expected=monthref.loc[f"{year}-{month:02d}"] if year==2024 else None
            receipt=process_month(store,year,month,policy,expected);write_json(p,receipt)
            pending[f"checkpoints/{name}"]=p
        elif upload:
            # local checkpoints might not have reached HF before interruption; include in next idempotent upload batch
            pending[f"checkpoints/{name}"]=p
        if year==2024:
            ref=monthref.loc[f"{year}-{month:02d}"]
            a=receipt["audit"]
            if abs(float(ref["rmse"])-a["reconstructed_rmse"])>2e-5 or abs(float(ref["fds_rmse"])-a["fds_rmse"])>2e-5:
                raise RuntimeError(f"Restored 2024 monthly metric failed: {year}-{month:02d}")
        receipts.append(receipt)
        print(f"{year}-{month:02d} N={receipt['audit']['n']:,} RMSE={receipt['audit']['reconstructed_rmse']:.6f}",flush=True)
        if len(pending)>=3:
            store.commit({"contract.json":store.root/"contract.json",**pending},f"R9 {mode}: checkpoint through {year}-{month:02d}");pending={}
    if pending:store.commit({"contract.json":store.root/"contract.json",**pending},f"R9 {mode}: monthly checkpoints")
    out,z,status=finalize(store,receipts,policy_doc)
    files={f"results/{p.name}":p for p in out.iterdir()}|{z.name:z,"source/r9_bias_mechanism.py":Path(__file__),"contract.json":store.root/"contract.json"}
    result=store.commit(files,f"R9 {mode}: final bias mechanism and distribution-shift diagnostics")
    if result:print("HF commit:",result.oid,"\nHF folder: https://huggingface.co/datasets/"+REPO+"/tree/main/"+store.prefix,flush=True)
    if result:
        write_json(store.root/"HF_upload_receipt.json",{"commit":result.oid,"prefix":store.prefix,"status":status["status"],"zip_sha256":sha(z)})
    print(json.dumps(status,indent=2));print("ZIP:",z)
    return z,out,status
