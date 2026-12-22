"""ASR major revision R7: retrospective capacity justification, NOT model selection for the submitted result."""
from __future__ import annotations
import os, sys, time, json, hashlib, zipfile, shutil, getpass, math, re
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import numpy as np
import pandas as pd
import joblib
from sklearn import __version__ as SK_VERSION
from tqdm.auto import tqdm
from threadpoolctl import threadpool_limits

REPO="wuff-mann/ASR-CYGNSS-HGMM-Reproducibility"
SOURCE_REV="4c3dbe774406628dd2028c072b628a5a96d58655"
R4="diagnostics/R4_fds_anchored_safe_residual_moe"
R6="diagnostics/R6_independent_PIRATA_RAMA_validation_v2/reports/full"
ROOT="diagnostics/R7_gmr_capacity_validation"
TRAIN="diagnostics/R2_confidence_adaptive_hybrid_gate/training/balanced_2021_2023.parquet"
SUPPORT="code/ASR_CYGNSS_Colab_Support_v1_0.zip"
FROZEN=R4+"/models/fds_gated_residual_gmr_2021_2023.joblib"
POLICY=R4+"/selection/frozen_safe_residual_policy_2024.json"
EXPECTED={TRAIN:"aef621f28845dcd0db22b721e1a0023a7a31f6b9d4daf24a177ce5d8e9e01c5b",
          SUPPORT:"6fbdc0c25fa7a38a6efd773e8e5aa0ec690ee2c7847b673cee13d58aa6f9bc2c",
          FROZEN:"17e39fe9bdedc8c340b438355bc23c50ce6221abacedc27370d4d2c2717ed63c",
          POLICY:"629c48e02018d4c95b3fcf919b6fc7312738287908dabf36429a10bdfed93ef8",
          R6+"/matched_pairs.parquet":"c5d9373fde46563a01931e7dbfcd5e8468aa887353c35bc2c12b68482d28d36b"}
EDGES=[0.,3.,5.,7.,10.,80.]
NOMINAL=[16,24,32,48,64]
FULL_CAPS=[120000,120000,120000,120000,180000]
CV_CAPS=[30000,30000,30000,30000,45000]
CV_VAL_CAP=30000
FOLDS=[((2021,),2022),((2021,2022),2023)]
SEED=20260804
CONFIGS={"half":[8,12,16,24,32],"nominal":NOMINAL,"double":[32,48,64,96,128]}
FEATURE_COLS=["cyg_nbrcs","cyg_les","cyg_inc_angle","cyg_mss","cyg_swh","cyg_wind_speed"]
TARGET="smap_spd"
POLICY_KNOTS=[0.,5.,10.,15.,20.,30.]
BINS=[0.,3.,5.,7.,10.,13.,15.,20.,80.]
METHODS=["FDS","half","nominal","double","BIC_selected","CV_selected"]

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def canonical(o):return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def json_write(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+".part")
    q.write_text(json.dumps(o,indent=2,allow_nan=False));q.replace(p)
def read_json(p):return json.loads(Path(p).read_text())
def secret(key):
    try:
        from google.colab import userdata
        v=userdata.get(key)
    except Exception:v=None
    return v or os.environ.get(key) or getpass.getpass(key+": ")

def retry(fn,label,commit=False,attempts=5):
    for i in range(attempts):
        try:return fn()
        except Exception as e:
            r=getattr(e,"response",None);status=getattr(r,"status_code",None)
            transient=status in (429,408,500,502,503,504) or type(e).__name__ in ("ConnectionError","ConnectError","ReadError","WriteError","ReadTimeout","ConnectTimeout","Timeout","TimeoutError","RemoteProtocolError")
            if not transient or i+1==attempts:raise
            secs=min(120,5*2**i)
            if status==429:
                secs=3615 if commit else 90
                raw=getattr(r,"headers",{}).get("Retry-After")
                if raw:
                    try:secs=max(1,int(raw))+5
                    except Exception:
                        try:secs=max(1,int((parsedate_to_datetime(raw)-datetime.now(timezone.utc)).total_seconds()))+5
                        except Exception:pass
            print(f"{label}: transient status={status}; wait {secs}s, checkpoint retained",flush=True)
            for remain in range(secs,0,-60):
                if secs>=120:print(f"cooldown {remain}s",flush=True)
                time.sleep(min(60,remain))

def make_xy(df, target=TARGET):
    from asr_cygnss.features import make_features
    f=df.cyg_wind_speed.to_numpy(np.float64)
    if not np.isfinite(f).all() or (f<0).any() or (f>80).any():raise ValueError("FDS out of frozen domain")
    x=np.column_stack([make_features(*[df[k].to_numpy(np.float64) for k in FEATURE_COLS[:5]]),f,np.log1p(f)])
    y=df[target].to_numpy(np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError("nonfinite feature/reference")
    return x,y,f

def labels(f):return np.clip(np.digitize(f,EDGES[1:-1]),0,4)

def fit_indices(f,mask,caps,seed=SEED):
    lab=labels(f);rng=np.random.default_rng(seed);out=[]
    for e,cap in enumerate(caps):
        a=np.flatnonzero((lab==e)&mask)
        if len(a)>cap:a=rng.choice(a,cap,replace=False)
        if not len(a):raise ValueError(f"No expert {e} rows")
        out.append(a)
    return out

def restore_original(x,y,f,bundle):
    inds=fit_indices(f,np.ones(len(f),bool),FULL_CAPS)
    audit=[]
    for e,idx in enumerate(inds):
        obj=bundle["experts"][e]
        a=x[idx];b=(y-f)[idx]
        n=int(obj.scaler_x.n_samples_seen_)
        err_x=float(np.max(np.abs(a.mean(0)-obj.scaler_x.mean_)))
        err_y=float(abs(b.mean()-obj.scaler_y.mean_[0]))
        err_vx=float(np.max(np.abs(a.var(0)-obj.scaler_x.var_)))
        err_vy=float(abs(b.var()-obj.scaler_y.var_[0]))
        assert n==len(idx)==FULL_CAPS[e]
        np.testing.assert_allclose(a.mean(0),obj.scaler_x.mean_,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(a.var(0),obj.scaler_x.var_,rtol=1e-9,atol=1e-12)
        np.testing.assert_allclose(b.mean(),obj.scaler_y.mean_[0],rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(b.var(),obj.scaler_y.var_[0],rtol=1e-9,atol=1e-12)
        p=obj.gmm.get_params()
        assert p["covariance_type"]=="full" and p["random_state"]==SEED+e and p["max_iter"]==250 and p["reg_covar"]==1e-5 and p["n_init"]==1 and p["tol"]==.001 and p["init_params"]=="kmeans"
        audit.append(dict(expert=e,n=len(idx),index_sha256=hashlib.sha256(idx.astype("<i8").tobytes()).hexdigest(),mean_x_max_abs_diff=err_x,mean_y_abs_diff=err_y,var_x_max_abs_diff=err_vx,var_y_abs_diff=err_vy))
    return inds,audit

def create_expert(k,e):
    from asr_cygnss.model import GaussianMixtureRegressor
    return GaussianMixtureRegressor(int(k),random_state=SEED+e,max_iter=250,reg_covar=1e-5)

def full_bic(obj,x,z):
    j=np.column_stack([obj.scaler_x.transform(x),obj.scaler_y.transform(z.reshape(-1,1))])
    g=obj.gmm
    k=g.n_components;d=j.shape[1]
    npar=(k-1)+k*d+k*d*(d+1)//2
    ll=0.
    for a in range(0,len(j),50000):ll+=float(g.score_samples(j[a:a+50000]).sum())
    bic=-2*ll+npar*np.log(len(j))
    return dict(k=int(k),n_train=len(j),dimension=int(d),n_parameters=int(npar),log_likelihood=ll,bic=float(bic),bic_per_training_row=float(bic/len(j)),converged=bool(g.converged_),n_iter=int(g.n_iter_))

def cv_metrics(obj,x,z):
    pred=obj.predict(x,chunk_size=20000)
    err=pred-z;j=np.column_stack([obj.scaler_x.transform(x),obj.scaler_y.transform(z.reshape(-1,1))])
    n=len(z);sse=float(np.dot(err,err))
    return dict(n_val=n,sse=sse,sae=float(np.abs(err).sum()),sum_error=float(err.sum()),rmse=math.sqrt(sse/n),mae=float(np.abs(err).mean()),bias=float(err.mean()),joint_loglik_mean=float(obj.gmm.score(j)),converged=bool(obj.gmm.converged_),n_iter=int(obj.gmm.n_iter_))

def apply_policy(f,d,p):
    if not np.allclose(p["alpha_knots"],1.):raise ValueError("Controller alpha is not frozen unity")
    lam=np.interp(f,POLICY_KNOTS,p["lambda_knots"])
    pos=np.interp(f,POLICY_KNOTS,p["positive_cap_knots"])
    neg=np.interp(f,POLICY_KNOTS,p["negative_cap_knots"])
    clipped=np.clip(d,-neg,pos)
    rel=np.where(np.abs(d)>p["disagreement_threshold"],p["disagreement_shrink"],1.)
    return np.maximum(f+np.clip(lam*rel,0.,1.)*clipped,0.)

def predictions(x,f,models,p,bic_cfg,cv_cfg):
    lab=labels(f);delta={c:np.empty(len(f),float) for c in CONFIGS}
    for e in range(5):
        ii=np.flatnonzero(lab==e)
        if not len(ii):continue
        for c in CONFIGS:
            delta[c][ii]=models[c][e].predict(x[ii],chunk_size=50000)
    raw={"FDS":f}
    for c,d in delta.items():raw[c]=apply_policy(f,d,p)
    for name,configs in [("BIC_selected",bic_cfg),("CV_selected",cv_cfg)]:
        d=np.empty(len(f),float)
        for e,c in enumerate(configs):
            mask=lab==e;d[mask]=delta[c][mask]
        raw[name]=apply_policy(f,d,p)
    if not all(np.isfinite(v).all() for v in raw.values()):raise ValueError("nonfinite prediction")
    return raw

def group_masks(y):
    out={"all":np.ones(len(y),bool),"5-15":(y>=5)&(y<15),"0-10":(y>=0)&(y<10),"10-20":(y>=10)&(y<20)}
    for a,b in zip(BINS[:-1],BINS[1:]):out[f"[{a:g},{b:g})"]=(y>=a)&(y<b)
    return out

def stats(y,p):
    e=p-y
    return [int(len(y)),float(np.dot(e,e)),float(np.abs(e).sum()),float(e.sum()),float(y.sum()),float(p.sum()),float(np.dot(y,y)),float(np.dot(p,p)),float(np.dot(y,p))]
def summary(v):
    n,sse,sae,err,sy,sp,syy,spp,syp=v
    if n<=0:return {"n":0}
    den=math.sqrt(max(0.,syy-sy*sy/n)*max(0.,spp-sp*sp/n))
    return dict(n=int(n),rmse=math.sqrt(sse/n),mae=sae/n,bias=err/n,correlation=(syp-sy*sp/n)/den if den>0 else None)

def evaluate(y,preds,day,groups=None):
    groups=group_masks(y) if groups is None else groups
    rows=[];daily=[]
    for group,m in groups.items():
        if not m.any():continue
        for method,v in preds.items():
            rows.append(dict(group=group,method=method,stat=stats(y[m],v[m])))
    # Daily block sums for primary all and 5-15 comparisons.
    for group in ["all","5-15"]:
        m=groups.get(group)
        if m is None or not m.any():continue
        dd=pd.DataFrame({"day":day[m]})
        for method,v in preds.items():dd[method]=(v[m]-y[m])**2
        dd["n"]=1
        for d,s in dd.groupby("day").sum().iterrows():
            daily.append(dict(day=str(d),group=group,n=int(s["n"]),sse={method:float(s[method]) for method in preds}))
    return rows,daily

def aggregate(records):
    a=defaultdict(lambda:np.zeros(9,float))
    for r in records:a[(r["group"],r["method"])]+=r["stat"]
    rows=[]
    for (group,m),v in a.items():
        out=summary(v);base=summary(a[(group,"FDS")]);nom=summary(a[(group,"nominal")])
        out.update(group=group,method=m,delta_vs_FDS=out["rmse"]-base["rmse"],delta_vs_nominal=out["rmse"]-nom["rmse"])
        rows.append(out)
    return pd.DataFrame(rows)

def bootstrap(daily):
    rows=[]
    for group in ["all","5-15"]:
        a=defaultdict(lambda:np.zeros(1+len(METHODS),float))
        for r in daily:
            if r["group"]==group:a[r["day"]]+=np.array([r["n"]]+[r["sse"][m] for m in METHODS])
        if len(a)<10:continue
        z=np.array([a[k] for k in sorted(a)]);rng=np.random.default_rng(SEED)
        ix=rng.integers(0,len(z),size=(2000,len(z)));sample=z[ix].sum(axis=1)
        rm=np.sqrt(sample[:,1:]/sample[:,0,None]);actual=np.sqrt(z[:,1:].sum(0)/z[:,0].sum())
        for m in METHODS:
            j=METHODS.index(m)
            for ref in ["FDS","nominal"]:
                k=METHODS.index(ref);d=rm[:,j]-rm[:,k]
                lo,hi=np.quantile(d,[.025,.975])
                rows.append(dict(group=group,method=m,reference=ref,days=len(z),delta_rmse=float(actual[j]-actual[k]),ci_low=float(lo),ci_high=float(hi)))
    return pd.DataFrame(rows)

class Store:
    """Immutable task receipts; batch only a few commits, never write old R4/R6 paths."""
    def __init__(self,work,contract,sync=True):
        from huggingface_hub import HfApi,hf_hub_download,CommitOperationAdd
        self.hfget=hf_hub_download;self.op=CommitOperationAdd;self.work=Path(work)
        self.token=secret("HF_TOKEN") if sync else None;self.api=HfApi(token=self.token);self.sync=sync
        self.contract=contract;self.chash=hashlib.sha256(canonical(contract)).hexdigest()
        self.prefix=ROOT+"/"+contract["mode"].lower()+"_"+self.chash[:12]
        self.local=self.work/"runs"/self.chash[:12];self.local.mkdir(parents=True,exist_ok=True)
        self.cache=self.work/"source";self.cache.mkdir(parents=True,exist_ok=True)
        self.queue={}
        self.remote=set()
        self.head=None
        if sync:
            self.head=retry(lambda:self.api.repo_info(REPO,repo_type="dataset").sha,"HF head")
            self.remote=set(retry(lambda:self.api.list_repo_files(REPO,repo_type="dataset",revision=self.head),"HF inventory"))
        old=self.local/"contract.json"
        if old.exists() and read_json(old)!=contract:raise ValueError("local experiment contract mismatch")
        json_write(old,contract);self.add("contract.json",old)
    def source(self,path):
        p=Path(retry(lambda:self.hfget(REPO,path,repo_type="dataset",token=self.token,revision=SOURCE_REV,local_dir=str(self.cache)),"download "+path))
        if path in EXPECTED and sha(p)!=EXPECTED[path]:raise ValueError("Pinned input hash mismatch "+path)
        return p
    def add(self,rel,path):
        if self.sync:self.queue[rel]=Path(path)
    def flush(self,label):
        if not self.queue:return
        def f():
            ops=[self.op(path_in_repo=self.prefix+"/"+k,path_or_fileobj=str(p)) for k,p in self.queue.items()]
            return self.api.create_commit(REPO,repo_type="dataset",operations=ops,commit_message="R7 "+label,parent_commit=self.head)
        c=retry(f,"HF "+label,commit=True);self.head=c.oid
        self.remote.update(self.prefix+"/"+k for k in self.queue);self.queue.clear()
    def task(self,name,fn,model=False):
        jrel="checkpoints/"+name+".json";mrel="checkpoints/"+name+".joblib"
        j=self.local/jrel;m=self.local/mrel;j.parent.mkdir(parents=True,exist_ok=True)
        if self.prefix+"/"+jrel in self.remote:
            # Remote published data has precedence over local partial writes.
            for rel,p in [(jrel,j)]+([(mrel,m)] if model else []):
                cached=retry(lambda rel=rel:self.hfget(REPO,self.prefix+"/"+rel,repo_type="dataset",token=self.token,revision=self.head,local_dir=str(self.work/"resume")),"resume "+rel)
                shutil.copy2(cached,p)
        if j.exists():
            r=read_json(j)
            if r.get("contract_sha256")!=self.chash or r.get("task")!=name:raise ValueError("checkpoint contract mismatch "+name)
            if model and (not m.is_file() or sha(m)!=r.get("model_sha256")):raise ValueError("checkpoint model mismatch "+name)
            obj=joblib.load(m) if model else None
            if self.prefix+"/"+jrel not in self.remote:
                if model:self.add(mrel,m)
                self.add(jrel,j)
            print("Resume:",name,flush=True)
            return r["result"],obj
        start=time.monotonic();print("Run:",name,flush=True)
        r,obj=fn()
        data=dict(contract_sha256=self.chash,task=name,result=r,elapsed_seconds=time.monotonic()-start)
        if model:
            tmp=m.with_suffix(".joblib.part");joblib.dump(obj,tmp,compress=3);tmp.replace(m)
            data["model_sha256"]=sha(m);self.add(mrel,m)
        json_write(j,data);self.add(jrel,j);return r,obj

def select_candidates(bic,cv):
    bcfg=[];ccfg=[];summary_rows=[]
    for e in range(5):
        br=bic[(bic.expert==e)&bic.converged]
        cr=cv[(cv.expert==e)&cv.all_converged]
        if br.empty or cr.empty:raise RuntimeError(f"No converged choice expert {e}; review convergence")
        b=br.sort_values(["bic","k"]).iloc[0];c=cr.sort_values(["cv_rmse","k"]).iloc[0]
        bc=str(b["capacity"]);cc=str(c["capacity"])
        bcfg.append(bc);ccfg.append(cc)
        n=bic[(bic.expert==e)&(bic.capacity=="nominal")].iloc[0]
        cn=cv[(cv.expert==e)&(cv.capacity=="nominal")].iloc[0]
        summary_rows.append(dict(expert=e,fds_lower=EDGES[e],fds_upper=EDGES[e+1],nominal_k=NOMINAL[e],bic_selected_k=int(b.k),bic_selected_capacity=bc,
          nominal_delta_BIC=float(n.bic-b.bic),nominal_delta_BIC_per_row=float((n.bic-b.bic)/n.n_train),cv_selected_k=int(c.k),
          cv_selected_capacity=cc,nominal_cv_rmse=float(cn.cv_rmse),best_cv_rmse=float(c.cv_rmse),nominal_cv_penalty=float(cn.cv_rmse-c.cv_rmse)))
    return bcfg,ccfg,pd.DataFrame(summary_rows)

def run(mode="FULL",work="/content/asr_r7",sync=True,eval_cap=0,threads=2):
    """FULL: complete predeclared CV+BIC and the original R4 2025 confirmation.
    PILOT: smaller fixed samples, NOT publication evidence."""
    mode=mode.upper()
    if mode not in ("FULL","PILOT"):raise ValueError("mode FULL or PILOT")
    if SK_VERSION!="1.6.1":raise RuntimeError("Frozen model requires scikit-learn 1.6.1; restart after install")
    if eval_cap<0 or threads<1:raise ValueError("invalid configuration")
    import scipy
    contract=dict(format="ASR_R7_CAPACITY_V1",mode=mode,source_revision=SOURCE_REV,code_sha256=sha(__file__),
        source_hashes=EXPECTED,nominal=NOMINAL,alternatives=CONFIGS,train_years=[2021,2022,2023],cv_folds=[[list(a),b] for a,b in FOLDS],
        full_caps=FULL_CAPS,cv_caps=CV_CAPS if mode=="FULL" else [1500]*5,cv_val_cap=CV_VAL_CAP if mode=="FULL" else 1000,
        eval_cap=int(eval_cap),controller="frozen_R4_2024_same_all",selection="minimum training BIC; pooled forward validation residual RMSE; converged only",
        versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=SK_VERSION,pandas=pd.__version__),threads=threads)
    st=Store(work,contract,sync)
    print("R7 path:",st.prefix,"source revision:",SOURCE_REV)
    z=st.source(SUPPORT);sup=Path(work)/"support";sup.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(z) as f:f.extractall(sup)
    sys.path.insert(0,str(sup))
    bundle=joblib.load(st.source(FROZEN));policy=read_json(st.source(POLICY))["selected_policy"]
    assert bundle["components"]==NOMINAL and bundle["training_years"]==[2021,2022,2023]
    assert bundle["fds_expert_edges_ms"]==EDGES
    d=pd.read_parquet(st.source(TRAIN),columns=FEATURE_COLS+[TARGET,"source_month","cyg_time_sec"])
    assert len(d)==1300000
    yrs=d.source_month.str[:4].astype(int).to_numpy()
    actual=(pd.Timestamp("2015-01-01")+pd.to_timedelta(d.cyg_time_sec,unit="s")).dt.year.to_numpy()
    assert np.array_equal(yrs,actual) and set(yrs)=={2021,2022,2023}
    x,y,f=make_xy(d);resid=y-f
    exact,audit=restore_original(x,y,f,bundle)
    out=st.local/"reports";out.mkdir(exist_ok=True)
    pd.DataFrame(audit).to_csv(out/"training_sample_exactness.csv",index=False)
    st.add("reports/training_sample_exactness.csv",out/"training_sample_exactness.csv");st.flush("contract and frozen sample audit")
    # Pilot is coherent and explicitly separate; full fits use the exact frozen sample indices.
    fullinds=exact if mode=="FULL" else [v[:2000] for v in exact]
    models={c:{} for c in CONFIGS};brows=[];crows=[]
    with threadpool_limits(limits=threads):
        for e in tqdm(range(5),desc="Exact-sample BIC and capacity fits"):
            idx=fullinds[e]
            for cap,ks in CONFIGS.items():
                k=ks[e];is_frozen=(cap=="nominal" and mode=="FULL")
                def fit():
                    obj=bundle["experts"][e] if is_frozen else create_expert(k,e).fit(x[idx],resid[idx])
                    b=full_bic(obj,x[idx],resid[idx]);b.update(expert=e,capacity=cap,frozen_original=is_frozen)
                    return b,obj
                r,obj=st.task(f"full/e{e}_{cap}",fit,model=not is_frozen)
                if is_frozen:obj=bundle["experts"][e]
                models[cap][e]=obj;brows.append(r)
            st.flush(f"full capacity expert {e}")
        for train_years,val_year in FOLDS:
            tr=fit_indices(f,np.isin(yrs,train_years),contract["cv_caps"],seed=SEED+val_year)
            va=fit_indices(f,yrs==val_year,[contract["cv_val_cap"]]*5,seed=SEED+val_year+100)
            for e in tqdm(range(5),desc=f"Forward CV -> {val_year}"):
                ti,vi=tr[e],va[e]
                for cap,ks in CONFIGS.items():
                    k=ks[e]
                    def fit():
                        obj=create_expert(k,e).fit(x[ti],resid[ti]);r=cv_metrics(obj,x[vi],resid[vi])
                        r.update(expert=e,capacity=cap,k=k,train_years=list(train_years),validation_year=val_year,n_train=len(ti))
                        return r,None
                    r,_=st.task(f"cv/{val_year}_e{e}_{cap}",fit);crows.append(r)
                st.flush(f"CV {val_year} expert {e}")
        bic=pd.DataFrame(brows);nom_bic=bic[bic.capacity=="nominal"].set_index("expert").bic;
        bic["delta_BIC_vs_nominal"]=bic.bic-bic.expert.map(nom_bic)
        cvfold=pd.DataFrame(crows);cv=[]
        for (e,cap,k),g in cvfold.groupby(["expert","capacity","k"]):
            n=int(g.n_val.sum());sse=float(g.sse.sum())
            cv.append(dict(expert=int(e),capacity=cap,k=int(k),n_val=n,cv_rmse=math.sqrt(sse/n),cv_mae=float(g.sae.sum()/n),cv_bias=float(g.sum_error.sum()/n),all_converged=bool(g.converged.all()),folds=len(g)))
        cv=pd.DataFrame(cv);bcfg,ccfg,chosen=select_candidates(bic,cv)
        for name,tab in [("full_capacity_bic",bic),("cv_folds",cvfold),("cv_summary",cv),("capacity_selection_audit",chosen)]:
            tab.to_csv(out/(name+".csv"),index=False);st.add("reports/"+name+".csv",out/(name+".csv"))
        json_write(out/"candidate_configurations.json",dict(configurations=CONFIGS,BIC_selected=[CONFIGS[c][e] for e,c in enumerate(bcfg)],CV_selected=[CONFIGS[c][e] for e,c in enumerate(ccfg)],
            interpretation="retrospective candidates only; submitted model remains nominal"))
        st.add("reports/candidate_configurations.json",out/"candidate_configurations.json");st.flush("CV BIC tables and locked diagnostic configurations")
        # No choices below this point use 2025 or buoy observations.
        del d,x,y,f,resid,exact,fullinds
        # All 12 original R4 monthly confirmation samples; documented optional common row cap.
        month_records=[];month_daily=[];monthly=[]
        months=range(1,13) if mode=="FULL" else [1]
        for month in tqdm(months,desc="R4 2025 confirmation"):
            def evaluate_month():
                rel=R4+f"/confirmation_2025/month={month:02d}/manifest.json"
                m=read_json(st.source(rel));assert m["frozen_policy"]==policy and m["target_year_calibration"] is False
                rp=st.source(m["source"]);df=pd.read_parquet(rp,columns=FEATURE_COLS+[TARGET,"cyg_time_sec"])
                assert len(df)==m["rows_total"]
                df=df.sort_values("cyg_time_sec",kind="stable").iloc[int(m["excluded_first_5pct_rows"]):].reset_index(drop=True)
                assert len(df)==int(m["test_rows"])
                actual_year=(pd.Timestamp("2015-01-01")+pd.to_timedelta(df.cyg_time_sec,unit="s")).dt.year
                assert actual_year.eq(2025).all()
                cap=eval_cap or (3000 if mode=="PILOT" else 0)
                if cap and len(df)>cap:
                    a=np.sort(np.random.default_rng(SEED+month).choice(len(df),cap,replace=False));df=df.iloc[a].reset_index(drop=True)
                xx,yy,ff=make_xy(df);p=predictions(xx,ff,models,policy,bcfg,ccfg)
                day=(pd.Timestamp("2015-01-01")+pd.to_timedelta(df.cyg_time_sec,unit="s")).dt.strftime("%Y-%m-%d").to_numpy()
                rows,ds=evaluate(yy,p,day)
                return dict(month=month,n=len(df),original_test_rows=m["test_rows"],source_sha256=sha(rp),manifest_sha256=sha(st.source(rel)),stats=rows,daily=ds),None
            r,_=st.task(f"confirmation/month_{month:02d}",evaluate_month)
            month_records.extend(r["stats"]);month_daily.extend(r["daily"])
            tab=aggregate(r["stats"]);tab["month"]=month;monthly.append(tab)
            # Batch completed month receipts; source data remain in the reusable disk cache.
            if month%3==0 or month==max(months):st.flush(f"confirmation through {month:02d}")
        conf=aggregate(month_records);bt=bootstrap(month_daily)
        conf.to_csv(out/"confirmation_2025_metrics.csv",index=False);bt.to_csv(out/"confirmation_2025_paired_bootstrap.csv",index=False)
        pd.concat(monthly,ignore_index=True).to_csv(out/"confirmation_2025_monthly.csv",index=False)
        # Exact full-sample control check. A mismatch is explicitly visible and not publication-ready.
        original=pd.read_csv(st.source(R4+"/confirmation_2025/confirmation_metrics.csv"))
        checks=[]
        for method,orig in [("FDS","FDS raw"),("nominal","R4 safe residual")]:
            a=conf[(conf.group=="all")&(conf.method==method)].iloc[0];b=original[original.method==orig].iloc[0]
            checks.append(dict(method=method,n_r7=int(a.n),n_original=int(b.n),rmse_r7=float(a.rmse),rmse_original=float(b.rmse),rmse_abs_diff=float(abs(a.rmse-b.rmse)),bias_abs_diff=float(abs(a.bias-b.bias)),mae_abs_diff=float(abs(a.mae-b.mae))))
        full_eval=(mode=="FULL" and eval_cap==0)
        exact_confirm=bool(full_eval and all(r["n_r7"]==r["n_original"] and max(r["rmse_abs_diff"],r["bias_abs_diff"],r["mae_abs_diff"])<2e-5 for r in checks))
        pd.DataFrame(checks).to_csv(out/"confirmation_reproduction_check.csv",index=False)
        # Repeat capacity ablation on unchanged independent buoy pair sets, all windows separately.
        def buoy_task():
            df=pd.read_parquet(st.source(R6+"/matched_pairs.parquet"))
            assert len(df)==25971
            rows=[];daily=[];maxerr=0.
            for w,g in df.groupby("window",sort=True):
                xx,yy,ff=make_xy(g,"ref_buoy_u10n");p=predictions(xx,ff,models,policy,bcfg,ccfg)
                maxerr=max(maxerr,float(np.max(np.abs(p["nominal"]-g.corrected.to_numpy(float)))))
                gs=group_masks(yy)
                for ar in sorted(g.ref_array.unique()):gs["array:"+ar+" 5-15"]=(g.ref_array.to_numpy()==ar)&gs["5-15"]
                a,b=evaluate(yy,p,g.day.astype(str).to_numpy(),gs)
                for v in a:v["window"]=w
                for v in b:v["window"]=w
                rows.extend(a);daily.extend(b)
            return dict(stats=rows,daily=daily,nominal_max_abs_vs_R6=maxerr),None
        r,_=st.task("buoys/all",buoy_task);bu=[];bbs=[]
        for w in sorted({a["window"] for a in r["stats"]}):
            a=aggregate([v for v in r["stats"] if v["window"]==w]);a["window"]=w;bu.append(a)
            b=bootstrap([v for v in r["daily"] if v["window"]==w]);b["window"]=w;bbs.append(b)
        pd.concat(bu,ignore_index=True).to_csv(out/"buoy_capacity_metrics.csv",index=False)
        pd.concat(bbs,ignore_index=True).to_csv(out/"buoy_capacity_paired_bootstrap.csv",index=False)
        buoy_exact=bool(mode=="FULL" and r["nominal_max_abs_vs_R6"]<2e-5)
        status=dict(mode=mode,contract_sha256=st.chash,source_revision=SOURCE_REV,full_BIC_fits=len(brows),cv_fits=len(crows),confirmation_months=len(monthly),
            all_BIC_converged=bool(bic.converged.all()),all_CV_converged=bool(cvfold.converged.all()),confirmation_full_sample=full_eval,
            confirmation_reproduced=exact_confirm,buoy_nominal_reproduced=buoy_exact,buoy_nominal_max_abs_diff=r["nominal_max_abs_vs_R6"],
            selected_bic=[CONFIGS[c][e] for e,c in enumerate(bcfg)],selected_cv=[CONFIGS[c][e] for e,c in enumerate(ccfg)],
            original_nominal_remains_frozen=True,publication_ready=bool(full_eval and exact_confirm and buoy_exact and bic.converged.all() and cvfold.converged.all()),
            interpretation="Retrospective capacity justification; not evidence that BIC/CV originally selected nominal. No 2025 or buoy selection.")
        json_write(out/"status.json",status)
        plots(out,bic,cv,conf,pd.concat(bu,ignore_index=True))
        for p in out.iterdir():
            if p.is_file():st.add("reports/"+p.name,p)
        st.add("code/r7_capacity.py",Path(__file__))
        st.flush("final capacity report")
    archive=shutil.make_archive(str(st.local/"ASR_R7_capacity_results"),"zip",out)
    print(json.dumps(status,indent=2));print("Result ZIP:",archive)
    print("HF:",f"https://huggingface.co/datasets/{REPO}/tree/main/{st.prefix}/reports")
    return out,archive

def plots(out,bic,cv,conf,bu):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    colors={"half":"#7f9a9e","nominal":"#245b78","double":"#d09a55"}
    for cap in CONFIGS:
        d=bic[bic.capacity==cap].sort_values("expert");e=d.expert.to_numpy()
        ax[0].plot(e,d.delta_BIC_vs_nominal/d.n_train,"o-",label=cap,color=colors[cap])
        q=cv[cv.capacity==cap].sort_values("expert");ax[1].plot(q.expert,q.cv_rmse,"o-",label=cap,color=colors[cap])
    ax[0].axhline(0,color="0.4",lw=.8);ax[0].set_ylabel("ΔBIC / training row (vs nominal)")
    ax[1].set_ylabel("Pooled forward-CV residual RMSE (m/s)")
    ticks=[f"{a:g}–{b:g}" for a,b in zip(EDGES[:-1],EDGES[1:])]
    for a in ax:a.set_xticks(range(5),ticks);a.set_xlabel("FDS expert range (m/s)");a.legend(frameon=False)
    for ext in ["png","pdf"]:fig.savefig(out/f"capacity_BIC_CV.{ext}",dpi=240)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for a,d,title in [(ax[0],conf[conf.group=="all"],"2025 SMAP confirmation"),(ax[1],bu[(bu.group=="5-15")&(bu.window=="25km_60min")],"PIRATA/RAMA: 5–15 m/s")]:
        d=d.set_index("method").reindex(METHODS)
        a.bar(range(len(d)),d.delta_vs_nominal,color=["#999999","#7f9a9e","#245b78","#d09a55","#56856d","#85618b"])
        a.axhline(0,color="0.35",lw=.8);a.set_xticks(range(len(d)),["FDS","½ K","K","2 K","BIC","CV"],rotation=0);a.set_ylabel("ΔRMSE vs submitted nominal (m/s)");a.set_title(title)
    for ext in ["png","pdf"]:fig.savefig(out/f"capacity_confirmation_buoys.{ext}",dpi=240)
    plt.close(fig)
