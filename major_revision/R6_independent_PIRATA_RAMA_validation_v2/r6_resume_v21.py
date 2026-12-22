"""R6 v2.1: resume transport only. Frozen v2 analysis source is unchanged."""
import os, sys, json, time, re, shutil, zipfile, hashlib, importlib.metadata
from pathlib import Path
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import r6_buoy_validation_v2 as core

CORE_SHA = "a210f05c160c48066a6adfbe55cbf282250090fba595546ea415dce32edf6b5c"
BATCH_DAYS = 7

def wait_seconds(exc, attempt, commit=False):
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status not in (429, 408, 500, 502, 503, 504):
        if type(exc).__name__ not in ("ConnectionError", "ConnectError", "ReadError", "WriteError", "RemoteProtocolError", "Timeout", "ReadTimeout", "ConnectTimeout", "PoolTimeout", "TimeoutError"):
            return None
    if status == 429:
        header = getattr(response, "headers", {}).get("Retry-After")
        if header:
            try: return max(1, int(header)) + 5
            except (ValueError, TypeError):
                try: return max(1, int((parsedate_to_datetime(header)-datetime.now(timezone.utc)).total_seconds())) + 5
                except Exception: pass
        body = str(exc) + " " + str(getattr(response, "text", ""))
        if commit or re.search(r"\b(hour|hours)\b", body, re.I):
            return 3615
        return 90
    return min(120, 5 * 2**attempt)

def retry(fn, label, commit=False, attempts=5, sleep=time.sleep):
    for attempt in range(attempts):
        try: return fn()
        except Exception as exc:
            delay = wait_seconds(exc, attempt, commit)
            if delay is None or attempt+1 == attempts: raise
            print(f"{label}: temporary HF/network failure ({type(exc).__name__}). Retrying after {delay}s; staged files retained.", flush=True)
            for remaining in range(delay, 0, -60):
                if delay >= 120: print(f"HF cooldown: {remaining}s remaining", flush=True)
                sleep(min(60, remaining))

def validate_receipt(j, p, day, bh):
    r = json.loads(j.read_text())
    expected = dict(day=day, code_sha256=CORE_SHA, buoy_sha256=bh,
                    model_sha256=core.MODEL_SHA, policy_sha256=core.POLICY_SHA)
    for k, v in expected.items():
        if r.get(k) != v: raise ValueError(f"{day}: receipt {k} mismatch")
    n = r.get("n_pairs")
    if type(n) is not int or n < 0: raise ValueError(f"{day}: invalid n_pairs")
    if type(r.get("complete")) is not bool: raise ValueError(f"{day}: invalid completion flag")
    if not r["complete"] and (n or r.get("reason") != "no accepted reference coverage"):
        raise ValueError(f"{day}: unsupported incomplete receipt")
    if n:
        if not p.is_file() or core.sha(p) != r.get("pairs_sha256"):
            raise ValueError(f"{day}: missing or hash-mismatched pair file")
        d = pd.read_parquet(p)
        if len(d) != n or not d["day"].astype(str).str[:10].eq(day).all():
            raise ValueError(f"{day}: pair rows or date mismatch")
    else: d = None
    return r, d

def paths_for(root, day):
    return root/f"{day}.json", root/f"{day}.parquet"

def write_json_atomic(path, obj):
    tmp = path.with_suffix(".json.part")
    core.dump(tmp, obj)
    tmp.replace(path)

def batch_mapping(pending, keys, bh):
    m = {}
    for day in keys:
        j,p = paths_for(pending,day)
        r,_ = validate_receipt(j,p,day,bh)
        if r["n_pairs"]: m[f"daily/{day}.parquet"] = p
        m[f"daily/{day}.json"] = j
    return m

def run(mode="FULL", work="/content/asr_r6_v2", batch_days=BATCH_DAYS):
    if mode != "FULL": raise ValueError("This recovery notebook is FULL only.")
    if not isinstance(batch_days,int) or not 1<=batch_days<=14: raise ValueError("batch_days must be 1–14")
    import joblib, earthaccess, sklearn
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download, CommitOperationAdd
    source = Path(core.__file__)
    if core.sha(source)!=CORE_SHA: raise RuntimeError("Frozen v2 analysis source hash mismatch")
    orch_hash=core.sha(__file__)
    work=Path(work);work.mkdir(parents=True,exist_ok=True)
    cache=work/"cache";out=work/"results";rawcache=work/"raw_granules";pending=work/"pending"/"daily"
    for folder in (cache,out,rawcache,pending): folder.mkdir(parents=True,exist_ok=True)
    token=core.secret("HF_TOKEN");api=HfApi(token=token)
    repo,root=core.REPO,core.ROOT
    info=retry(lambda:api.repo_info(repo,repo_type="dataset"),"HF metadata")
    rev=info.sha
    head=rev
    existing=set(retry(lambda:api.list_repo_files(repo,repo_type="dataset",revision=rev),"HF file inventory"))
    def remote(k): return root+"/"+k
    def hfget(k):
        return Path(retry(lambda:hf_hub_download(repo,k,repo_type="dataset",token=token,revision=rev,local_dir=str(cache/"hf")),f"HF download {k}"))
    def commit(mapping,msg):
        # Same paths/bytes on retry; optimistic parent protects published receipts
        # if another notebook writes to this shared repository concurrently.
        nonlocal head
        def action():
            ops=[CommitOperationAdd(path_in_repo=remote(k),path_or_fileobj=str(p)) for k,p in mapping.items()]
            return api.create_commit(repo_id=repo,repo_type="dataset",operations=ops,commit_message=msg,parent_commit=head)
        result=retry(action,msg,commit=True)
        head=result.oid
        return result
    support=hfget("code/ASR_CYGNSS_Colab_Support_v1_0.zip")
    support_root=work/"support";support_root.mkdir(exist_ok=True)
    with zipfile.ZipFile(support) as z:z.extractall(support_root)
    sys.path.insert(0,str(support_root))
    from asr_cygnss.features import make_features
    core.make_features=make_features
    mp,pp=hfget(core.MODEL),hfget(core.POLICY)
    if core.sha(mp)!=core.MODEL_SHA: raise RuntimeError("Frozen R4 model mismatch")
    meta=json.loads(pp.read_text())
    if hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()!=core.POLICY_SHA: raise RuntimeError("Frozen R4 policy mismatch")
    bundle=joblib.load(mp);policy=meta["selected_policy"]
    assert bundle["training_years"]==[2021,2022,2023] and meta["selection_year"]==2024
    assert np.allclose(policy["alpha_knots"],1.)
    assert [bundle["experts"][k].n_components for k in sorted(bundle["experts"])]==[16,24,32,48,64]
    bp=hfget(remote("buoys/pirata_rama_2025_u10n.parquet"));ap=hfget(remote("buoys/source_inventory.csv"))
    old=json.loads(hfget(remote("buoys/provenance.json")).read_text())
    bh=core.sha(bp)
    for k,v in dict(code_sha256=CORE_SHA,buoy_sha256=bh,support_sha256=core.sha(support),model_sha256=core.MODEL_SHA,policy_sha256=core.POLICY_SHA).items():
        if old.get(k)!=v: raise RuntimeError(f"Frozen snapshot provenance mismatch: {k}")
    actual_versions=dict(python=sys.version,sklearn=sklearn.__version__,pycoare=importlib.metadata.version("pycoare"))
    differences={k:{"original":old.get(k),"resume":v} for k,v in actual_versions.items() if old.get(k)!=v}
    if differences: print("Runtime version differences (original v2 resume policy):",differences)
    buoy=pd.read_parquet(bp);audit=pd.read_csv(ap)
    print("Buoy records",len(buoy),"stations",buoy.station.nunique(),"snapshot",bh)
    dates=pd.date_range(core.START,core.END,inclusive="left")
    keys=[d.strftime("%Y-%m-%d") for d in dates]
    confirmed=[k for k in keys if remote(f"daily/{k}.json") in existing]
    print(f"HF pinned revision {rev}; {len(confirmed)}/{len(keys)} prior receipts; {len(keys)-len(confirmed)} dates to recover/process.")
    hf_daily=cache/"hf"/root/"daily"
    if confirmed:
        patterns=[]
        for k in confirmed:
            patterns.append(remote(f"daily/{k}.json"))
            if remote(f"daily/{k}.parquet") in existing: patterns.append(remote(f"daily/{k}.parquet"))
        retry(lambda:snapshot_download(repo_id=repo,repo_type="dataset",revision=rev,token=token,
            local_dir=str(cache/"hf"),allow_patterns=patterns,max_workers=6),"HF existing daily files (read only)")
    receipts={};frames={}
    for day in tqdm(confirmed,desc="Verify published daily receipts"):
        j,p=paths_for(hf_daily,day);r,d=validate_receipt(j,p,day,bh)
        receipts[day]=r
        if d is not None:frames[day]=d
    # The v2 loop wrote day.json and day.parquet before the failed HF commit.
    # If the same Colab disk is still available, recover that exact output.
    legacy=out/"day.json"
    if legacy.is_file():
        try:
            k=json.loads(legacy.read_text()).get("day")
            if k in keys and k not in receipts:
                j,p=paths_for(pending,k)
                if not j.is_file():
                    r,_=validate_receipt(legacy,out/"day.parquet",k,bh)
                    if r["n_pairs"]: shutil.copy2(out/"day.parquet",p)
                    shutil.copy2(legacy,j)
                    print("Recovered previously computed but uncommitted v2 day:",k)
        except Exception as exc:
            print("Legacy local day not recoverable; it will be recalculated:",exc)
    queued=[]; recovered=[]; computed=[]; commits=0
    def flush():
        nonlocal commits
        if not queued:return
        # Never mix daily files with any other experiment. A single run must own this prefix.
        mapping=batch_mapping(pending,queued,bh)
        print(f"Publishing {len(queued)} days ({queued[0]} .. {queued[-1]}), {len(mapping)} files in one HF commit.",flush=True)
        commit(mapping,f"R6 v2.1 batch {queued[0]} to {queued[-1]}")
        commits+=1
        for k in queued:
            j,p=paths_for(pending,k);j.unlink(missing_ok=True);p.unlink(missing_ok=True)
        queued.clear()
    os.environ["EARTHDATA_USERNAME"]=core.secret("EARTHDATA_USERNAME")
    os.environ["EARTHDATA_PASSWORD"]=core.secret("EARTHDATA_PASSWORD")
    earthaccess.login(strategy="environment",persist=False)
    try:
        for day in tqdm(dates,desc="R6 FULL calendar",initial=0):
            k=day.strftime("%Y-%m-%d")
            if k in receipts:continue
            j,p=paths_for(pending,k)
            if j.exists():
                r,d=validate_receipt(j,p,k,bh);recovered.append(k)
            else:
                b=buoy[(buoy.time>=day-pd.Timedelta(hours=2))&(buoy.time<day+pd.Timedelta(hours=26))].reset_index(drop=True)
                r=dict(day=k,n_pairs=0,n_valid_cygnss=0,granules=[],buoy_sha256=bh,code_sha256=CORE_SHA,
                    model_sha256=core.MODEL_SHA,policy_sha256=core.POLICY_SHA,orchestrator_sha256=orch_hash,complete=False)
                if b.empty:
                    r["reason"]="no accepted reference coverage";d=None
                else:
                    gs=earthaccess.search_data(short_name="CYGNSS_L2_V3.2",provider="POCLOUD",cloud_hosted=True,downloadable=True,
                        temporal=(day.isoformat(),(day+pd.Timedelta(days=1)-pd.Timedelta(seconds=1)).isoformat()),count=-1)
                    if not gs:raise RuntimeError(f"No CYGNSS granules returned for {k}; cannot mark complete")
                    files=earthaccess.download(gs,str(rawcache),threads=4)
                    if len(files)!=len(gs) or any(not Path(f).is_file() for f in files):raise RuntimeError(f"Incomplete CYGNSS download {k}: {len(files)}/{len(gs)}")
                    daily=[];nvalid=0;granules=[]
                    for f in files:
                        chunks,n=core.process_granule(f,bundle,policy,b,day);daily.extend(chunks);nvalid+=n
                        granules.append(dict(name=Path(f).name,sha256=core.sha(f),valid_samples=n))
                    if nvalid==0:raise RuntimeError(f"No QC-passing CYGNSS samples {k}")
                    d=pd.concat(daily,ignore_index=True).drop_duplicates(["window","granule","source_index"]) if daily else pd.DataFrame()
                    r.update(n_pairs=len(d),n_valid_cygnss=nvalid,granules=granules,complete=True)
                    if len(d):
                        tmp=p.with_suffix(".parquet.part");d.to_parquet(tmp,index=False);tmp.replace(p);r["pairs_sha256"]=core.sha(p)
                    write_json_atomic(j,r)
                    for f in files:Path(f).unlink(missing_ok=True)
                if not j.exists():write_json_atomic(j,r)
                r,d=validate_receipt(j,p,k,bh);computed.append(k)
            receipts[k]=r
            if d is not None:frames[k]=d
            queued.append(k)
            if len(queued)>=batch_days:flush()
        flush()
    except Exception:
        print(f"Stopped without marking unfinished dates complete. {len(queued)} staged dates remain on this Colab disk. Restart this notebook to resume.")
        raise
    assert set(receipts)==set(keys)
    ordered=[receipts[k] for k in keys]
    results=pd.concat([frames[k] for k in keys if k in frames],ignore_index=True) if frames else pd.DataFrame()
    for name in ("metrics.csv","status.json","wind_bin_rmse.png","window_delta.png","matched_pairs.parquet"):
        (out/name).unlink(missing_ok=True)
    core.report(results,out,sum(bool(r["complete"]) for r in ordered),len(keys))
    status=json.loads((out/"status.json").read_text())
    status.update(calendar_traversal_complete=True,no_reference_days=[r["day"] for r in ordered if r.get("reason")=="no accepted reference coverage"],
        buoy_file_inventory=audit.status.value_counts().to_dict(),buoy_file_errors_require_review=bool((audit.status=="ERROR").any()))
    core.dump(out/"status.json",status);core.dump(out/"day_receipts.json",ordered)
    core.dump(out/"resume_provenance.json",dict(frozen_core_sha256=CORE_SHA,orchestrator_sha256=orch_hash,
        pinned_start_revision=rev,prior_confirmed_days=confirmed,recovered_local_days=recovered,newly_computed_days=computed,
        batch_days=batch_days,batch_commits=commits,versions=actual_versions,version_differences_from_reference=differences,
        model_sha256=core.MODEL_SHA,policy_sha256=core.POLICY_SHA,buoy_sha256=bh,support_sha256=core.sha(support)))
    if not results.empty:results.to_parquet(out/"matched_pairs.parquet",index=False)
    names=["metrics.csv","status.json","day_receipts.json","wind_bin_rmse.png","window_delta.png","matched_pairs.parquet","resume_provenance.json"]
    mapping={f"reports/full/{k}":out/k for k in names if (out/k).exists()}
    mapping["code/r6_resume_v21.py"]=Path(__file__)
    commit(mapping,"R6 FULL report and v2.1 resume provenance")
    print("Results:",f"https://huggingface.co/datasets/{repo}/tree/main/{root}/reports/full")
