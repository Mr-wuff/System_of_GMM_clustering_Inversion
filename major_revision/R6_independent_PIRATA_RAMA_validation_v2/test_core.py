import ast
from typing import Any
from pathlib import Path
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
s=Path(__file__).with_name("r6_buoy_validation.py").read_text()
tree=ast.parse(s)
names={"xyz","match","metrics","fds_expert_label","interpolate_by_fds","apply_safe_policy"}
code=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
EPOCH=pd.Timestamp("2015-01-01");SEED=20260805
POLICY_KNOTS=(0.,5.,10.,15.,20.,30.)
FDS_EXPERT_EDGES=(0.,3.,5.,7.,10.,80.)
exec(compile(code,"core","exec"))
d=pd.Timestamp("2025-01-01");sec=(d-EPOCH).total_seconds()
buoy=pd.DataFrame({"lat":[0.,0.,0.],"lon":[-179.95,179.98,179.98],"time":[d,d+pd.Timedelta(hours=3),d+pd.Timedelta(minutes=10)]})
cyg=pd.DataFrame({"lat":[0.,0.,0.],"lon":[179.99,179.99,170.],"cyg_time_sec":[sec,sec+7200,sec]})
i,j,dist,t=match(cyg,buoy,25,60)
assert i.tolist()==[0,1],(i,j)
assert j.tolist()==[2,1],(i,j)
i,j,dist,t=match(cyg,buoy,15,30)
assert i.tolist()==[0] and j.tolist()==[2],(i,j)
rng=np.random.default_rng(0);df=pd.DataFrame(dict(ref_buoy_u10n=rng.uniform(5,15,500),day=np.repeat([f"2025-01-{i:02}" for i in range(1,26)],20),ref_station="S1",distance_km=10.,time_difference_sec=100.,ref_pressure_measured=True))
df["cyg_wind_speed"]=df.ref_buoy_u10n+1
df["corrected"]=df.ref_buoy_u10n+.5
m=metrics(df)
assert m["n"]==500 and np.isclose(m["delta_rmse"],-.5) and np.isclose(m["delta_ci_low"],-.5)
policy={"lambda_knots":[.02,.15,.5,1,.6,.1],"positive_cap_knots":[1,1,2,3,3,4],"negative_cap_knots":[.75,.75,2,3,3,2],"disagreement_threshold":5,"disagreement_shrink":.75}
p,aux=apply_safe_policy(np.array([5.,5.,15.]),np.array([10.,-10.,1.]),policy,True)
assert np.allclose(p,[5+.15*.75,5-.15*.75*.75,16.])
print("PASS: synthetic dateline, dual-window, time boundary, paired day bootstrap, frozen cap/shrink")
