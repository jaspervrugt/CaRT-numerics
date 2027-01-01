"""Validate complete hourly Q and J against the previous portable dispatch."""
import json,numpy as np
from optimize_ode_native import OUT,run,compare,save
from numerics_campaign import OUT as CAMPAIGN
rows=[]
for path in sorted(CAMPAIGN.glob('forcing_24_CAMELS_*_v*.json')):
    d=json.loads(path.read_text());trial=d['trial']
    if trial not in (0,2,6):continue
    with np.load(CAMPAIGN/(d['case']+'.npz')) as v:f,z,a,floor=[v[k] for k in ('f','z','a','floor')]
    n=len(f);days=n//24;mask=np.zeros(days);mask[days//8:days//4]=1;mask[days//3:days//2]=1;f=f.copy();f[:,3]=np.repeat(mask,24)
    for joint in (False,True):
        row=dict(model=d['model'],case=d['case'],trial=trial,joint=joint)
        try:
            args=(d['model'],f,z,a,np.array(d['parameters']),float(floor))
            ref=run(*args,'installed','rk2',1e-3,1e-3,joint,24)
            cand=run(*args,'release','rk2',1e-3,1e-3,joint,24)
            row.update(compare(cand,ref),seconds=cand[3],old_seconds=ref[3],speedup=ref[3]/cand[3])
        except Exception as e:row['error']=repr(e)
        rows.append(row);save(OUT/'rk2_hourly_full_dispatch.json',rows);print(row,flush=True)
