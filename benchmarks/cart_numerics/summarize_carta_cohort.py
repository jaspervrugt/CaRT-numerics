"""Summarize paired cohort work-precision by model, region and tolerance."""
import json,csv
from pathlib import Path
import numpy as np
import optimize_ode_native as opt
P=opt.OUT/'carta_cohort'; rows=json.loads((P/'results.json').read_text())
key=lambda r:(r.get('region'),r.get('gauge'),r.get('model'),r.get('vector'))
base={key(r):r for r in rows if r.get('method')=='rk2' and r.get('tol')==1e-3 and 'cpu' in r}
summary=[]
for model in ['CaRT','CaRTplus']:
 for region in ['all','GB','Japan']:
  for method,tol in [('rk2',1e-3),('rk2',3e-4),('rk2',1e-4),('analytic_routing',1e-3),('analytic_routing',3e-4),('analytic_routing',1e-4),('analytic_routing',3e-5),('analytic_routing',1e-5)]:
   v=[r for r in rows if r.get('model')==model and (region=='all' or r.get('region')==region) and r.get('method')==method and r.get('tol')==tol and 'cpu'in r and key(r) in base]
   if not v:continue
   b=[base[key(r)] for r in v];ratio=[x['wall']/max(y['wall'],1e-9) for x,y in zip(b,v)];s=dict(model=model,region=region,method=method,tol=tol,n=len(v),median_speedup=float(np.median(ratio)),total_speedup=sum(x['wall'] for x in b)/sum(x['wall'] for x in v),speed_p10=float(np.quantile(ratio,.1)),faster=int(sum(x>1 for x in ratio)),all_errors_no_worse=int(sum(all(y[k]<=x[k] for k in ('q_rel','j_rel','gradient_rel')) for x,y in zip(b,v))),q_exceed_01=sum(r['q_over_01'] for r in v),n_intervals=sum(r['n'] for r in v))
   for k in ('q_rel','j_rel','gradient_rel','loss_rel','q_p999','q_max','balance_max'):
    s[k+'_median']=float(np.median([r[k] for r in v]));s[k+'_p90']=float(np.quantile([r[k] for r in v],.9));s[k+'_max']=max(r[k] for r in v)
   summary.append(s)
opt.save(P/'summary.json',summary)
with (P/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
for s in summary:
 if s['region']!='all':continue
 print(s['model'],s['method'],s['tol'],s['n'],'speed',round(s['median_speedup'],2),round(s['total_speedup'],2),'p90 % Q/J/G',*[round(100*s[k+'_p90'],4) for k in ['q_rel','j_rel','gradient_rel']],'q99.9 p90',round(s['q_p999_p90'],5),'all<=',s['all_errors_no_worse'])
print('errors:',[(key(r),r.get('method'),r.get('tol'),r.get('error',r.get('reference_error'))) for r in rows if 'error'in r or 'reference_error'in r])

