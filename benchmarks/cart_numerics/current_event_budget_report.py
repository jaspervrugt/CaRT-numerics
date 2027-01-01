"""Summarize closed paired event water budgets. Additive event means (mm).
Event windows are fixed from archived joint discharge; the replay is checked.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
DIR=Path(__file__).resolve().parents[2]/'results/numerical_current_discharge_20261217/event_budget'
RUN=DIR/'runs'
NAMES=['Corrected precipitation','External inflow','Net exchange','Channel loss','Atmospheric loss','Storage change']
# Sign convention: each contribution to q_O-q_S, not each flux difference.
SIGN=np.array([1.,1.,1.,-1.,-1.,-1.])
COL=['#50a5c9','#858585','#db9332','#a75580','#5aa76c','#4959a0']

def group(kind,model):
    paths=sorted(RUN.glob(kind+'_'+model+'_*.json'));items=[json.loads(p.read_text()) for p in paths]; x=[]; q=[]; errs=[]; replay=[]; failed=[]; cases=[]; modes={}; src=[]
    for path,meta in zip(paths,items):
        if meta['status']!='ok':failed.append(dict(case=path.stem,error=meta['error']));continue
        modes[meta['ode_mode']]=modes.get(meta['ode_mode'],0)+1
        errs+=meta['closure_max_mm'];replay.append([meta['seq_replay_max_mm'],meta['ode_replay_max_mm']]);
        with np.load(path.with_suffix('.npz')) as a:
            delta=(a['ode'][:,:6]-a['seq'][:,:6])*SIGN;qd=a['qo']-a['qs'];
            for i in a['events']:
                sl=slice(i-5,i+6);x.append(delta[sl]);q.append(qd[sl]);cases.append(path.stem);src.append(a['qs'][sl].sum())
    if not x:return None
    X=np.asarray(x);Q=np.asarray(q);source=np.asarray(src); totals=X.sum(axis=1);qt=Q.sum(axis=1);error=Q-X.sum(axis=2)
    curve=np.cumsum(X,axis=1).mean(axis=0);qcurve=np.cumsum(Q,axis=1).mean(axis=0)
    groups={}
    for name,sl in [('five',slice(3,8)),('eleven',slice(None)),('pre',slice(0,5)),('crest',slice(5,6)),('post',slice(6,11))]:
        a=X[:,sl].sum(axis=1);b=Q[:,sl].sum(axis=1);groups[name]={'mean_contributions_mm':a.mean(axis=0).tolist(),'mean_discharge_difference_mm':float(b.mean()),'median_discharge_difference_mm':float(np.median(b)),'percent_of_mean_sequential_11day_volume':(100*a.mean(axis=0)/source.mean()).tolist()}
    summary=dict(trajectories_ok=len(items)-len(failed),trajectories_attempted=len(items),events=len(Q),failed=failed,modes=modes,maximum_closure_mm=max(errs),maximum_replay_mm=np.max(replay,axis=0).tolist(),maximum_event_closure_mm=float(np.abs(error.sum(axis=1)).max()),mean_sequential_volume_mm=float(source.mean()),groups=groups,mean_cumulative_contributions_mm=curve.tolist(),mean_cumulative_discharge_difference_mm=qcurve.tolist())
    return summary

def main():
    results={kind:{m:group(kind,m) for m in ['CaRT','CaRTplus']} for kind in ['n100','decade_baseline']}
    (DIR/'event_budget_summary.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    for k,data in results.items():
        for m,g in data.items():
            if g:print(k,m,{key:g[key] for key in ('trajectories_ok','trajectories_attempted','events','modes','maximum_closure_mm','maximum_replay_mm','maximum_event_closure_mm','mean_sequential_volume_mm')},g['groups']['eleven'],flush=True)
    fig,ax=plt.subplots(2,2,figsize=(8,6),layout='constrained'); classes=[('n100','Broad daily'),('decade_baseline','Decade baseline')]
    for j,(k,title) in enumerate(classes):
        for i,m in enumerate(['CaRT','CaRTplus']):
            g=results[k][m];a=ax[i,j];
            if not g:continue
            v=g['groups']['eleven']['mean_contributions_mm'];q=g['groups']['eleven']['mean_discharge_difference_mm'];a.bar(range(6),v,color=COL);a.axhline(0,color='.4',lw=.8);a.axhline(q,color='black',linestyle='--',label=r'Mean $\Delta q$');a.set_xticks(range(6),['P','J','Exchange','Channel','ET','Storage'],rotation=30,ha='right');a.set_ylabel('Contribution (mm)');a.set_title(('CaRT+' if i else 'CaRT')+' | '+title+f' ({g["events"]} events)');a.legend(frameon=False,fontsize=8)
    fig.savefig(DIR/'event_budget_components.pdf');fig.savefig(DIR/'event_budget_components.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(8,3.8),layout='constrained')
    for i,m in enumerate(['CaRT','CaRTplus']):
        g=results['n100'][m]
        if not g:continue
        for j,label in enumerate(NAMES):ax[i].plot(np.arange(-5,6),np.array(g['mean_cumulative_contributions_mm'])[:,j],color=COL[j],label=label)
        ax[i].plot(np.arange(-5,6),g['mean_cumulative_discharge_difference_mm'],color='black',lw=2,ls='--',label='Discharge difference');ax[i].set(xlabel='Day relative to shared crest',ylabel='Mean cumulative contribution (mm)',title='CaRT+' if i else 'CaRT');ax[i].axhline(0,color='.5',lw=.6);ax[i].grid(alpha=.15)
    ax[0].legend(frameon=False,fontsize=7);fig.savefig(DIR/'event_budget_cumulative.pdf');fig.savefig(DIR/'event_budget_cumulative.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
