"""Generate verified publication assets; never overwrite existing paper files."""
from pathlib import Path
import json,csv,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; D=ROOT/'results/cart_numerics_final_20261225'; PUB=D/'publication';PUB.mkdir(exist_ok=True)
MODELS=('CaRT','CaRTplus'); LABELS={'CaRT':r'$\mathrm{CaRT}$','CaRTplus':r'$\mathrm{CaRT}^{+}$'}
plt.rcParams.update({'font.family':'serif','font.size':11,'pdf.fonttype':42,'axes.spines.top':True,'axes.spines.right':True,'xtick.direction':'out','ytick.direction':'out'})

def dump(name,obj): (PUB/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
def csvfile(name,rows):
    if not rows:return
    with (PUB/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def paper():
    rows=json.loads((D/'paper_work_precision.json').read_text()); assert len(rows)==252,('incomplete paper timings',len(rows))
    s=[]
    for (model,method,rt,at),group in __import__('itertools').groupby(sorted(rows,key=lambda r:(r['model'],r['method'],r['rtol'],r['atol'])),key=lambda r:(r['model'],r['method'],r['rtol'],r['atol'])):
        allrows=list(group);a=[r for r in allrows if 'error' not in r];assert len(allrows)==6
        s.append(dict(model=model,method=method,rtol=rt,atol=at,successful=len(a),attempted=len(allrows),cpu=float(np.mean([r['cpu'] for r in a])) if a else None,wall=float(np.mean([r['wall'] for r in a])) if a else None,q_max=max((r['q_max'] for r in a),default=None),j_norm_rel=max((r['j_norm_rel'] for r in a),default=None),j_rel=max((r['j_rel'] for r in a),default=None),dense_exact=sum(r.get('dense_exact',False) for r in a)))
    dump('work_precision_summary.json',s);csvfile('work_precision_summary.csv',s)
    styles={'rk2':('black','s','RK2'),'analytic_dense':('#969696','^','RK2-AR (dense)'),'analytic_static':('#145cb8','o','RK2-AR (fixed-size)'),'dop853':('#22804b','D','DOP853')}
    fig,ax=plt.subplots(2,2,figsize=(8,6),layout='constrained')
    for i,m in enumerate(MODELS):
        for j,(metric,ylabel) in enumerate([('q_max',r'$\mathcal{E}_{q}$ (mm)'),('j_norm_rel',r'$\mathcal{E}_{J}$')]):
            a=ax[i,j]
            for k,(color,marker,label) in styles.items():
                v=sorted([r for r in s if r['model']==m and r['method']==k and r['successful']==6 and (k!='analytic_static' or r['dense_exact']==6)],key=lambda r:r['rtol'],reverse=True)
                if v:a.loglog([r['cpu'] for r in v],[max(r[metric],1e-30) for r in v],marker=marker,color=color,label=label,ms=4,lw=1.5)
            a.set(ylabel=ylabel,title=LABELS[m]);a.text(.04,.96,f'({chr(97+2*i+j)})',transform=a.transAxes,va='top');a.grid(visible=False)
            if i==1:a.set_xlabel('CPU time (s)')
    for j in range(2):
        lim=[ax[i,j].get_ylim() for i in range(2)];v=(min(q[0] for q in lim),max(q[1] for q in lim));[ax[i,j].set_ylim(v) for i in range(2)]
    lo=min(a.get_xlim()[0] for a in ax.flat);hi=max(a.get_xlim()[1] for a in ax.flat);[a.set_xlim(lo,hi) for a in ax.flat]
    h,l=ax[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=2,frameon=False);fig.savefig(PUB/'final_rk_work_precision.pdf');plt.close(fig)
    def sci(v):
        if v is None:return '--'
        a,b=f'{v:.2e}'.split('e');return rf'${a}\times10^{{{int(b)}}}$'
    def tol(v):return sci(v)
    lines=[r'\begin{table}[!htbp]',r'\centering\small',r'\caption{Serial native work--precision experiment for the current ten-parameter CaRT and 27-catchment-parameter CaRT$^+$ (37 public coordinates including shared parameters). Six daily cases per model; the two values of $X_4$ and the three forcing records match the earlier work--precision study. Errors are maxima and timings are means over successful cases; only complete settings are plotted. The fixed-size RK2-AR variant is directly benchmarked at all listed tolerances, although the installed default dispatch is restricted to $10^{-3}$ and $3\times10^{-4}$.}\label{si:tab:ar-work-precision}',r'\begin{tabular}{@{}llrrrrr@{}}\toprule',r'Method & $(\mathrm{rtol},\mathrm{atol})$ & $n$ & CPU (s) & $\mathcal E_q$ & $\mathcal E_J$ & $\mathcal E_{J,\mathrm{native}}$\\\midrule']
    for m in MODELS:
        lines.append(r'\multicolumn{7}{@{}l}{\textbf{'+('CaRT' if m=='CaRT' else r'CaRT$^+$')+r'}}\\')
        for r in sorted([q for q in s if q['model']==m],key=lambda q:(q['method'],-q['rtol'])):
            name=styles[r['method']][2]; pair=rf'$({r["rtol"]:.0e},{r["atol"]:.0e})$';cpu='--' if r['cpu'] is None else f'{r["cpu"]:.4f}'
            lines.append(f'{name} & {pair} & {r["successful"]}/6 & {cpu} & {sci(r["q_max"])} & {sci(r["j_norm_rel"])} & {sci(r["j_rel"])}'+r'\\')
        lines.append(r'\midrule' if m==MODELS[0] else r'\bottomrule')
    lines += [r'\end{tabular}',r'\end{table}'];(PUB/'si_work_precision_table.tex').write_text('\n'.join(lines))

def archive():
    rows=json.loads((D/'archive_work_precision.json').read_text());s=[]
    for m in MODELS:
        for res in (1,24):
            for t in (1e-3,3e-4):
                g=[r for r in rows if r['model']==m and r['resolution']==res and r['rtol']==t];a=[r for r in g if 'error' not in r]
                if not a:continue
                result=dict(model=m,resolution=res,tol=t,n=len(a),attempted=len(g),basins=len({r['case'] for r in a}),intervals=sum(r['n'] for r in a),dense_exact=sum(r['dense_exact'] for r in a),q_over_01=sum(r['q_over_01'] for r in a),pooled_speedup=sum(r['dense_wall'] for r in a)/sum(r['wall'] for r in a))
                for key in ('q_max','q_p999','q_rel','j_norm_rel','gradient_rel','gradient_cosine','balance_max'):
                    v=[r[key] for r in a if key in r];result[key+'_median']=float(np.median(v)) if v else None;result[key+'_p99']=float(np.quantile(v,.99)) if v else None;result[key+'_max']=max(v) if v else None;result[key+'_min']=min(v) if v else None
                s.append(result)
    dump('archived_cohort_summary.json',s);csvfile('archived_cohort_summary.csv',s)

NAMES=['Corrected precipitation','External inflow','Net exchange','Channel loss','Atmospheric loss','Storage change']; SIGN=np.array([1.,1.,1.,-1.,-1.,-1.]);COL=['#50a5c9','#858585','#db9332','#a75580','#5aa76c','#4959a0']
def events():
    s=[];curves={};runs=D/'events/runs'
    for kind in ('ensemble','decade'):
        for m in MODELS:
            files=sorted(runs.glob(f'{kind}_{m}_*.json')); records=[json.loads(f.read_text()) for f in files];good=[(f,r) for f,r in zip(files,records) if r['status']=='ok']; v=[];qs=[];qo=[];errors=[];h=[];sens=[]
            for f,r in good:
                with np.load(f.with_suffix('.npz')) as a:
                    assert a['js'].shape[1]==(10 if m=='CaRT' else 37)
                    qsd,qod,js,jo=a['qs'],a['qo'],a['js'],a['jo'];delta=(a['ode'][:,:6]-a['seq'][:,:6])*SIGN
                    for p in a['events']:
                        sl=slice(p-5,p+6);v.append(delta[sl]);qs.append(qsd[sl]);qo.append(qod[sl]);h.append(np.stack([qsd[sl],qod[sl]])/qsd[p-2:p+3].max());phase=(slice(p-5,p),slice(p,p+1),slice(p+1,p+6));x=np.stack([js[w].sum(axis=0) for w in phase]);y=np.stack([jo[w].sum(axis=0) for w in phase]);sens.append(np.divide(abs(y-x),abs(x)+abs(y),out=np.full_like(x,np.nan),where=(abs(x)+abs(y))>1e-10))
            if not v:continue
            v=np.asarray(v);qs=np.asarray(qs);qo=np.asarray(qo);dif=qo-qs;err=dif-v.sum(axis=2);contrib=v.sum(axis=1).mean(axis=0);qmean=float(dif.sum(axis=1).mean());curves[kind,m]=(v,dif,qs,qo,np.asarray(h),np.asarray(sens));s.append(dict(kind=kind,model=m,parameters=10 if m=='CaRT' else 37,successful=len(good),attempted=len(records),events=len(v),mean_contributions=contrib.tolist(),mean_discharge_difference=qmean,max_closure=float(np.max(abs(err.sum(axis=1)))),maximum_daily_closure=max(r['closure_max'] for _,r in good),failed=[r for r in records if r['status']!='ok']))
    dump('event_budget_summary.json',s)
    for kind in ('ensemble','decade'):
        fig,ax=plt.subplots(2,2,figsize=(8,5.7),layout='constrained')
        for i,m in enumerate(MODELS):
            if (kind,m) not in curves:continue
            v,dif,qs,qo,h,sens=curves[kind,m];x=np.arange(-5,6);a,b=ax[i];c=v.sum(axis=1).mean(axis=0);a.bar(range(6),c,color=COL);a.axhline(dif.sum(axis=1).mean(),color='black',ls='--',label='Mean discharge difference');a.axhline(0,color='.55',lw=.8);a.set(xticks=range(6),xticklabels=['P','J','Exchange','Channel','ET','Storage'],ylabel='Contribution (mm)',title=f'{LABELS[m]} ({len(v):,} events)');a.tick_params(axis='x',labelrotation=25);a.legend(frameon=False,fontsize=8)
            for j,name in enumerate(NAMES):b.plot(x,np.cumsum(v,axis=1).mean(axis=0)[:,j],color=COL[j],lw=1.4,label=name)
            b.plot(x,np.cumsum(dif,axis=1).mean(axis=0),color='black',ls='--',lw=2,label='Discharge difference');b.axhline(0,color='.55',lw=.8);b.set(xlabel='Day relative to shared crest',ylabel='Mean cumulative contribution (mm)');a.text(.02,.98,f'({chr(97+2*i)})',transform=a.transAxes,va='top');b.text(.02,.98,f'({chr(98+2*i)})',transform=b.transAxes,va='top')
        h,l=ax[0,1].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,fontsize=8,frameon=False);fig.savefig(PUB/f'final_event_budget_{kind}.pdf');plt.close(fig)
    # Separate hydrograph and sensitivity diagnostics for the SI.
    fig,ax=plt.subplots(2,2,figsize=(8,5.8),layout='constrained')
    for i,m in enumerate(MODELS):
        if ('ensemble',m) not in curves:continue
        v,dif,qs,qo,h,sens=curves['ensemble',m];x=np.arange(-5,6);a,b=ax[i];med=np.median(h,axis=0);a.plot(x,med[0],'o-',color='#2459a6',label='Sequential',ms=3);a.plot(x,med[1],'o-',color='#c57827',label='ODE',ms=3);a.legend(frameon=False);a.set(title=LABELS[m],ylabel='Normalized discharge');z=100*np.cumsum(dif,axis=1)/qs.sum(axis=1)[:,None];lo,mid,hi=np.percentile(z,[25,50,75],axis=0);b.fill_between(x,lo,hi,color='#c57827',alpha=.16);b.plot(x,mid,'o-',color='#c57827',ms=3);b.axhline(0,color='.5',lw=.8);b.set(ylabel='Cumulative difference (%)');[c.set_xlabel('Day relative to shared crest') for c in (a,b)]
    fig.savefig(PUB/'final_event_hydrographs.pdf');plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(8,5),layout='constrained')
    for m,a in zip(MODELS,ax):
        if ('ensemble',m) not in curves:continue
        v=curves['ensemble',m][-1];im=a.imshow(np.nanmedian(v,axis=0).T,aspect='auto',vmin=0,vmax=1,cmap='viridis');a.set(title=LABELS[m],xticks=range(3),xticklabels=['Rise','Crest','Fall'],ylabel='Parameter coordinate');a.set_yticks(range(v.shape[-1]),range(1,v.shape[-1]+1),fontsize=7)
    fig.colorbar(im,ax=ax,label='Median symmetric sensitivity discrepancy',shrink=.8);fig.savefig(PUB/'final_event_sensitivities.pdf');plt.close(fig)
    lines=[r'\begin{table}[!htbp]',r'\centering\small',r'\caption{Mean signed contributions to the ODE-minus-sequential discharge volume over 11-day event windows (mm). The broad ensemble retains the original three daily forcing records and 100-point local parameter design for each current model. The six-basin decade sample is reported separately.}\label{tab:final-event-budget}',r'\begin{tabular}{@{}llrrrrrrrr@{}}\toprule',r'Sample & Model & $n$ & Precip. & External & Exchange & Channel & ET & Storage & $\Delta Q$\\\midrule']
    for r in s:
        label='CaRT' if r['model']=='CaRT' else r'CaRT$^+$';lines.append(f'{r["kind"]} & {label} & {r["events"]} & '+' & '.join(f'{v:.3f}' for v in r['mean_contributions']+[r['mean_discharge_difference']])+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}']);(PUB/'event_budget_table.tex').write_text('\n'.join(lines))

if __name__=='__main__':
    import sys
    for stage in sys.argv[1:] or ['paper','archive','events']:globals()[stage]()
