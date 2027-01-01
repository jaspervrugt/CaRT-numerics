"""Event-aligned comparison of CURRENT sequential and coupled CaRT hydrographs.
Uses saved joint trajectories, not the superseded CaRT+ implementation.
The two samples (daily LHS, decade baseline) are reported independently.
"""
from pathlib import Path
import json
import numpy as np
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/numerical_current_discharge_20261217'
DEST=OUT/'hydrograph_diagnostics'; DEST.mkdir(exist_ok=True)
MODELS=('CaRT','CaRTplus')
LABELS=(r'$\mathrm{CaRT}$',r'$\mathrm{CaRT}^{+}$')
S,O='#2459a6','#c57827'

def pct(a,q): return np.percentile(a,q,axis=0)
def med(a): return np.nanmedian(a,axis=0)
def data(model,kind):
    p=OUT/('n100' if kind=='ensemble' else 'decade_baseline')
    for path in sorted(p.glob(model+'_*.npz')):
        if 'pending' in path.name or (kind=='ensemble' and path.stem.endswith('_-01')):continue
        with np.load(path) as a:
            if kind=='ensemble': keys=('sequential_joint_q','reference_q','sequential_joint_J','reference_J')
            else: keys=('sequential_1_q','reference_1_q','sequential_1_J','reference_1_J')
            yield path.stem,*(a[k] for k in keys)

def collect(model,kind):
    hydro=[]; cumulative=[]; phase=[]; sens=[]; opposite=[]; timing=[]; ratio=[]; concentration=[]; volume5=[]; volume11=[]; flow=[]; flow_relative=[]; runs=[]; cols=[]
    for name,s,o,js,jo in data(model,kind):
        assert len(s)==len(o)==len(js)==len(jo)
        avg=(s+o)/2; d=o-s
        # Within-trajectory flow strata, not pooled depth thresholds.
        cuts=pct(avg,[0,20,40,60,80,95,100]); bin_=np.minimum(np.searchsorted(cuts[1:-1],avg,side='right'),5)
        flow.append([np.nan if not any(bin_==i) else med(abs(d[bin_==i])) for i in range(6)])
        flow_relative.append([np.nan if not any(bin_==i) else med(abs(d[bin_==i])/np.maximum(avg[bin_==i],1e-10)) for i in range(6)])
        norm=np.linalg.norm(js,axis=0); cols.append(np.divide(np.linalg.norm(jo-js,axis=0),norm,out=np.full_like(norm,np.nan),where=norm>max(norm.max()*1e-10,1e-12)))
        peaks=find_peaks(avg,height=pct(avg,95),distance=7)[0]
        start=len(hydro)
        for p in peaks:
            if p<5 or p+5>=len(s):continue
            sl=slice(p-5,p+6); win=slice(p-2,p+3); sv=s[sl].sum(); sp=s[win].max(); op=o[win].max()
            if sv<=1e-10 or sp<=1e-10 or o[win].sum()<=1e-10:continue
            hydro.append(np.stack((s[sl],o[sl]))/sp); cumulative.append(100*np.cumsum(d[sl])/sv)
            ratio.append(100*(op-sp)/sp); timing.append(int(np.argmax(o[win])-np.argmax(s[win])))
            concentration.append(100*(op/o[win].sum()-sp/s[win].sum())); volume5.append(100*d[win].sum()/s[win].sum()); volume11.append(100*d[sl].sum()/sv)
            left=p; right=p
            while left>p-5 and avg[left-1]<avg[left]:left-=1
            while right<p+5 and avg[right+1]<avg[right]:right+=1
            phases=(slice(left,p),slice(p,p+1),slice(p+1,right+1))
            phase.append([100*d[w].sum()/sv for w in phases]); a=np.stack([js[w].sum(axis=0) for w in phases]); b=np.stack([jo[w].sum(axis=0) for w in phases]); active=(abs(a)+abs(b))>1e-10
            sens.append(np.divide(abs(b-a),abs(a)+abs(b),out=np.full_like(a,np.nan),where=active)); opposite.append(np.where(active,(a*b<0).astype(float),np.nan))
        runs.append(dict(name=name,events=len(hydro)-start,rmse=float(np.sqrt(np.mean(d*d))),bias=float(d.mean())))
    arrays={k:np.asarray(v) for k,v in locals().copy().items() if k in ('hydro','cumulative','phase','sens','opposite','timing','ratio','concentration','volume5','volume11','flow','flow_relative','cols')}
    np.savez_compressed(DEST/f'{kind}_{model}.npz',**arrays)
    t=arrays['timing']; r=arrays['ratio']; stats=dict(trajectories=len(runs),events=len(t),sequential_peak_higher=int((r<0).sum()),ode_peak_later=int((t>0).sum()),timing_median=float(med(t)),peak_relative_median=float(med(r)),peak_share_difference_pp=float(med(arrays['concentration'])),volume5_median=float(med(arrays['volume5'])),volume11_median=float(med(arrays['volume11'])),phase_median=med(arrays['phase']).tolist(),flow_median=med(arrays['flow']).tolist(),flow_relative_median=med(arrays['flow_relative']).tolist(),rmse_quantiles=pct([v['rmse'] for v in runs],[50,95,100]).tolist(),runs=runs)
    return arrays,stats

def main():
    allstats={}; ds={}
    for kind in ('ensemble','decade'):
        allstats[kind]={}
        for model in MODELS:
            a,s=collect(model,kind);allstats[kind][model]=s;ds[kind,model]=a
            print(kind,model,{k:v for k,v in s.items() if k!='runs'},flush=True)
    (DEST/'summary.json').write_text(json.dumps(allstats,indent=2,allow_nan=False))
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    days=np.arange(-5,6); fig,axs=plt.subplots(2,2,figsize=(8,5.8),layout='constrained')
    for i,(m,label) in enumerate(zip(MODELS,LABELS)):
        a=ds['ensemble',m]; h=med(a['hydro']); c=a['cumulative']; ax,bx=axs[i]
        ax.plot(days,h[0],'o-',color=S,label='Sequential',ms=3);ax.plot(days,h[1],'o-',color=O,label='ODE',ms=3);ax.axvline(0,color='.65',lw=.8);ax.set(title=f'({chr(97+2*i)}) {label} ({len(c):,} events)',ylabel='Normalized discharge',xticks=days);ax.legend(frameon=False,fontsize=9)
        lo,mid,hi=pct(c,[25,50,75]);bx.fill_between(days,lo,hi,color=O,alpha=.16,label='Interquartile range');bx.plot(days,mid,'o-',color=O,ms=3);bx.axhline(0,color='.5',lw=.8);bx.set(title=f'({chr(98+2*i)}) Cumulative difference',ylabel='ODE minus sequential (%)',xticks=days);ins=bx.inset_axes([.56,.65,.42,.29]); ph=med(a['phase']);ins.bar(range(3),ph,color=[S,'.5',O]);ins.axhline(0,color='.5',lw=.7);ins.set_xticks(range(3),['Rise','Crest','Fall'],fontsize=7);ins.tick_params(axis='y',labelsize=7)
        for z in (ax,bx):z.grid(alpha=.14);z.set_xlabel('Day relative to shared crest')
    fig.savefig(DEST/'current_event_hydrographs.pdf');fig.savefig(DEST/'current_event_hydrographs.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8,4.8),layout='constrained')
    for ax,m,label in zip(axs,MODELS,LABELS):
        a=ds['ensemble',m];v=med(a['sens']).T;op=np.nanmean(a['opposite'],axis=0).T;im=ax.imshow(v,aspect='auto',vmin=0,vmax=1,cmap='viridis');r,c=np.where(op>=.25);ax.scatter(c,r,s=10,c='white',edgecolors='black',linewidths=.35);ax.set(title=label,xticks=range(3),xticklabels=['Rise','Crest','Fall'],ylabel='Parameter coordinate');ax.set_yticks(np.arange(len(v)),np.arange(1,len(v)+1),fontsize=6 if len(v)>20 else 9)
    fig.colorbar(im,ax=axs,label='Median symmetric sensitivity discrepancy',shrink=.8);fig.savefig(DEST/'current_event_sensitivities.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
    for ax,key,y in zip(axs,['flow','flow_relative'],['Median absolute difference (mm)','Median symmetric relative difference']):
        for m,label,col in zip(MODELS,LABELS,[S,O]):
            a=ds['ensemble',m][key];ax.plot(range(6),med(a),'o-',label=label,color=col);ax.fill_between(range(6),np.nanpercentile(a,25,axis=0),np.nanpercentile(a,75,axis=0),color=col,alpha=.13)
        ax.set(yscale='log',xticks=range(6),xticklabels=['0–20','20–40','40–60','60–80','80–95','95–100'],ylabel=y,xlabel='Shared flow percentile');ax.legend(frameon=False);ax.grid(alpha=.2)
    fig.savefig(DEST/'current_flow_regime.pdf');plt.close(fig)
if __name__=='__main__':main()
