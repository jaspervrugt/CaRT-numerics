"""Summarize the independent 1000-vector forward-accuracy domain experiment."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from parameter_domain_experiment import OUT,N,SAGE
import sys
sys.path.insert(0,str(SAGE/'Python/gui_python'))
from sage_parameter_order import parameter_order
from sage_parameter_text import parameter_text, run_parameter_symbols
PAPER=SAGE/'papers/cart_numerics'

def number(x):
 if x is None or not np.isfinite(x):return '--'
 if x==0:return '0'
 e=int(np.floor(np.log10(abs(x))))
 return rf'{x/10**e:.2f}\times10^{{{e}}}'

def main():
 manifest=json.loads((OUT/'manifest.json').read_text());summary={};by_model={};correlations={};prefix=[]
 for model in ('CaRT','CaRTplus'):
  data=[]
  for index in range(N):
   p=OUT/f'{model}_{index:04d}.json'
   if not p.exists():raise RuntimeError(f'Incomplete domain experiment: {p.name}')
   d=json.loads(p.read_text());assert d['index']==index and d['model']==model;data.append(d)
  by_model[model]=data;summary[model]={};correlations[model]={}
  for tol in (1e-3,1e-4):
   records=[];worst_abs=np.full(N,np.nan);worst_relative=np.full(N,np.nan)
   for d in data:
    values=[]
    for r in d['records']:
     result=next(c for c in r['production'] if c['tolerance']==tol)
     records.append(dict(index=d['index'],scenario=r['scenario'],reference_status=r['reference_status'],**result))
     if result['status']=='ok' and 'q_max_mm' in result:values.append(result)
    if len(values)==3:
     worst_abs[d['index']]=max(c['q_max_mm'] for c in values)
     worst_relative[d['index']]=max(c['q_relative_l2'] for c in values)
   valid=[r for r in records if r['status']=='ok' and 'q_max_mm' in r]
   success=[r for r in records if r['status']=='ok'];key=str(tol)
   vector_valid=np.isfinite(worst_abs)
   entry=dict(intended_cases=3*N,completed=len(success),reference_scored=len(valid),
     complete_scored_vectors=int(vector_valid.sum()),
     reference_failures=sum(r['reference_status']!='ok' for r in records),
     failures=[r for r in records if r['status']!='ok'],
     q_max_mm_quantiles=np.percentile([r['q_max_mm'] for r in valid],[50,90,95,99,100]).tolist(),
     q_relative_quantiles=np.percentile([r['q_relative_l2'] for r in valid],[50,90,95,99,100]).tolist(),
     vector_worst_mm_quantiles=np.percentile(worst_abs[vector_valid],[50,90,95,99,100]).tolist(),
     vector_worst_relative_quantiles=np.percentile(worst_relative[vector_valid],[50,90,95,99,100]).tolist(),
     balance_max=max(r['balance_max'] for r in success),
     wall_median=float(np.median([r['seconds'] for r in success])),
     denominator_floored=sum(r.get('q_reference_floor',False) for r in valid),
     worst_cases=sorted(valid,key=lambda r:r['q_max_mm'],reverse=True)[:5])
   summary[model][key]=entry
   unit=np.array(manifest['designs'][model]['unit']);rho=[float(spearmanr(unit[vector_valid,j],worst_abs[vector_valid]).statistic) for j in range(unit.shape[1])]
   correlations[model][key]=rho
   for count in (100,250,500,1000):
    values=worst_abs[:count];valid_prefix=values[np.isfinite(values)]
    prefix.append(dict(model=model,tolerance=tol,vectors=count,scored=len(valid_prefix),
       q95_vector_worst_mm=float(np.percentile(valid_prefix,95)),qmax=float(np.max(valid_prefix))))
   np.savez_compressed(OUT/f'{model}_{key}_vector_errors.npz',absolute=worst_abs,relative=worst_relative)
  print(model,summary[model]['0.001']['completed'],'completed,',summary[model]['0.001']['reference_scored'],'scored',flush=True)
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
 (OUT/'parameter_rank_associations.json').write_text(json.dumps(correlations,indent=2,allow_nan=False),encoding='utf-8')
 (OUT/'sample_accumulation.json').write_text(json.dumps(prefix,indent=2),encoding='utf-8')
 plt.rcParams.update({'font.size':12,'axes.labelsize':13,'pdf.fonttype':42})
 fig,axes=plt.subplots(2,2,figsize=(8,6),layout='constrained')
 fig.get_layout_engine().set(wspace=0.10,hspace=0.08)
 for row,model in enumerate(('CaRT','CaRTplus')):
  for col,metric in enumerate(('absolute','relative')):
   ax=axes[row,col]
   for tol,color in [(1e-3,'#bd6528'),(1e-4,'#176b9c')]:
    values=np.load(OUT/f'{model}_{tol}_vector_errors.npz')[metric];values=np.sort(values[np.isfinite(values)]);ax.step(np.maximum(values,1e-15),np.arange(1,len(values)+1)/len(values),where='post',label=f'{tol:g}',color=color)
   ax.set_xscale('log');ax.set_ylim(0,1.01)
   if col == 0:
    ax.set_ylabel('Fraction of parameter vectors')
   if row == 1:
    ax.set_xlabel('Maximum daily error (mm)' if metric=='absolute' else 'Relative discharge error')
   model_label = r'$\mathtt{CaRT}^{+}_{\mathrm{o}}$' if row else r'$\mathtt{CaRT}_{\mathrm{o}}$'
   ax.text(.04,.96,f'({chr(97+row*2+col)}) '+model_label,transform=ax.transAxes,ha='left',va='top',fontsize=13)
   ax.grid(alpha=.2)
   if row == 0 and col == 0:
    legend=ax.legend(title='RK2 tolerance',fontsize=12,title_fontsize=12,frameon=False,loc='lower right',labelcolor='linecolor')
    for line in legend.get_lines():
     line.set_linewidth(2*line.get_linewidth())
 fig.savefig(PAPER/'parameter_domain_ecdf.pdf');fig.savefig(OUT/'parameter_domain_ecdf.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(8,8),layout='constrained')
 for ax,model,number_model in zip(axes,('CaRT','CaRTplus'),(19,18)):
  design=manifest['designs'][model];order=parameter_order(number_model,len(design['bounds']))
  rho=np.array([correlations[model][str(tol)] for tol in (1e-3,1e-4)]).T[order]
  image=ax.imshow(rho,aspect='auto',cmap='RdBu_r',vmin=-1,vmax=1)
  symbols=run_parameter_symbols(dict(model=number_model,model_parameters={str(number_model):dict(parameters=design['bounds'])}))
  ax.set_xticks([0,1],['1e-3','1e-4']);ax.set_yticks(np.arange(len(order)),[parameter_text(symbols[i]) for i in order],fontsize=9)
  ax.set_title(r'$\mathtt{CaRT}^{+}_{\mathrm{o}}$' if model=='CaRTplus' else r'$\mathtt{CaRT}_{\mathrm{o}}$',fontsize=12);ax.set_xlabel('Joint RK2 tolerance')
 fig.colorbar(image,ax=axes,orientation='horizontal',fraction=.035,pad=.04,label='Spearman rank association with worst-scenario absolute error')
 fig.savefig(PAPER/'parameter_domain_associations.pdf');fig.savefig(OUT/'parameter_domain_associations.png',dpi=180);plt.close(fig)
 body=r'Model & Tolerance & Completed & Scored & $P_{95}(E_{q,\max})$ & $\max E_{q,\max}$ \\'+'\n'+r' & & /3000 & /3000 & mm & mm \\'+'\n'+r'\midrule'+'\n'
 for model,label in [('CaRT',r'\co{}'),('CaRTplus',r'\cpo{}')]:
  for tol in (1e-3,1e-4):
   e=summary[model][str(tol)];body+=' & '.join([label,'$'+number(tol)+'$',str(e['completed']),str(e['reference_scored']),'$'+number(e['q_max_mm_quantiles'][2])+'$','$'+number(e['q_max_mm_quantiles'][4])+'$'])+r' \\'+'\n'
 text=[r'\subsection{Independent parameter-domain stress test}\label{sec:parameter-domain}',
 r'To assess sensitivity to parameter choice beyond the illustrative vectors, we draw an independent 1000-vector Latin hypercube for each model over the same normalized calibration bounds. Each marginal coordinate occupies all 1000 equal-probability strata once. Different seeds are used for the two models and for the earlier 100-vector daily study. Each complete vector is applied to the pulse, snowmelt and wet--dry forcings of Section~\ref{sec:controlled-numerics}, with identical prescribed initial hydrological stores and routing refinement $m=4$. The experiment therefore contains 3000 forcing--parameter cases per model, but only 1000 distinct parameter vectors per model. Reusing vectors across forcing cases is deliberate pairing, not additional independent parameter replication.',
 r'Native RK2 jointly advances discharge and eleven (\co{}) or 35 fitted physical-coordinate (\cpo{}) sensitivities at equal tolerances $10^{-3}$ and $10^{-4}$. A discharge-only DOP853 solution at relative tolerance $10^{-9}$ and absolute tolerance $10^{-11}$ supplies the forward reference for each case. This extension assesses the forward accuracy of the joint production call. It does not supply 1000-vector reference Jacobians; those are assessed in the separate daily experiment. We retain production failures and failed references separately, and report both completion and reference-scored coverage.',
 r'We summarize each complete vector by its largest error across the three forcing cases. This prevents treating its three responses as independent parameter samples. Absolute daily errors accompany relative errors, and reference norms at or below $10^{-12}$ mm are flagged. Pooled case percentiles and worst-case records remain available in the archive.',
 r'\begin{table}[!htbp]\centering\small\begin{tabular}{llrrrr}\toprule'+'\n'+body+r'\bottomrule\end{tabular}\caption{Independent parameter-domain stress test of joint production RK2. $E_{q,\max}$ is the maximum absolute daily discharge error over a 12-day case. Percentiles and maxima use reference-scored cases; coverage uses all 3000 intended cases per model and tolerance.}\label{tab:parameter-domain}\end{table}',
 r'\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{parameter_domain_ecdf.pdf}\caption{Discharge-error distributions over independent parameter vectors. Each value is the largest error across the three controlled forcing cases for one vector; vectors lacking any required score are excluded from the curve but retained in the coverage counts of Table~\ref{tab:parameter-domain}. Left: maximum absolute daily error. Right: maximum relative discharge-vector error. These are forward errors of joint discharge--Jacobian calls, not Jacobian-error distributions.}\label{fig:parameter-domain}\end{figure}',
 r'An independent parameter design broadens the tested domain without establishing a worst-case bound. Latin-hypercube stratification covers each marginal range, not all interactions in the 11- or 35-dimensional space. The distribution is defined by the stated bounds and transformations rather than a posterior or a distribution of real catchments. The controlled forcings intentionally exercise process transitions but do not represent every climate or sequence of extremes. Consequently, recommendations concern the tested domains and workloads; median behavior alone cannot certify all parameter combinations.',
 r'Descriptive rank associations between parameter coordinates and the worst-scenario absolute error, sample-accumulation diagnostics, and the largest-error records are provided in the Supporting Online Information. Associations are not causal attributions: parameters can interact and the adaptive controller responds to the full augmented state. Failed and unscored vectors remain visible when interpreting these diagnostics.']
 text.append(r'Across the independent cases, the pooled 95th-percentile maximum daily discharge error decreases from 0.00104 to 0.000112 mm for \co{} and from 0.00608 to 0.000698 mm for \cpo{} when equal RK2 tolerances tighten from $10^{-3}$ to $10^{-4}$. The largest \cpo{} error at $10^{-3}$ is 0.691 mm in a snowmelt case, far above its median. All 3000 production cases per model complete at $10^{-3}$; at $10^{-4}$, \co{} completes all cases and \cpo{} reports two failures in wet--dry cases. Thus improved upper-quantile accuracy among completed calls does not establish monotonic completion under tolerance tightening. Absolute errors accompany relative errors because weak discharge can amplify relative discrepancies.')
 text.append(r'We additionally recheck 16 selected largest-error or failed configurations. Fifteen admit both tighter DOP853 and independent RK45 forward checks; their largest reference-tolerance change is $1.23\times10^{-6}$ mm and largest independent-formula difference is $3.49\times10^{-9}$ mm. The two reported production failures are reproduced, including at equal tolerances $10^{-5}$. For one failed-production configuration, both stricter forward reference attempts also fail, so its original reference-based score retains an explicit reference-refinement qualification. The original reference is practical, not asserted exact; these checks do not validate every reference trajectory or identify the causes of the native failures.')
 (PAPER/'parameter_domain_results.tex').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
 supporting=[r'\section{Parameter-domain diagnostics}\label{si:parameter-domain}',r'\begin{figure}[!htbp]\centering\includegraphics[width=.95\linewidth]{parameter_domain_associations.pdf}\caption{Descriptive Spearman associations of normalized parameter coordinates with the largest absolute daily discharge error across the three controlled forcing cases. The unit of analysis is a complete parameter vector, and only vectors with all three required scores enter an association. Parameters follow the GUI table order. No significance tests or causal interpretations are assigned.}\label{fig:parameter-associations}\end{figure}',r'Prefix summaries below use the fixed randomized order of the completed 1000-vector design. Prefixes are not independently generated Latin hypercubes, so these are sample-accumulation diagnostics rather than confidence intervals or a proof that the tail distribution has converged.']
 body=r'Model & Tolerance & Vectors & Scored vectors & $P_{95}$ worst-scenario error (mm) \\'+'\n'+r'\midrule'+'\n'
 for r in prefix:body+=' & '.join([r'\co{}' if r['model']=='CaRT' else r'\cpo{}','$'+number(r['tolerance'])+'$',str(r['vectors']),str(r['scored']),'$'+number(r['q95_vector_worst_mm'])+'$'])+r' \\'+'\n'
 supporting.append(r'\begin{table}[!htbp]\centering\small\begin{tabular}{llrrr}\toprule'+'\n'+body+r'\bottomrule\end{tabular}\caption{Accumulation of parameter-domain evidence. Each vector contributes its largest absolute daily error over three forcing cases.}\label{tab:parameter-accumulation}\end{table}')
 supporting.append(r'Accumulating the fixed design from 100 to 1000 vectors changes the 95th percentile of the worst-scenario daily error at $10^{-3}$ from 0.00116 to 0.00135 mm for \co{} and from 0.00611 to 0.00854 mm for \cpo{}. The largest observed errors increase from 0.00635 to 0.0126 mm and from 0.237 to 0.691 mm, respectively. Thus a 100-vector illustration can miss important tails even when its upper quantile is of the same order. These prefixes are not independent validation samples.')
 supporting.append(r'For \co{}, the strongest marginal rank association of absolute error is with normalized production capacity ($\rho=-0.857$ at $10^{-3}$ and $-0.806$ at $10^{-4}$), followed by routing time ($-0.359$ and $-0.428$). For \cpo{}, the largest absolute marginal association is with lapse rate ($0.327$ and $0.336$). These coefficients are conditional on the synthetic forcings, bounds and controller and are not causal effects or an exhaustive account of interactions.')
 supporting.append(r'The tail archive retains every selected normalized and physical parameter vector and the rechecked hydrographs. In the two failed-production wet--dry cases (design indices 377 and 737), joint RK2 also fails at $10^{-5}$. Both tighter forward reference methods fail for index 377; both complete and agree for index 737. No unverified mechanism is assigned to these failures, and they are not removed from the production coverage counts.')
 (PAPER/'parameter_domain_supporting.tex').write_text('\n\n'.join(supporting)+'\n',encoding='utf-8')
 print('Generated independent parameter-domain results and supporting diagnostics')

if __name__=='__main__':main()
