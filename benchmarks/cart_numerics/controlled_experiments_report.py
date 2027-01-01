"""Build the controlled-experiment paper section from recorded results only."""
from pathlib import Path
import json
import hashlib
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from controlled_experiments import OUT, SAGE, DAYS
PAPER=SAGE/'papers/cart_numerics'
LABELS={'CaRT':r'\co{}','CaRTplus':r'\cpo{}'}
TITLES={'dry':'Dry input','recession':'Recession','constant':'Constant rainfall','pulse':'Rainfall pulse','snowmelt':'Snowmelt','wet_dry':'Wetting/drying'}

def sci(value):
    if value==0:return '0'
    exponent=int(np.floor(np.log10(abs(value))));return rf'{value/10**exponent:.2f}\times10^{{{exponent}}}'

def main():
    rows=json.loads((OUT/'results.json').read_text())
    summary=json.loads((OUT/'summary.json').read_text())
    plt.rcParams.update({'font.size':12,'axes.labelsize':13,'xtick.labelsize':12,'ytick.labelsize':12,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(9,5.6),layout='constrained')
    fig.get_layout_engine().set(wspace=0.12, hspace=0.10)
    for row,model in enumerate(('CaRT','CaRTplus')):
        for col,name in enumerate(('constant','pulse','snowmelt')):
            data=np.load(OUT/f'{model}_{name}.npz');ax=axes[row,col];day=np.arange(1,DAYS+1)
            for key,label,color,style in [('legacy',r'Legacy $\mathtt{CaRT}_{\rm s}$','#777777',':'),('uniform',r'Uniform-input $\mathtt{CaRT}_{\rm s}$','#bd6528','--'),('reference',r'$\mathtt{CaRT}_{\rm o}$','#176b9c','-')]:
                ax.plot(day,data[key],style,color=color,lw=1.8,label=label)
            model_label = r'$\mathtt{CaRT}^{+}$' if row else r'$\mathtt{CaRT}$'
            ax.text(0.035, 0.965, f'({chr(97+row*3+col)}) '+model_label,
                    transform=ax.transAxes, ha='left', va='top', fontsize=13,
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=1.5))
            if row == 0:
                ax.set_title(TITLES[name], fontsize=12)
            ax.set_xticks([1,3,6,9,12])
            if row == 1:
                ax.set_xlabel('Day')
            if col == 0:
                ax.set_ylabel('Discharge depth (mm)')
            ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels()
    legend=fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,labelcolor='linecolor',handlelength=3.6,handletextpad=0.8,columnspacing=1.8)
    for line in legend.get_lines():
        line.set_linewidth(3.6)
        line.set_dash_capstyle('butt')
        line.set_solid_capstyle('butt')
        if line.get_linestyle() == ':':
            line.set_dash_capstyle('round')
            line.set_dashes([0.01, 2.2])
        elif line.get_linestyle() == '--':
            line.set_dashes([3.2, 2.0])
    fig.savefig(PAPER/'controlled_response.pdf');fig.savefig(OUT/'controlled_response.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    for ax,model in zip(axes,('CaRT','CaRTplus')):
        for name,color in [('constant','#176b9c'),('pulse','#bd6528'),('snowmelt','#278260'),('wet_dry','#9153a2')]:
            r=next(r for r in rows if r['model']==model and r['scenario']==name)
            for method,marker,style in [('euler','o','--'),('heun_fixed','s','-')]:
                entries=[c for c in r['checks'] if c['method']==method and c.get('status')=='ok']
                ax.loglog([c['step_days'] for c in entries],[max(c['max_absolute_mm'],1e-15) for c in entries],marker+style,color=color,label=TITLES[name]+(' / Euler' if method=='euler' else ' / Heun'),ms=4)
        from matplotlib.ticker import NullLocator
        ax.set_xticks([1/128,1/64,1/32,1/16], ['1/128','1/64','1/32','1/16'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(r'$\mathtt{CaRT}^{+}_{\mathrm{o}}$' if model=='CaRTplus' else r'$\mathtt{CaRT}_{\mathrm{o}}$', fontsize=12);ax.set_xlabel('Internal step (days)');ax.set_ylabel('Maximum daily error (mm)');ax.grid(alpha=.2)
    handles,labels=axes[1].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False,fontsize=8)
    fig.savefig(PAPER/'controlled_refinement.pdf');fig.savefig(OUT/'controlled_refinement.png',dpi=180);plt.close(fig)
    text=[r'\subsection{Controlled forcing, interval consistency, and loss gradients}\label{sec:controlled-numerics}',
    r'We first separate three questions: consistency of a coupled ODE solution under a change of reporting interval, error from its numerical integration, and differences from the sequential formulations. The controlled experiment uses the same illustrative parameter vectors as the daily verification below and six prescribed 12-day forcings for each model. Precipitation and PET are interval depths, temperature is constant within each day, and all intervals enter the forcing-derived reference calculations. The cases are: dry input; recession from a 15-mm quick store; constant rainfall of 6 mm/d; a 30-mm/d pulse on days 3--4; snow accumulation under 8 mm/d precipitation at $-5\,^{\circ}$C on days 1--4 followed by $10\,^{\circ}$C without precipitation; and 20 mm/d precipitation on days 1--3 followed by 3 mm/d PET. Except in the wet--dry case, PET is zero. Warm cases use $15\,^{\circ}$C.',
    r'Hydrological stores and routing queues initially contain zero water except for 0.001 mm of groundwater in both formulations and the prescribed recession quick store. A positive groundwater reference avoids the undefined normalization of sequential \cp{} connectivity at zero initial groundwater. The coupled memory states start at zero; sequential diagnostic memories and all parameter-dependent reference calculations retain their implementation-specific definitions. This is a controlled comparison of complete formulations, not an assertion that every auxiliary state or constitutive relation is identical. We use routing refinement $m=4$ and hold it fixed.',
    r'The coupled reference uses DOP853 with relative tolerance $10^{-11}$ and absolute tolerance $10^{-13}$. A second integration uses native RK45 with the same tolerances. For the interval-consistency experiment we repeat each daily forcing value over 24 and 96 subintervals, divide precipitation and PET depths by that factor, retain temperature and the reference mask, and sum the resulting discharge depths to days. Parameters, initial stores and continuous forcing are unchanged. This changes reporting intervals rather than meteorological information. Separately, fixed-step Euler and Heun use maximum internal steps of $1/16$, $1/32$, $1/64$, and $1/128$ day; the integrator also ends steps at forcing boundaries and events.',
    r'\begin{figure}[!htbp]\centering\includegraphics[width=\linewidth]{controlled_response.pdf}\caption{Responses to prescribed forcing at fixed parameter vectors and hydrological initial stores. Gray: legacy sequential; orange: uniform-input sequential; blue: tight coupled ODE. Differences include process interaction, routing representation, diagnostic memories and reference conventions, and are not estimates of integration error.}\label{fig:controlled-response}\end{figure}',
    'Across the 12 coupled reference runs, the largest absolute interval water-budget residual is $'+sci(summary['max_reference_balance_mm'])+r'$ mm. The maximum daily discharge difference after hourly or 15-minute subdivision is $'+sci(summary['max_subdivision_mm'])+r'$ mm; independent RK45 differs from DOP853 by at most $'+sci(summary['max_independent_formula_mm'])+r'$ mm. These tests support numerical consistency for the prescribed forcing, states and parameters. They do not imply that daily and hourly observed meteorology contain equivalent information.',
    r'\begin{figure}[!htbp]\centering\includegraphics[width=.95\linewidth]{controlled_refinement.pdf}\caption{Integration error for the controlled coupled equations at fixed routing refinement. Errors are maximum absolute daily discharge differences from tight DOP853. Dashed curves: Euler; solid curves: Heun. Only completed calls are connected; failed configurations are retained in the experiment records.}\label{fig:controlled-refinement}\end{figure}']
    failed=summary['failed_fixed_calls'];total=sum(c['method'] in ('euler','heun_fixed') for r in rows for c in r['checks'])
    text.append(f'Of {total} fixed-step model calls, {len(failed)} fail the native admissibility or integration checks. '+r'They occur for \cpo{} under snowmelt and wet--dry forcing: Euler at $1/16$ and $1/32$ day and Heun at $1/16$ day. Both methods complete these cases at $1/64$ and $1/128$ day. Failure is reported separately from the error distribution of completed calls. This experiment demonstrates why a selected fixed step must be checked against the fastest active processes; conservation alone does not establish trajectory accuracy.')
    text.append(r'To test the final contraction from discharge sensitivities to a loss gradient, we define a fixed synthetic target $y_i=q_{*,i}[1+0.1\sin(i-1+0.4)]+0.05$ mm, where $q_*$ is the tight discharge-only reference, and use $L=(2n)^{-1}\sum_i(q_i-y_i)^2$. The normalized-parameter gradient is $\nabla_u L=J_u^{\mathsf T}(q-y)/n$. The target is held fixed under parameter perturbation; it is a numerical test, not an observed-discharge skill assessment. Calibration bounds and logarithmic transformations match the daily verification. A tight joint solve supplies the reference gradient. Centered differences of the complete loss, with normalized perturbations $10^{-4}$, $10^{-5}$ and $10^{-6}$, check one unit direction in each constant-rain and pulse case.')
    fd=[min(c['relative_error'] for c in r['loss_gradient_directional_check']) for r in rows if 'loss_gradient_directional_check' in r]
    text.append('The worst best-agreement relative directional-gradient discrepancy among these four checks is $'+sci(max(fd))+r'$. This verifies the tested loss contractions; it does not certify every parameter direction or remove differentiability qualifications at active-set boundaries.')
    body=r'Model & Forcing & $E_{\nabla L}$ ($10^{-3}$) & $E_{\nabla L}$ ($10^{-5}$) \\'+'\n'+r'\midrule'+'\n'
    for r in rows:
        values=[next(c['loss_gradient_relative_l2'] for c in r['checks'] if c['method']=='rk2' and c['joint'] and c['tolerance']==tol) for tol in (1e-3,1e-5)]
        body+=' & '.join([LABELS[r['model']],TITLES[r['scenario']],*[('$'+sci(v)+'$') if v is not None else '--' for v in values]])+r' \\'+'\n'
    text.append(r'\begin{table}[!htbp]\centering\small\begin{tabular}{llrr}\toprule'+'\n'+body+r'\bottomrule\end{tabular}\caption{Relative Euclidean errors of normalized-parameter squared-error loss gradients under native RK2, using equal absolute and relative tolerances as indicated. Reference gradients use tight joint DOP853. Forward and sensitivity components jointly control the production time mesh; these are measured global errors rather than the requested local tolerances.}\label{tab:controlled-loss-gradients}\end{table}')
    text.append(r'The fixed-parameter response differences in Figure~\ref{fig:controlled-response} must therefore be read alongside the same-equation refinement tests. Refining the ODE solver establishes integration accuracy for the selected coupled equations. It does not establish that their solution must coincide with a sequential map whose forcing treatment, routing and within-interval process interactions differ. We consequently retain formulation differences, numerical errors, physical admissibility and computational cost as separate outcomes in the ensemble and training experiments below.')
    (PAPER/'controlled_numerical_experiments.tex').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    # Recompute archived training summaries without recalibration or mutable run folders.
    audit={}
    for name in ('CAMELS_GB_daily_CaRT_parameter_swap','CAMELS_GB_daily_CaRTplus_parameter_swap_tight'):
        folder=SAGE/'results/Python'/name
        with (folder/'basin_scores.csv').open(newline='') as stream: scores=list(csv.DictReader(stream))
        failed_rows=[r for r in scores if r['error']]
        medians={}
        for role in ('training','held_out'):
            for period in ('train','evaluation'):
                for source in ('sequential','ode'):
                    for target in ('sequential','ode'):
                        group=[r for r in scores if (r['role'],r['period'],r['source'],r['target'])==(role,period,source,target) and not r['error']]
                        medians['|'.join((role,period,source,target))]={metric:float(np.median([float(r[metric]) for r in group])) for metric in ('nse','kge')}
        audit[name]=dict(rows=len(scores),failed_rows=len(failed_rows),medians=medians,
            files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (folder/'basin_scores.csv',folder/'provenance.json',folder/'summary.json')})
    (OUT/'training_archive_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('Generated controlled figures, section, loss-gradient table and training archive audit')

if __name__=='__main__':main()
