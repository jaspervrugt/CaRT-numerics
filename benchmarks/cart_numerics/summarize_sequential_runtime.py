"""Summarize verified sequential times without imputing missing language cases."""
from pathlib import Path
import csv,json,statistics
root=Path(__file__).resolve().parents[2]
src=root/'results/extended_cross_language_20261221'
rows=[]
for engine,name in [('cpp','C++'),('matlab','MATLAB'),('python','Python'),('julia','Julia'),('fortran','Fortran'),('r','R')]:
    timings=[]
    qs=[];js=[]
    for model in ('CaRT','CaRTplus'):
        for workload in ('q','qj'):
            records=[json.loads(f.read_text()) for f in sorted(src.glob(f'{model}_*_{engine}_sequential_{workload}.json'))]
            valid=[r for r in records if r.get('status')=='ok']
            timings.append(statistics.median(r['median_s'] for r in valid) if len(valid)==3 else None)
            qs.extend(r['max_q_error_mm'] for r in valid if 'max_q_error_mm' in r)
            js.extend(r['relative_J_error'] for r in valid if r.get('relative_J_error') is not None)
    rows.append([name,*timings,max(qs,default=None),max(js,default=None)])
with (src/'sequential_runtime_summary.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['language','CaRT_q_s','CaRT_qj_s','CaRTplus_q_s','CaRTplus_qj_s','max_q_difference_mm','max_relative_J_difference']);w.writerows(rows)
def fmt(x):return '--' if x is None else f'{x:.4g}'
table=r'''% Verified sequential benchmark; replace missing entries only after numerical validation.
\begin{table}[htbp]
\centering\small
\begin{tabular}{lrrrr}
\toprule
& \multicolumn{2}{c}{CaRT$_{s}$} & \multicolumn{2}{c}{CaRT$^{+}_{s}$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
Language & $Q$ & $Q+J$ & $Q$ & $Q+J$ \\
\midrule
'''
for name,*r in rows:table+=r'\textsc{'+name+'} & '+' & '.join(map(fmt,r[:4]))+r'\\'+'\n'
table+=r'''\bottomrule
\end{tabular}
\caption{Median sequential runtime (s) for three ten-year daily forcing records. Each basin-specific runtime is the median of three warmed single-threaded calls, including initialization and the full simulation. $Q$ denotes discharge and $Q+J$ denotes joint evaluation of discharge and the analytical sensitivity matrix. Data loading and output serialization are excluded. Missing entries denote workloads not yet measured.}
\label{tab:language-runtime-sequential}
\end{table}
'''
(src/'sequential_runtime_table.tex').write_text(table,encoding='utf-8')
for row in rows:print(row)
