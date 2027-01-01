"""Repeat the archived 3,000 CaRT+ matched prior-vector pairs with RK2-AR.

Preserve all vectors, basin assignments and dates; no fitting or selection.
Archive every pair and failure, without overwriting the earlier RK2 results.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT.parent / 'SITEhydrology'
ARCHIVE = SITE / 'results/cartplus37_three_region_prior_20261221'
OUT = ROOT / 'results/cartplus_prior_analytic_routing_20261226'
REGIONS = ('CAMELS_GB', 'CAMELS_US', 'CAMELS_AU')
SOLVER = dict(cart_formulation='ode', cart_solver='analytic_routing',
              cart_rtol=.001, cart_atol=.001, cart_refinement=16)
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf8')
    os.replace(temp, path)


def task_path(region, draw):
    return OUT / region / 'pairs' / f'{draw:04d}.json'


def worker(region, draw):
    """Use exactly the archived vector and basin, with the current solver."""
    previous = load(ARCHIVE / region / 'pairs' / f'{draw:04d}.json')
    task = {k: previous[k] for k in ('region', 'gauge', 'draw', 'u', 'theta')}
    target = task_path(region, draw)
    scratch = OUT / region / 'scratch' / f'{draw:04d}'
    task['scratch'] = str(scratch)
    task_file = scratch / 'task.json'
    save(task_file, task)
    reason = ''
    try:
        run = subprocess.run([sys.executable, __file__, '--child', str(task_file)],
                             capture_output=True, timeout=180, creationflags=subprocess.CREATE_NO_WINDOW)
        reason = f'exit {run.returncode}: {run.stderr.decode(errors="replace")[-1500:]}'
    except subprocess.TimeoutExpired:
        reason = '180 s wall-time limit exceeded'
    data = scratch / 'data.json'
    result = load(data) if data.exists() else dict(data_status='failed', reason=reason)
    result['arms'] = {}
    for arm in 'so':
        path = scratch / f'{arm}.json'
        result['arms'][arm] = load(path) if path.exists() else dict(status='failed', reason=reason)
    if (scratch / 'paired.json').exists():
        result['paired'] = load(scratch / 'paired.json')
    result.update({k: task[k] for k in ('region', 'gauge', 'draw', 'u', 'theta')})
    save(target, result)
    # The original experiment records no full trajectories. Retain the same
    # durable statistics and avoid accumulating redundant arrays.
    for arm in 'so':
        (scratch / f'{arm}.npy').unlink(missing_ok=True)
    return result


def child(task):
    sys.path[:0] = [str(SITE/'Python/tools'), str(SITE/'Python/python')]
    import run_cartplus37_three_region as original
    original.old.ODE = SOLVER.copy()
    original.child(task, 'so')


def batch_child(tasks, verify=False):
    """Reuse the reader's bounded wide-table cache, not model results.

    Each task retains its original gauge, period and parameter vector.
    Commit each pair immediately; a killed batch can be resumed safely.
    """
    sys.path[:0] = [str(SITE/'Python/tools'), str(SITE/'Python/python')]
    import run_cartplus37_three_region as original
    original.old.ODE = SOLVER.copy()
    reader = original.read_region
    gauges = sorted({t['gauge'] for t in tasks})

    def selected_reader(*args, **kwargs):
        return reader(*args, basin_selection=gauges, **kwargs)

    original.read_region = selected_reader
    for task in tasks:
        path = task_path(task['region'], task['draw'])
        if path.exists() and not verify:
            continue
        scratch = Path(task['scratch'])
        original.child(task, 'so')
        data = scratch/'data.json'
        if not data.exists():
            continue
        result = load(data)
        result['arms'] = {}
        for arm in 'so':
            source = scratch/f'{arm}.json'
            if source.exists():
                result['arms'][arm] = load(source)
        if (scratch/'paired.json').exists():
            result['paired'] = load(scratch/'paired.json')
        if verify:
            reference = load(path)
            assert result['paired'] == reference['paired'], task['draw']
            for arm in 'so':
                a = {k:v for k,v in result['arms'][arm].items()
                     if k != 'seconds'}
                b = {k:v for k,v in reference['arms'][arm].items()
                     if k != 'seconds'}
                assert a == b, (task['draw'], arm)
        elif len(result['arms']) == 2 and 'paired' in result:
            result.update({k:task[k] for k in
                           ('region','gauge','draw','u','theta')})
            save(path, result)
        else:
            # The parent retries incomplete or failed pairs individually.
            continue
        for arm in 'so':
            (scratch/f'{arm}.npy').unlink(missing_ok=True)
        print('batch-verified' if verify else 'batch-completed',
              task['region'], task['draw'], flush=True)


def run_batch(region, draws):
    """Execute a small cache-sharing group in an isolated subprocess."""
    tasks = []
    for draw in draws:
        p = load(ARCHIVE/region/'pairs'/f'{draw:04d}.json')
        task = {k:p[k] for k in ('region','gauge','draw','u','theta')}
        # A separate scratch folder avoids reusing partial older results.
        task['scratch'] = str(OUT/region/'batch_scratch'/f'{draw:04d}'/
                              str(time.time_ns()))
        tasks.append(task)
    manifest = OUT/region/'batch_manifests'/f'{draws[0]:04d}.json'
    save(manifest, tasks)
    try:
        subprocess.run([sys.executable,__file__,'--batch-child',str(manifest)],
                       timeout=180*len(draws),check=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as e:
        print('Batch interrupted; retrying missing pairs:',e,flush=True)
    for draw in draws:
        if not task_path(region,draw).exists():
            worker(region,draw)
    return len(draws)


def summary():
    import numpy as np
    import csv
    report = {}
    stats_rows = []
    all_rmse = {}
    for region in REGIONS:
        rows = [load(p) for p in sorted((OUT/region/'pairs').glob('*.json'))]
        good = [r for r in rows if 'paired' in r and all(r['arms'][a]['status']=='completed' for a in 'so')]
        entry = dict(attempted=len(rows), finite_pairs=len(good),
                     negative={a:sum(r['arms'][a].get('negative_q_count',0)>0 for r in rows) for a in 'so'}, periods={})
        for period in ('train','evaluation'):
            rm = [r['paired'][period]['rmse_mm_day'] for r in good]
            dif = [r['arms']['o'][period]['nse']-r['arms']['s'][period]['nse'] for r in good if all(r['arms'][a][period]['nse'] is not None for a in 'so')]
            entry['periods'][period] = dict(nse_pairs=len(dif), median_rmse=float(np.median(rm)) if rm else None, p95_rmse=float(np.quantile(rm,.95)) if rm else None, median_abs_nse=float(np.median(np.abs(dif))) if dif else None)
            all_rmse[region,period] = rm
            for name,cohort in [('finite',good),('nonnegative',[r for r in good if all(r['arms'][a]['negative_q_count']==0 for a in 'so')])]:
                values=[r['paired'][period]['rmse_mm_day'] for r in cohort]
                delta=[r['arms']['o'][period]['nse']-r['arms']['s'][period]['nse'] for r in cohort if all(r['arms'][a][period]['nse'] is not None for a in 'so')]
                stats_rows.append(dict(region=region,period=period,cohort=name,pairs=len(cohort),valid_nse=len(delta),median_o_minus_s_nse=float(np.median(delta)) if delta else None,median_abs_nse=float(np.median(np.abs(delta))) if delta else None,median_q_rmse=float(np.median(values)) if values else None,p95_q_rmse=float(np.quantile(values,.95)) if values else None))
        report[region] = entry
    save(OUT/'summary.json',report)
    if all(v['attempted']==1000 for v in report.values()):
        with (OUT/'verified_statistics.csv').open('w',newline='',encoding='utf8') as stream:
            writer=csv.DictWriter(stream,fieldnames=stats_rows[0]);writer.writeheader();writer.writerows(stats_rows)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family':'serif','font.size':12,'pdf.fonttype':42})
        fig,axes=plt.subplots(1,2,figsize=(8,4),sharey=True,layout='constrained')
        for k,(ax,period) in enumerate(zip(axes,('train','evaluation'))):
            for region,color in zip(REGIONS,('#2166ac','#b35919','#258353')):
                x=np.sort(all_rmse[region,period]); y=np.arange(1,len(x)+1)/len(x)
                ax.step(x,y,where='post',label=region.replace('_','-'),color=color,lw=1.5)
            ax.set_xscale('symlog',linthresh=.01)
            ax.set(xlabel=r'$\mathcal{E}_q$ (mm/d)',ylim=(0,1),
                   xlim=(0,None),box_aspect=1)
            ax.annotate(f'({chr(97+k)}) {period.capitalize()}',xy=(0,1),xycoords='axes fraction',xytext=(2.7,-3.6),textcoords='offset points',ha='left',va='top')
        axes[0].set_ylabel('Empirical cumulative probability')
        legend=axes[0].legend(loc='lower right',frameon=False)
        for label,line in zip(legend.get_texts(),legend.get_lines()):label.set_color(line.get_color())
        fig.savefig(OUT/'CaRTplus_prior_RK2AR_ECDF_v2.pdf');fig.savefig(OUT/'CaRTplus_prior_RK2AR_ECDF_v2.png',dpi=180);plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--child'); ap.add_argument('--workers',type=int,default=8); ap.add_argument('--pilot',action='store_true'); ap.add_argument('--batch-child'); ap.add_argument('--batch-size',type=int,default=1); ap.add_argument('--verify-batch'); args=ap.parse_args()
    if args.child:
        child(load(Path(args.child))); return
    if args.batch_child:
        batch_child(load(Path(args.batch_child))); return
    if args.verify_batch:
        batch_child(load(Path(args.verify_batch)),verify=True); return
    design=load(ARCHIVE/'design.json'); design['solver']=SOLVER; design['source_archive']=str(ARCHIVE)
    design['dll_sha256']={name:hashlib.sha256((ROOT/'Native/models/CaRTPlus'/name).read_bytes()).hexdigest() for name in ('cart27_daily.dll','cartaplus_ode.dll','cartaplus_static_ode.dll')}
    if (OUT/'design.json').exists():
        assert load(OUT/'design.json')==design, 'Do not mix designs or DLL versions.'
    else:
        save(OUT/'design.json',design)
    js=range(4 if args.pilot else 1000)
    tasks=[(r,j) for r in REGIONS for j in js if not task_path(r,j).exists()]
    print('Pending',len(tasks),flush=True)
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.batch_size > 1:
            groups=[]
            for region in REGIONS:
                draws=[j for r,j in tasks if r==region]
                draws.sort(key=lambda j: load(ARCHIVE/region/'pairs'/
                                              f'{j:04d}.json')['gauge'])
                groups.extend((region,draws[k:k+args.batch_size])
                              for k in range(0,len(draws),args.batch_size))
            futures=[pool.submit(run_batch,r,js) for r,js in groups]
            done=0
            for future in cf.as_completed(futures):
                done+=future.result()
                print('Batch progress',done,len(tasks),flush=True)
        else:
            futures=[pool.submit(worker,r,j) for r,j in tasks]
            for i,future in enumerate(cf.as_completed(futures),1):
                v=future.result()
                if i%20==0 or args.pilot: print(i,len(tasks),v['region'],v['draw'],{a:x['status'] for a,x in v['arms'].items()},flush=True)
    summary()


if __name__=='__main__':
    main()

