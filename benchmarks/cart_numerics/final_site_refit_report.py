"""Summarize paired CAMELS-GB refits after all eligible basins complete."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REFIT = ROOT / 'results/cart_final_default_20261225/site_refit'
OLD = ROOT.parent / 'SITEhydrology/results/CAMELS_GB_python/cart10_project6_followon_20261220/final'
PUB = ROOT / 'results/cart_numerics_final_20261225/publication/site_refit'


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def stats(x):
    x = np.asarray(x, dtype=float)
    return dict(n=len(x), median=float(np.median(x)), mean=float(np.mean(x)),
                p05=float(np.quantile(x,.05)), p95=float(np.quantile(x,.95)))


def main():
    progress = load(REFIT / 'progress.json')
    assert progress['completed'] == progress['expected'] == 668
    assert not progress['errors']
    PUB.mkdir(parents=True, exist_ok=True)
    config = load(REFIT / 'config.json')
    lo, hi = np.array(config['lower']), np.array(config['upper'])
    gauges = sorted(p.stem for p in (REFIT / 'basins').glob('*.json'))
    assert len(gauges) == 668
    rows, vectors = [], []
    for gauge in gauges:
        branches = [load(OLD / m / 'basins' / f'{gauge}.json')
                    for m in ('cart_s', 'cart_o')]
        branches.append(load(REFIT / 'basins' / f'{gauge}.json'))
        assert all(r['status'] == 'completed' for r in branches)
        assert all(str(r['gauge']) == gauge for r in branches)
        v = np.stack([r['theta'] for r in branches])
        assert v.shape == (3,10) and np.isfinite(v).all()
        vectors.append((v-lo)/(hi-lo))
        record = {'gauge':gauge, 'warm_start':branches[2]['best']['start_source']}
        for name, r in zip(('seq','old_ode','new_ode'), branches):
            for period in ('train','evaluation'):
                for metric in ('nse','kge','rss'):
                    record[f'{name}_{period}_{metric}'] = float(r[period][metric])
            for i,z in enumerate(r['theta']):
                record[f'{name}_p{i+1}'] = z
        rows.append(record)
    v = np.array(vectors)
    with (PUB/'paired_basin_results.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    summary={'n':len(rows),'start_sources':{k:sum(r['warm_start']==k for r in rows)
                                           for k in ('cart_s','cart_o')}}
    for period in ('train','evaluation'):
        for metric in ('nse','kge','rss'):
            vals = {k:np.array([r[f'{k}_{period}_{metric}'] for r in rows])
                    for k in ('seq','old_ode','new_ode')}
            assert all(np.isfinite(a).all() for a in vals.values())
            summary[f'{period}_{metric}']={k:stats(a) for k,a in vals.items()}
            for k in ('seq','old_ode'):
                d=vals['new_ode']-vals[k]
                summary[f'{period}_{metric}'][f'new_minus_{k}']=stats(d)
                summary[f'{period}_{metric}'][f'new_better_than_{k}']=int(
                    np.sum(d<0 if metric=='rss' else d>0))
    summary['normalized_coordinate_difference']={
        'new_vs_sequential':stats(np.linalg.norm(v[:,2]-v[:,0],axis=1)),
        'new_vs_old_ode':stats(np.linalg.norm(v[:,2]-v[:,1],axis=1))}
    (PUB/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    # Plot paired empirical CDFs using only matched, successfully refitted basins.
    plt.rcParams.update({'font.family':'serif','font.size':11,'pdf.fonttype':42,
                         'xtick.direction':'out','ytick.direction':'out'})
    fig,ax=plt.subplots(1,2,figsize=(8,3.8),layout='constrained')
    for k,(a,period) in enumerate(zip(ax,('train','evaluation'))):
        for key,label,color,ls in [('seq',r'CaRT$_s$','#2459a6','-'),
                ('old_ode','Original ODE','#777777','--'),
                ('new_ode',r'CaRT$_o$','#c57827','-')]:
            x=np.sort([r[f'{key}_{period}_nse'] for r in rows]);y=np.arange(1,len(x)+1)/len(x)
            a.step(x,y,where='post',color=color,ls=ls,label=label,lw=1.6)
        a.set(xlabel='NSE',ylabel='Empirical cumulative probability' if k==0 else '',
              title=f'({chr(97+k)}) '+period.capitalize(),ylim=(0,1))
        if k==0:a.legend(frameon=False,fontsize=9)
    fig.savefig(PUB/'camels_gb_nse_ecdf.pdf');plt.close(fig)
    fig,ax=plt.subplots(2,5,figsize=(12,5.3),layout='constrained')
    for i,a in enumerate(ax.flat):
        a.scatter(v[:,0,i],v[:,2,i],s=7,c='#2459a6',alpha=.6,linewidths=0)
        a.plot([0,1],[0,1],'--',color='black',lw=1)
        a.set(xlim=(0,1),ylim=(0,1),xticks=np.linspace(0,1,6),
              yticks=np.linspace(0,1,6),aspect='equal',title=f'({chr(97+i)})  coordinate {i+1}')
        if i>=5:a.set_xlabel('Sequential')
        if i%5==0:a.set_ylabel('ODE')
    fig.savefig(PUB/'camels_gb_parameter_pairs.pdf');plt.close(fig)
    print('SITE REFIT ASSETS COMPLETE:', PUB,flush=True)


if __name__ == '__main__':
    main()
