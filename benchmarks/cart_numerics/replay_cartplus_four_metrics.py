"""Replay the archived CaRT+ matched design with SAGE ECDF diagnostics.

No fitting or sensitivities: same native vectors, basins, periods, and DLLs.
Every pair is checkpointed atomically and checked against archived discharge
RMSE and NSE. Undefined metrics remain missing in both-arm ECDF comparisons.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1')
ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'results/cartplus_prior_analytic_routing_20261226'
OUT = ROOT / 'results/cartplus_prior_four_metrics_20261226'
REGIONS = ('CAMELS_GB', 'CAMELS_US', 'CAMELS_AU')
PERIODS = ('train', 'evaluation')
METRICS = ('nse', 'kge', 'jkge', 's_fdc')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    os.replace(temp, path)


def pair_path(region, draw):
    return OUT / region / 'pairs' / f'{draw:04d}.json'


def replay(region, draws):
    """Use a bounded region-reader cache and independent discharge-only calls."""
    import numpy as np
    sys.path[:0] = [str(ROOT.parent/'SITEhydrology/Python/tools'),
                   str(ROOT/'Python/gui_python'), str(ROOT/'Python/python')]
    import run_cartplus37_three_region as original
    from sage_science import full_loss, observation_loss
    from engine import score
    design = load(SOURCE/'design.json')
    source_rows = [load(SOURCE/region/'pairs'/f'{j:04d}.json') for j in draws]
    root, _, dates = original.config(region)
    assert dates == design['regions'][region]['dates']
    gauges = sorted({r['gauge'] for r in source_rows})
    config = dict(data_root=root, region=region, model=31,
                  sage_root=str(ROOT), **dates)
    mc = dict(config, loss=7, jkge_operator=4, jkge_m=1, jkge_window=7,
              fdc_formulation=1, _physical_diagnostics=True)
    completed = 0
    for row in source_rows:
        draw, gauge = row['draw'], row['gauge']
        target = pair_path(region, draw)
        if target.exists():
            continue
        assert gauge == design['regions'][region]['gauges'][draw]
        if region == 'CAMELS_AU':
            d = original.read_region(root, gauge, region=region,
                                     sage_root=str(ROOT), basin_selection=gauges,
                                     **dates)
        else:
            d = original.old.read(root, gauge, **dates)
        original.old.prepare_cartplus_bands(config, gauge, d)
        cfg = dict(config, cartplus_bands=d['cartplus_elevation_bands'],
                   cartplus_training=d['train'],
                   cartplus_infiltration_floor=d['cartplus_infiltration_floor'],
                   mcode=4)
        q = {}
        for arm, solver in [('s', original.old.SEQ), ('o', design['solver'])]:
            v, _ = original.old.simulate(np.array(row['theta']), d['forcing'],
                                          dict(cfg, **solver), sensitivities=False,
                                          model=31)
            q[arm] = np.asarray(v)
            assert q[arm].shape == d['observed'].shape
            assert np.isfinite(q[arm]).all()
            assert int((q[arm] < 0).sum()) == row['arms'][arm]['negative_q_count']
        y = np.asarray(d['observed'])
        record = {k: row[k] for k in ('region','gauge','draw','u','theta')}
        record['negative_q_count'] = {a:int((q[a]<0).sum()) for a in 'so'}
        record['periods'] = {}
        for period in PERIODS:
            raw = d[period] & np.isfinite(y)
            mask = raw & (y >= 0)  # SAGE discharge-scoring convention
            days = d['dates'].astype('datetime64[D]')
            prefix = 'train' if period == 'train' else 'eval'
            cal = ((days >= np.datetime64(dates[prefix+'_start'])) &
                   (days <= np.datetime64(dates[prefix+'_end'])))
            rmse = float(np.sqrt(np.mean((q['s'][cal]-q['o'][cal])**2)))
            assert np.isclose(rmse,row['paired'][period]['rmse_mm_day'],rtol=1e-10,atol=1e-12), (region,draw,period,rmse)
            item = dict(n=int(mask.sum()), excluded_negative_observations=int((raw & (y<0)).sum()), rmse=rmse, arms={})
            for a in 'so':
                archived = row['arms'][a][period]
                old = score(y,q[a],raw)['nse']
                assert (old is None and archived['nse'] is None) or (old is not None and archived['nse'] is not None and np.isclose(old, archived['nse'],rtol=1e-10,atol=1e-12)), (region, draw, period, a, old, archived['nse'])
                v = score(y,q[a],mask)
                answer = {k:v[k] for k in ('nse','kge')}
                try:
                    comp = full_loss(y,q[a],mask.copy(),mc,d['dates'],components=True)
                    answer['jkge'] = float(1-np.sqrt(sum(comp.values())))
                except ValueError:
                    answer['jkge'] = None
                try:
                    yy,qq = y[mask],q[a][mask]
                    val=observation_loss(yy,qq,6,1)[0]
                    base=observation_loss(yy,np.full(len(yy),np.median(yy)),6,1)[0]
                    answer['s_fdc'] = float(1-val/base) if base > 0 else None
                except ValueError:
                    answer['s_fdc'] = None
                item['arms'][a] = {k:float(v) if v is not None and np.isfinite(v) else None for k,v in answer.items()}
            record['periods'][period] = item
        save(target,record)
        completed += 1
    return region, completed


def summarize():
    """Report common-support counts and paired metric differences."""
    import numpy as np
    import csv
    rows=[]
    for r in REGIONS:
        pairs=[load(pair_path(r,j)) for j in range(1000)]
        for p in PERIODS:
            for metric in METRICS:
                x=np.array([[z['periods'][p]['arms'][a][metric] for a in 'so'] for z in pairs],float)
                x=x[np.isfinite(x).all(axis=1)]
                delta=x[:,1]-x[:,0]
                rows.append(dict(region=r,period=p,metric=metric,n=len(x),median_s=float(np.median(x[:,0])),median_o=float(np.median(x[:,1])),median_delta=float(np.median(delta)),median_abs_delta=float(np.median(abs(delta))),p95_abs_delta=float(np.quantile(abs(delta),.95)),o_better=int((delta>0).sum()),equal=int((delta==0).sum())))
    with (OUT/'statistics.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    save(OUT/'summary.json',rows)
    print('Completed and verified all 3000 pairs',flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=16);ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    design=load(SOURCE/'design.json')
    for n,h in design['dll_sha256'].items():
        assert hashlib.sha256((ROOT/'Native/models/CaRTPlus'/n).read_bytes()).hexdigest()==h,n
    metadata=dict(source=str(SOURCE),solver=design['solver'],dll_sha256=design['dll_sha256'],jkge=dict(operator=4,mean_definition=1,reference='full observed record (excluding spin-up); period-specific simulated monthly means'),fdc='SAGE physical-discharge CDF skill relative to observed period median',support='common finite simulated and nonnegative finite observed dates; pairwise metric-valid ECDFs')
    if (OUT/'design.json').exists(): assert load(OUT/'design.json')==metadata
    else: save(OUT/'design.json',metadata)
    groups=[]
    for r in REGIONS:
        js=[j for j in range(3 if args.pilot else 1000) if not pair_path(r,j).exists()]
        js.sort(key=lambda j:design['regions'][r]['gauges'][j])
        groups.extend((r,js[k:k+32]) for k in range(0,len(js),32))
    print('Pending',sum(len(g[1]) for g in groups),flush=True)
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(replay,r,js) for r,js in groups]
        n=0
        for f in cf.as_completed(fs):
            r,k=f.result();n+=k;print(r,n,flush=True)
    if not args.pilot:summarize()


if __name__=='__main__':main()
