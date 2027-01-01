"""Repeat the existing SITE Algorithm 5 warm-start experiment with RK2-AR.

Keep the original archives untouched; use identical forcing, bounds, split,
optimizer budget and two start sources. All output is in the SAGE workspace.
"""
import os
import sys
import argparse
from pathlib import Path
import json
import ctypes
from concurrent.futures import ProcessPoolExecutor, as_completed
import reevaluate_camels_gb_rk2 as replay

ROOT=replay.ROOT
OUT=ROOT/'results/cart_final_default_20261225/site_refit'
sys.path.insert(0,str(replay.SITE/'Python/examples'))
from run_site_cart_gb import task, atomic_json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--workers',type=int,default=16);args=ap.parse_args()
    c,gauges,_=replay.inputs()
    c=dict(c,warm_start_from=str(replay.SOURCE.parent),
           warm_start_sources=['cart_s','cart_o'],starts=2,workers=args.workers,
           max_pending=args.workers,parallel=True,
           execution='Algorithm 5, original paired final vectors, new RK2-AR')
    c['optimizer_options']=dict(c['optimizer_options'],max_seconds=180,
                               iterations_per_parameter=30,evaluations_per_parameter=60)
    c['model_config']=dict(c['model_config'],cart_solver='analytic_routing',
       cart_rtol=.001,cart_atol=.001,cart_min_step=0.,cart_training_only=True,
       cart_tail_solver='analytic_routing',cart_tail_rtol=.001,cart_tail_atol=.001)
    c['native_kernel']=dict(filename='carta_static_ode.dll',parameter_count=10,
       sha256=replay.digest(ROOT/'Native/models/cart/carta_static_ode.dll'))
    for name in ('basins','trials','series'):(OUT/name).mkdir(parents=True,exist_ok=True)
    path=OUT/'config.json'
    if path.exists():assert replay.read(path)==c,'Configuration changed'
    else:atomic_json(path,c)
    pending=[g for g in gauges if not (OUT/'basins'/f'{g}.json').exists()]
    if args.pilot:pending=pending[:1]
    def report():
        rows=[replay.read(p) for p in (OUT/'basins').glob('*.json')]
        ok=[r for r in rows if r['status']=='completed']
        replay.save(OUT/'progress.json',dict(expected=len(gauges),completed=len(ok),
            errors=[r for r in rows if r['status']!='completed']))
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        with ProcessPoolExecutor(max_workers=1 if args.pilot else args.workers) as pool:
            futures={pool.submit(task,c,g,OUT):g for g in pending}
            for i,future in enumerate(as_completed(futures),1):
                g=futures[future];r=future.result()
                if r['status']!='completed':atomic_json(OUT/'basins'/f'{g}.json',r)
                print(f'SITE refit {i}/{len(pending)} {g} {r["status"]}',flush=True)
                if i%10==0 or i==len(pending):report()
    finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    report()

if __name__=='__main__':main()
