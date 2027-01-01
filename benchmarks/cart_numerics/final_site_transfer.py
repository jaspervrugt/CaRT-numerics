"""Replay paired current CaRT fits in both formulations without optimization."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import traceback
import numpy as np
from reevaluate_camels_gb_rk2 import ROOT, SOURCE, READ_KEYS, read, save, nse
REFIT = ROOT / 'results/cart_final_default_20261225/site_refit'
SEQ = SOURCE.parent / 'cart_s'
OUT = ROOT / 'results/cart_numerics_final_20261225/site_transfer'


def task(g):
    try:
        from xia_camels_us import read as reader
        from cartplus_basin_inputs import prepare_cartplus_bands, simulate_cart
        c, s = read(REFIT / 'config.json'), read(SEQ / 'config.json')
        rows = [read(d / 'basins' / f'{g}.json') for d in (SEQ, REFIT)]
        dat = reader(c['data_root'], g, **{k:c[k] for k in READ_KEYS})
        prepare_cartplus_bands(c, g, dat)
        y = np.asarray(dat['observed']).reshape(-1)
        train = np.asarray(dat['train']).reshape(-1).astype(bool)
        ev = np.asarray(dat['evaluation']).reshape(-1).astype(bool)
        base = dict(resolution=1, cartplus_bands=dat['cartplus_elevation_bands'],
                    cartplus_training=train)
        record = dict(gauge=g, status='ok')
        for form, config in [('s',s), ('o',c)]:
            conf = dict(config['model_config'], **base)
            for source, row in zip(('s','o'),rows):
                q, _ = simulate_cart(np.asarray(row['theta']), dat['forcing'],
                                     conf, sensitivities=False)
                q=np.asarray(q).reshape(-1)
                assert np.isfinite(q).all()
                r={k:nse(q[m],y[m]) for k,m in [('train',train),('evaluation',ev)]}
                if source==form:
                    assert max(abs(r[k]-row[k]['nse']) for k in r)<1e-10, (form,r,row['train']['nse'],row['evaluation']['nse'])
                record[form+source]=r
        return record
    except Exception:
        return dict(gauge=g,status='failed',error=traceback.format_exc())


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--workers',type=int,default=8);args=ap.parse_args()
    gauges=sorted(p.stem for p in (REFIT/'basins').glob('*.json'));assert len(gauges)==668
    OUT.mkdir(exist_ok=True,parents=True)
    if args.pilot:
        r=task(gauges[0]);print(r,flush=True);assert r['status']=='ok';return
    pending=[g for g in gauges if not (OUT/(g+'.json')).exists() or read(OUT/(g+'.json'))['status']!='ok']
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,future in enumerate(as_completed([pool.submit(task,g) for g in pending]),1):
            r=future.result();save(OUT/(r['gauge']+'.json'),r);print(i,len(pending),r['gauge'],r['status'],flush=True)
    rows=[read(OUT/(g+'.json')) for g in gauges];bad=[r for r in rows if r['status']!='ok'];assert not bad, bad[:2]
    result={'n':len(rows)}
    for period in ('train','evaluation'):
        vals={k:np.array([r[k][period] for r in rows]) for k in ('ss','oo','os','so')}
        result[period]={k:dict(median=float(np.median(v)),mean=float(np.mean(v))) for k,v in vals.items()}
        for k,a,b in [('s_to_o','oo','os'),('o_to_s','ss','so')]:
            d=vals[a]-vals[b];result[period][k]=dict(median=float(np.median(d)),mean=float(np.mean(d)),gt_005=int(np.sum(d>.05)))
    save(OUT/'summary.json',result);print(result,flush=True)

if __name__=='__main__':main()
