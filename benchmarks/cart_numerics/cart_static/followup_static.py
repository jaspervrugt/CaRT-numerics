"""Additional isolated CaRT+ regression, after the paired timing campaign.

Exercise archived training masks, bounded perturbations, saved SAGE basin
parameters, and a tight DOP853 numerical reference. Never modify SAGE.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from benchmark_static import ROOT, OUT, Solver, prepare, public_jacobian, opt, scale
from cartplus_basin_inputs import catalogue, prepare_cartplus_bands
from sage_parameter_scaling import defaults, normalized, physical, derivative
from sage_science import full_loss


def cases():
    """Yield the three cross-language fixtures with alternative inputs."""
    rng = np.random.default_rng(20261225)
    cat = catalogue()['31']['parameters']
    lo, hi = [[v[k] for v in cat] for k in ('lower', 'upper')]
    cfg = dict(model=31, lower=lo, upper=hi,
               parameter_scales=defaults(31, lo, hi))
    for model, case, f, z, a, p, floor in opt.fixtures(3652, None):
        if model != 'CaRTplus':
            continue
        for label, x4 in [('archive_nominal', p[1]), ('archive_short', .082)]:
            pp = p.copy()
            pp[1] = x4
            yield dict(case=case, variant=label, f=f, z=z, a=a, p=pp,
                       floor=floor, tol=1e-3)
        x = normalized(cfg, p)
        ff = f.copy()
        ff[:, 3] = 1
        for fraction in (.05, .15):
            xx = x.copy()
            xx[:27] = np.clip((1-fraction)*x[:27] +
                              fraction*rng.random(27), 0, 1)
            pp = physical(cfg, xx)
            yield dict(case=case, variant=f'perturbed_{fraction}', f=ff,
                       z=z, a=a, p=pp, floor=floor, tol=1e-3)
        yield dict(case=case, variant='dop853_reference', f=ff, z=z, a=a,
                   p=p, floor=floor, tol=1e-3, reference=True)


def australia():
    """Yield fitted and held-out examples from the saved AUS iteration 9.

    Sample unit-hydrograph time-base coordinates across the fitted field, independently
    for training and held-out basins. Three use the full 40-year record;
    the others use ten years straddling the original split boundary.
    """
    source = ROOT/'results/Python/CAMELS_AUS_numerics_20261223/cartplus_o/run.json'
    r = json.loads(source.read_text())
    cfg = r['config']
    cfg.setdefault('sage_root', str(ROOT))
    field = r['iteration_parameter_field']
    vectors = {str(g): np.array(x) for g, x in zip(field['gauges'],
                                                 field['normalized'])}
    base = ROOT/'results/cartplus_ode_speed_20261223/run_inputs/run_pruc60xy'
    paths = {json.loads(p.read_text())['text']['gauge']: p.parent
             for p in base.glob('*/basin.json')}
    for group, n in [('training_basins', 6), ('held_out_basins', 3)]:
        ordered = sorted((str(g) for g in r[group] if str(g) in paths
                          and str(g) in vectors), key=lambda g: vectors[g][1])
        sample = [ordered[i] for i in np.linspace(0, len(ordered)-1, n)
                  .round().astype(int)]
        for k, g in enumerate(sample):
            d = {v: np.load(paths[g]/(v+'.npy'), allow_pickle=False)
                 for v in ('dates','forcing','observed','train','evaluation')}
            prepare_cartplus_bands(cfg, g, d)
            bands = d['cartplus_elevation_bands']
            train = d['train'].reshape(-1)
            f = d['forcing']
            f = np.column_stack((f[:,0], f[:,2], f[:,1], train))
            end = np.flatnonzero(train)[-1]+1
            full = (group == 'training_basins' and k in (0,n-1)) or (
                    group == 'held_out_basins' and k == 1)
            sl = slice(None) if full else slice(end-1826, end+1826)
            pp = physical(cfg, vectors[g])
            yield dict(case='CAMELS_AUS_'+g, variant=group,
                       f=f[sl].copy(), z=np.asarray(bands['elevation_m']),
                       a=np.asarray(bands['area_fraction']), p=pp,
                       floor=float(d['cartplus_infiltration_floor']),
                       tol=float(cfg['model_config']['cart_rtol']),
                       obs=d['observed'].reshape(-1)[sl],
                       date_array=d['dates'][sl], config=cfg,
                       dates=[str(d['dates'][sl][0]),str(d['dates'][sl][-1])],
                       source=field['source'])


def compare(job, solvers):
    """Evaluate each solver independently, retaining either failure status."""
    f,z,a,p,floor,tol = [job[k] for k in ('f','z','a','p','floor','tol')]
    row = {k: job[k] for k in ('case','variant','tol','dates','source')
           if k in job}
    row.update(n=len(f), train_n=int(f[:,3].sum()), x4=float(p[1]),
               parameters=p.tolist())
    inputs, seed = prepare(f,z,a,p,floor)
    values = {}
    for name, solver in solvers.items():
        try:
            v = solver.evaluate(inputs,tol)
            row[name+'_cpu'] = v[4]
            row[name+'_wall'] = v[5]
            values[name] = v
        except Exception as exc:
            row[name+'_error'] = repr(exc)
    if 'dense' not in values or 'static' not in values:
        return row
    b,s = values['dense'],values['static']
    jr = public_jacobian(b[1],inputs[3],seed)
    js = public_jacobian(s[1],inputs[3],seed)
    sc = scale('CaRTplus',p)
    row.update(q_exact=bool(np.array_equal(s[0],b[0])),
               j_exact=bool(np.array_equal(s[1],b[1])),
               public_j_exact=bool(np.array_equal(js,jr)),
               balance_exact=bool(np.array_equal(s[2],b[2])),
               q_max=float(np.max(abs(s[0]-b[0]))),
               native_j_max=float(np.max(abs(s[1]-b[1]))),
               j_rel=opt.rel(js*sc,jr*sc),
               speedup=b[4]/max(s[4],1e-12))
    if 'instrumented' in values:
        v = values['instrumented']
        row.update(mesh_exact=bool(np.array_equal(v[3][:3],s[3][:3])),
                   instrumented_exact=all(np.array_equal(x,y)
                                          for x,y in zip(v[:3],b[:3])))
    if 'obs' in job:
        obs = job['obs']
        mask = (f[:,3]>0)&np.isfinite(obs)&(obs>=0)
        gb = 2*(jr[mask]*sc).T@(b[0][mask]-obs[mask])
        gs = 2*(js[mask]*sc).T@(s[0][mask]-obs[mask])
        row.update(loss_gradient_exact=bool(np.array_equal(gs,gb)),
                   loss_gradient_rel=opt.rel(gs,gb),scored=int(mask.sum()))
        # Also compare the actual loss from the saved SAGE configuration.
        cfg = job['config']
        vb,db = full_loss(obs,b[0],mask,cfg,job['date_array'])
        vs,ds = full_loss(obs,s[0],mask,cfg,job['date_array'])
        actual_scale = derivative(cfg,p)
        gb = (jr.T@db)*actual_scale
        gs = (js.T@ds)*actual_scale
        row.update(sage_loss_code=cfg['loss'],
                   sage_loss_exact=bool(vb==vs),
                   sage_gradient_exact=bool(np.array_equal(gs,gb)),
                   sage_gradient_rel=opt.rel(gs,gb))
    if job.get('reference'):
        try:
            start = time.process_time()
            ref = opt.run('CaRTplus',f,z,a,p,floor,'release','dop853',
                          1e-10,1e-12,True,1)
            row['dop853_cpu'] = time.process_time()-start
            for name,v,j in [('dense',b,jr),('static',s,js)]:
                row[name+'_q_ref'] = opt.rel(v[0],ref[0])
                row[name+'_q_ref_max'] = float(np.max(abs(v[0]-ref[0])))
                row[name+'_j_ref'] = opt.rel(j*sc,ref[1]*sc)
            # Reuse the same high-accuracy reference at the tighter RK2-AR
            # tolerance, rather than computing DOP853 twice.
            for name in ('dense','static'):
                v = solvers[name].evaluate(inputs,1e-4)
                j = public_jacobian(v[1],inputs[3],seed)
                row[name+'_tight_q_ref'] = opt.rel(v[0],ref[0])
                row[name+'_tight_q_ref_max'] = float(np.max(abs(v[0]-ref[0])))
                row[name+'_tight_j_ref'] = opt.rel(j*sc,ref[1]*sc)
        except Exception as exc:
            row['reference_error'] = repr(exc)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--group',choices=['fixtures','australia'],required=True)
    ap.add_argument('--resume',action='store_true')
    args = ap.parse_args()
    solvers = {'dense':Solver(opt.NATIVE/'CaRTPlus/cartaplus_ode.dll'),
               'static':Solver(OUT/'cartplus_static.dll'),
               'instrumented':Solver(ROOT/'results/cart_sparse_experimental/dense.dll')}
    dest = OUT/('followup_'+args.group+'.json')
    rows = json.loads(dest.read_text()) if args.resume and dest.exists() else []
    completed = {(r['case'],r['variant']) for r in rows}
    gen = cases() if args.group == 'fixtures' else australia()
    for job in gen:
        if (job['case'],job['variant']) in completed:
            continue
        print('START',job['case'],job['variant'],len(job['f']),flush=True)
        try:
            row = compare(job,solvers)
        except Exception as exc:
            row = dict(case=job['case'],variant=job['variant'],
                       error=repr(exc))
        rows.append(row)
        opt.save(OUT/('followup_'+args.group+'.json'),rows)
        print('DONE',json.dumps({k:v for k,v in row.items()
                                 if k!='parameters'}),flush=True)
    print('COMPLETE',args.group,len(rows),flush=True)


if __name__ == '__main__':
    main()

