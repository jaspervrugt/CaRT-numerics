"""Assess whether a sequential calibration direction transfers to the ODE loss.

All readable current ensemble cases contribute to the first-order analysis.
For each model/basin stratum, select the minimum, median and maximum angle
using *local* parameter gradients, holding the shared CaRT+ coefficients fixed.
Validate the predicted change in the ODE loss with actual tightly integrated
discharge-only evaluations along the box-projected sequential direction.
This is a directional diagnostic, not a calibration or predictive ranking.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from current_discharge_benchmark import ROOT, INPUT, OUT, design, solve, physical
from current_discharge_gradient_report import observations, loss_gradient, compare


def objective(q, y):
    mask = np.isfinite(y) & (y >= 0)
    y = y[mask]
    return float(np.sum((q[mask]-y)**2)/np.sum((y-y.mean())**2))


def projected_direction(x, gradient, h):
    n = np.linalg.norm(gradient)
    if not np.isfinite(n) or n == 0:
        return None
    return np.clip(x - h*gradient/n, 0., 1.) - x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples', type=int, default=100)
    p.add_argument('--preview', action='store_true')
    args = p.parse_args()
    folder = OUT/f'n{args.samples:03d}'
    manifest = json.loads((folder/'manifest.json').read_text())
    ys = observations()
    rows = []
    directions = {}
    for model in ('CaRT', 'CaRTplus'):
        nlocal = 11 if model == 'CaRT' else 27
        for case in manifest['inputs']:
            stem = case['stem']
            for idx in range(args.samples):
                path = folder/f'{model}_{stem}_{idx:03d}.json'
                if not path.exists() or not path.with_suffix('.npz').exists():
                    continue
                try:
                    meta = json.loads(path.read_text())
                    if not meta.get('complete'): continue
                    with np.load(path.with_suffix('.npz')) as archive:
                        if not all(k in archive for k in ('reference_q','reference_J','sequential_joint_q','sequential_joint_J')):
                            continue
                        _, go, n = loss_gradient(archive['reference_q'],archive['reference_J'],ys[stem])
                        _, gs, _ = loss_gradient(archive['sequential_joint_q'],archive['sequential_joint_J'],ys[stem])
                except (OSError, ValueError, KeyError):
                    continue
                x = np.asarray(meta['coordinates'])
                _, full_angle = compare(gs, go)
                _, angle = compare(gs[:nlocal],go[:nlocal])
                if angle is None or full_angle is None: continue
                step = projected_direction(x[:nlocal], gs[:nlocal], 1e-3)
                if step is None: continue
                predicted = float(go[:nlocal]@step)
                row = dict(model=model, basin=stem, index=idx, observations=n,
                           local_angle_deg=angle, all_angle_deg=full_angle,
                           predicted_ode_loss_change=predicted,
                           projected_step_norm=float(np.linalg.norm(step)))
                rows.append(row)
                directions[(model,stem,idx)] = (x,gs,go,case)
    expected = args.samples*len(manifest['inputs'])*2
    if len(rows) != expected and not args.preview:
        raise RuntimeError(f'{len(rows)}/{expected} usable cases; wait for ensemble or run --preview')
    summaries = []
    selected = []
    for model in ('CaRT','CaRTplus'):
        for case in manifest['inputs']:
            basin=case['stem']; rr=[r for r in rows if r['model']==model and r['basin']==basin]
            if not rr: continue
            rr.sort(key=lambda r:r['local_angle_deg'])
            summaries.append(dict(model=model,basin=basin,n=len(rr),
                local_angle_median=float(np.median([r['local_angle_deg'] for r in rr])),
                local_angle_p95=float(np.quantile([r['local_angle_deg'] for r in rr],.95)),
                local_obtuse=sum(r['local_angle_deg']>90 for r in rr),
                all_obtuse=sum(r['all_angle_deg']>90 for r in rr),
                projected_ascent=sum(r['predicted_ode_loss_change']>0 for r in rr)))
            for name,j in [('minimum',0),('median',len(rr)//2),('maximum',len(rr)-1)]:
                selected.append(dict(rr[j], selection=name))
    result=dict(preview=args.preview,planned=expected,usable=len(rows),summary=summaries,
                first_order=rows,finite_steps=[])
    destination=folder/('gradient_direction_preview.json' if args.preview else 'gradient_direction.json')
    def save(): destination.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    save()
    for r in selected:
        model,stem,idx=r['model'],r['basin'],r['index']
        nlocal=11 if model=='CaRT' else 27
        x,gs,go,case=directions[(model,stem,idx)]
        cfg,_=design(model,args.samples)
        with np.load(INPUT/(stem+'.npz')) as data:
            f,z,a=(data[k] for k in ('f','z','a'))
        def loss(coord):
            q,_,_,_=solve(model,f,z,a,physical(cfg,coord),case['floor'],'O',False)
            return objective(q[365:],ys[stem])
        try:
            base=loss(x)
            qs,_,_,anchors=solve(model,f,z,a,physical(cfg,x),case['floor'],'S',False)
            base_s=objective(qs[365:],ys[stem])
            for h in (1e-4,1e-3):
                step=projected_direction(x[:nlocal],gs[:nlocal],h)
                xp=x.copy();xp[:nlocal]+=step
                pred=float(go[:nlocal]@step); actual=loss(xp)-base
                qs_free,_,_,_=solve(model,f,z,a,physical(cfg,xp),case['floor'],'S',False)
                qs_fixed,_,_,_=solve(model,f,z,a,physical(cfg,xp),case['floor'],'S',False,fixed=anchors)
                actual_s=objective(qs_free[365:],ys[stem])-base_s
                actual_s_fixed=objective(qs_fixed[365:],ys[stem])-base_s
                result['finite_steps'].append(dict(r,h=h,predicted=pred,actual=actual,
                    predicted_sequential=float(gs[:nlocal]@step),actual_sequential=actual_s,
                    actual_sequential_fixed=actual_s_fixed,
                    same_sign=bool(np.sign(pred)==np.sign(actual)),status='ok'))
                save()
        except Exception as exc:
            result['finite_steps'].append(dict(r,status='failed',error=repr(exc)))
            save()
        print(model,stem,r['selection'],round(r['local_angle_deg'],2),flush=True)
    print('Usable cases',len(rows),'/',expected,'finite steps',len(result['finite_steps']),flush=True)


if __name__=='__main__':main()
