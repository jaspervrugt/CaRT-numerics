"""Current native kernels on the original six controlled 12-day forcings.

Uses current native initialization, not the retired model's prescribed state
vector. Consequently this is a repeat of the forcing protocol rather than
an exact reproduction of the legacy initial-condition experiment. Forcing
and physical coefficients are fixed during an ODE integration comparison.
"""
import json
from time import perf_counter
import numpy as np
from current_discharge_benchmark import ROOT, OUT, design, solve, norm_error, plus, cart_o, physical, derivative


def coupled(model, f,z,a,p, method,rtol,atol,step=None,resolution=1,joint=True):
    if model=='CaRT':
        q,j,d=cart_o(f,z,a,p,jacobian=joint,solver=method,refinement=4,rtol=rtol,atol=atol,
                     max_step=step,resolution=resolution,return_diagnostics=True)
        return q,j,d['balance_residual_mm']
    regional,seeds=plus.decode_regional(p[27:],31)
    q,j,b=plus.continuous(f,z,a,np.r_[p[:27],regional],refinement=4,solver=method,rtol=rtol,atol=atol,
                          max_step=step,resolution=resolution,jacobian=joint,model=31)
    return q,None if j is None else j*np.r_[np.ones(27),seeds],b


def main():
    old=json.loads((ROOT/'results/numerical_controls_20261120/manifest.json').read_text())
    z,a=np.asarray(old['elevation']),np.asarray(old['area']);out=OUT/'controlled_baseline';out.mkdir(parents=True,exist_ok=True)
    for model in ('CaRT','CaRTplus'):
        cfg,x=design(model,0);p=physical(cfg,x[0]);chain=derivative(cfg,p)
        for scenario,forcing in old['forcing'].items():
            f=np.asarray(forcing,float); rows=[]; arrays={}; path=out/f'{model}_{scenario}.json'
            def evaluate(name,method,rtol,atol,step=None,resolution=1,joint=True):
                row=dict(label=name,solver=method,step=step,resolution=resolution,joint=joint)
                start=perf_counter()
                try:
                    sub=np.repeat(f,resolution,axis=0);sub[:,[0,2]]/=resolution
                    q,j,b=coupled(model,sub,z,a,p,method,rtol,atol,step,resolution,joint)
                    q=q.reshape(len(f),resolution).sum(1)
                    if j is not None: j=j.reshape(len(f),resolution,-1).sum(1)*chain
                    row.update(status='ok',seconds=perf_counter()-start,balance_max_mm=float(np.abs(b).max()))
                    arrays[name+'_q']=q
                    if j is not None: arrays[name+'_J']=j
                    rows.append(row); return q,j,row
                except Exception as exc:
                    row.update(status='failed',error=repr(exc),seconds=perf_counter()-start);rows.append(row);return None
            ref=evaluate('reference','dop853',1e-11,1e-13)
            def compare(value):
                if value is None or ref is None: return
                q,j,row=value;qr,jr,_=ref
                # The fixed-step solver may remain finite but produce enormous
                # tangents. Use a scaled norm and preserve such outcomes rather
                # than overflowing the squared norm or invalidating the JSON.
                def scaled_norm(v):
                    scale=float(np.max(np.abs(v)))
                    return 0. if scale==0 else scale*float(np.linalg.norm(v/scale))
                error=scaled_norm(j-jr)/max(scaled_norm(jr),1e-30) if j is not None else None
                q_error=float(np.abs(q-qr).max())
                row.update(q_max_mm=q_error if np.isfinite(q_error) else None,
                           J_relative=error if error is not None and np.isfinite(error) else None)
                if not np.isfinite(q_error) or (error is not None and not np.isfinite(error)):
                    row.update(status='overflow',error='Numerical discrepancy exceeds floating-point range')
            compare(evaluate('rk45','rk45',1e-11,1e-13,1/96))
            compare(evaluate('hourly_uniform','dop853',1e-11,1e-13,resolution=24))
            for solver in ('euler','heun_fixed'):
                for n in (16,32,64,128):
                    compare(evaluate(f'{solver}_{n}',solver,1e-11,1e-13,1/n))
            for tol in (1e-3,1e-4): compare(evaluate(f'rk2_{tol}','rk2',tol,tol))
            try:
                q,j,b,_=solve(model,f,z,a,p,0.,'S',True)
                arrays['sequential_q']=q;arrays['sequential_J']=j*chain
                row=dict(label='sequential',status='ok',comparison='formulation_difference_not_solver_error')
                rows.append(row);compare((q,j*chain,row))
            except Exception as exc:rows.append(dict(label='sequential',status='failed',error=repr(exc)))
            path.write_text(json.dumps(dict(model=model,scenario=scenario,rows=rows,initialization='native',refinement=4),indent=2,allow_nan=False),encoding='utf-8')
            np.savez_compressed(path.with_suffix('.npz'),**arrays)
            print(model,scenario,'completed',sum(v['status']=='ok' for v in rows),'of',len(rows),flush=True)


if __name__=='__main__':main()
