"""Checkpointed serial six-language ten-year Q and Q+J experiment.

The implementations are independent. C++ has compile-time static supports;
other languages currently use dependency-indexed compact arrays. Results
are not a comparison of equally optimized compiler implementations.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import subprocess
import sys
import time
import numpy as np
import python_sparse_ar
from python_vector_route import route_pair
python_sparse_ar.route_pair=route_pair
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(HERE.parents[1]/'cart_static'))
from benchmark_all_solvers import evaluate, relative, CartSolver, Solver, \
    opt
from benchmark import pointer
BASE=ROOT/'results/cart_sparse_language_full_ar';
OUT=BASE/'final_optimization'/'decade'
FIX=ROOT/'results/cart_sparse_languages_cascade/decade_1e6'


def inputs(path):
    with path.open('rb') as stream:
        model,n,np_,width=np.fromfile(stream,'<i4',4)
        f=np.fromfile(stream,'<f8',n*4).reshape(n,4,order='F').copy()
        z=np.fromfile(stream,'<f8',5);
        a=np.fromfile(stream,'<f8',5);
        p=np.fromfile(stream,'<f8',np_)
    return model,f,z,a,p


def cpp(path,target,jacobian=True):
    model,f,z,a,p=inputs(path);
    n=len(f)
    # SAGE dispatches discharge-only calls to the primal AR kernel;
    # the static sensitivity DLL requires a non-null Jacobian buffer.
    stem=('cartaplus' if model else 'carta')
    directory=opt.NATIVE/('CaRTPlus' if model else 'cart')
    lib=directory/(stem+('_static_ode.dll' if jacobian else '_ode.dll'))
    bind=Solver(lib) if model else CartSolver(lib)
    def run(ff):
        args=tuple(np.ascontiguousarray(v,dtype=float) for v in (ff,z,a,p, \
            np.ones(len(ff))))
        if jacobian:
            return evaluate(bind,args,'CaRTplus' if model else 'CaRT',1, \
                1e-3,1e-3,1e100)
        q=np.empty(len(ff));
        b=np.empty(len(ff));
        j=np.empty((len(ff),0))
        opts=np.array([.001,.001,0.,.02,.01]);
        seed=np.ones(42)
        if model:
            call=(len(ff),*map(pointer,(*args,None)),16,
                  *map(pointer,(opts,seed,q,None,b)),1,1e100,0.)
        else:
            call=(len(ff),*map(pointer,(*args,None)),16,.001,.001,1,
                  *map(pointer,(q,None,b)),1e100,0.)
        c=time.process_time();
        t=time.perf_counter();
        status=bind.run(*call)
        cpu=time.process_time()-c;
        wall=time.perf_counter()-t
        if status or not np.isfinite(q).all():
            raise RuntimeError(f'Native primal status {status}')
        return q,j,b,cpu,wall
    run(f[:8]);
    rows=[run(f) for _ in range(3)]
    q,j,b,*_=rows[-1]
    np.r_[[v[4] for v in rows],[v[3] for v in rows],q,j.ravel(order= \
        'F')].astype('<f8').tofile(target)


def python(path,target,jacobian=True):
    model,f,z,a,p=inputs(path)
    def run(ff):
        return python_sparse_ar.simulate(ff,z,a,p,plus=bool(model), \
            jacobian=jacobian)
    run(f[:8]);
    cpu=[];
    wall=[]
    for k in range(3):
        # Preserve each completed full-record trial, even if the outer
        # benchmark is interrupted before all three trials are complete.
        trial=target.with_name(target.name+f'.repeat{k+1}')
        n=len(f);
        width=len(p) if jacobian else 0
        if trial.exists():
            data=np.fromfile(trial,'<f8')
            assert len(data)==2+n*(1+width) and np.isfinite(data).all(), \
                trial
            w,c=data[:2];
            q=data[2:2+n]
            j=data[2+n:].reshape(n,width,order='F')
        else:
            a0=time.process_time();
            t0=time.perf_counter();
            q,j=run(f)
            c=time.process_time()-a0;
            w=time.perf_counter()-t0
            assert np.isfinite(q).all() and np.isfinite(j).all()
            tmp=trial.with_name(trial.name+'.partial')
            np.r_[w,c,q,j.ravel(order='F')].astype('<f8').tofile(tmp)
            os.replace(tmp,trial)
        cpu.append(c);
        wall.append(w)
        print(path.name,'Python repeat',k+1,'CPU',cpu[-1],flush=True)
    np.r_[wall,cpu,q,j.ravel(order='F')].astype('<f8').tofile(target)


def summarize():
    rows=[]
    for path in sorted(FIX.glob('*.input')):
        model,f,z,a,p=inputs(path);
        n=len(f);
        width=len(p)
        for suffix,workload in (('.q','Q'),('','Q+J')):
            target=OUT/(path.name+'.cpp'+suffix)
            if not target.exists():
                continue
            ref=np.fromfile(target,'<f8')
            assert len(ref)==6+n*(1+(width if workload=='Q+J' else 0))
            for lang in ('cpp','julia','fortran','python','r','matlab'):
                file=OUT/(path.name+'.'+lang+suffix)
                if not file.exists():
                    continue
                v=np.fromfile(file,'<f8');
                assert len(v)==len(ref) and np.isfinite(v).all(),file
                row=dict(model='CaRT+' if model else 'CaRT',case= \
                    path.stem,language=lang,days=n,workload=workload,
                         cpu_median=float(np.median(v[3:6])),wall_median= \
                             float(np.median(v[:3])),
                         q_relative=relative(v[6:6+n],ref[6:6+n]),
                         q_max=float(np.max(np.abs(v[6:6+n]-ref[6:6+n]))),
                         j_relative=relative(v[6+n:],ref[6+ \
                             n:]) if workload=='Q+J' else None)
                rows.append(row)
    if rows:
        with (OUT/'comparison.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0]);
            writer.writeheader();
            writer.writerows(rows)
    print('Completed timing rows:',len(rows),'/72',flush=True)
    return rows


def main():
    ap=argparse.ArgumentParser();
    ap.add_argument('--summarize',action='store_true');
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.summarize:
        summarize();
        return
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1', \
        MKL_NUM_THREADS='1')
    julia=next((Path.home()/'.julia/juliaup').glob('julia-*/bin/julia.exe'))
    rscript=Path('C:/Program Files/R/R-4.6.2/bin/Rscript.exe')
    for lang in ('cpp','julia','fortran','python','r'):
      for jacobian in (False,True):
        suffix='' if jacobian else '.q'
        for path in sorted(FIX.glob('*.input')):
            target=OUT/(path.name+'.'+lang+suffix)
            if target.exists():
                continue
            temp=target.with_name(target.name+'.tmp')
            mode='qj' if jacobian else 'q'
            print('Starting',lang,mode,path.name,flush=True)
            if lang=='cpp':
                cpp(path,temp,jacobian)
            elif lang=='python':
                python(path,temp,jacobian)
            elif lang=='julia':
                subprocess.run([str(julia),'--startup-file=no', \
                    '--threads=1',str(HERE/'bench_full_julia.jl'),str( \
                    HERE/'julia'),str(path),str(temp),'3',mode],check= \
                    True,env=env)
            elif lang=='r':
                subprocess.run([str(rscript),str(HERE/'bench_full_r.r'), \
                    str(HERE/'r_matrix_ar.r'),str(path),str(temp),'3', \
                    mode],check=True,env=env)
            else:
                model,f,z,a,p=inputs(path);
                n=len(f);
                width=len(p)
                data=bytearray(path.read_bytes());
                pos=16+8*(n*4+10+width)+12*width+4
                data[pos:pos+16]=np.array([.001,.001],dtype='<f8').tobytes()
                fixture=OUT/(path.name+'.fortran_fixture');
                fixture.write_bytes(data)
                exe=HERE/'fortran'/('cartplus' if model else 'cart')/( \
                    'sparse.exe' if jacobian else 'primal.exe')
                subprocess.run([str(exe),str(fixture),str(temp),'three'], \
                    check=True,env=env)
                if not jacobian:
                    np.fromfile(temp,'<f8')[:6+n].tofile(temp)
            os.replace(temp,target);
            summarize()
    (OUT/'five_languages_complete.txt').write_text( \
        'Five independent benchmarks complete. '
        'MATLAB desktop timing remains.\n')

if __name__=='__main__':
    main()

