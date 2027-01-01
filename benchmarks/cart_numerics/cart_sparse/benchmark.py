"""Compare structurally sparse forward RK2-AR against dense RK2-AR.

All native coordinates are seeded in both methods to preserve the error
controller, including the five coordinates fixed at the public interface.
Timing includes the native integration but excludes Python conversions.
"""
import argparse
import ctypes as C
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'benchmarks/cart_numerics'))
import optimize_ode_native as opt
from benchmark_carta_cohort import scale

OUT = ROOT/'results/cart_sparse_experimental'
NATIVE = opt.plus
P = C.POINTER(C.c_double)
U = C.POINTER(C.c_uint64)


def pointer(a):
    """Return the contiguous double array pointer or a null pointer."""
    return None if a is None else a.ctypes.data_as(P)


class Solver:
    """Retain the DLL and supply identical native solver arguments."""
    def __init__(self, path):
        self.dll = C.CDLL(str(path))
        self.run = self.dll.cartplus_configured_run
        self.run.argtypes = [C.c_size_t, *([P]*6), C.c_int, *([P]*5),
                             C.c_int, C.c_double, C.c_double]
        self.run.restype = C.c_int
        self.reset = getattr(self.dll, 'cart_sparse_reset', None)
        self.read = getattr(self.dll, 'cart_sparse_read', None)
        if self.read:
            self.reset.argtypes = []
            self.reset.restype = None
            self.read.argtypes = [U]
            self.read.restype = None

    def evaluate(self, inputs, tol):
        """Return native arrays, mesh statistics, CPU and wall seconds."""
        weather, z, a, packed, duration = inputs
        n = len(weather)
        q = np.empty(n)
        jac = np.empty((n, 42))
        balance = np.empty(n)
        settings = np.array([tol, tol, 0., .02, .01])
        seed = np.ones(42)
        stats = np.zeros(273, dtype=np.uint64)
        if self.reset:
            self.reset()
        args = (n, *map(pointer, (weather, z, a, packed, duration, None)),
                16, *map(pointer, (settings, seed, q, jac, balance)),
                1, 1e100, 0.)
        cpu = time.process_time()
        wall = time.perf_counter()
        status = self.run(*args)
        elapsed = time.perf_counter()-wall
        process = time.process_time()-cpu
        if status or not all(np.isfinite(v).all() for v in (q,jac,balance)):
            raise RuntimeError(f'Native integration failed: status {status}')
        if self.read:
            self.read(stats.ctypes.data_as(U))
        return q, jac, balance, stats, process, elapsed


def prepare(f,z,a,p,floor,resolution=1):
    """Map public parameters to native coordinates (same as SAGE)."""
    cfg = dict(cartplus_training=f[:,3],
               cartplus_bands=dict(elevation_m=z,area_fraction=a),
               cartplus_infiltration_floor=float(floor),resolution=resolution)
    w,z,a,physical,seed = NATIVE.model_inputs(p,f[:,[0,2,1]],cfg,31)
    columns = NATIVE.CART27_COLUMNS
    packed = np.zeros(42)
    packed[columns] = physical
    packed[9] *= (4./9.)**4
    packed[35] *= (30./packed[34])**3.5
    packed[17] = 1.
    inputs = tuple(np.ascontiguousarray(v,dtype=float)
                   for v in (w,z,a,packed,np.full(len(w),1/resolution)))
    return inputs,seed


def public_jacobian(jac,packed,seed):
    """Convert all internal derivative lanes to public SAGE coordinates."""
    exchange = jac[:,35].copy()
    j = jac[:,NATIVE.CART27_COLUMNS].copy()
    j[:,5] *= (4./9.)**4
    j[:,4] *= (30./packed[34])**3.5
    j[:,2] -= exchange*3.5*packed[35]/packed[34]
    return j*seed


def masks(stats):
    """Summarize observed structural support, not numerical nonzeros."""
    count = int(stats[3])
    raw = [int(x) for x in stats[17:17+count]]
    pilot = [int(x) for x in stats[4:17]]
    cols = sum(1<<int(k) for k in NATIVE.CART27_COLUMNS)
    return dict(pilot_masks=pilot, main_masks=raw,
                pilot_active=sum(m.bit_count() for m in pilot),
                pilot_dense=len(pilot)*42,
                main_active=sum(m.bit_count() for m in raw),
                main_dense=len(raw)*42,
                physical_active=sum(m.bit_count() for m in raw[:62]),
                physical_dense=62*42,
                public_active=sum((m&cols).bit_count() for m in raw[:62]),
                public_dense=62*37)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--days',type=int,default=365)
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--variants',nargs='+',default=['sparse_blocks','sparse_lanes'])
    ap.add_argument('--tag',default='pilot')
    args = ap.parse_args()
    dlls = {'installed':Solver(opt.NATIVE/'CaRTPlus/cartaplus_ode.dll'),
            'dense':Solver(OUT/'dense.dll')}
    for variant in args.variants:
        dlls[variant] = Solver(OUT/(variant+'.dll'))
    rows = []
    for model,case,f,z,a,p,floor in opt.fixtures(args.days,None):
        if model!='CaRTplus':
            continue
        for label,x4 in [('nominal',float(p[1])),('short',.082)]:
            pp = p.copy(); pp[1] = x4
            sc = scale(model,pp)
            inputs,seed = prepare(f,z,a,pp,floor)
            reference = opt.run(model,f,z,a,pp,floor,'release','dop853',
                                1e-10,1e-12,True,1)
            qref,jref = reference[:2]
            for tol in (1e-3,1e-4):
                row = dict(case=case,variant=label,x4=x4,n=len(f),tol=tol)
                data = {}
                # Warm each DLL; then rotate test order on each repeat to
                # reduce the influence of clock and temperature drift.
                try:
                    for name,solver in dlls.items():
                        data[name] = [solver.evaluate(inputs,tol)]
                    for i in range(args.repeats):
                        order = list(dlls)
                        order = order[i%len(order):]+order[:i%len(order)]
                        for name in order:
                            data[name].append(dlls[name].evaluate(inputs,tol))
                    baseline = data['installed'][0]
                    dense = data['dense'][0]
                    row['dense_matches_installed'] = all(
                        np.array_equal(a,b) for a,b in zip(dense[:3],baseline[:3]))
                    design = {}
                    for name,values in data.items():
                        q,j,b,stats,*_ = values[0]
                        pub = public_jacobian(j,inputs[3],seed)
                        di = dict(q_max=float(np.max(abs(q-baseline[0]))),
                                  j_internal_max=float(np.max(abs(j-baseline[1]))),
                                  j_public_rel=opt.rel(pub,public_jacobian(baseline[1],inputs[3],seed)),
                                  q_exact=bool(np.array_equal(q,baseline[0])),
                                  j_exact=bool(np.array_equal(j,baseline[1])),
                                  balance_exact=bool(np.array_equal(b,baseline[2])),
                                  q_ref_max=float(np.max(abs(q-qref))),
                                  j_ref_rel=opt.rel(pub*sc,jref*sc),
                                  cpu=float(np.mean([v[4] for v in values[1:]])),
                                  wall=float(np.median([v[5] for v in values[1:]])),
                                  repeat_exact=all(np.array_equal(v[1],j) and np.array_equal(v[0],q) for v in values))
                        if name != 'installed':
                            di.update(mesh=[int(x) for x in stats[:3]],
                                      mesh_exact=bool(np.array_equal(stats[:3],dense[3][:3])))
                        if name.startswith('sparse') or name.startswith('packed'):
                            di.update(masks(stats))
                        design[name]=di
                    row['methods'] = design
                    print(case,label,tol,[(n,round(d['wall'],4),d['j_exact'],d.get('mesh_exact'),d.get('physical_active')) for n,d in design.items()],flush=True)
                except Exception as exc:
                    row['error']=repr(exc)
                    print(row,flush=True)
                rows.append(row)
                opt.save(OUT/('benchmark_'+args.tag+'.json'),rows)
    print('COMPLETE',len(rows),flush=True)


if __name__ == '__main__':
    main()

