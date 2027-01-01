"""Isolated C++/Julia profiling diagnostic; does not change benchmark kernels/results.

Run with Python from the SAGEhydrology repository. The diagnostic uses the
first 730 days of GB basin 10002, including the original training mask. Timing
and validation outputs are kept apart from the published decade experiment.
"""
import ctypes as C
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
BASE = P / 'mesh_harmonized'
sys.path.insert(0, str(BASE))
import run_mesh as mesh
import numpy as np

OUT = mesh.OUT / 'cpp_julia_profile_730d'
SRC = OUT / 'source'
OUT.mkdir(exist_ok=True)
SRC.mkdir(exist_ok=True)
REPS = 3
DLL_DIRS = [os.add_dll_directory(str(Path(shutil.which('g++')).parent))] if os.name == 'nt' else []

def replace_once(s, a, b):
    assert s.count(a) == 1, (a, s.count(a))
    return s.replace(a, b)

def prepare():
    shutil.copytree(BASE / 'native', SRC / 'native', dirs_exist_ok=True)
    for path in BASE.glob('*.jl'):
        shutil.copy2(path, SRC / path.name)
    h = SRC / 'native/models/CaRTPlus/cartplus_runge_kutta.hpp'
    s = h.read_text()
    s = replace_once(s, '#include <algorithm>', '#include <algorithm>\n#include <chrono>')
    s = replace_once(s, 'inline int mesh_mode=0;', '''inline int mesh_mode=0;
inline unsigned long long profile_ns[4]={};
inline auto tick(){return std::chrono::steady_clock::now();}
inline void charge(int i, std::chrono::steady_clock::time_point t){
  profile_ns[i]+=std::chrono::duration_cast<std::chrono::nanoseconds>(tick()-t).count();
}''')
    s = replace_once(s, '    std::array<std::vector<S>, 13> k;\n    for (auto& stage : k) stage.resize(n);\n    std::vector<S> next(n);\n    rhs(y, k[0]); ++strict_counts[2];', '''    auto phase=tick();
#ifdef PROFILE_REUSE
    static thread_local std::array<std::vector<S>,13> k;
    static thread_local std::vector<S> next;
    next.resize(n);
#else
    std::array<std::vector<S>,13> k;
    std::vector<S> next(n);
#endif
    for(auto& stage:k) stage.resize(n);
    charge(0,phase);
    phase=tick(); rhs(y,k[0]); charge(1,phase); ++strict_counts[2];''')
    s = replace_once(s, '        for (int s = 1; s <= 12; ++s) {\n            const double* weights', '        for (int s = 1; s <= 12; ++s) {\n            phase=tick();\n            const double* weights')
    s = replace_once(s, '            rhs(next, k[s]);\n        }', '            charge(2,phase); phase=tick(); rhs(next,k[s]); charge(1,phase);\n        }')
    s = replace_once(s, '        double norm5 = 0, norm3 = 0;', '        phase=tick();\n        double norm5 = 0, norm3 = 0;')
    s = replace_once(s, '        strict_counts[2] += 12;', '        charge(3,phase);\n        strict_counts[2] += 12;')
    h.write_text(s)
    for f in (SRC/'native/models/cart/cart_ode.cpp', SRC/'native/models/CaRTPlus/cartplus_continuous.cpp'):
        with f.open('a') as o:
            o.write('\nextern "C" __declspec(dllexport) void profile_reset(){for(auto &v: cartplus::continuous::profile_ns)v=0;}\n'
                    'extern "C" __declspec(dllexport) void profile_get(unsigned long long* p){for(int i=0;i<4;i++)p[i]=cartplus::continuous::profile_ns[i];}\n')
    f = SRC/'integration.jl'; s = f.read_text()
    s = replace_once(s,'const STRICT_COUNTS=zeros(Int,3)','const STRICT_COUNTS=zeros(Int,3)\nconst PROFILE_NS=zeros(UInt64,4)')
    s = replace_once(s,'    rhs!(k[1], y)\n    STRICT_COUNTS[3]+=1','    phase=time_ns(); rhs!(k[1],y); PROFILE_NS[2]+=time_ns()-phase\n    STRICT_COUNTS[3]+=1')
    s = replace_once(s,'        @inbounds for s in 2:13\n            weights','        @inbounds for s in 2:13\n            phase=time_ns()\n            weights')
    s = replace_once(s,'            rhs!(k[s], next)\n        end\n        norm5, norm3','            PROFILE_NS[3]+=time_ns()-phase; phase=time_ns(); rhs!(k[s],next); PROFILE_NS[2]+=time_ns()-phase\n        end\n        phase=time_ns()\n        norm5, norm3')
    s = replace_once(s,'        STRICT_COUNTS[3]+=12','        PROFILE_NS[4]+=time_ns()-phase\n        STRICT_COUNTS[3]+=12')
    f.write_text(s)
    f = SRC/'CoupledCaRT.jl'; s = f.read_text()
    for state in ('pilot','state'):
        s = replace_once(s,f'    workspace = Workspace({state}, solver)',f'    phase=time_ns(); workspace = Workspace({state}, solver); PROFILE_NS[1]+=time_ns()-phase')
    f.write_text(s)
    f=SRC/'benchmark.jl'; s=f.read_text()
    s=replace_once(s,'            fill!(CoupledCaRT.STRICT_COUNTS,0)','            fill!(CoupledCaRT.STRICT_COUNTS,0); fill!(CoupledCaRT.PROFILE_NS,0)')
    s=replace_once(s,'                println("counts ",CoupledCaRT.STRICT_COUNTS)','                println("counts ",CoupledCaRT.STRICT_COUNTS); println("phases ",join(CoupledCaRT.PROFILE_NS,","))')
    f.write_text(s)

def build():
    variants = {'gcc_generic': [], 'gcc_native': ['-march=native'],
                'gcc_native_scalar': ['-march=native','-DCART_FAST_SCALAR'],
                'gcc_native_scalar_reuse': ['-march=native','-DCART_FAST_SCALAR','-DPROFILE_REUSE']}
    if '--avx2-only' in sys.argv:
        variants={'gcc_generic_scalar': ['-DCART_FAST_SCALAR'],
                  'gcc_avx2_scalar': ['-march=x86-64-v3','-DCART_FAST_SCALAR'],
                  'gcc_avx2_scalar_reuse': ['-march=x86-64-v3','-DCART_FAST_SCALAR','-DPROFILE_REUSE']}
    for name, flags in variants.items():
        for plus in (False,True):
            model='plus' if plus else 'cart'
            dll=OUT/f'{name}_{model}{"27" if plus else ""}.dll'
            source=SRC/('native/models/CaRTPlus/cartplus_continuous.cpp' if plus else 'native/models/cart/cart_ode.cpp')
            cmd=['g++','-std=c++17','-O3','-shared','-static-libgcc','-static-libstdc++',*(['-DCART27_ODE'] if plus else []),*flags,str(source),'-o',str(dll)]
            if '--reuse-builds' in sys.argv and dll.exists():continue
            print('BUILD',name,model,flush=True)
            p=subprocess.run(cmd,capture_output=True,text=True)
            (OUT/f'{name}_{model}_build.log').write_text(' '.join(cmd)+'\n'+p.stdout+'\n'+p.stderr)
            if p.returncode: raise RuntimeError(p.stderr)
    return variants

def loadlib(path):
    l=C.CDLL(str(path)); l.mesh_size.restype=l.mesh_used.restype=C.c_size_t
    l.mesh_load.argtypes=[mesh.ptr,C.c_size_t];l.mesh_copy.argtypes=[mesh.ptr];l.strict_get.argtypes=[C.POINTER(C.c_ulonglong)]
    return l

def run_cpp(data, rep_count, name=None):
    tag,f,z,a,p,chain,joint,ref,trace=data; qr,jr,cr=ref
    plus=chain is not None
    l=mesh.getlib(plus) if name is None else loadlib(OUT/f'{name}_{"plus27" if plus else "cart"}.dll')
    old=mesh.libs.get(plus); mesh.libs[plus]=l
    rows=[]
    try:
        mesh.native(f[:8],z,a,p,chain,joint)
        for _ in range(rep_count):
            if name is not None:l.profile_reset()
            q,j,c,t,_=mesh.native(f,z,a,p,chain,joint,trace)
            dq,dj=mesh.check(q,j,c,qr,jr,cr)
            if dq>1e-7 or (dj is not None and dj>1e-8): raise RuntimeError(('strict agreement',tag,name,dq,dj))
            phases=None
            if name is not None:
                arr=(C.c_ulonglong*4)();l.profile_get(arr);phases=[v/1e9 for v in arr]
            rows.append(dict(seconds=t,phases=phases,max_q_error_mm=dq,relative_j_error=dj,counts=c))
    finally: mesh.libs[plus]=old
    return rows

def julia_run(cases,profile):
    folder=OUT/('julia_profile' if profile else 'julia_original');folder.mkdir(exist_ok=True)
    for data in cases:
        tag,f,z,a,p,chain,joint,ref,trace=data
        mesh.savebin(folder,tag,f,z,a,p,chain,joint,trace)
        op=folder/f'{tag}.output'
        if op.exists():op.unlink()
    cmd=[str(mesh.JULIA),'--startup-file=no','--threads=1','--gcthreads=1',str((SRC if profile else BASE)/'benchmark.jl'),str(folder),str(REPS)]
    proc=subprocess.run(cmd,capture_output=True,text=True,timeout=600)
    (folder/'run.log').write_text(proc.stdout+'\n'+proc.stderr)
    if proc.returncode:raise RuntimeError(proc.stderr)
    results={}; lines=proc.stdout.splitlines(); pending=[]; counts=[]
    for line in lines:
        if line.startswith('counts '):counts.append(list(map(int,re.findall(r'\d+',line))))
        elif line.startswith('phases '):pending.append([int(x)/1e9 for x in line.split()[1].split(',')])
        elif ' median=' in line:
            tag=line.split('.input')[0]; results[tag]=(counts,pending);counts=[];pending=[]
    out={}
    for tag,f,z,a,p,chain,joint,ref,trace in cases:
        qr,jr,cr=ref;n=len(f);width=37 if chain is not None else 10
        raw=np.fromfile(folder/f'{tag}.output','<f8');q=raw[REPS:REPS+n];j=raw[REPS+n:REPS+n+n*width].reshape(n,width,order='F') if joint else None
        c,ph=results[tag];dq,dj=mesh.check(q,j,c[-1],qr,jr,cr)
        assert all(x==cr for x in c) and dq<1e-7 and (dj is None or dj<1e-8)
        out[tag]=[dict(seconds=float(t),phases=ph[i] if profile else None,max_q_error_mm=dq,relative_j_error=dj,counts=c[i]) for i,t in enumerate(raw[:REPS])]
    return out

def main():
    prepare(); variants={} if '--julia-only' in sys.argv else build()
    cases=[]
    for tag,f,z,a,p,chain,joint in mesh.fixtures(730):
        if 'GB_10002' not in tag:continue
        qr,jr,cr,_,trace=mesh.native(f,z,a,p,chain,joint)
        cases.append((tag,f,z,a,p,chain,joint,(qr,jr,cr),trace))
    checkpoint=OUT/'profile_results.json'
    results=json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    def save():
        (OUT/'profile_results.json').write_text(json.dumps(results,indent=2))
        for tag,eng in results.items():
            print(tag,[(k,round(float(np.median([r['seconds'] for r in v])),4)) for k,v in eng.items()],flush=True)
    if '--julia-only' not in sys.argv:
        for data in cases:
            tag=data[0]; results.setdefault(tag,{})
            if '--avx2-only' in sys.argv and not data[6]:continue
            for variant in [None,*variants]:
                key=variant or 'cpp_original'
                if key in results[tag]:continue
                try:results[tag][key]=run_cpp(data,REPS,variant);save()
                except Exception as e:
                    print('REJECT',tag,key,repr(e),flush=True)
                    with (OUT/'rejected_variants.log').open('a') as log:log.write(f'{tag} {key} {e!r}\n')
    if '--avx2-only' not in sys.argv:
        for prof in (False,True):
            key='julia_profile' if prof else 'julia_original'
            if all(key in results.get(x[0],{}) for x in cases):continue
            for tag,rows in julia_run(cases,prof).items():results.setdefault(tag,{})[key]=rows
            save()

if __name__=='__main__':main()
