"""Build the dense CaRT counterpart with accepted-step fingerprinting."""
from pathlib import Path
import shutil
import subprocess
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results/cart_static_experimental'
base=OUT/'cart_dense_source'
for folder in ('cart','CaRTPlus'):
    (base/folder).mkdir(parents=True,exist_ok=True)
for path in (ROOT/'Native/models/CaRTPlus').glob('*.hpp'):
    shutil.copy2(path,base/'CaRTPlus'/path.name)
header=base/'CaRTPlus/cartplus_runge_kutta.hpp'
s=header.read_text()
s='#include <cstdint>\n#include <cstring>\ninline thread_local std::uint64_t cfp=0,cacc=0,crej=0;\n'+s
s=s.replace('if (error <= 1.) {','if (error <= 1.) {\n            std::uint64_t bits; std::memcpy(&bits,&h,8); cfp=(cfp^bits)*1099511628211ULL; ++cacc;',1)
s=s.replace('} else if (rejected_steps) {\n            ++*rejected_steps;','} else {\n            ++crej; if(rejected_steps) ++*rejected_steps;',1)
header.write_text(s)
source=base/'cart/cart_ode.cpp'
source.write_text((ROOT/'Native/models/cart/cart_ode.cpp').read_text()+
    '\nextern "C" __declspec(dllexport) void cart_sparse_reset(){cfp=cacc=crej=0;}\n'
    'extern "C" __declspec(dllexport) void cart_sparse_read(std::uint64_t* out){out[0]=cfp;out[1]=cacc;out[2]=crej;}\n')
flags=['-std=c++17','-O3','-march=x86-64-v3','-ffp-contract=off',
       '-DCART_FAST_SCALAR','-DCART_REUSE_STAGES','-DCART_UNINIT_CHAIN',
       '-DCART_UNROLL_DOP','-DCART_STAGE_MAJOR','-DCART_ANALYTIC_MODEL','-shared','-static']
subprocess.run(['g++',*flags,str(source),'-o',str(OUT/'cart_dense.dll')],check=True)
