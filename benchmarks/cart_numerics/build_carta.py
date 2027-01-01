"""Build the two experimental analytical-routing DLLs; no legacy replacement."""
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[2]
N=ROOT/'Native/models'
flags=['-std=c++17','-O3','-march=x86-64-v3','-ffp-contract=off',
       '-DCART_FAST_SCALAR','-DCART_REUSE_STAGES','-DCART_UNINIT_CHAIN',
       '-DCART_UNROLL_DOP','-DCART_ANALYTIC_MODEL','-shared','-static']
for src,name,defs in [
    ('cart/cart_ode.cpp','cart/carta_ode.dll',['-DCART_STAGE_MAJOR']),
    ('CaRTPlus/cartplus_continuous.cpp','CaRTPlus/cartaplus_ode.dll',
     ['-DCART_PRECOMPUTE_EXACT','-DCART27_ODE'])]:
    subprocess.run(['g++',*flags,*defs,str(N/src),'-o',str(N/name)],check=True)
    print('Built',N/name)
