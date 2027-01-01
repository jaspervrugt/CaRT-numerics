"""Compile the experimental static-state CaRT+ DLL, leaving SAGE intact."""
from pathlib import Path
import subprocess
import hashlib
import json

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
NATIVE=ROOT/'Native/models/CaRTPlus'
OUT=ROOT/'results/cart_static_experimental'
OUT.mkdir(exist_ok=True)
flags=['-std=c++17','-O3','-march=x86-64-v3','-ffp-contract=off',
       '-DCART_FAST_SCALAR','-DCART_REUSE_STAGES','-DCART_UNINIT_CHAIN',
       '-DCART_UNROLL_DOP','-shared','-static','-I',str(NATIVE)]
target=OUT/'cartplus_static.dll'
command=['g++',*flags,str(HERE/'cartplus_static.cpp'),'-o',str(target)]
subprocess.run(command,check=True)
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
files=[HERE/'cartplus_static.cpp',HERE/'static_jet.hpp',
       NATIVE/'cartplus_runge_kutta.hpp',NATIVE/'cartplus_tangent.hpp',
       NATIVE/'cart_analytic_routing.hpp',NATIVE/'cartplus_continuous.cpp']
(OUT/'build.json').write_text(json.dumps(dict(command=command,
    compiler=subprocess.check_output(['g++','--version'],text=True),
    sources={str(p.relative_to(ROOT)):sha(p) for p in files},
    dll=sha(target),installed=sha(NATIVE/'cartaplus_ode.dll')),indent=2))
