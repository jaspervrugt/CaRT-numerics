"""Build Windows fixed-size sparse numerical-routing ODE candidates."""
from pathlib import Path
import subprocess,hashlib,json
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'results/cart_sparse_all_solvers'
OUT.mkdir(exist_ok=True,parents=True)
flags=['-std=c++17','-O3','-march=x86-64-v3','-ffp-contract=off',
       '-DCART_FAST_SCALAR','-DCART_REUSE_STAGES','-DCART_UNINIT_CHAIN',
       '-DCART_UNROLL_DOP','-DCART_STATIC_NUMERIC','-DCART_STATIC_HYBRID',
       '-shared','-static','-I',str(ROOT/'Native/models/CaRTPlus')]
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest={}
for name,defs in [('cart',['-DCART_STAGE_MAJOR']),
                  ('cartplus',['-DCART27_ODE','-DCART_PRECOMPUTE_EXACT'])]:
    src=HERE/(name+'_static.cpp'); target=OUT/(name+'_sparse_ode.dll')
    cmd=['g++',*flags,*defs,str(src),'-o',str(target)]
    subprocess.run(cmd,check=True)
    manifest[name]=dict(command=cmd,sha256=sha(target),source=sha(src))
(OUT/'build_manifest.json').write_text(json.dumps(manifest,indent=2))
