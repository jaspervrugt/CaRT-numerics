"""Verify the language-comparison table (original Table 4, now Table 5) from saved simulation outputs; no original meteorological input is required."""
from pathlib import Path
import csv, json, statistics, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
S = ROOT/'results/extended_cross_language_20261221'
C = ROOT/'results/cart_sparse_language_full_ar/final_optimization/decade'
F = ROOT/'results/cart_sparse_languages_cascade/decade_1e6'
LANGS = ('cpp','julia','fortran','matlab','python','r')
MODELS = ('CaRT','CaRTplus')
MODES = ('q','qj')

def relative(a,b):
    scale = max(float(np.max(abs(a))),float(np.max(abs(b))),1e-30)
    return float(np.linalg.norm(a/scale-b/scale)/
                 max(np.linalg.norm(b/scale),1e-30/scale))

def check():
    seq, ode = {}, {}
    sq,sj,cq,cj,tq,tj = [],[],[],[],[],[]
    detail = list(csv.DictReader((C/'comparison.csv').open()))
    tight = json.loads((C/'tight_reference_comparison.json').read_text())
    assert len(detail)==len(tight)==72
    for model in MODELS:
        fixtures = [x for x in json.loads((ROOT/'case_metadata.json').read_text()) if x['model']==model]
        refs = sorted(S.glob(model+'_*_cpp_sequential_q.json'))
        assert len(fixtures)==len(refs)==3
        for lang in LANGS:
            for mode in MODES:
                st,ct = [],[]
                for p in refs:
                    stem=p.stem.removesuffix('_cpp_sequential_q')
                    name=stem+'_'+lang+'_sequential_'+mode
                    r=json.loads((S/(name+'.json')).read_text())
                    assert r['status']=='ok' and len(r['times_s'])==3
                    assert min(r['times_s'])>0
                    median=statistics.median(r['times_s'])
                    assert np.isclose(median,r['median_s'],rtol=1e-12)
                    st.append(median)
                    with np.load(S/(name+'.npz')) as a, np.load(S/(stem+'_cpp_sequential_'+mode+'.npz')) as b:
                        q,qr=a['q'].ravel(),b['q'].ravel()
                        assert len(q)==3652 and np.isfinite(q).all()
                        sq.append(float(max(abs(q[365:]-qr[365:]))))
                        if mode=='qj':
                            j,jr=a['j'],b['j']
                            assert j.shape==jr.shape and np.isfinite(j).all()
                            sj.append(relative(j[365:],jr[365:]))
                for p in fixtures:
                    n,width=p['n'],p['width']
                    assert n==3652
                    suff='.q' if mode=='q' else ''
                    v=np.fromfile(C/(p['filename']+'.'+lang+suff),'<f8')
                    b=np.fromfile(C/(p['filename']+'.cpp'+suff),'<f8')
                    r=np.fromfile(C/(p['filename']+'.dop853_tight_ref'),'<f8')
                    assert len(v)==len(b)==6+n*(1+width*(mode=='qj'))
                    assert len(r)==n*(1+width) and np.isfinite(v).all()
                    assert min(v[:3])>0
                    ct.append(float(np.median(v[:3])))
                    cq.append(relative(v[6:6+n],b[6:6+n]))
                    tq.append(relative(v[6:6+n],r[:n]))
                    if mode=='qj':
                        cj.append(relative(v[6+n:],b[6+n:]))
                        tj.append(relative(v[6+n:],r[n:]))
                seq[lang,model,mode]=statistics.median(st)
                ode[lang,model,mode]=statistics.median(ct)
    audit=json.loads((C.parent/'submission_audit_manifest.json').read_text())
    for (lang,model,mode),v in ode.items():
        key=f'{lang} / {model.replace("plus","+")} / '+('Q' if mode=='q' else 'Q+J')
        assert np.isclose(v,audit['wall_medians_seconds'][key],rtol=1e-12)
    columns=['language','seq_cart_q','seq_cart_qj','seq_cartplus_q','seq_cartplus_qj',
             'ode_cart_q','ode_cart_qj','ode_cartplus_q','ode_cartplus_qj']
    rows=[[lang]+[d[lang,m,k] for d in (seq,ode) for m in MODELS for k in MODES] for lang in LANGS]
    accuracy=dict(sequential_max_absolute_Q_mm=max(sq),sequential_max_relative_J=max(sj),
                  coupled_max_relative_Q=max(cq),coupled_max_relative_J=max(cj),
                  tight_reference_max_relative_Q=max(tq),tight_reference_max_relative_J=max(tj))
    assert np.isclose(accuracy['coupled_max_relative_Q'],audit['max_relative_Q'],rtol=1e-10)
    assert np.isclose(accuracy['coupled_max_relative_J'],audit['max_relative_J'],rtol=1e-10)
    print(','.join(columns))
    for row in rows: print(','.join([row[0]]+[f'{v:.9g}' for v in row[1:]]))
    print(json.dumps(accuracy,indent=2))
    print('PASS: 144 workloads, 432 warmed timing repetitions.')
    return columns,rows,accuracy

if __name__=='__main__':
    manifest=ROOT/'SHA256.json'
    if manifest.exists():
        for name,expected in json.loads(manifest.read_text()).items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
        print('Archive SHA256: PASS')
    check()
