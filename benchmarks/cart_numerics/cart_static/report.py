"""Summarize completed exactness gates and timings without rerunning tests."""
import json
from pathlib import Path
import hashlib
import statistics as st
import subprocess

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'results/cart_static_experimental'
NATIVE=ROOT/'Native/models/CaRTPlus'


def load(name):
    p=OUT/name
    return json.loads(p.read_text()) if p.exists() else []


def exact(r):
    return all(r.get(k,False) for k in ('q_exact','j_exact','balance_exact',
                                       'mesh_exact','instrumented_exact'))


def table(rows):
    lines=['| Basin | Vector | Days | Training days | Tol. | Dense CPU (s) | Static CPU (s) | Speedup | Exact* |',
           '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        def fmt(k,form):
            v=r.get(k)
            return format(v,form) if v is not None else '—'
        lines.append('| '+' | '.join((r['case'].replace('CaRTplus_','').replace('_reference',''),
                     r['variant'],str(r.get('n','—')),str(r.get('train_n','—')),
                     fmt('tol','.0e'),fmt('dense_cpu','.3f'),fmt('static_cpu','.3f'),
                     fmt('speedup','.2f'), 'yes' if exact(r) else 'NO'))+' |')
    return lines


def main():
    primary=load('benchmark_decade.json')
    fixture=load('followup_fixtures.json')
    aus=load('followup_australia.json')
    three=load('benchmark_three_way.json')
    allrows=primary+fixture+aus
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources=[HERE/'cartplus_static.cpp',HERE/'static_jet.hpp',
             *sorted(NATIVE.glob('*.hpp')),
             NATIVE/'cartplus_continuous.cpp']
    manifest=dict(compiler=subprocess.check_output(['g++','--version'],text=True),
                  installed=sha(NATIVE/'cartaplus_ode.dll'),
                  static=sha(OUT/'cartplus_static.dll'),
                  instrumented=sha(ROOT/'results/cart_sparse_experimental/dense.dll'),
                  sources={str(p.relative_to(ROOT)):sha(p) for p in sources})
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    lines=['# CaRT+ RK2-AR: statically sized sensitivities','',
           'Experimental C++ DLL only; no installed SAGE library or default changed.',
           '', '## Implementation', '',
           '- Each integration row owns a fixed-size derivative array with compile-time support.',
           '- 62 model integration rows (including reserved slot): 1,615 native sensitivity entries vs 2,604 (38.0% reduction).',
           '- 42 native derivative seeds preserved, including five fixed at the public interface; all 37 public derivatives recovered by the same chain rule.',
           '- All branches included conservatively, no magnitude threshold, omitted entries are structurally zero. Compile-time checks reject narrowing of support.',
           '- The same 13- and 69-row original RMS error denominators and derivative order are used, so integration decisions can be tested for exact equality.',
           '- The implementation also avoids per-step routing coefficient allocations and copies by using fixed arrays and pointer swapping. Speedups measure the complete candidate, not an isolated sparsity-only effect.',
           '- The 37 public columns have at most 1,452 potentially nonzero entries instead of 2,294 (36.7% fewer). Pilot support uses at most 135 instead of 546 native entries (75.3% fewer).',
           '- Scope: daily forcing, m9=16, RK2-AR, joint discharge/Jacobian. Other solvers, refinements, forecast-only and hourly paths are not implemented in the candidate.',
           '', '## Primary repeated timings', '',
           f'{len(primary)}/12 cases recorded; {sum(map(exact,primary))} exact. 3 serial paired post-warmup runs per case; CPU process time averaged, wall time median. All 3652 dates flagged training solely to test full pilot and tangent workload.', '']
    lines+=table(primary)
    lines+=['','*Exact = discharge, all 42 native Jacobian lanes, water-balance residual and instrumented accepted/rejected step counts and mesh fingerprint agree with the installed dense solver. Array equality is numerical exactness (signed zero is not distinguished).','']
    for tol in (1e-3,1e-4):
        rows=[r for r in primary if r['tol']==tol and exact(r) and 'speedup' in r]
        if rows:
            d=sum(r['dense_cpu'] for r in rows); s=sum(r['static_cpu'] for r in rows)
            lines.append(f'- Tolerance {tol:.0e}: {len(rows)}/6 usable cases; pooled speedup {d/s:.3f}x, median {st.median(r["speedup"] for r in rows):.3f}x; CPU reduction {100*(1-s/d):.1f}%.')
    lines+=['','## Additional fixture tests','',f'{len(fixture)}/15 recorded; {sum(map(exact,fixture))} exact. One run per solver here; timings are indicative, not repeated. The archive mask is unchanged; perturbations are seeded and bounded in normalized coordinates.','']+table(fixture)
    lines+=['','## Saved CAMELS-AUS iteration-9 basin vectors','',f'{len(aus)}/9 recorded; {sum(map(exact,aus))} exact. Six training and three held-out basins selected by unit-hydrograph time-base coordinate quantiles; six ten-year and three full-record tests with original masks. The saved RK2 tolerance (1e-4) is retained. Not a full SAGE optimizer iteration.','']+table(aus)
    lines+=['',f'Exact actual SAGE loss gradients: {sum(r.get("sage_gradient_exact",False) for r in aus)}/{len(aus)} recorded. Exact least-squares gradients: {sum(r.get("loss_gradient_exact",False) for r in aus)}/{len(aus)} recorded.','', '## Independent numerical reference','', '| Basin | Tight DOP853 CPU (s) | Relative Q error (static) | Relative normalized J error (static) | Equal errors (dense/static) |','|---|---:|---:|---:|---|']
    for r in fixture:
        if r['variant']=='dop853_reference':
            if 'dop853_cpu' in r:
                eq=all(r['dense_'+k]==r['static_'+k] for k in ('q_ref','q_ref_max','j_ref'))
                lines.append(f'| {r["case"]} | {r["dop853_cpu"]:.3f} | {r["static_q_ref"]:.3e} | {r["static_j_ref"]:.3e} | {eq} |')
            else: lines.append(f'| {r["case"]} | — | — | — | reference failed |')
            if 'static_tight_j_ref' in r:
                eq=all(r['dense_tight_'+k]==r['static_tight_'+k] for k in ('q_ref','q_ref_max','j_ref'))
                lines.append(f'| {r["case"]} (RK2-AR 1e-4) | same | {r["static_tight_q_ref"]:.3e} | {r["static_tight_j_ref"]:.3e} | {eq} |')
    lines+=['','Reference DOP853 tolerances 1e-10 / 1e-12; relative norm of Jacobian after transformation to normalized SAGE parameter coordinates. Fixed-array storage does not itself address RK2-AR discretization error.','']
    lines+=['','## Three-way comparison (dense vs runtime mask vs fixed-size)','',f'{len(three)}/6 cases recorded, three paired runs at each tolerance.','', '| Basin | Tol. | Dense CPU (s) | Runtime mask CPU (s) | Fixed-size CPU (s) | All exact |','|---|---:|---:|---:|---:|---|']
    for r in three:
        m=r.get('methods',{})
        if m:
            exact3=all(v['exact'] for v in m.values()) and r['same_mesh']
            lines.append(f'| {r["case"]} | {r["tol"]:.0e} | {m["dense"]["cpu"]:.3f} | {m["runtime_mask"]["cpu"]:.3f} | {m["fixed_size"]["cpu"]:.3f} | {exact3} |')
    lines+=['','## Errors / exceptions','']
    errors=[(r['case'],r['variant'],{k:v for k,v in r.items() if 'error' in k}) for r in allrows if any('error' in k for k in r)]
    lines += [f'- `{c}` / `{v}`: {e}' for c,v,e in errors] or ['No recorded exceptions in completed rows.']
    lines+=['','## Reproducibility','', 'Source: `benchmarks/cart_numerics/cart_static/`. Raw JSON and logs in `results/cart_static_experimental/`. `manifest.json` identifies DLLs and source files. Primary timing: `python benchmarks/cart_numerics/cart_static/benchmark_static.py`. Follow-ups: `followup_static.py --group fixtures` or `--group australia`. `report.py` regenerates this document from available rows.','', 'Do not infer production-wide stability, training-iteration speedup, or six-language agreement from this experimental sample. Integration into SAGE requires the remaining API paths and broader regression coverage.']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('REPORT', len(primary),len(fixture),len(aus),flush=True)


if __name__=='__main__':
    main()


