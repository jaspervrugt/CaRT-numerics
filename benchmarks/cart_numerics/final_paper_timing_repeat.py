"""Repeat publication work-precision timings without concurrent experiments."""
import json
import shutil
from pathlib import Path
import final_paper_rebenchmark as bench
import final_paper_report as report

ORIGINAL = bench.OUT
DEST = ORIGINAL / 'isolated_timing'
DEST.mkdir(exist_ok=True)
for source in ORIGINAL.glob('*_reference.npz'):
    target = DEST / source.name
    if not target.exists():
        shutil.copy2(source, target)
libs, hashes = bench.libraries()
previous = json.loads((ORIGINAL / 'design.json').read_text())
assert previous['libraries'] == hashes, 'Native binaries changed since original run'
bench.OUT = DEST
bench.opt.save(DEST / 'design.json', previous)
bench.paper(libs)
rows = json.loads((DEST / 'paper_work_precision.json').read_text())
old = json.loads((ORIGINAL / 'paper_work_precision.json').read_text())
key = lambda r: (r['case'], r['variant'], r['method'], r['rtol'], r['atol'])
lookup = {key(r): r for r in old}
assert len(rows) == len(lookup) == 252
for r in rows:
    a = lookup[key(r)]
    assert ('error' in r) == ('error' in a), (key(r), r, a)
    if 'error' not in r:
        for k in ('q_max', 'q_rel', 'j_norm_rel', 'j_rel', 'balance_max'):
            assert r[k] == a[k], (key(r), k, r[k], a[k])
report.D = DEST
report.PUB = DEST / 'publication'
report.PUB.mkdir(exist_ok=True)
report.paper()
print('ISOLATED TIMING COMPLETE: all 252 settings reproduce numerical results',
      flush=True)
