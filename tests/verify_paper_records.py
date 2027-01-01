"""Verify saved case counts and selected publication statistics. No solver execution."""
from pathlib import Path
import csv, json, statistics, zipfile, math, hashlib
R = Path(__file__).resolve().parents[1]
r = R / 'results'
# Verify per-region common prior vectors, matching all 37 coordinates and sample counts.
with zipfile.ZipFile(r/'CaRTplus_prior_transfer_3000.zip') as z:
    pairs = {}
    for region in ('CAMELS_GB','CAMELS_US','CAMELS_AU'):
        prefix = f'results/cartplus_prior_analytic_routing_20261226/{region}/pairs/'
        mp = f'results/cartplus_prior_four_metrics_20261226/{region}/pairs/'
        rows = [json.loads(z.read(n)) for n in z.namelist() if n.startswith(prefix) and n.endswith('.json')]
        metrics = {int(a['draw']):a for a in (json.loads(z.read(n)) for n in z.namelist() if n.startswith(mp) and n.endswith('.json'))}
        assert len(rows)==len(metrics)==1000
        assert {int(a['draw']) for a in rows}==set(range(1000))
        negative = {arm:0 for arm in ('s','o')}
        for a in rows:
            b=metrics[int(a['draw'])]
            assert a['gauge']==b['gauge'] and a['u']==b['u'] and a['theta']==b['theta']
            assert len(a['u'])==len(a['theta'])==37
            for arm in negative:
                assert a['arms'][arm]['status']=='completed'
                negative[arm]+=int(a['arms'][arm]['negative_q_count']>0)
        pairs[region]=negative
        print(region,'1000 pairs + four metrics;',negative)
    assert sum(a['s'] for a in pairs.values())==15 and sum(a['o'] for a in pairs.values())==0
# Verify final paired calibration table, parameter widths and published aggregate values.
p=r/'cart_numerics_final_20261225/publication/site_refit/paired_basin_results.csv'
with p.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
assert len(rows)==668 and len({a['gauge'] for a in rows})==668
assert not any(a['gauge']=='54022' for a in rows)
assert all(math.isfinite(float(a[f'{model}_p{i}'])) for a in rows for model in ('seq','new_ode','old_ode') for i in range(1,11))
s=statistics.median(float(a['seq_evaluation_nse']) for a in rows)
o=statistics.median(float(a['new_ode_evaluation_nse']) for a in rows)
paired=statistics.median(float(a['new_ode_evaluation_nse'])-float(a['seq_evaluation_nse']) for a in rows)
assert round(s,5)==0.84522 and round(o,5)==0.84706 and round(paired,5)==0.00117
print('SITE 668 basins: median evaluation NSE:',s,o,'paired difference:',paired)
# Integrity of the archived numerical checkpoint container.
with zipfile.ZipFile(r/'numerical_campaign_1368.zip') as z:
    cases=[n for n in z.namelist() if '/forcing_' in n and n.endswith('.json')]
    assert len(cases)==1368,len(cases)
    print('Three-resolution case records:',len(cases))
for a in json.loads((r/'inventory.json').read_text()):
    with zipfile.ZipFile(r/a['archive']) as z:
        assert len(z.namelist())==a['files']
        assert z.testzip() is None
print('PASS: selected scientific record checks and result-container integrity.')
