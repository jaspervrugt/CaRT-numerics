"""Run follow-ups serially after the main benchmark has completed."""
from pathlib import Path
import subprocess
import json
import time
import sys

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results/cart_static_experimental'
HERE=Path(__file__).resolve().parent
path=OUT/'benchmark_decade.json'
for _ in range(7200):
    try:
        if len(json.loads(path.read_text()))==12:
            break
    except (OSError,ValueError):
        pass
    time.sleep(2)
else:
    raise SystemExit('Primary campaign did not finish in four hours.')
time.sleep(3)
for group in ('fixtures','australia'):
    with (OUT/f'followup_{group}.log').open('w',encoding='utf-8') as log:
        rc=subprocess.run([sys.executable,'-u',str(HERE/'followup_static.py'),
                           '--group',group],cwd=ROOT,stdout=log,
                          stderr=subprocess.STDOUT).returncode
    print('FINISHED',group,rc,flush=True)
subprocess.run([sys.executable,str(HERE/'report.py')],cwd=ROOT,check=False)
