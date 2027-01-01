"""Wait for the final three-way campaign and regenerate the summary."""
from pathlib import Path
import sys
import time
import json
import subprocess
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'results/cart_static_experimental'
for _ in range(720):
    p=OUT/'benchmark_three_way.json'
    try:
        if len(json.loads(p.read_text()))==6:
            time.sleep(3)
            subprocess.run([sys.executable,str(HERE/'report.py')],check=True)
            break
    except (OSError,ValueError):
        pass
    time.sleep(20)
else:
    raise SystemExit('Three-way campaign did not complete in four hours.')
