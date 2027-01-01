from pathlib import Path
import sys,subprocess
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[2]/'results/cart_static_experimental'
for script,args,log in [('benchmark_three_way.py',['--no-wait','--resume'],'three_way.log'),('followup_static.py',['--group','australia','--resume'],'followup_australia.log')]:
    with (OUT/log).open('a',encoding='utf-8') as f:
        proc=subprocess.run([sys.executable,'-u',str(HERE/script),*args],stdout=f,stderr=subprocess.STDOUT)
        print('END',script,proc.returncode,flush=True)
    subprocess.run([sys.executable,str(HERE/'report.py')],check=False)
