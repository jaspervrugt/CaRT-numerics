from pathlib import Path
p=Path(__file__).with_name('validate_analytic_routing.py')
s=p.read_text(encoding='utf-8-sig');s=s.split('# Actual hourly CAMELS')[0].replace("O/'extended.json'","O/'additional.json'")
exec(compile(s,str(p),'exec'))
for model,case,f,z,a,p,floor in opt.fixtures(120,'CAMELS_GB'):
    f=f.copy();f[:,3]=1;p=p.copy();p[1]=.082
    compare(model,case,f,z,a,p,floor,1)
# Actual second Japan late basin at tighter tolerances.
s=p if False else Path(__file__).with_name('validate_analytic_routing.py').read_text(encoding='utf-8-sig')
exec(s.split('# Japan slow late vector')[1].split('\n',1)[1].replace("g='055'","g='070'").replace("'Japan_055_late'","'Japan_070_late'"))
