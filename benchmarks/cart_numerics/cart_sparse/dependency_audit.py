"""Conservative, all-branches dependency sets for CaRT+ RK2-AR.

Indices are zero-based internal parameter slots (42 lanes). Edges are
read from the current daily C++ rate laws. Use unions irrespective of
whether a local branch is active. Initialization and the recharge pilot
are included. The observed dependency masks must be subsets of these.
"""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results/cart_sparse_experimental'
PUBLIC={8,33,34,19,35,9,0,1,2,13,14,15,21,20,10,6,7,41,16,32,36,
        4,11,39,25,26,30,5,27,28,29,37,38,12,22,23,24}


def dependencies(m=16):
    """Return conservative dependency sets of physical/diagnostic rows."""
    snow={0,1,2,3,4,5}
    veg={22,23,24}
    surface=snow|veg|{6,7,21}
    infil=surface|{11}
    soil=infil|{8,9,10}
    near=infil|{14,15}
    wet=infil|{25,26}
    dep=soil|near|{13,16,17,18}
    recharge=soil|dep|{13}
    groundwater=recharge|{19,20}
    connectivity=wet|soil|{25,27,28,29,30}
    routing=dep|connectivity|{32,33}
    quick=routing|connectivity|{12,34,35,36,37,38,39,40}
    reported=quick|groundwater|near|{13,41}
    pilot=[snow]*5+[surface,soil,near,wet,dep,set(),veg,recharge]
    physical=[snow]*5+[surface,soil,near,wet,dep,set(),veg,groundwater,quick]+[routing]*(3*m)
    # Discharge, ET, exchange, effective P, recharge, transmission loss,
    # preloss. Conservative dependencies allow algebraic cancellation.
    extra=[reported,dep|groundwater|surface|near|{13},quick|routing,
           {2},recharge,reported,reported]
    return pilot,physical,extra


def audit():
    pilot,phys,extra=dependencies()
    count=lambda sets:sum(len(x) for x in sets)
    public=lambda sets:sum(len(x&PUBLIC) for x in sets)
    info=dict(physical_rows=len(phys),pilot_rows=len(pilot),
              main_rows=len(phys+extra),physical_internal=count(phys),
              physical_public=public(phys),pilot_internal=count(pilot),
              main_internal=count(phys+extra),main_public=public(phys+extra),
              physical_dense_internal=len(phys)*42,
              physical_dense_public=len(phys)*37,
              pilot_dense_internal=len(pilot)*42,
              main_dense_internal=len(phys+extra)*42,
              state_counts=[len(s) for s in phys],
              state_public_counts=[len(s&PUBLIC) for s in phys])
    # Check every reported actual support against the conservative graph.
    checks=[]
    for path in OUT.glob('benchmark_*.json'):
        for row in json.loads(path.read_text()):
            for name,data in row.get('methods',{}).items():
                if 'main_masks' not in data:continue
                for kind,actual,allowed in [('pilot',data['pilot_masks'],pilot),
                    ('main',data['main_masks'],phys+extra)]:
                    if len(actual)!=len(allowed):raise ValueError((path,kind,len(actual),len(allowed)))
                    for i,(mask,allow) in enumerate(zip(actual,allowed)):
                        if set(k for k in range(42) if mask>>k&1)-allow:
                            checks.append(dict(file=path.name,case=row['case'],
                                method=name,kind=kind,state=i,unexpected=list(set(k for k in range(42) if mask>>k&1)-allow)))
    info['violations']=checks
    (OUT/'dependency_audit.json').write_text(json.dumps(info,indent=2))
    print(info)


if __name__=='__main__':
    audit()
