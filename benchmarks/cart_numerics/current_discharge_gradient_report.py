"""Assess the NSE-loss gradient from saved current discharge Jacobians.

Verify the archived forcing against the regional reader before pairing any
observations, and use only finite nonnegative observed discharge. Report
relative gradient error and angle; do not identify a small hydrograph error
with a small gradient error. Can be run after every completed ensemble.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from current_discharge_benchmark import ROOT, INPUT, OUT, OLD
from regional_data import read_region


def observations():
    obs = {}
    for case in OLD['cases']:
        region,gauge=case['name'].split()
        data=read_region(ROOT.parent/'Data'/region,gauge,region=region,
                         sage_root=ROOT/'Python/resources/sage',spinup=0,
                         train_start='2001-01-01',train_end='2001-12-31',
                         eval_start='2002-01-01',eval_end='2002-12-31')
        with np.load(INPUT/(case['stem']+'.npz')) as file:
            np.testing.assert_allclose(data['forcing'],file['f'][:,[0,2,1]],rtol=0,atol=1e-10)
        obs[case['stem']]=np.asarray(data['observed'][365:],float)
    return obs


def loss_gradient(q,j,y):
    mask=np.isfinite(y)&(y>=0)
    q,j,y=q[mask],j[mask],y[mask]
    ss=np.sum((y-y.mean())**2)
    if ss<=0: raise ValueError('NSE denominator not positive')
    return np.sum((q-y)**2)/ss, 2*j.T@(q-y)/ss, int(mask.sum())


def compare(g,reference):
    nr=np.linalg.norm(reference);ng=np.linalg.norm(g)
    return (float(np.linalg.norm(g-reference)/nr) if nr>0 else None,
            float(np.degrees(np.arccos(np.clip(g@reference/(ng*nr),-1,1))))
            if nr>0 and ng>0 else None)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--samples',type=int,default=0)
    args=p.parse_args(); folder=OUT/f'n{args.samples:03d}'; ys=observations(); rows=[]
    for file in sorted(folder.glob('CaRT*.npz')):
        meta=json.loads(file.with_suffix('.json').read_text());y=ys[meta['case']['stem']]
        with np.load(file) as raw:
            if 'reference_J' not in raw: continue
            lr,gr,n=loss_gradient(raw['reference_q'],raw['reference_J'],y)
            for label in ('sequential_joint',*(f'ode_{i}_1' for i in range(6))):
                if label+'_J' not in raw: continue
                loss,g,_=loss_gradient(raw[label+'_q'],raw[label+'_J'],y)
                e,a=compare(g,gr)
                rows.append(dict(model=meta['model'],basin=meta['case']['stem'],index=meta['index'],
                                 observations=n,setting=label,loss=float(loss),reference_loss=float(lr),
                                 relative_gradient_error=e,gradient_angle_degrees=a))
    (folder/'nse_gradient_report.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf-8')
    print(f'{len(rows)} scored gradient comparisons')
    for row in rows:
        if row['index']==-1 and row['setting'] in ('sequential_joint','ode_1_1','ode_2_1','ode_5_1'):
            print(row['model'],row['basin'],row['setting'],f"relative={row['relative_gradient_error']:.6g}",
                  f"angle={row['gradient_angle_degrees']:.6g}")


if __name__=='__main__':main()
