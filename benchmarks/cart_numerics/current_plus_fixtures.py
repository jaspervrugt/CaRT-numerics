"""Packed CaRT+ benchmark inputs and exact 42-slot to 37-coordinate chain rule."""
from pathlib import Path
import numpy as np
import current_discharge_benchmark as b
ROOT=b.ROOT; OUT=ROOT/'results/current_cross_language_20261220'

def packed_inputs(f,z,a,p,floor):
    cfg=dict(cartplus_training=f[:,3],cartplus_bands=dict(elevation_m=z,area_fraction=a),cartplus_infiltration_floor=float(floor))
    w,z,a,p,seeds=b.plus.model_inputs(p,f[:,[0,2,1]],cfg,31)
    columns=b.plus.CART27_COLUMNS
    packed=np.zeros(42);packed[columns]=p;packed[9]*=(4/9)**4;packed[35]*=(30/packed[34])**3.5;packed[17]=1.
    chain=np.zeros((42,37));chain[columns,np.arange(37)]=1.;chain[9,5]=(4/9)**4;chain[35,4]=(30/packed[34])**3.5;chain[35,2]=-3.5*packed[35]/packed[34];chain*=seeds
    return w,z,a,packed,chain

if __name__=='__main__':
    from scipy.io import savemat
    for p in sorted(OUT.glob('CaRTplus_*_reference.npz')):
        stem=p.stem.removesuffix('_reference')
        with np.load(p) as d:w,z,a,p,chain=packed_inputs(*(d[key] for key in ('f','z','a','p','floor')))
        print(stem,p)
        np.savez(OUT/f'{stem}_packed.npz',f=w,z=z,a=a,p=p,chain=chain)
        for joint in (False,True):
            name=stem+('_qj' if joint else '_q');j=42 if joint else 0
            with (OUT/'julia'/f'{name}.input').open('wb') as s:
                np.array([1,len(w),42,j],dtype='<i4').tofile(s)
                for x in (w.ravel(order='F'),z,a,p):np.array(x,dtype='<f8').tofile(s)
                np.arange(1,j+1,dtype='<i4').tofile(s);np.ones(j,dtype='<f8').tofile(s)
                np.array([1],dtype='<i4').tofile(s);np.array([1e-8,1e-10],dtype='<f8').tofile(s);np.array([0],dtype='<i4').tofile(s);np.array([1.],dtype='<f8').tofile(s)
            savemat(OUT/'matlab'/f'{name}.mat',dict(f=w,z=z,a=a,p=p,chain=chain,withJac=joint,rtol=1e-8,atol=1e-10))
