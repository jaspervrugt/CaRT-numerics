"""Independent matrix exponential / Frechet derivative kernel regression."""
from pathlib import Path
import subprocess, numpy as np
from scipy.linalg import expm,expm_frechet
import optimize_ode_native as opt
out=opt.OUT/'analytic_routing'; exe=out/'test_analytic_cascade.exe'
subprocess.run(['g++','-std=c++17','-O2',str(Path(__file__).with_suffix('.cpp')),'-o',str(exe)],check=True)
data=np.loadtxt(subprocess.check_output([str(exe)],text=True).splitlines())
n=32; m=16;x=np.arange(1,n+1)/m;cdf=np.where(x<=1,.5*x**2.5,1-.5*np.maximum(2-x,0)**2.5);eta=np.diff(np.r_[0,cdf]);eta=eta/np.cumsum(eta[::-1])[::-1]
G=-np.eye(n);G[np.arange(1,n),np.arange(n-1)]=1-eta[:-1]
y=np.r_[.5+.01*np.arange(n),1.7,1.5,0.]; errors=[]
for row in data:
    l,h=row[:2];v=row[2:].reshape(n+1,4);A=np.zeros((n+3,n+3));A[:n,:n]=l*G;A[0,n]=1.;A[n,n+1]=1/h;A[n+2,:n]=l*eta
    dA=np.zeros_like(A);dA[:n,:n]=G;dA[n+2,:n]=eta
    T,D=expm_frechet(h*A,h*dA);a=T@y;b=D@y;c=T@np.r_[np.zeros(n),1,-1,0];d=T@np.r_[np.zeros(n),0,1,0]
    oracle=np.column_stack([a,b,c,d])[np.r_[np.arange(n),n+2]];oracle[-1]/=h
    err=float(np.max(abs(v-oracle)));errors.append(err);print(l,h,err)
assert max(errors)<2e-8,max(errors)
print('PASS: independent matrix exponential and Frechet derivative',max(errors))
opt.save(out/'kernel_validation.json',dict(cases=len(errors),max_abs_error=max(errors),passed=True))
