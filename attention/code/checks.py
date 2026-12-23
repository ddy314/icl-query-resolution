"""Deterministic algebra, rational enclosure and data consistency checks."""
from pathlib import Path
import json, math
from fractions import Fraction as F
import pandas as pd
import numpy as np
from scipy.integrate import quad
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
def d(k):
    if not k:return F(1)
    if k%2:return F(2*(k+2),3)
    return F(2*(k+1)**2,3*k)
def bracket(N=70):
    # d_j <= 2(j+2), successive majorant ratio < 4/(N+2).
    low=sum(d(j)*2**j/math.factorial(j) for j in range(N+1))
    high=low+F(2*(N+3)*2**(N+1),math.factorial(N+1))/(1-F(4,N+2))
    emin=sum(F(4**j,math.factorial(j)) for j in range(N+1))
    emax=emin+F(4**(N+1),math.factorial(N+1))/(1-F(4,N+2))
    lo,hi=1-high/emin,1-low/emax
    assert int(lo*10**15)==int(hi*10**15)==630774687975673
    return float(lo),float(hi-lo)
def g(x):
    return (4/3)*quad(lambda t:(1-t)*math.exp(-2*t)*math.cos(x*t),0,1)[0]
def fisher():
    return quad(lambda t:3*t*t/.8**3*(g(0)*(1-t*t)**2/(2*(1+t*t))+g(t)*(1-t*t)),0,.8)[0]
def sharp(r,m,u=.384):
    s=1/np.tan((np.arange(r)+.5)*np.pi/r)
    return (1-2*u/3)/r+u*(r-m)/r**2+2*(np.sort(s*s)[:r-m]).sum()/r**2
def skew(x):
    return np.cross(x,np.eye(3)).T
def algebra():
    rng=np.random.default_rng(71221)
    for k in [2,3,4,7,16,31,64,101]:
        v=np.arange(k)
        S=np.sign(v[None]-v[:,None])
        s=np.sort(abs(1/np.tan((v+.5)*np.pi/k)))
        assert np.allclose(np.linalg.svd(S,compute_uv=False)[::-1],s,atol=1e-11)
    # Build all nine matrices in the quadratic endpoint explicitly.
    for sizes in [[3,4],[4,4,3],[2,3,6,4]]:
        E=np.stack([skew(x) for x in np.eye(3)])
        r=sum(sizes)
        S=np.zeros((r,r)); K=np.zeros((3,3,3*r,3*r))
        i=0
        c=0
        for k in sizes:
            l,rt=Rotation.random(2,random_state=rng).as_matrix()
            q=np.eye(k)-np.ones((k,k))/k
            t=np.arange(k)
            s=q@np.sign(t[None]-t[:,None])@q
            S[i:i+k,i:i+k]=s
            x=rng.normal(size=(k,3))
            h=np.cross((q@x)[:,None,:],(q@x)[None,:,:])
            area=h[np.triu_indices(k,1)].sum(0)
            for e in E:
                # epsilon_{cab} = -J(e_c)_{ab}.
                a=-np.kron(s,e)/2
                K[:,:,3*i:3*(i+k),3*i:3*(i+k)]+=(l@e@rt)[:,:,None,None]*a
            c=c+l@skew(area)@rt
            if i==0:xx=x
            else:xx=np.concatenate([xx,x])
            i+=k
        assert np.allclose(np.einsum('i,abij,j->ab',xx.ravel(),K,xx.ravel()),c)
        A=K.reshape(-1,3*r)/np.sqrt(3)
        assert np.allclose(A.T@A,np.kron(S.T@S,np.eye(3)/3))
    for t in np.linspace(0,.8,9):
        j=skew([0,0,t])
        cov=np.block([[np.eye(3),-j],[j,np.eye(3)]])
        M=[]
        for e in E:
            z=e*0
            M.append(np.linalg.solve(cov,np.block([[z,-e],[e,z]])))
        info=np.einsum('aij,bji->ab',M,M)/2
        assert np.allclose(info,np.diag([2/(1-t*t)]*2+[2*(1+t*t)/(1-t*t)**2]))
def read(name):return pd.read_csv(OUT/(name+'.csv'))
def checks():
    algebra()
    val,width=bracket()
    result=dict(unordered=val,enclosure_width=width,task=fisher(),area=8/math.pi**2)
    assert abs(result['task']-.289881549598876)<1.e-12
    for name in ['base','nopos']:
        for seed in [61,103,251]:
            val=json.loads((OUT/f'{name}{seed}.json').read_text())
            assert len(val['curve'])==30
            assert val['choice']==min(val['curve'],key=lambda x:x[2])[0]
            assert (ROOT/'weights'/f'{name}{seed}.pt').stat().st_size>500000
        d=read(name+'_grid')
        assert np.allclose((d.matched+d.counter)/2,d.center+d.odd,atol=2.e-6)
    a=read('base_grid').query('n==64 and r<=64')
    assert np.allclose(a.pair_bound,read('nopos_grid').pair_bound)
    for f,count in [('base_grid',912),('nopos_grid',144),('base_effects',336),('nopos_effects',144),
                    ('context',336),('repair',240),('fisher',512),('resample',288),('sketch',1536),
                    ('shift',1152),('broad',5328),('geometry',4608),('patch',2400),('linear',42),('joint',96),('adapt',3072),('confirm',576)]:
        v=read(f)
        assert len(v)==count,(f,len(v),count)
        assert not v.isnull().any().any()
        result[f+'_rows']=len(v)
    for m in (16,64):
        for seed in (61,103,251):
            tags=[k+str(m)+str(seed) for k in ('bins','cosine')]
            a,b=[json.loads((OUT/(tag+'.json')).read_text()) for tag in tags]
            assert len(a)==len(b)==24 and all(i[2]==j[2] for i,j in zip(a,b))
            assert all((ROOT/'weights'/(tag+'.pt')).stat().st_size>500000 for tag in tags)
    for seed in (419,701,953):
        tags=[k+str(seed) for k in ('bins16','cosine16','cosine64')]
        val=json.loads((OUT/f'base{seed}.json').read_text())
        assert val['choice']==min(val['curve'],key=lambda x:x[2])[0]
        curves=[json.loads((OUT/(tag+'.json')).read_text()) for tag in tags]
        assert all(len(curve)==24 for curve in curves)
        assert all(i[2]==j[2]==k[2] for i,j,k in zip(*curves))
    assert len(list((ROOT/'weights').glob('*.pt')))==30
    assert len(read('confirm').groupby(['seed','m','method','rep']))==576
    adapt=read('adapt')
    assert len(adapt.groupby(['m','seed','r','rep','training','method']))==len(adapt)
    d=read('geometry')
    assert d.maxerr.max()<1.e-5 and d[d.r==d.m].pair.max()<1.e-10
    assert np.allclose(d[d.r==d.m].bag,d[d.r==d.m].pooled,atol=1e-6)
    assert read('context').invariant.max()<1e-5
    assert read('broad').trial.nunique()==11
    result['risk']={}
    for r,m in [(1024,64),(1024,256),(8192,64),(8192,256),(8192,1024)]:
        result['risk'][f'{r}/{m}']=sharp(r,m)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':checks()
