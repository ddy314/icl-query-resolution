"""Sketch oracle via independent Gaussian replicas, plus weight-frozen resampling."""
from geometry import *
def basis(k,d,kind):
    i=torch.arange(k,device=DEV,dtype=torch.double)+.5
    if kind=='cosine':
        j=torch.arange(d,device=DEV,dtype=torch.double)
        Q=torch.cos(math.pi/k*i[:,None]*j[None,:])*math.sqrt(2/k)
        Q[:,0]/=math.sqrt(2)
    elif kind=='local':
        assert d%2==0 and d>=2
        f=torch.arange(1,d,2,device=DEV,dtype=torch.double)[:-1]
        phase=f[None,:]*i[:,None]*(math.pi/k)
        Q=torch.linalg.qr(torch.cat([torch.ones(k,1,device=DEV),i[:,None]/k,phase.cos(),phase.sin()],1),mode='reduced').Q
    else:raise ValueError(kind)
    assert Q.size(1)==d and (Q.T@Q-torch.eye(d,device=DEV)).abs().max()<1.e-9
    return Q.float()
def projected(h,p,b):
    x=h.reshape(-1,p.size(0),3)
    return (p@(p.T@x)).reshape(b,-1,3)
@torch.no_grad()
def oracle(b=64,reps=64):
    rows=[]
    torch.manual_seed(20261222)
    for r,ms in [(1024,[16,64,256]),(8192,[64,256,1024])]:
        ops={}
        for m in ms:
            for kind,blocks in [('bins',m),('local',m//8),('local',m//16),('cosine',1)]:
                k=r//blocks
                ops[m,kind,blocks]=torch.ones(k,1,device=DEV)/math.sqrt(k) if kind=='bins' else basis(k,m//blocks,kind)
        for rep in range(reps):
            w=tasks(b)
            x,y=pairs(w,r);a,d=pairs(w,r)
            h=(x+y-a-d)/2
            t=endpoint(x,y)
            for (m,kind,blocks),p in ops.items():
                delta=projected(h,p,b)
                drift=torch.linalg.cross(w.expand_as(h),delta)
                tt=endpoint(a+delta-drift,d+delta+drift)
                rows.append(dict(r=r,m=m,kind=kind,blocks=blocks,rep=rep,risk=avg(score(t,tt))/2))
            if rep%16==15:print(r,rep,flush=True)
        save('sketch',rows)
@torch.no_grad()
def inference(reps=32):
    data=[]
    for seed in SEEDS:
        net=load(seed)
        torch.manual_seed(127823)
        for r in [256,1024,8192]:
            ops=[]
            for blocks in [1,4,16]:
                p=basis(64//blocks,64//blocks,'cosine')@basis(r//blocks,64//blocks,'cosine').T
                ops.append(p)
            for rep in range(reps):
                c,z,t,tr,_=batch(64,64,r,twin=True)
                v=dict(seed=seed,r=r,rep=rep,bins=avg(score(net(c,reducez(z)),t)))
                for b,p in zip([1,4,16],ops):
                    zz=(p@z.reshape(-1,r//b,3)).reshape(-1,64,3)
                    v['dct'+str(b)]=avg(score(net(c,zz),t))
                    if b==1:v['swapped']=avg(score(net(swap(c),zz),t))
                data.append(v)
        print('frozen',seed,flush=True)
    save('resample',data)
if __name__=='__main__':
    inference()
    oracle()
