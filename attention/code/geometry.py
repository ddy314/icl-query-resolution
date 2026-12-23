"""Two independent replicas conditional on each statistic, and a paired coarse target."""
from evaluate import *

def endpoint(x,y):
    return product(rot(x/math.sqrt(x.size(1)))@rot(y/math.sqrt(y.size(1))))
def project_sum(x,m):
    return x.reshape(len(x),m,-1,3).mean(2,keepdim=True).expand(-1,-1,x.size(1)//m,-1).reshape_as(x)
def permute(u,m):
    b,r=u.shape[:2]
    k=r//m
    order=torch.rand(b,m,k,device=DEV).argsort(2)
    order=(order+k*torch.arange(m,device=DEV)[None,:,None]).reshape(b,r)
    return u[torch.arange(b,device=DEV)[:,None],order]
def geometry(reps=128,b=128):
    torch.manual_seed(91820)
    rows=[]
    for prior in ['zero','ball']:
        for r in [16,64,256,1024]:
            for rep in range(reps):
                w=tasks(b) if prior=='ball' else torch.zeros(b,1,3,device=DEV)
                x,y=pairs(w,r);z=x+y
                a,d=pairs(w,r)
                u=rot(x/r**.5)@rot(y/r**.5)
                t=product(u)
                # Independent draw conditional on every query value z.
                h=(z-a-d)/2
                drift=torch.linalg.cross(w.expand_as(h),h)
                v=rot((a+h-drift)/r**.5)@rot((d+h+drift)/r**.5)
                for m in sorted(set([1,4,16,64,256,r])):
                    if m>r:continue
                    delta=project_sum(h,m)
                    jt=torch.linalg.cross(w.expand_as(h),delta)
                    x2,y2=a+delta-jt,d+delta+jt
                    err=(reducez(x2+y2,m)-reducez(z,m)).abs().max()
                    s=endpoint(x2,y2)
                    bagpair=product(permute(u,m))
                    bagz=product(permute(v,m))
                    coarse=endpoint(reducez(x,m),reducez(y,m))
                    rows.append(dict(prior=prior,r=r,m=m,rep=rep,maxerr=float(err),
                        pair=avg(score(t,bagpair))/2,bag=avg(score(t,bagz))/2,
                        pooled=avg(score(t,s))/2,coupling=avg(score(t,coarse)),
                        gain=avg(score(t,s)-score(t,bagz))/2))
            print(prior,r,flush=True)
    save('geometry',rows)
if __name__=='__main__':geometry()
