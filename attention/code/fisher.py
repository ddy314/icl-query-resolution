"""Check the task-estimation coefficient using a feasible one-step estimator."""
from evaluate import *

def clip(x,rho):
    return x*torch.clamp(rho/x.norm(dim=-1,keepdim=True),max=1.)
def efficient(c):
    n=c.shape[1]
    cm=(c.transpose(1,2)@c)/n
    t=clip(torch.linalg.cross(c[...,:3],c[...,3:]).mean(1)/2,.94)
    eye=torch.eye(3,device=DEV)
    j=skew(t)
    s=torch.zeros(len(c),6,6,device=DEV)
    s[:,:3,:3]=eye;s[:,3:,3:]=eye
    s[:,:3,3:]=-j;s[:,3:,:3]=j
    si=torch.linalg.inv(s)
    d=si@(cm-s)@si
    grad=torch.einsum('pij,bij->bp',skew(eye),d[:,3:,:3])
    u=t.square().sum(1,keepdim=True)
    dt=(1-u)/2*(grad-2*t*(grad*t).sum(1,keepdim=True)/(1+u))
    return clip(t+dt,.96)
def main():
    torch.manual_seed(912027)
    rows=[]
    for rep in range(128):
        w=tasks(128)
        a,b=pairs(w,4096);c=torch.cat([a,b],-1)
        z=torch.randn(128,1024,3,device=DEV)*2**.5
        r=1024
        q=rot(z/r**.5)
        def f(t):return product(rot(t[:,None]/r)@q)
        target=f(w[:,0])
        for n in [64,256,1024,4096]:
            we=efficient(c[:,:n])
            wm=clip(torch.linalg.cross(a[:,:n],b[:,:n]).mean(1)/2,.96)
            rows.append(dict(rep=rep,n=n,efficient=avg(score(f(we),target))*n,
                        moment=avg(score(f(wm),target))*n,
                        parameter=avg((we-w[:,0]).square().sum(1))*n))
    save('fisher',rows)
if __name__=='__main__':main()
