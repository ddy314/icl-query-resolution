"""Conditional replicas with common residuals for target gains and responses."""
from area import *
from sector import project
@torch.no_grad()
def one(k,m,r,b=64,groups=False,sets=None):
    w=tasks(b);a,y=pairs(w,64); c=torch.cat([a,y],2)
    W=w[:,0]
    M=basis(r,m,'cosine')
    v,v2=torch.randn(2,b,m,3,device=DEV)
    vp=torch.cat((v[:,:k],v2[:,k:]),1)
    def realized():
        x,y=pairs(w,r)
        t0=M.T@(x+y)/math.sqrt(2)
        def target(z):
            delta=M@((z-t0)/math.sqrt(2))
            dw=torch.linalg.cross(w.expand_as(delta),delta)
            return endpoint(x+delta-dw,y+delta+dw)
        return target
    t,u=realized(),realized()
    T,Tp=t(v),t(vp); U,Up=u(v),u(vp)
    DT,DU=T-Tp,U-Up
    d=transported(v,W,k);dp=transported(vp,W,k)
    h=transported(v,estimate(c),k);hp=transported(vp,estimate(c),k)
    def ip(a,b):return inner(a,b)/2
    target_energy=ip(DT,DU)
    def avgcov(a):return ip(a,(DT+DU)/2)
    vals=dict(D=target_energy,oracle_m=risk(T,U)/2,oracle_k=risk(T,Up)/2,
        oracle_v=ip(d-dp,d-dp),oracle_c=avgcov(d-dp),
        feasible_v=ip(h-hp,h-hp),feasible_c=avgcov(h-hp))
    if groups:
        p=project(lambda z:t(torch.cat([v[:,:k],z],1)),v[:,k:])
        for name,x in p.items():vals['target_'+name]=inner(x-(T+Tp)/2 if name=='scalar' else x,DU)
    netrows=[]
    if sets:
        Q=basis(m,m,'cosine')*math.sqrt(2)
        low=basis(k,k,'cosine')@v[:,:k]*math.sqrt(2)
        for seed,small,big in sets:
            a=small(c,low)
            g,gp=big(c,Q@v),big(c,Q@vp)
            var=ip(g-gp,g-gp);cov=avgcov(g-gp)
            short=sum(risk(a,t) for t in [T,U,Tp,Up])/4
            long=(risk(g,T)+risk(g,U)+risk(gp,Tp)+risk(gp,Up))/4
            V=ip(h-hp,h-hp);C=avgcov(h-hp);J=ip(g-gp,h-hp)
            netrows.append(dict(seed=seed,**floats(dict(short=short,long=long,gap=long-short,V=var,C=cov,
                  high=var-2*cov,low=long-short-var+2*cov,J=J,v=V,c=C,
                  newgap=long-short+V-2*C+2*J,randomized=long-short+2*cov))))
    return floats(vals),netrows
def main():
    sets=models()
    torch.manual_seed(702318)
    totals=[];responses=[]
    for k,r,reps in [(16,1024,128)]+[(kk,4096,64) for kk in (8,16,32,64,128)]:
        for rep in range(reps):
            info,rows=one(k,4*k,r,groups=(r==1024),sets=sets if r==1024 else None)
            if r==1024:
                responses.extend([dict(rep=rep,**row) for row in rows])
                totals.append(dict(rep=rep,k=k,r=r,**info))
                if rep%16==15:
                    print('primary',rep,flush=True)
                    store('pair',responses);store('target',totals)
            else:
                sweep.append(dict(rep=rep,k=k,r=r,**info))
        if r==1024:sweep=[]
        else:
            print(k,r,flush=True);store('sweep',sweep)
if __name__=='__main__':main()
