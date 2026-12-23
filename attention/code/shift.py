"""Can a single three-vector transfer unrelated tasks, across all slots at once?"""
from probe import collect
from evaluate import *
def fit(net):
    H,W=collect(net,64,64,64)
    x=H[:,1,1].double()
    x-=x.mean(0)
    w=W.double()-W.double().mean(0)
    gram=x.T@x
    coef=torch.linalg.solve(gram+1e-4*gram.trace()/64*torch.eye(64,device=DEV),x.T@w)
    effect=torch.linalg.lstsq(w,H[:,1].reshape(len(w),-1).double()).solution
    return coef.float(),effect.reshape(3,3,64).float()
def spread(v):
    return torch.cat([v[:,0:1],v[:,1:2].expand(-1,64,-1),v[:,2:3].expand(-1,64,-1)],1)
@torch.no_grad()
def main():
    rows=[]
    for seed in SEEDS:
        net=load(seed)
        torch.manual_seed(213502)
        dec,effect=fit(net)
        random=torch.linalg.qr(torch.randn(64,64,device=DEV)).Q
        def early(c,z):return net.run(net.embed(c,z),0,1)
        def late(a):return net.finish(net.run(a,1))
        for rep in range(32):
            c,z,y,yr,w=batch(64,64,64,twin=True)
            a=early(c,z);p=late(a)
            for twin in (True,False):
                if twin: c1,w1,tr=swap(c),-w,yr
                else:
                    c1,w1=c.roll(1,0),w.roll(1,0)
                    # Resample hidden query pairs for the independent donor, conditional on z.
                    s=w1[:,None];x0,y0=pairs(s,64)
                    delta=(z-x0-y0)/2;j=torch.linalg.cross(s.expand_as(delta),delta)
                    tr=product(rot((x0+delta-j)/8)@rot((y0+delta+j)/8))
                b=early(c1,z);pt=late(b)
                pred=(b[:,1:65]-a[:,1:65]).mean(1)@dec
                truth=w1-w
                shift=torch.einsum('bi,ijk->bjk',pred,effect)
                oracle=torch.einsum('bi,ijk->bjk',truth,effect)
                d=b-a
                mean=torch.stack([d[:,0],d[:,1:65].mean(1),d[:,65:].mean(1)],1)
                for name,v in [('estimated',shift),('true',oracle),('random',shift@random),
                               ('wrong',shift.roll(1,0)),('mean',mean),('opposite',-shift)]:
                    pa=late(a+spread(v))
                    rows.append(dict(rep=rep,seed=seed,twin=int(twin),method=name,
                        reference=avg(score(p,pt)),residual=avg(score(pa,pt)),
                        baseline=avg(score(p,tr)),after=avg(score(pa,tr)),donor=avg(score(pt,tr)),
                        original=avg(score(pa,y)),taskerr=avg((pred-truth).square().sum(1)),
                        energy=avg(truth.square().sum(1))))
        print(seed,flush=True)
    save('shift',rows)
if __name__=='__main__':main()
