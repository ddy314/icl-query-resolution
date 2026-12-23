"""Matched trials and exact query twins at both seen and extrapolated lengths."""
from model import *
import csv,numpy as np
def save(name,rows):
    with (OUT/(name+'.csv')).open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
def avg(t):return float(t.mean())
def reducez(z,m=64):
    k=z.size(1)//m
    return z.reshape(len(z),m,k,3).sum(2)/math.sqrt(k)
def row(model,c,z,y,yr):
    a=model(c,z);b=model(swap(c),z)
    return dict(matched=avg(score(a,y)),swapped=avg(score(b,y)),counter=avg(score(b,yr)),
       pair_bound=avg(score(y,yr))/4,contrast=1-avg(score(a-b,y-yr))/avg(score(y,yr)),
       center=avg(score((a+b)/2,(y+yr)/2)),odd=avg(score(a-b,y-yr))/4)
@torch.no_grad()
def evaluate(key,reps=16):
    rows=[]; effects=[]
    for seed in SEEDS:
        net=load(seed,key)
        torch.manual_seed(84907)
        for rep in range(reps):
            c,z,y,yr,w=batch(64,1024,1024,twin=True)
            # Same task and examples across inputs of different query lengths.
            for r in [16,32,64,128,256,512,1024]:
                if r==1024:q,T,Tr=z,y,yr
                else:
                    x0,y0=pairs(w[:,None],r)
                    A,B=rot(x0/math.sqrt(r)),rot(y0/math.sqrt(r))
                    q,T,Tr=x0+y0,product(A@B),product(B@A)
                for n in ([16,32,64,128,256,512,1024] if r in (64,1024) and key!='nopos' else [64]):
                    if key=='nopos' and r>64:
                        torch.randperm(r,device=DEV);torch.randn_like(q[:,0]);torch.randint(r,(len(q),),device=DEV)
                        continue
                    prefix=c[:,:n]
                    info=dict(seed=seed,rep=rep,n=n,r=r)
                    vals=row(net,prefix,q,T,Tr)
                    rows.append(dict(**info,**vals))
                    if n==64:
                        pred=net(prefix,q)
                        shuffled=q[:,torch.randperm(r,device=DEV)]
                        altered=q.clone()
                        altered[:,0]=torch.randn_like(q[:,0])*math.sqrt(2)
                        idx=torch.randint(r,(len(q),),device=DEV)
                        ids=torch.arange(len(q),device=DEV)
                        z1=q.clone();z1[ids,idx]=altered[:,0]
                        q2=net(prefix,z1)
                        effects.append(dict(**info,unrelated=avg(score(net(prefix.roll(1,0),q),T)),
                         reversed=avg(score(net(prefix,q.flip(1)),T)),permuted=avg(score(net(prefix,shuffled),T)),
                         sensitivity=avg(score(pred,q2))*r/2,mean_energy=avg(score(pred,0*pred)),
                         coarse=avg(score(net(prefix,reducez(q)),T)) if r>=64 else -1,
                         conditional_var=avg(score(pred,net(prefix,q.roll(1,0))))/2))
        print(key,seed,[(v['r'],round(v['matched'],4)) for v in rows if v['seed']==seed and v['n']==64 and v['rep']==0],flush=True)
    save(key+'_grid',rows);save(key+'_effects',effects)
if __name__=='__main__':
    import sys
    for k in sys.argv[1:] or ['base','nopos']:evaluate(k)
