"""Hold architecture and weights fixed. All suffixes and distractors are from the same task."""
from evaluate import *

def balance(net,c,z,queries=False):
    # Bias is broadcast over heads and recipients. Keep unit mass on the readout.
    x=net.embed(c,z)
    b,l,d=x.shape
    bias=torch.zeros(1,1,1,l,device=DEV)
    bias[:,:,:,1:1+c.size(1)]=math.log(64/c.size(1))
    if queries:bias[:,:,:,1+c.size(1):]=math.log(64/z.size(1))
    for a in net.blocks:
        q,k,v=a.qkv(a.ln(x)).reshape(b,l,3,a.h,d//a.h).permute(2,0,3,1,4).unbind()
        att=F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
        x=x+a.out(att.transpose(1,2).reshape(b,l,d))
        x=x+a.ff(x)
    return net.finish(x)
@torch.no_grad()
def main(reps=16):
    data=[]; ctx=[]
    for seed in SEEDS:
        net=load(seed)
        torch.manual_seed(713227)
        for rep in range(reps):
            w=tasks(64)
            a,b=pairs(w,1024); c=torch.cat([a,b],-1)
            cc=c[:,:64]
            for r in [64,128,256,512,1024]:
                x,y=pairs(w,r);z=x+y
                u,v=rot(x/r**.5),rot(y/r**.5)
                t,tr=product(u@v),product(v@u)
                k=r//64
                z0=reducez(z)
                t0=product(rot(reducez(x)/8)@rot(reducez(y)/8))
                p=net(cc,z0);pt=net(swap(cc),z0)
                shuffled=z[:,torch.randperm(r,device=DEV)]
                raw=net(cc,z)
                def err(zhat):return avg(score(net(cc,zhat),t))
                info=dict(seed=seed,rep=rep,r=r)
                data.append(dict(**info,raw=avg(score(raw,t)),coarse=avg(score(p,t)),
                    calibrated=avg(score(balance(net,cc,z,True),t)),
                    swapped=avg(score(pt,t)),counter=avg(score(pt,tr)),
                    coarsetarget=avg(score(p,t0)),coupling=avg(score(t0,t)),
                    shuffle=err(reducez(shuffled)),sample=err(z[:,::k]),mean=err(z0/k**.5),
                    reverse=err(z0.flip(1)), bound=avg(score(t,tr))/4,odd=avg(score(p-pt,t-tr))/4))
                if r==64:
                    for n in [16,32,64,128,256,512,1024]:
                        ct=c[:,:n]; bal=balance(net,ct,z)
                        dup=cc.repeat(1,n//64,1) if n>=64 else None
                        ctx.append(dict(seed=seed,rep=rep,n=n,raw=avg(score(net(ct,z),t)),
                            balanced=avg(score(bal,t)),swapped=avg(score(balance(net,swap(ct),z),t)),
                            duplicate=avg(score(net(dup,z),t)) if n>=64 else -1,
                            invariant=float((balance(net,dup,z)-p).abs().max()) if n>=64 else -1))
            if rep%4==3:print(seed,rep,flush=True)
        save('repair',data);save('context',ctx)
if __name__=='__main__': main()
