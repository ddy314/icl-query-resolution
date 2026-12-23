"""Split-sample decoding and counterfactual activation patching."""
from evaluate import *

@torch.no_grad()
def collect(net,n,r,batches=32):
    W=[]; features=[]
    for _ in range(batches):
        c,z,y,yr,w=batch(64,n,r,twin=True)
        x=net.embed(c,z)
        W.append(w)
        slots=[]
        for j in range(5):
            slots.append(torch.stack([x[:,0],x[:,1:n+1].mean(1),x[:,n+1:].mean(1)],1))
            if j<4:x=net.blocks[j](x)
        features.append(torch.stack(slots,1))
    return torch.cat(features),torch.cat(W)
@torch.no_grad()
def probe(seed,n=64,r=64):
    torch.manual_seed(99031)
    net=load(seed)
    H,W=collect(net,n,r,64)
    test,wtest=collect(net,n,r,16)
    rows=[]
    subspaces={}
    for layer in range(5):
        for k,label in enumerate(['read','demo','query']):
            h=H[:,layer,k].double(); mean=h.mean(0)
            x=h-mean; w=W.double()-W.double().mean(0)
            gram=x.T@x
            if gram.trace()<1.e-6:continue
            coef=torch.linalg.solve(gram+1e-4*gram.trace()/64*torch.eye(64,device=DEV),x.T@w)
            pred=(test[:,layer,k].double()-mean)@coef+W.double().mean(0)
            r2=1-(pred-wtest).square().sum()/wtest.square().sum()
            basis=torch.linalg.qr(x.T@w,mode='reduced').Q.float()
            control=torch.linalg.qr(torch.randn(64,3,device=DEV),mode='reduced').Q
            subspaces[layer,k]=(basis,control)
            rows.append(dict(seed=seed,layer=layer,stream=label,r2=float(r2)))
    # Neither signs nor projection directions use these new episodes.
    patches=[]
    for rep in range(16):
        c,z,y,yr,w=batch(64,n,r,twin=True)
        a=net.embed(c,z)
        b=net.embed(swap(c),z)
        p=net.finish(net.run(a)); twin=net.finish(net.run(b))
        for layer in range(1,5):
            a=net.blocks[layer-1](a);b=net.blocks[layer-1](b)
            for k,(label,slice_) in enumerate([('read',slice(0,1)),('demo',slice(1,n+1)),('query',slice(n+1,None))]):
                if (layer,k) not in subspaces:continue
                if layer==4 and k>0:continue
                basis,control=subspaces[layer,k]
                d=b[:,slice_]-a[:,slice_]
                target=(d@basis)@basis.T
                orth=d-target
                random=(d@control)@control.T
                # Random projection and equal-norm random direction control.
                eq=random*target.norm(dim=-1,keepdim=True)/random.norm(dim=-1,keepdim=True).clamp(min=1e-7)
                for name,update in [('all',d),('task3',target),('orth',orth),('random3',random),('norm_control',eq)]:
                    v=a.clone();v[:,slice_]+=update
                    b1=net.finish(net.run(v,layer))
                    patches.append(dict(rep=rep,seed=seed,layer=layer,stream=label,method=name,
                        before=avg(score(p,yr)),donor=avg(score(twin,yr)),after=avg(score(b1,yr)),
                        reference=avg(score(p,twin)),remaining=avg(score(b1,twin)),original=avg(score(b1,y)),
                        movement=avg(score(b1,p))))
    return rows,patches
if __name__=='__main__':
    dec=[];patch=[]
    for seed in SEEDS:
        a,b=probe(seed)
        dec+=a;patch+=b
        print(seed,flush=True)
    save('linear',dec);save('patch',patch)
