"""Fixed quadratic readout of the newly measured DCT band."""
from common import *
from functools import lru_cache
@lru_cache(None)
def operators(k,m,B,device=DEV,dtype=torch.float32):
    # Limit coefficient rounding when integrating differences of trigonometric terms.
    p=torch.arange(m,device=device,dtype=torch.float64)
    mid=(torch.arange(B,device=device,dtype=p.dtype)+.5)/B
    low=2*torch.cos(math.pi*mid[:,None]*p[None,:k])*torch.sinc(p[:k]/(2*B))/B
    low[:,0]/=math.sqrt(2)
    z=p[k:]
    def integral(t):
        return torch.sin(math.pi*mid[:,None,None]*t)*torch.sinc(t/(2*B))/B
    kernel=(integral(z[:,None]+z)+integral(z[:,None]-z))/(math.pi*z[:,None])
    return low.to(dtype),kernel.to(dtype)
def estimate(c):
    u=torch.linalg.cross(c[:,:,:3],c[:,:,3:]).mean(1)/2
    return u*torch.clamp(.8/u.norm(dim=-1,keepdim=True),max=1.)
def prefix(p):
    # Inclusive prefix products, preserving chronological order.
    j=1
    while j<p.size(1):
        p=torch.cat([p[:,:j],p[:,:-j]@p[:,j:]],dim=1)
        j*=2
    return p
def transported(x,w,k=16,B=None,details=False):
    # x[b,p,a] are standard Gaussian DCT coordinates.
    m=x.size(1);B=B or min(2*k,math.ceil(16*k**(1/3)))
    low,M=operators(k,m,B,x.device,x.dtype)
    h=x[:,k:]
    # Sum over p,q of the integrated primitive-times-velocity cross product.
    form=(h.transpose(1,2)[:,None]@(M@h[:,None]))
    area=torch.stack([form[:,:,1,2]-form[:,:,2,1],form[:,:,2,0]-form[:,:,0,2],
                      form[:,:,0,1]-form[:,:,1,0]],2)
    increments=low@x[:,:k]+w[:,None]/B
    half=rot(increments*.5)
    full=half@half
    left=prefix(full)
    total=left[:,-1]
    mid=left@half.transpose(-1,-2)
    def apply(A):
        return skew((mid@A[...,None]).sum(1).squeeze(-1))@total
    delta=apply(area)
    if not details:return delta
    return delta,skew(area.sum(1)),apply(area.flip(1)),total

@torch.no_grad()
def check(reps=128):
    sets=models(); torch.manual_seed(516203)
    k,m,r=16,64,1024
    Q=basis(r,m,'cosine').T/math.sqrt(2)
    Uk=basis(k,k,'cosine')*math.sqrt(2);Um=basis(m,m,'cosine')*math.sqrt(2)
    rows=[]
    for rep in range(reps):
        c,z,t,_,w=batch(64,64,r)
        x=Q@z;s=Uk@x[:,:k];q=Um@x
        d,plain,back,base=transported(x,estimate(c),k,details=True)
        for seed,f,g in sets:
            a=f(c,s);b=g(c,q)
            info=stats(a,b,t)
            info.update(a_plus=risk(a+d,t),b_plus=risk(b+d,t),b_minus=risk(b-d,t),
                  a_minus=risk(a-d,t),plain=risk(b+plain,t),reverse=risk(b+back,t),
                  random=risk(b+d.roll(1,0),t),v=inner(d,d),cov=inner(d,t),
                  orth=inner(d,a),learned=inner(d,b-a),base=risk(base,t),
                  base_plus=risk(base+d,t))
            rows.append(dict(seed=seed,rep=rep,**floats(info)))
        if rep%32==31:print(rep,flush=True);store('area',rows)
if __name__=='__main__':check()
