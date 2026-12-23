"""Finite orthogonal projections on the added DCT coefficients."""
from common import *
import itertools
def project(fun,h):
    # Each even parity class only requires four sign flips paired with their negatives.
    signs=torch.tensor(list(itertools.product([1.,-1.],repeat=2)),device=h.device,dtype=h.dtype)
    signs=torch.cat([torch.ones_like(signs[:,0:1]),signs],1)
    def even(x):return .5*(fun(x)+fun(-x))
    def pack(x):return torch.stack([even(x*s) for s in signs])
    f=pack(h)
    scalar=f.mean(0)
    cross=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        sign=(signs[:,i]*signs[:,j])[:,None,None,None]
        axes=[0,1,2];axes[i],axes[j]=axes[j],axes[i]
        # Need only antisymmetric part of each two-odd parity.
        cross.append(((f-pack(h[:,:,axes]))*sign).mean(0)/2)
    axial=sum(cross)
    return dict(odd=fun(h)-f[0],axial=axial,symmetric=f[0]-scalar-axial,scalar=scalar)
def pieces(fun,h,hp):
    p=project(fun,h);fp=fun(hp)
    # p['scalar'] contains the common conditional mean.
    return p,fp
def sample(k=16,m=64,r=1024,b=64):
    w=tasks(b);a,d=pairs(w,64);c=torch.cat([a,d],2)
    x,y=pairs(w,r);z=x+y
    M=op(r,m);P=op(m,k)
    u=M@z;low=P@u;lo=P.T@low;h=u-lo
    v=torch.randn_like(h)*math.sqrt(2);hp=v-P.T@(P@v)
    def target(x,y):
        observed=M@(x+y)
        def value(hh):
            dz=M.T@((lo+hh-observed)/2)
            dw=torch.linalg.cross(w.expand_as(dz),dz)
            return endpoint(x+dz-dw,y+dz+dw)
        return value
    return c,lo,h,hp,low,target(x,y),target(*pairs(w,r))
@torch.no_grad()
def main(reps=128):
    sets=models()
    torch.manual_seed(429506)
    data=[]
    for rep in range(reps):
        c,lo,h,hp,low,ta,tb=sample()
        for seed,small,big in sets:
            short=small(c,low);t=ta(h);a=short
            def fun(q):return big(c,lo+q)
            p,fp=pieces(fun,h,hp)
            long=fun(h)
            # Conditional-replica centering for scalar. Cross terms below are unbiased.
            row=stats(a,long,t)
            for key,val in p.items():
                if key=='scalar':
                    var=inner(val-a,long-fp)
                    cov=inner(val-fp,t-a)
                else:
                    var=inner(val,val)
                    cov=inner(val,t-a)
                row['v_'+key]=var;row['c_'+key]=cov
            row.update(graft=risk(a+p['axial'],t),no_axial=risk(long-p['axial'],t),
                      norm_axial=inner(p['axial'],p['axial']))
            data.append(dict(rep=rep,seed=seed,**floats(row)))
        if rep%16==15:print(rep,flush=True);store('sector',data)
if __name__=='__main__':main()
