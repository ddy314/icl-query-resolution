"""Ablate the alternating response in the continued models with independent inputs."""
from continue_train import *
from sector import project
from itertools import product as cartesian
def axial_forward(net,c,lo,h):
    # Vectorize just the 4 even sign evaluations and their negatives per permutation.
    signs=torch.tensor(list(cartesian([1.,-1.],repeat=3)),device=h.device)
    def parts(order):
        q=lo[None]+signs[:,None,None,:]*h[None,:,:,order]
        state=net(c.repeat(8,1,1),q.flatten(0,1))
        return state.reshape(8,len(h),3,3)
    base=parts([0,1,2]);ax=0.
    for i,j in [(0,1),(0,2),(1,2)]:
        order=[0,1,2];order[i],order[j]=order[j],order[i]
        scale=(signs[:,i]*signs[:,j])[:,None,None,None]
        ax+=((base-parts(order))*scale).mean(0)/2
    return base[0],ax,(base[0]-base[7])/2,(base[0]+base[7])/2-base.mean(0)-ax
@torch.no_grad()
def main(extra=False):
    torch.manual_seed(96205624 if extra else 8297451)
    nets=[(s,retrieve(s,16,9600),retrieve(s,64,9600)) for s in SIX]
    r=1024;A,B=op(r,64),op(64,16)
    data=[]
    for rep in range(256 if extra else 64):
        c,z,t,_,w=batch(64,64,r)
        q=A@z;l=B@q;lo=B.T@l;h=q-lo
        for seed,f,g in nets:
            a=f(c,l);b,ax,odd,sym=axial_forward(g,c,lo,h)
            if rep==0:
                check=project(lambda hh:g(c,lo+hh),h)['axial']
                assert (ax-check).abs().max()<2e-5
            # Removing, reversing and sign-preserving amplification. Only one stream changes.
            data.append(dict(rep=rep,seed=seed,**floats(dict(**stats(a,b,t),removed=risk(b-ax,t),
                         inverted=risk(b-2*ax,t),plus=risk(b+ax,t),graft=risk(a+ax,t),
                         v=inner(ax,ax),c=inner(ax,t-a),odd_removed=risk(b-odd,t),sym_removed=risk(b-sym,t)))))
            if not extra:
                del data[-1]['odd_removed'],data[-1]['sym_removed']
        if rep%16==15:print(rep,flush=True)
    store('ablate' if extra else 'remove',data)
if __name__=='__main__':main('--extra' in sys.argv)
