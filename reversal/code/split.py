"""Conditional replacement and parity, preserving both input laws."""
from common import *
@torch.no_grad()
def main(reps=128):
    sets=models()
    r=1024
    A,B=op(r,64),op(64,16)
    torch.manual_seed(327651)
    rows=[]
    for rep in range(reps):
        c,z,t,_,w=batch(64,64,r)
        x=A@z;y=B@x; lo=B.T@y; h=x-lo
        g=torch.randn_like(x)*math.sqrt(2); g=g-B.T@(B@g)
        for seed,small,big in sets:
            a,b=small(c,y),big(c,x)
            bp,bm,bpm=big(c,lo+g),big(c,lo-h),big(c,lo-g)
            even=(b+bm)/2;odd=(b-bm)/2
            evenp=(bp+bpm)/2
            u=even-a;up=evenp-a
            oe=inner(odd,odd);oc=inner(odd,t-a)
            ev=risk(even,evenp)/2; ec=inner(even-evenp,t-a)
            L=inner(u,up)+2*inner(up,a-t)
            v=stats(a,b,t)
            vals=dict(**v,low=L,ve=ev,ce=ec,vo=oe,co=oc,high=ev-2*ec+oe-2*oc,
                replace=risk(bp,t),reflected=risk(bm,t),even=risk(even,t),lowvar=inner(u,up),
                avg2=risk((b+bp)/2,t),zero=risk(big(c,lo),t),noise=risk(b,bp)/2,
                plus_odd=risk(a+odd,t),plus_even=risk(a+even-evenp,t),delta=risk(a,b))
            rows.append(dict(rep=rep,seed=seed,**floats(vals)))
        if rep%16==15:print(rep,flush=True);store('split',rows)
if __name__=='__main__':main()
