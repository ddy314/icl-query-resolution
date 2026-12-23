"""Freeze an output-space coefficient without labels, then test on fresh paths."""
import csv
from area import transported, estimate
from continue_train import SIX, retrieve
from remove import axial_forward
from common import OUT, batch, op, basis, torch, inner, risk, store, floats

def coefficients():
    rows=[]
    for seed in SIX:
        with (OUT/f'long{seed}.csv').open() as stream:
            fit=[r for r in csv.DictReader(stream) if int(r['step'])==9600]
        assert len(fit)==64
        # J and v are computed from two band draws. No target enters either.
        eta=sum(float(r['J']) for r in fit)/sum(float(r['v']) for r in fit)
        rows.append(dict(seed=seed,eta=eta))
    store('direction_fit',rows)
    return {row['seed']:row['eta'] for row in rows}

@torch.no_grad()
def run():
    eta=coefficients()
    nets=[(s,retrieve(s,16,9600),retrieve(s,64,9600)) for s in SIX]
    torch.manual_seed(7842319)
    P=op(64,16)
    M=basis(1024,64,'cosine').T/(2**.5)
    Q=basis(64,64,'cosine')*(2**.5)
    rows=[]
    for rep in range(256):
        c,z,t,_,_=batch(64,64,1024)
        xi=M@z
        x=Q@xi
        low=P@x
        lo=P.T@low
        A=transported(xi,estimate(c))
        for seed,f,g in nets:
            a=f(c,low)
            b,ax,_,_=axial_forward(g,c,lo,x-lo)
            u=eta[seed]*A
            residual=ax-u
            short=risk(a,t)
            stats=dict(short=short,fine=risk(b,t),gap=risk(b,t)-short,
                       no_area=risk(b-u,t)-short,no_rest=risk(b-residual,t)-short,
                       no_both=risk(b-ax,t)-short,transfer=risk(a+u,t)-short,
                       total=inner(ax,ax),unexplained=inner(residual,residual),
                       component=inner(u,u),overlap=inner(ax,u),v=inner(A,A),
                       slope=2*inner(A,b-t))
            rows.append(dict(rep=rep,seed=seed,**floats(stats)))
        if rep%64==63:
            store('direction',rows)
            print(rep,flush=True)

if __name__=='__main__':
    run()
