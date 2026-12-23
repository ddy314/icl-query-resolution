"""Paired finite-budget controls at the training and transfer horizons."""
from remove import axial_forward
from continue_train import SIX, retrieve
from common import batch, op, torch, swap, risk, inner, store, floats

def equal_steps(vectors):
    """Shorten every intervention to the smallest of the three norms per episode."""
    norms = torch.stack([x.norm(dim=(-2, -1), keepdim=True) for x in vectors])
    radius = norms.amin(0)
    shifts = [x * (radius / n.clamp_min(1e-20)) for x, n in zip(vectors, norms)]
    mismatch = torch.stack([(x.norm(dim=(-2, -1), keepdim=True) - radius).abs().amax()
                            for x in shifts]).amax()
    return shifts, mismatch

@torch.no_grad()
def run():
    networks = [(s, retrieve(s,16,9600), retrieve(s,64,9600)) for s in SIX]
    rows = []
    for r in (256, 1024):
        torch.manual_seed(1223400 + r)
        M, P = op(r,64), op(64,16)
        for rep in range(128):
            c, z, t, twin, _ = batch(64,64,r,twin=True)
            x = M @ z
            low = P @ x
            lo = P.T @ low
            for seed, short, fine in networks:
                a = short(c,low)
                b, ax, odd, sym = axial_forward(fine,c,lo,x-lo)
                [da,do,ds], err = equal_steps([ax,odd,sym])
                donor = fine(swap(c),x)
                info = dict(short=risk(a,t),fine=risk(b,t),removed=risk(b-ax,t),
                            alt=risk(b-da,t),odd=risk(b-do,t),sym=risk(b-ds,t),
                            size=inner(da,da),maxerr=err,wrong=risk(donor,t),
                            twin=risk(donor,twin),unrelated=risk(fine(c.roll(1,0),x),t))
                rows.append(dict(r=r,rep=rep,seed=seed,**floats(info)))
            if rep%32==31:
                print(r,rep,flush=True)
                store('matched',rows)
if __name__=='__main__':run()
