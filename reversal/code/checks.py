"""Validate record counts, algebraic identities, forecasts and training pairing."""
from plots import *
import json
def main():
    for f,reps,n in [('split',128,6),('sector',128,6),('pair',128,6),('target',128,1),('area',128,6),
                     ('holdout',128,6),('remove',64,6),('ablate',256,6),('bands',256,66),('sweep',64,5)]:
        d=read(f)
        assert d.rep.nunique()==reps and (d.groupby('rep').size()==n).all(),f
        assert np.isfinite(d.to_numpy()).all(),f
        fields=[key for key in ('rep','seed','j','k') if key in d.columns]
        assert not d.duplicated(fields).any()
    for seed in seeds:
        a,b=[json.loads((ROOT/'results'/f'curve{seed}_{m}.json').read_text()) for m in [16,64]]
        assert len(a)==len(b)==48 and all(i[2]==j[2] for i,j in zip(a,b))
        d=read(f'long{seed}')
        assert (d.groupby('step').size()==64).all() and len(d)==256
        assert np.allclose(d.gap,d.high+d.low,atol=1e-6)
    d=read('target')
    assert np.allclose(d.filter(like='target_').sum(axis=1),d.D,atol=1e-6)
    d=read('pair')
    assert np.allclose(d.gap,d.low+d.high,atol=1.e-6)
    assert np.allclose(d.high,d.V-2*d.C,atol=1.e-6)
    assert np.allclose(d.newgap,d.gap+d.v+2*(d.J-d.c),atol=1.e-6)
    d=read('area')
    assert np.allclose(d.b_plus+d.b_minus,2*(d.long+d.v),atol=1.e-6)
    f=read('prediction_check')
    assert len(f)==54
    for seed in seeds:
        q=read('pair').query('seed==@seed').mean()
        v=f[f.seed==seed]
        assert np.allclose(v.pred_gap,q.gap+2*(q.J-q.c)*v.strength+q.v*v.strength**2)
    out={}
    for name in ['pair','area','sector','target','holdout','ablate']:
        d=read(name)
        if name=='ablate':
            for key in ['removed','odd_removed','sym_removed']:
                d[key+'_gap']=d[key]-d.short
        y=d.groupby('rep').mean().drop(columns='seed',errors='ignore')
        out[name]=dict(mean=y.mean().to_dict(),sem=y.sem().to_dict())
    out['hits']=int(f.hit.sum())
    (ROOT/'results'/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print('Tables, projection sums, paired training and transfer quadratics checked.')
if __name__=='__main__':main()
