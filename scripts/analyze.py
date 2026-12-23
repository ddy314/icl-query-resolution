"""Rebuild study tables and paired simultaneous intervals from batch summaries."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'reversal'/'results'
TABLES = ROOT/'artifacts'/'tables'
SEEDS = [61,103,251,419,701,953]

def read(name):
    return pd.read_csv(BASE/(name+'.csv'))

def main():
    TABLES.mkdir(exist_ok=True,parents=True)
    d=read('matched')
    assert not d.duplicated(['r','seed','rep']).any()
    assert len(d)==2*128*6 and np.isfinite(d.to_numpy()).all()
    assert d.maxerr.max()<1e-6
    rows=[]
    for (r,s),group in d.groupby(['r','seed']):
        assert len(group)==128 and s in SEEDS and r in [256,1024]
        for control in ('odd','sym'):
            diff=group.alt-group[control]
            crit=t.ppf(1-.05/(2*24),len(diff)-1)
            mu,se=diff.mean(),diff.sem()
            rows.append(dict(r=r,seed=s,contrast='alternating minus '+control,
                 excess=mu,se=se,lower=mu-crit*se,upper=mu+crit*se))
    ci=pd.DataFrame(rows)
    ci.to_csv(TABLES/'matched-intervals.csv',index=False)
    print('Family of 24 paired contrasts, smallest lower endpoint:',ci.lower.min())
    d.groupby(['r','seed']).mean().drop(columns='rep').to_csv(TABLES/'matched-means.csv')
    one=read('direction')
    assert len(one)==256*len(SEEDS) and set(one.seed)==set(SEEDS)
    assert not one.duplicated(['seed','rep']).any()
    fit=read('direction_fit').set_index('seed')
    means=one.groupby('seed').mean()
    errors=one.groupby('seed').sem()
    report=fit.copy()
    for key in ('gap','no_area','no_rest','no_both','transfer'):
        report[key]=means[key]
        report[key+'_se']=errors[key]
    report['explained']=1-means.unexplained/means.total
    # Delta-method standard error of one minus a ratio of paired means.
    def ratio_se(group):
        den=group.total.mean()
        ratio=group.unexplained.mean()/den
        return (group.unexplained-ratio*group.total).sem()/den
    report['explained_se']=pd.Series({s:ratio_se(g) for s,g in one.groupby('seed')})
    report.to_csv(TABLES/'direction.csv')
    parts=[]
    for name in ('pair','area','holdout','ablate','sector','matched'):
        frame=read(name)
        if name=='matched':frame=frame[frame.r==1024].drop(columns='r')
        if name=='ablate':
            for k in ('removed','odd_removed','sym_removed'):frame[k+'_gap']=frame[k]-frame.short
        if name=='holdout':frame['adjusted_gap']=frame.adjusted-frame.short
        for s in SEEDS+['mean']:
            if s=='mean':tst=frame.groupby('rep').mean()
            else:tst=frame[frame.seed==s].set_index('rep')
            for k in tst.columns.drop('seed'):
                parts.append(dict(experiment=name,seed=s,metric=k,value=tst[k].mean(),se=tst[k].sem()))
    pd.DataFrame(parts).to_csv(TABLES/'paired-summary.csv',index=False)
    run=pd.concat([read('long'+str(s)) for s in SEEDS])
    run.groupby(['step','seed']).mean().drop(columns='rep').to_csv(TABLES/'continuation.csv')
    s=read('sweep').groupby('k').mean()
    s['fraction']=(2*s.feasible_c-s.feasible_v)/s.D
    s.drop(columns='rep').to_csv(TABLES/'band-gain.csv')
    assert np.allclose(read('pair').low+read('pair').high,read('pair').gap,atol=1e-6)
    # Nested label edits on identical observations.
    assert np.allclose(read('holdout').adjusted,read('holdout').long+
                       read('holdout').slope+read('holdout').v,atol=2e-6)
    print('Fine, context exchanged, paired target:',d[d.r==1024][['fine','wrong','twin']].mean().values)
    print('Matched differences:',ci.groupby('contrast').excess.mean().to_dict())

if __name__=='__main__':main()
