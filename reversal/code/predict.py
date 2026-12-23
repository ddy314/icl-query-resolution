"""Estimate crossover using paired statistics and freeze before the final test."""
from pathlib import Path
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parents[1]/'results'
def roots(a,b,c):
    x=np.roots([a,b,c])
    if not np.isreal(x).all():return np.nan,np.nan
    return tuple(np.sort(x))
def forecast():
    d=pd.read_csv(OUT/'pair.csv')
    models=d.groupby('seed').mean()
    rows=[]
    for seed,x in models.iterrows():
        a=x.v;b=2*(x.J-x.c);c=x.gap
        l,h=roots(a,b,c)
        for z in np.arange(9)/4:
            rows.append(dict(seed=seed,strength=z,lower=l,upper=h,pred_gap=a*z*z+b*z+c))
    p=pd.DataFrame(rows)
    p.to_csv(OUT/'forecast.csv',index=False)
    return p
def report():
    p=pd.read_csv(OUT/'forecast.csv')
    d=pd.read_csv(OUT/'holdout.csv')
    r=[]
    for seed,v in d.groupby('seed'):
        y=v.mean()
        l,h=roots(y.v,y.slope,y.gap)
        for z in np.arange(9)/4:
            f=v.gap+z*v.slope+z*z*v.v
            r.append(dict(seed=seed,strength=z,test_lo=l,test_hi=h,measured=f.mean(),se=f.sem()))
    q=p.merge(pd.DataFrame(r),validate='one_to_one')
    q['hit']=q.measured*q.pred_gap>0
    q.to_csv(OUT/'prediction_check.csv',index=False)
    print(q.groupby('seed')[['lower','upper','test_lo','test_hi','hit']].mean())
    print(q.hit.sum(),len(q));print(q[~q.hit])
if __name__=='__main__':
    import sys
    if '--forecast' in sys.argv:forecast()
    else:report()
