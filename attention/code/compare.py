"""Paired differences and conditional Monte Carlo standard errors for the confirmation."""
from checks import *
def compare():
    d=read('confirm')
    d['arm']=d.method+d.m.astype(str)
    q=d.pivot(index=['seed','rep'],columns='arm',values='risk')
    q['representation']=q.bins16-q.cosine16
    q['budget']=q.cosine64-q.cosine16
    byrep=q.groupby('rep').mean()
    out=q.groupby('seed').mean()
    out.loc['mean']=byrep.mean()
    out.loc['conditional_se']=byrep.sem()
    out.to_csv(OUT/'confirm_report.csv')
    print(out.round(6).to_string())
if __name__=='__main__':compare()
