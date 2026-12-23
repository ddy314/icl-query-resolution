"""Shared inputs from the previous study. All new outputs live here."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parent/'attention'/'code'))
from adapt import *
OUT=HERE/'results'
WEIGHTS=HERE/'weights'
SIX=[61,103,251,419,701,953]
def store(name,rows):
    with (OUT/(name+'.csv')).open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
def op(r,m):return operator(r,m,'cosine')
def inner(a,b):return ((a*b).sum((-1,-2))/3).mean()
def risk(a,b):return inner(a-b,a-b)
def stats(a,b,t):
    return dict(short=risk(a,t),long=risk(b,t),gap=risk(b,t)-risk(a,t))
def floats(d):return {k:float(v) for k,v in d.items()}
def models():return [(s,load(s,'cosine16'),load(s,'cosine64')) for s in SIX]
