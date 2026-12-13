import pandas as pd, numpy as np, sys
from common import ndcg10
d=pd.read_parquet(sys.argv[1])
def z(c):
    g=d.groupby('search_id')[c]; return ((d[c]-g.transform('mean'))/(g.transform('std')+1e-9)).fillna(0)
Y=sum(z(c) for c in ['y0','y1','y2'])/3
for c in ['y0','y1','y2','q0']: print(c, round(ndcg10(d.assign(score=d[c])),5))
print('yeti bag', round(ndcg10(d.assign(score=Y)),5))
for w in [0.15,0.25,0.35]: print('bag+qsm',w, round(ndcg10(d.assign(score=(1-w)*Y+w*z('q0'))),5))
