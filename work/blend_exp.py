import pandas as pd, numpy as np, sys
from common import ndcg10
f=sys.argv[1]; a,b=sys.argv[2],sys.argv[3]
d=pd.read_parquet(f)
def z(c):
    g=d.groupby('search_id')[c]; return ((d[c]-g.transform('mean'))/(g.transform('std')+1e-9)).fillna(0)
for w in [0,0.3,0.5,0.7,1]:
    print(w, round(ndcg10(d.assign(score=(1-w)*z(a)+w*z(b))),5))
