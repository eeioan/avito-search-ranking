import pandas as pd, numpy as np, sys, itertools
from common import ndcg10
v=int(sys.argv[1]); names=sys.argv[2:]
base=None; Z={}
for n in names:
    d=pd.read_parquet(f'v2/val_{n}_{v}.pq')
    if base is None: base=d[['search_id','item_id','target']]
    d=base.merge(d[['search_id','item_id','score']],on=['search_id','item_id'])
    g=d.groupby('search_id').score
    Z[n]=((d.score-g.transform('mean'))/(g.transform('std')+1e-9)).fillna(0).values
    print(n, round(ndcg10(d),5))
for r in range(2,len(names)+1):
    for c in itertools.combinations(names,r):
        print(c, round(ndcg10(base.assign(score=sum(Z[x] for x in c))),5))
