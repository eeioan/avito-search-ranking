import pandas as pd, numpy as np, itertools
from common import ndcg10
def rk(d): return d.groupby('search_id').score.rank(pct=True)
for v in [3,4]:
    P={'yeti':f'val_cb_YetiRank_{v}.pq','yeti_emb':f'val_cb_YetiRank_{v}_emb.pq','qsm':f'val_cb_QuerySoftMax_{v}.pq','lgb':f'val_lgb_{v}.pq'}
    base=pd.read_parquet(P['yeti'])[['search_id','item_id','target']]
    R={}
    for k,f in P.items():
        d=pd.read_parquet(f); d=base.merge(d[['search_id','item_id','score']],on=['search_id','item_id'])
        R[k]=rk(d).values; print(v,k,round(ndcg10(d),5))
    for combo,w in [(('yeti','yeti_emb'),(1,1)),(('yeti','lgb'),(1,1)),(('yeti','qsm'),(1,1)),(('yeti','yeti_emb','qsm','lgb'),(1,1,1,1)),(('yeti','yeti_emb','qsm','lgb'),(2,2,1,1)),(('yeti','yeti_emb','lgb'),(1,1,1))]:
        s=sum(wi*R[c] for c,wi in zip(combo,w))
        print(v,combo,w,round(ndcg10(base.assign(score=s)),5))
