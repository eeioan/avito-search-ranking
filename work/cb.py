import pandas as pd, numpy as np, sys
from catboost import CatBoostRanker, Pool
from common import ndcg10
from load import load
mode=sys.argv[1]; loss=sys.argv[2]; it=int(sys.argv[3]); VAL=int(sys.argv[4]) if mode=='val' else -1
df,feats=load(emb='-emb' in sys.argv)
SEED=int(([a[3:] for a in sys.argv if a.startswith('-s=')] or ['0'])[0])
TAG=f'_s{SEED}'+('_emb' if '-emb' in sys.argv else '')
TD=[d for d in range(5) if d!=VAL]
T=df[df.day.isin(TD)&(df.is_test==0)]
T=T[T.groupby('search_id').target.transform('max')>0]
m=CatBoostRanker(loss_function=loss,iterations=it,learning_rate=0.05,depth=8,task_type='GPU',verbose=500,random_seed=SEED,l2_leaf_reg=10)
m.fit(Pool(T[feats],T.target,group_id=T.search_id))
if mode=='val':
    V=df[(df.day==VAL)&(df.is_test==0)]
    res=[]
    for n in range(500,it+1,500):
        res.append((round(ndcg10(V.assign(score=m.predict(V[feats],ntree_end=n))),5),n))
    print(loss,'v=',VAL,res,flush=True)
    V[['search_id','item_id','target']].assign(score=m.predict(V[feats])).to_parquet(f'val_cb_{loss.split(":")[0]}_{VAL}{TAG}.pq')
else:
    X=df[df.is_test==1]
    X[['search_id','item_id']].assign(score=m.predict(X[feats])).to_parquet(f'test_cb_{loss.split(":")[0]}{TAG}.pq')
