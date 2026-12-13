import pandas as pd, numpy as np, sys, time, importlib
from catboost import CatBoostRanker, Pool
from load2 import load2
C=importlib.import_module(sys.argv[1]); OUT=sys.argv[2]
df,feats=load2(ridge=False,f3=getattr(C,'F3',False),f4=getattr(C,'F4',False),f5=getattr(C,'F5',False),f6=getattr(C,'F6',False),f7=getattr(C,'F7',False),ce=getattr(C,'CE',False),f8=getattr(C,'F8',False),f9=getattr(C,'F9',False))
if hasattr(C,'prep'): df,feats=C.prep(df,feats)
lab=df.is_test.values==0
T=df[lab]; T=T[T.groupby('search_id').target.transform('max')>0]
w=T.day.map({3:1.3,4:2.0}).fillna(1.0).values
X=df[~lab]; res={}
for c in C.FINAL:
    t0=time.time()
    F=[f for f in feats if not any(f.startswith(x) for x in c.get('drop',[]))]
    m=CatBoostRanker(loss_function=c.get('loss','YetiRank'),iterations=c.get('it',4000),learning_rate=c.get('lr',0.05),depth=c.get('depth',8),
                     task_type='GPU',verbose=0,random_seed=c.get('seed',0),l2_leaf_reg=10)
    m.fit(Pool(T[F],T.target,group_id=T.search_id,group_weight=w))
    res[c['name']]=m.predict(X[F]); print(c['name'],round(time.time()-t0),'s',len(F),'feats',flush=True)
    pd.DataFrame(res).assign(search_id=X.search_id.values,item_id=X.item_id.values).to_parquet(OUT)
