"""Load once, run many configs. Config = dict(name, days(train), w(dict day->weight), loss, it, lr, depth, extra params, feats filter)."""
import pandas as pd, numpy as np, sys, time, json, importlib
from catboost import CatBoostRanker, Pool
from common import ndcg10
from load2 import load2
VAL=int(sys.argv[1]); cfgmod=sys.argv[2]
C=importlib.import_module(cfgmod)
df,feats=load2(ridge=False,f3=getattr(C,'F3',False),f4=getattr(C,'F4',False),f5=getattr(C,'F5',False),f6=getattr(C,'F6',False),f7=getattr(C,'F7',False),ce=getattr(C,'CE',False),f8=getattr(C,'F8',False),f9=getattr(C,'F9',False))
if hasattr(C,'prep'): df,feats=C.prep(df,feats)
lab=df.is_test.values==0; day=df.day.values
V=df[(day==VAL)&lab]
res={}
for c in C.CFGS:
    t0=time.time()
    days=[d for d in c.get('days',range(5)) if d!=VAL]
    T=df[np.isin(day,days)&lab]
    if c.get('pos_only',True): T=T[T.groupby('search_id').target.transform('max')>0]
    w=T.day.map(c.get('w',{3:1.3,4:2.0})).fillna(1.0).values
    F=[f for f in feats if not any(f.startswith(x) for x in c.get('drop',[]))]+c.get('add',[])
    m=CatBoostRanker(loss_function=c.get('loss','YetiRank'),iterations=c.get('it',4000),learning_rate=c.get('lr',0.05),depth=c.get('depth',8),
                     task_type=c.get('task','GPU'),verbose=0,random_seed=c.get('seed',0),l2_leaf_reg=c.get('l2',10),**c.get('kw',{}))
    m.fit(Pool(T[F],T.target,group_id=T.search_id,group_weight=w))
    it=m.tree_count_
    sc=[(n,round(ndcg10(V.assign(score=m.predict(V[F],ntree_end=n))),5)) for n in [it//2,3*it//4,it]]
    p=m.predict(V[F]); res[c['name']]=p
    if c.get('imp'):
        fi=pd.Series(m.get_feature_importance(type='PredictionValuesChange'),F).sort_values(ascending=False); print(fi.head(25).round(2).to_dict(),flush=True)
    print(c['name'],'v=',VAL,sc,f'{round(time.time()-t0)}s',flush=True)
    pd.DataFrame(res,index=V.index).assign(search_id=V.search_id.values,item_id=V.item_id.values,target=V.target.values).to_parquet(f'v2/exp_{cfgmod}_{VAL}.pq')
