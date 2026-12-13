import pandas as pd, numpy as np, time, sys
from catboost import CatBoostRanker, Pool
from load2 import load2
IT=int(sys.argv[1]) if len(sys.argv)>1 else 2000
df,feats=load2(ridge=False)
lab=df.is_test.values==0; day=df.day.values
cache={}
def fit_pred(train_days, pred_mask):
    key=tuple(sorted(train_days))
    if key not in cache:
        t0=time.time()
        T=df[np.isin(day,train_days)&lab]; T=T[T.groupby('search_id').target.transform('max')>0]
        gw=T.day.map({3:1.3,4:2.0}).fillna(1.0).values
        m=CatBoostRanker(loss_function='YetiRank',iterations=IT,learning_rate=0.08,depth=8,task_type='GPU',verbose=0,random_seed=0,l2_leaf_reg=10)
        m.fit(Pool(T[feats],T.target,group_id=T.search_id,group_weight=gw)); cache[key]=m
        print('fit',key,round(time.time()-t0),flush=True)
    return cache[key].predict(df.loc[pred_mask,feats])
out={}
for scheme,outer in [('v4',4),('v3',3),('test',None)]:
    s1=np.full(len(df),np.nan,np.float32)
    TD=[d for d in range(5) if d!=outer]
    for d in TD:
        m=(day==d)&lab; s1[m]=fit_pred([x for x in TD if x!=d],m)
    m=(day==outer)&lab if outer is not None else ~lab
    s1[m]=fit_pred(TD,m)
    out['s1_'+scheme]=s1
    pd.DataFrame(out).to_parquet('oof_s1.pq'); print('scheme done',scheme,flush=True)
