import pandas as pd, numpy as np, sys, time
from common import ndcg10
from load2 import load2
A=sys.argv; mode=A[1]; kind=A[2]; it=int(A[3]); VAL=int(A[4]) if mode=='val' else -1
opt=lambda k,d: ([a.split('=',1)[1] for a in A if a.startswith(k+'=')] or [d])[0]
SEED=int(opt('-s',0)); DW=opt('-dw','1')=='1'; TAG=opt('-tag',kind)
df,feats=load2(emb=opt('-emb','1')=='1',ridge=opt('-ridge','1')=='1',f2=opt('-f2','1')=='1',f3=opt('-f3','0')=='1')
for x in opt('-x','').split(','):
    if x: feats=[f for f in feats if not f.startswith(x)]
print('n feats',len(feats),flush=True)
TD=[d for d in range(5) if d!=VAL]
T=df[df.day.isin(TD)&(df.is_test==0)]
haspos=T.groupby('search_id').target.transform('max')>0
dw=T.day.map({3:1.3,4:float(opt('-w4',2.0))}).fillna(1.0).values if DW else np.ones(len(T))
V=df[(df.day==VAL)&(df.is_test==0)] if mode=='val' else df[df.is_test==1]
t0=time.time()
if kind in ('YetiRank','QuerySoftMax','YetiRankPairwise'):
    from catboost import CatBoostRanker, Pool
    Tp=T[haspos.values]; w=dw[haspos.values]
    gw=pd.Series(w,index=Tp.index).groupby(Tp.search_id.values).transform('first').values
    m=CatBoostRanker(loss_function=kind,iterations=it,learning_rate=float(opt('-lr',0.05)),depth=int(opt('-d',8)),task_type='GPU',verbose=0,random_seed=SEED,l2_leaf_reg=10)
    m.fit(Pool(Tp[feats],Tp.target,group_id=Tp.search_id,group_weight=gw))
    pred=lambda X,n=None: m.predict(X,ntree_end=n or 0)
elif kind in ('Logloss','MultiClass'):
    from catboost import CatBoostClassifier
    y=(T.target>0).astype(int).values if kind=='Logloss' else T.target.map({0:0,1:1,3:2}).values
    w=dw*np.where(T.target.values==3,3.0,1.0) if kind=='Logloss' else dw
    m=CatBoostClassifier(loss_function=kind,iterations=it,learning_rate=float(opt('-lr',0.08)),depth=int(opt('-d',8)),task_type='GPU',verbose=0,random_seed=SEED,l2_leaf_reg=10)
    m.fit(T[feats],y,sample_weight=w)
    if kind=='Logloss': pred=lambda X,n=None: m.predict(X,prediction_type='RawFormulaVal',ntree_end=n or 0)
    else:
        def pred(X,n=None):
            P=m.predict_proba(X,ntree_end=n or 0); return np.log(P[:,1]+3*P[:,2]+1e-9)
elif kind in ('xendcg','lambdarank'):
    import lightgbm as lgb
    Tp=T[haspos.values]; w=dw[haspos.values]
    d=lgb.Dataset(Tp[feats],Tp.target,group=Tp.groupby('search_id',sort=False).size().values,weight=w)
    p=dict(objective='rank_xendcg' if kind=='xendcg' else 'lambdarank',lambdarank_truncation_level=20,label_gain=[0,1,2,3],learning_rate=float(opt('-lr',0.03)),num_leaves=int(opt('-nl',63)),min_data_in_leaf=int(opt('-mdl',200)),feature_fraction=float(opt('-ff',0.6)),
           bagging_fraction=0.8,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=8,seed=SEED)
    m=lgb.train(p,d,it); pred=lambda X,n=None: m.predict(X,num_iteration=n)
print('fit',round(time.time()-t0),'s',flush=True)
if mode=='val':
    res=[]
    for n in range(it//6,it+1,it//6):
        res.append((round(ndcg10(V.assign(score=pred(V[feats],n))),5),n))
    print(TAG,'v=',VAL,res,flush=True)
    V[['search_id','item_id','target']].assign(score=pred(V[feats])).to_parquet(f'v2/val_{TAG}_{VAL}.pq')
else:
    V[['search_id','item_id']].assign(score=pred(V[feats])).to_parquet(f'v2/test_{TAG}_s{SEED}.pq')
    print('saved',TAG)
