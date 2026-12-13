import pandas as pd, numpy as np, sys, time
from catboost import CatBoostRanker, Pool
from common import ndcg10
from load2 import load2
A=sys.argv; mode=A[1]; IT=int(A[2]); outer=int(A[3]) if mode=='val' else None
opt=lambda k,d: ([a.split('=',1)[1] for a in A if a.startswith(k+'=')] or [d])[0]
SEED=int(opt('-s',0)); LOSS=opt('-loss','YetiRank'); ONLY=opt('-only','0')=='1'
df,feats=load2(ridge=False)
s1=pd.read_parquet('oof_s1.pq')['s1_'+('test' if outer is None else f'v{outer}')].values
df['s1']=s1
g=df.groupby('search_id').s1
df['s1_z']=((df.s1-g.transform('mean'))/(g.transform('std')+1e-9)).astype(np.float32)
df['s1_rk']=g.rank(ascending=False,method='first').astype(np.float32)
df['s1_gap1']=(df.s1-g.transform('max')).astype(np.float32)
df['s1_std']=g.transform('std').astype(np.float32)
e=np.exp(df.s1-g.transform('max')); df['e']=e; df['s1_sm']=(e/df.groupby('search_id').e.transform('sum')).astype(np.float32)
# delta features vs neighbours in s1 order
o=df.sort_values(['search_id','s1'],ascending=[True,False]); same_prev=o.search_id.values[1:]==o.search_id.values[:-1]
new=['s1','s1_z','s1_rk','s1_gap1','s1_std','s1_sm']
for c in ['pctr','log_price','bm25','q_cov','item_age_days','emb_e5','s1','user_item_views_7d']:
    v=o[c].values.astype(np.float32)
    up=np.r_[np.nan,np.where(same_prev,v[1:]-v[:-1],np.nan)]
    dn=np.r_[np.where(same_prev,v[:-1]-v[1:],np.nan),np.nan]
    df.loc[o.index,'du_'+c]=up; df.loc[o.index,'dd_'+c]=dn; new+=['du_'+c,'dd_'+c]
F=new if ONLY else feats+new
lab=df.is_test.values==0; day=df.day.values
TD=[d for d in range(5) if d!=outer]
T=df[np.isin(day,TD)&lab]; T=T[T.groupby('search_id').target.transform('max')>0]
gw=T.day.map({3:1.3,4:2.0}).fillna(1.0).values
t0=time.time()
m=CatBoostRanker(loss_function=LOSS,iterations=IT,learning_rate=float(opt('-lr',0.03)),depth=int(opt('-d',6)),task_type='GPU',verbose=0,random_seed=SEED,l2_leaf_reg=10)
m.fit(Pool(T[F],T.target,group_id=T.search_id,group_weight=gw))
print('fit',round(time.time()-t0),flush=True)
TAG=opt('-tag','s2')
if mode=='val':
    V=df[(day==outer)&lab]
    print('s1 alone',round(ndcg10(V.assign(score=V.s1)),5))
    res=[(round(ndcg10(V.assign(score=m.predict(V[F],ntree_end=n))),5),n) for n in range(IT//5,IT+1,IT//5)]
    print(TAG,'v=',outer,res,flush=True)
    V[['search_id','item_id','target']].assign(score=m.predict(V[F])).to_parquet(f'v2/val_{TAG}_{outer}.pq')
else:
    X=df[~lab]; X[['search_id','item_id']].assign(score=m.predict(X[F])).to_parquet(f'v2/test_{TAG}_s{SEED}.pq'); print('saved')
