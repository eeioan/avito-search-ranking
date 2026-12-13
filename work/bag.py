import pandas as pd, numpy as np, sys, time
from catboost import CatBoostRanker, Pool
from common import ndcg10
from load2 import load2
A=sys.argv; mode=A[1]; VAL=int(A[2]) if mode=='val' else None
opt=lambda k,d: ([a.split('=',1)[1] for a in A if a.startswith(k+'=')] or [d])[0]
NY=int(opt('-ny',5)); NQ=int(opt('-nq',3)); F3=opt('-f3','0')=='1'
df,feats=load2(ridge=False,f3=F3)
lab=df.is_test.values==0; day=df.day.values
TD=[d for d in range(5) if d!=VAL]
T=df[np.isin(day,TD)&lab]; T=T[T.groupby('search_id').target.transform('max')>0]
gw=T.day.map({3:1.3,4:2.0}).fillna(1.0).values
pool=Pool(T[feats],T.target,group_id=T.search_id,group_weight=gw)
V=df[(day==VAL)&lab] if mode=='val' else df[~lab]
def z(s):
    s=pd.Series(s,index=V.index); g=s.groupby(V.search_id.values)
    return ((s-g.transform('mean'))/(g.transform('std')+1e-9)).fillna(0).values
preds={}
cfg=[('yeti',s,'YetiRank',4000,0.05) for s in range(NY)]+[('qsm',s,'QuerySoftMax',1000,0.03) for s in range(NQ)]
for name,s,loss,it,lr in cfg:
    t0=time.time()
    m=CatBoostRanker(loss_function=loss,iterations=it,learning_rate=lr,depth=8,task_type='GPU',verbose=0,random_seed=100+s,l2_leaf_reg=10,bootstrap_type='Bernoulli',subsample=0.8)
    m.fit(pool); p=m.predict(V[feats]); preds[f'{name}{s}']=p
    msg=f'{name}{s} fit {round(time.time()-t0)}s'
    if mode=='val': msg+=f' single {ndcg10(V.assign(score=p)):.5f}'
    print(msg,flush=True)
    pd.DataFrame(preds,index=V.index).assign(search_id=V.search_id.values,item_id=V.item_id.values,**({'target':V.target.values} if mode=='val' else {})).to_parquet(f'v2/bag_{mode}_{VAL}{"_f3" if F3 else ""}.pq')
if mode=='val':
    Z={k:z(v) for k,v in preds.items()}
    ys=[k for k in Z if k.startswith('yeti')]; qs=[k for k in Z if k.startswith('qsm')]
    for n in range(1,len(ys)+1): print('yeti bag',n, round(ndcg10(V.assign(score=sum(Z[k] for k in ys[:n]))),5))
    for n in range(1,len(qs)+1): print('qsm bag',n, round(ndcg10(V.assign(score=sum(Z[k] for k in qs[:n]))),5))
    zy=np.mean([Z[k] for k in ys],0); zq=np.mean([Z[k] for k in qs],0)
    for w in [0,0.25,0.4,0.5,0.6,0.75,1]: print('w_qsm',w, round(ndcg10(V.assign(score=(1-w)*zy+w*zq)),5))
