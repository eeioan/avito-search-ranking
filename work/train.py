import pandas as pd, numpy as np, lightgbm as lgb, sys, time, json
from common import ndcg10
from te import add_te
df=pd.read_parquet('feats.pq')
txt=pd.read_parquet('text.pq',columns=['query'])
import glob
for f in sorted(glob.glob('emb_*.pq')):
    if '-noemb' in sys.argv: break
    e=pd.read_parquet(f); c=e.columns[0]; df[c]=e[c].values
    g=df.groupby('search_id')[c]; df[c+'_dm']=(df[c]-g.transform('mean')).astype('float32'); df[c+'_rk']=g.rank(pct=True,ascending=False).astype('float32')
df['query_h']=pd.util.hash_array(txt['query'].values.astype(object)).astype(np.int64); del txt
mode=sys.argv[1] if len(sys.argv)>1 else 'val'
VAL_DAY=int(([a[3:] for a in sys.argv if a.startswith('-v=')] or ['4'])[0]); TRAIN_DAYS=[d for d in range(5) if d!=VAL_DAY] if mode=='val' else [0,1,2,3,4]
use_te = '--te' in sys.argv
if use_te:
    df=add_te(df,['item_id'],'item',TRAIN_DAYS)
    df=add_te(df,['location_id','category'],'loccat',TRAIN_DAYS)
    df=add_te(df,['query_h'],'query',TRAIN_DAYS)
drop={'search_id','item_id','target','is_test','day','query_h'}
feats=[c for c in df.columns if c not in drop]
excl=[a[3:] for a in sys.argv if a.startswith('-x=')]
feats=[f for f in feats if not any(f.startswith(e) for e in excl)]
df=df.sort_values(['search_id']).reset_index(drop=True)
trm=df.day.isin(TRAIN_DAYS)&(df.is_test==0)
# drop searches with no positives in train (no gradient for lambdarank)
pos=df[trm].groupby('search_id').target.transform('max')>0
tri=df[trm].index[pos.values]
T=df.loc[tri]
params=dict(objective='lambdarank',metric='ndcg',ndcg_eval_at=[10],label_gain=[0,1,2,3],learning_rate=0.05,
            num_leaves=63,min_data_in_leaf=100,feature_fraction=0.7,bagging_fraction=0.8,bagging_freq=1,
            lambdarank_truncation_level=20,verbose=-1,num_threads=7)
for a in sys.argv:
    if a.startswith('-p='):
        k,v=a[3:].split(':'); params[k]=type(params.get(k,1.0))(v) if k in params else float(v)
dtr=lgb.Dataset(T[feats],T.target,group=T.groupby('search_id',sort=False).size().values)
NR=int([a for a in sys.argv if a.startswith('-n=')][0][3:]) if any(a.startswith('-n=') for a in sys.argv) else 600
if mode=='val':
    V=df[(df.day==VAL_DAY)&(df.is_test==0)]
    dv=lgb.Dataset(V[feats],V.target,group=V.groupby('search_id',sort=False).size().values,reference=dtr)
    ev={}
    m=lgb.train(params,dtr,NR,valid_sets=[dv],callbacks=[lgb.log_evaluation(100),lgb.record_evaluation(ev)])
    best=[]
    for n in range(50,NR+1,50):
        s=ndcg10(V.assign(score=m.predict(V[feats],num_iteration=n)))
        best.append((round(s,5),n)); 
    print('exact ndcg by iters',best)
    imp=pd.Series(m.feature_importance('gain'),feats).sort_values(ascending=False)
    print(imp.head(25).round(0).to_dict())
    tag=[a for a in sys.argv if a.startswith('-tag=')]
    if tag: pd.DataFrame({'search_id':V.search_id,'item_id':V.item_id,'target':V.target,'score':m.predict(V[feats])}).to_parquet(f'val_{tag[0][5:]}.pq')
else:
    m=lgb.train(params,dtr,NR)
    X=df[df.is_test==1]
    tag=[a for a in sys.argv if a.startswith('-tag=')][0][5:]
    pd.DataFrame({'search_id':X.search_id,'item_id':X.item_id,'score':m.predict(X[feats])}).to_parquet(f'test_{tag}.pq')
    print('saved',tag)
