import pandas as pd, numpy as np, base64, zlib
from sklearn.metrics import ndcg_score
from common import ndcg10
# 1) metric vs sklearn on val preds (continuous scores, no ties)
d=pd.read_parquet('val_cb_YetiRank_4.pq')
mine=ndcg10(d)
vals=[]
for sid,g in d.groupby('search_id'):
    if g.target.max()>0:
        vals.append(ndcg_score([g.target.values],[g.score.values],k=10) if len(g)>1 else 1.0)
print('mine',round(mine,6),'sklearn',round(np.mean(vals),6))
# 2) decode packed file and compare to submission ranking
D='../DS Bootcamp Classic ML + LLM 27w1/'
lines=open('submission-top10.txt').read().split('\n')
idx=np.frombuffer(zlib.decompress(base64.b64decode(lines[2])),dtype='u1')
s=pd.read_csv('submission.csv',dtype={'search_id':str,'item_id':str}).sort_values(['search_id','item_id'])
s['pos']=s.groupby('search_id').cumcount()
r=s.sort_values(['search_id','score','item_id'],ascending=[True,False,True])
top=r[r.groupby('search_id').cumcount()<10]
print('packed matches top10:', np.array_equal(top.pos.values.astype('u1'),idx), len(idx))
# 3) sanity: avg model rank of items user viewed, and pctr correlation
t=pd.read_parquet('test.pq',columns=['search_id','item_id','pctr']).merge(s,on=['search_id','item_id'])
print('spearman score~pctr within search', t.groupby('search_id')[['score','pctr']].corr(method='spearman').xs('pctr',level=1)['score'].mean().round(3))
