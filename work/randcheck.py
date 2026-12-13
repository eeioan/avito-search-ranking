import pandas as pd, numpy as np
from common import ndcg10
tr=pd.read_parquet('train.pq',columns=['search_id','item_id','target','day','pctr'])
g=tr.groupby('search_id')
s=pd.DataFrame({'npos':g.target.apply(lambda x:(x>0).sum()),'n3':g.target.apply(lambda x:(x==3).sum()),'n':g.size(),'day':g.day.first()})
P=s[s.npos>0]
print(P.npos.value_counts().sort_index().head(10).to_dict())
print('share with contact',(P.n3>0).mean())
tr=tr.merge(s,left_on='search_id',right_index=True)
for name,m in [('all',tr.npos>0),('npos>=2',tr.npos>=2),('npos>=3',tr.npos>=3),('has3',tr.n3>0),('npos==1',tr.npos==1)]:
    d=tr[m]; print(name, d.search_id.nunique(), 'rand',round(ndcg10(d.assign(score=0)),4),'pctr',round(ndcg10(d.assign(score=d.pctr)),4))
# random NDCG per npos
for k in range(1,7):
    d=tr[tr.npos==k]; print('npos',k,round(ndcg10(d.assign(score=0)),4))
