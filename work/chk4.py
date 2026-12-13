import pandas as pd, numpy as np
from common import ndcg10
f=pd.read_parquet('feats.pq',columns=['search_id','item_id','day','is_test','target','pctr'])
f4=pd.read_parquet('feats4.pq',columns=['it_pctr_vs_mean','it_cnt_day','it_mean_prk','it_mean_pctr'])
d=pd.concat([f,f4],axis=1)
d['multi']=d.it_cnt_day>1
print(d.groupby('is_test').agg(multi=('multi','mean'),sd=('it_pctr_vs_mean','std'),ab=('it_pctr_vs_mean',lambda x:(x.abs()>0.01).mean())))
tr=d[d.is_test==0]
print('ctr by pctr_vs_mean bins (multi items):')
m=tr[tr.multi]
print(m.groupby(pd.qcut(m.it_pctr_vs_mean,10,duplicates='drop')).target.agg(lambda x:(x>0).mean()).round(4))
for v in [3,4]:
    V=tr[tr.day==v]
    print(v,'pctr',round(ndcg10(V.assign(score=V.pctr)),4),
          'pctr+2*vs_mean',round(ndcg10(V.assign(score=V.pctr+2*V.it_pctr_vs_mean)),4),
          'vs_mean only',round(ndcg10(V.assign(score=V.it_pctr_vs_mean+1e-3*V.pctr)),4))
