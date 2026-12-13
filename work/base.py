import pandas as pd, numpy as np
from common import ndcg10
tr=pd.read_parquet('train.pq')
for d in range(5):
    v=tr[tr.day==d]
    print(d, 'pctr',round(ndcg10(v.assign(score=v.pctr)),4), 'rand', round(ndcg10(v.assign(score=0)),4))
print('all pctr', ndcg10(tr.assign(score=tr.pctr)))
print('item_age neg', ndcg10(tr.assign(score=-tr.item_age_days)))
print('user_item_views', ndcg10(tr.assign(score=tr.user_item_views_7d.fillna(0)+tr.pctr*1e-3)))
