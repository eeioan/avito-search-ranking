import pandas as pd, numpy as np
tr=pd.read_parquet('train.pq')
tr['pos']=tr.target>0
# user key: per day, history constant within a day
s=tr.drop_duplicates('search_id')
uk=['day','user_known','user_history_present','user_views_7d']
print('searches',len(s))
c=s[s.user_views_7d>0].groupby(uk).size()
print('ukey searches dist',c.describe(), (c>1).mean())
# same ukey + same query?
cq=s[s.user_views_7d>0].groupby(uk+['query']).size()
print('ukey+query repeats share',(cq>1).mean())
tr['uk_ok']=tr.user_views_7d>0
t=tr[tr.uk_ok].copy()
t['ui_cnt']=t.groupby(uk+['item_id']).search_id.transform('size')
t['u_srch']=t.groupby(uk).search_id.transform('nunique')
print(t.groupby(t.ui_cnt.clip(upper=6)).agg(n=('pos','size'),ctr=('pos','mean'),c3=('target',lambda x:(x==3).mean())))
# label sharing: if same (ukey,item) appears >1, are labels equal?
d=t[t.ui_cnt>1].groupby(uk+['item_id']).pos.agg(['mean','size'])
print('dup pairs',len(d),'any pos',(d['mean']>0).mean(),'all pos given any',((d['mean']==1)&True).sum()/max((d['mean']>0).sum(),1))
# items appearing for the same user across days (different ukey because history changes)
# global item repeats within day (any user)
tr['i_day']=tr.groupby(['day','item_id']).search_id.transform('size')
print(tr.groupby(tr.i_day.clip(upper=8)).pos.agg(['size','mean']))
