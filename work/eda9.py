import pandas as pd, numpy as np, time, zlib
t0=time.time()
c=['search_id','item_id','day','is_test','target','item_age_days','category','user_views_7d','user_logcat_views_7d','user_logcat_median_view_price_7d','pctr','pctr_rank_abs','n_in_search']
df=pd.read_parquet('feats.pq',columns=c)
q=pd.read_parquet('text.pq',columns=['query'])['query']; df['qh']=pd.util.hash_array(q.values.astype(object)).astype(np.int64)
sg=pd.Series(df.search_id.unique()); grp=dict(zip(sg,[zlib.crc32(x.encode())%3 for x in sg]))
df['gid']=np.where(df.is_test==1,9,df.search_id.map(grp).values)
ok=(df.user_views_7d>0).values
df['uk']=pd.util.hash_pandas_object(df[['gid','day','user_views_7d','category','user_logcat_views_7d','user_logcat_median_view_price_7d']].fillna(-1),index=False).values.astype(np.int64)
df.loc[~ok,'uk']=-1
p=df.pctr.clip(1e-4,1-1e-4); df['lg']=np.log(p/(1-p)); df['prk']=df.pctr_rank_abs/df.n_in_search
d=df[ok].sort_values(['uk','item_id','item_age_days'])
same=(d.uk.values[1:]==d.uk.values[:-1])&(d.item_id.values[1:]==d.item_id.values[:-1])
lg=d.lg.values; pr=d.prk.values; qh=d.qh.values; y=d.target.values
d['ui_next_dlg']=np.r_[np.where(same,lg[1:]-lg[:-1],np.nan),np.nan]
d['ui_prev_dlg']=np.r_[np.nan,np.where(same,lg[1:]-lg[:-1],np.nan)]
d['ui_next_dprk']=np.r_[np.where(same,pr[1:]-pr[:-1],np.nan),np.nan]
d['ui_next_sameq']=np.r_[np.where(same,(qh[1:]==qh[:-1]).astype(float),np.nan),np.nan]
d['prev_y']=np.r_[np.nan,np.where(same,y[:-1],np.nan)]
d['y']=(d.target>0).astype(float)
tr=d[d.is_test==0]
print('base',tr.y.mean().round(4))
for col in ['ui_next_dlg','ui_prev_dlg','ui_next_dprk']:
    m=tr[tr[col].notna()]
    print(col,m.groupby(pd.qcut(m[col],10,duplicates='drop'),observed=True).y.agg(['mean','size']).round(4))
print(tr.groupby('ui_next_sameq',dropna=False).y.agg(['mean','size']))
print('y given prev_y',tr.groupby('prev_y').y.agg(['mean','size']))
# test vs train distributions
for col in ['ui_next_dlg','ui_next_dprk','ui_next_sameq']:
    print(col,d.groupby('is_test')[col].agg(['mean','std','count']).round(4).to_dict())
print(time.time()-t0)
