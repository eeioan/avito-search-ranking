import pandas as pd, numpy as np, time, zlib
t0=time.time()
c=['search_id','item_id','day','is_test','target','item_age_days','category','user_views_7d','user_logcat_views_7d','user_logcat_median_view_price_7d','pctr']
df=pd.read_parquet('feats.pq',columns=c)
q=pd.read_parquet('text.pq',columns=['query'])['query']; df['qh']=pd.util.hash_array(q.values.astype(object)).astype(np.int64)
sg=pd.Series(df.search_id.unique()); grp=dict(zip(sg,[zlib.crc32(x.encode())%3 for x in sg]))
df['gid']=np.where(df.is_test==1,9,df.search_id.map(grp).values)
ok=(df.user_views_7d>0).values
df['uk']=pd.util.hash_pandas_object(df[['gid','day','user_views_7d','category','user_logcat_views_7d','user_logcat_median_view_price_7d']].fillna(-1),index=False).values.astype(np.int64)
df.loc[~ok,'uk']=-1
out=pd.DataFrame(index=df.index)
# per user-item: order shows by age (= time)
d=df[ok].sort_values(['uk','item_id','item_age_days'])
same=(d.uk.values[1:]==d.uk.values[:-1])&(d.item_id.values[1:]==d.item_id.values[:-1])
a=d.item_age_days.values*24
prev=np.r_[np.nan,np.where(same,a[1:]-a[:-1],np.nan)]
nxt=np.r_[np.where(same,a[1:]-a[:-1],np.nan),np.nan]
out.loc[d.index,'ui_prev_gap_h']=prev; out.loc[d.index,'ui_next_gap_h']=nxt
d['one']=1; out.loc[d.index,'ui_show_idx']=d.groupby(['uk','item_id']).one.cumsum().values
# search-level: estimate time offsets between searches of the same user via shared items
o=out.loc[d.index]
s=pd.DataFrame({'sid':d.search_id.values,'nx':o.ui_next_gap_h.values,'pv':o.ui_prev_gap_h.values})
sa=s.groupby('sid').agg(s_next_gap=('nx','median'),s_prev_gap=('pv','median'),s_n_next=('nx','count'),s_n_prev=('pv','count'))
out=out.join(df[['search_id']]).merge(sa,left_on='search_id',right_index=True,how='left').drop(columns='search_id')
out.index=df.index
# share of search items that reappear in next search of the user, and whether this item reappears
out['ui_has_next']=out.ui_next_gap_h.notna().astype(np.float32)
out['ui_has_prev']=out.ui_prev_gap_h.notna().astype(np.float32)
out['s_share_next']=(out.s_n_next/df.groupby('search_id').item_id.transform('size')).astype(np.float32)
# relative: this item reappears while others in search do not
out['ui_next_vs_s']=(out.ui_has_next-out.s_share_next).astype(np.float32)
out=out.astype(np.float32)
print(out.groupby(df.is_test).agg(['mean','count']).T.round(3))
tr=df.is_test.values==0; y=df.target.values>0
m=out[tr].assign(y=y[tr])
print('y by has_next/has_prev'); print(m.groupby(['ui_has_prev','ui_has_next']).y.agg(['mean','size']))
mm=m[m.ui_next_gap_h.notna()]
print(mm.groupby(pd.qcut(mm.ui_next_gap_h,8,duplicates='drop'),observed=True).y.mean().round(4))
out.to_parquet('feats7.pq'); print('done',time.time()-t0)
