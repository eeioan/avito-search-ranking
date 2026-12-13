import pandas as pd, numpy as np, time, zlib
t0=time.time()
df=pd.read_parquet('feats.pq',columns=['search_id','item_id','day','is_test','target','pctr','item_age_days','user_views_7d'])
q=pd.read_parquet('text.pq',columns=['query'])['query']; df['qh']=pd.util.hash_array(q.values.astype(object)).astype(np.int64)
sg=pd.Series(df.search_id.unique()); grp=dict(zip(sg,[zlib.crc32(x.encode())%3 for x in sg]))
df['dg']=np.where(df.is_test==1, df.day*10, df.day*10+df.search_id.map(grp).values)
p=df.pctr.clip(1e-4,1-1e-4); df['lg']=np.log(p/(1-p))
out=pd.DataFrame(index=df.index)
# (c) item x query across searches
gi=df.groupby(['dg','qh','item_id']); n=gi.lg.transform('size')
s=gi.lg.transform('sum'); out['qi_loo_lg']=(df.lg-(s-df.lg)/(n-1)).where(n>1).astype(np.float32); out['qi_n']=n.astype(np.float32)
# global time-ordered dynamics of item within density group
d=df.sort_values(['dg','item_id','item_age_days'])
same=(d.dg.values[1:]==d.dg.values[:-1])&(d.item_id.values[1:]==d.item_id.values[:-1])
lg=d.lg.values; a=d.item_age_days.values*24
out.loc[d.index,'it_prev_dlg']=np.r_[np.nan,np.where(same,lg[1:]-lg[:-1],np.nan)]
out.loc[d.index,'it_next_dlg']=np.r_[np.where(same,lg[:-1]-lg[1:],np.nan),np.nan]
out.loc[d.index,'it_prev_gap']=np.r_[np.nan,np.where(same,a[1:]-a[:-1],np.nan)]
out.loc[d.index,'it_next_gap']=np.r_[np.where(same,a[1:]-a[:-1],np.nan),np.nan]
d['one']=1; out.loc[d.index,'it_show_ord']=(d.groupby(['dg','item_id']).one.cumsum()/d.groupby(['dg','item_id']).one.transform('sum')).values
# item pctr trend: corr of lg with time in group (needs >=3 shows) -> slope approx via first/last
first=d.groupby(['dg','item_id']).lg.transform('first'); last=d.groupby(['dg','item_id']).lg.transform('last')
out.loc[d.index,'it_lg_trend']=(last-first).values
out=out.astype(np.float32)
print(out.groupby(df.is_test).agg(['mean','std','count']).T.round(4))
out.to_parquet('feats8.pq'); print('done',time.time()-t0)
