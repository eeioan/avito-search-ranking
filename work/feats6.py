import pandas as pd, numpy as np, time
t0=time.time()
c=['search_id','item_id','day','is_test','target','pctr','category','user_views_7d','user_logcat_views_7d','user_logcat_median_view_price_7d','user_known','user_history_present','pctr_rank_abs','n_in_search']
df=pd.read_parquet('feats.pq',columns=c)
p=df.pctr.clip(1e-4,1-1e-4); df['lg']=np.log(p/(1-p)); df['prk']=df.pctr_rank_abs/df.n_in_search
ok=(df.user_views_7d>0)
import zlib
sg=pd.Series(df.search_id.unique()); grp=dict(zip(sg,[zlib.crc32(x.encode())%3 for x in sg]))
df['gid']=np.where(df.is_test==1,9,df.search_id.map(grp).values)
df['uk']=pd.util.hash_pandas_object(df[['gid','day','user_views_7d','category','user_logcat_views_7d','user_logcat_median_view_price_7d']].fillna(-1),index=False).values
df['uk']=df.uk.astype('int64'); df.loc[~ok,'uk']=-1
s=df.drop_duplicates('search_id')
print('searches per ukey', s[s.uk!=-1].groupby('uk').size().describe().round(2).to_dict())
out=pd.DataFrame(index=df.index)
k=['uk','item_id']; gi=df.groupby(k)
n=gi.lg.transform('size').astype(np.float32)
for col in ['lg','prk']:
    sm=gi[col].transform('sum'); mo=((sm-df[col])/(n-1)).where((n>1)&ok)
    out['u_loo_'+col]=(df[col]-mo).astype(np.float32)
out['u_item_n']=n.where(ok).astype(np.float32)
out['u_lg_max_dev']=(df.lg-gi.lg.transform('max')).where(ok&(n>1)).astype(np.float32)
us=df.groupby('uk').search_id.transform('nunique')
out['u_nsearch']=us.where(ok).astype(np.float32)
out['u_item_share']=(n/us).where(ok).astype(np.float32)
df['u_item_n_']=out.u_item_n.values
out['u_item_n_rk']=df.groupby('search_id').u_item_n_.rank(pct=True).astype(np.float32)
print(out.groupby(df.is_test).agg(['mean','count']).T.round(3))
tr=df.is_test==0
m=pd.concat([df[tr][['target']],out[tr]],axis=1); m['y']=m.target>0
print(m.groupby(m.u_item_n.clip(upper=5)).y.mean().round(4))
mm=m[m.u_item_n>1]
print(mm.groupby(pd.qcut(mm.u_loo_lg,8,duplicates='drop'),observed=True).y.mean().round(4))
out.to_parquet('feats6.pq'); print('done',time.time()-t0)
