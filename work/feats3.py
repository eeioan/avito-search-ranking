import pandas as pd, numpy as np
from te import add_te
df=pd.read_parquet('feats.pq',columns=['search_id','day','is_test','target','pctr','category','location_id'])
tx=pd.read_parquet('text.pq',columns=['query','title'])
t=tx.title.str.replace('ё','е')
df['title_h']=pd.util.hash_array(t.values.astype(object)).astype(np.int64)
df['fw']=pd.util.hash_array(t.str.split().str[0].fillna('').values.astype(object)).astype(np.int64)
df['q_h']=pd.util.hash_array(tx['query'].values.astype(object)).astype(np.int64)
df['tday']=df.day.where(df.is_test==0, 99)
# add_te treats rows whose day not in train_days as "other" -> stats from all train days
D=[0,1,2,3,4]
df=df.assign(day_orig=df.day); df['day']=df.tday
df=add_te(df,['title_h'],'title',D,prior_w=30)
df=add_te(df,['category','fw'],'catfw',D,prior_w=30)
df=add_te(df,['q_h','title_h'],'qtitle',D,prior_w=30)
df=add_te(df,['category','location_id'],'catloc2',D,prior_w=30)
# per-category pctr calibration from previous day (test uses day 4)
lab=df[df.is_test==0]
cal=(lab.assign(y=(lab.target>0)).groupby(['day','category']).agg(y=('y','mean'),p=('pctr','mean')))
cal['c']=cal.y/cal.p; cal=cal['c'].rename('pcal').reset_index()
cal['day']=cal.day+1; cal.loc[cal.day==5,'day']=99
df=df.merge(cal,on=['day','category'],how='left')
cols=[c for c in df.columns if c.endswith(('_te1','_te3','_n'))]+['pcal']
out=df[cols].astype(np.float32)
for c in ['title_te1','catfw_te1','qtitle_te1']:
    df[c]=out[c].values; g=df.groupby('search_id')[c]
    out[c+'_rk']=g.rank(pct=True,ascending=False).astype(np.float32); out[c+'_dm']=(df[c]-g.transform('mean')).astype(np.float32)
out['pctr_cal']=(df.pctr*df.pcal).astype(np.float32)
print(out.describe().T[['mean','count']])
out.to_parquet('feats3.pq')
