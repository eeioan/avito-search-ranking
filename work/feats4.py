import pandas as pd, numpy as np, time
t0=time.time()
df=pd.read_parquet('feats.pq',columns=['search_id','item_id','day','is_test','pctr','location_id','log_price','category','pctr_rank_abs','n_in_search'])
tx=pd.read_parquet('text.pq',columns=['query','title'])
df['q']=pd.util.hash_array(tx['query'].values.astype(object)).astype(np.int64)
df['t']=pd.util.hash_array(tx.title.values.astype(object)).astype(np.int64); del tx
e5=pd.read_parquet('emb_e5.pq').iloc[:,0].values; df['e5']=e5
out=pd.DataFrame(index=df.index)
import zlib
sg=pd.Series(df.search_id.unique()); grp=dict(zip(sg,[zlib.crc32(x.encode())%3 for x in sg]))
df['dg']=np.where(df.is_test==1, df.day*10, df.day*10+df.search_id.map(grp).values)
df['prk']=df.pctr_rank_abs/df.n_in_search
df['top3']=(df.pctr_rank_abs<=3).astype(np.float32)
# item behaviour across searches of same day (label-free)
gi=df.groupby(['dg','item_id'])
cnt=gi.search_id.transform('size'); out['it_cnt_day']=cnt.astype(np.float32)
out['it_mean_prk']=gi.prk.transform('mean').astype(np.float32)
out['it_top3_share']=gi.top3.transform('mean').astype(np.float32)
out['it_mean_pctr']=gi.pctr.transform('mean').astype(np.float32)
out['it_pctr_vs_mean']=(df.pctr-out.it_mean_pctr).astype(np.float32)
out['it_nq_day']=df.groupby(['dg','item_id']).q.transform('nunique').astype(np.float32)
out['it_mean_e5']=gi.e5.transform('mean').astype(np.float32)
# split-level (test is one period)
df['split']=np.where(df.is_test==1,9,df.dg%10)
gs=df.groupby(['split','item_id'])
out['it_mean_prk_split']=gs.prk.transform('mean').astype(np.float32)
out['it_ndays']=gs.day.transform('nunique').astype(np.float32)
# query-level: share of searches for this query (same day) that contain item
qn=df.groupby(['dg','q']).search_id.transform('nunique')
qi=df.groupby(['dg','q','item_id']).search_id.transform('size')
out['q_nsearch_day']=qn.astype(np.float32); out['it_q_share']=(qi/qn).astype(np.float32)
# within-search relative versions
for c in ['it_cnt_day','it_mean_prk','it_top3_share','it_q_share','it_nq_day','it_mean_prk_split']:
    df[c]=out[c].values; g=df.groupby('search_id')[c]
    out[c+'_rk']=g.rank(pct=True).astype(np.float32); out[c+'_rel']=(df[c]/(g.transform('max')+1e-9)).astype(np.float32)
# location relations
lc=df.groupby(['search_id','location_id']).item_id.transform('size')
mx=lc.groupby(df.search_id).transform('max')
out['loc_is_modal']=(lc==mx).astype(np.int8); out['loc_cnt_s']=lc.astype(np.int16)
# duplicates within search: same title count, rank of price among same-title items
out['dup_title_cnt']=df.groupby(['search_id','t']).item_id.transform('size').astype(np.int16)
out['dup_price_rk']=df.groupby(['search_id','t']).log_price.rank(pct=True).astype(np.float32)
# category/loc mismatch: price rank among items of same location within search
out['loc_price_rk']=df.groupby(['search_id','location_id']).log_price.rank(pct=True).astype(np.float32)
print(out.groupby(df.is_test).mean().T.round(3).head(40))
out=out.drop(columns=['loc_is_modal','loc_cnt_s','loc_price_rk'])
out.to_parquet('feats4.pq'); print('done',time.time()-t0,out.shape)
