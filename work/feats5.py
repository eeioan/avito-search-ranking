import pandas as pd, numpy as np, time, zlib
t0=time.time()
df=pd.read_parquet('feats.pq',columns=['search_id','item_id','day','is_test','pctr','pctr_rank_abs','n_in_search','user_item_views_7d'])
e5=pd.read_parquet('emb_e5.pq').iloc[:,0].values; df['e5']=e5
sg=pd.Series(df.search_id.unique()); grp=dict(zip(sg,[zlib.crc32(x.encode())%3 for x in sg]))
gid=df.search_id.map(grp).values
df['dg']=np.where(df.is_test==1, df.day*10, df.day*10+gid)
df['sp']=np.where(df.is_test==1, 9, gid)          # split-level group (density matched)
p=df.pctr.clip(1e-4,1-1e-4); df['lg']=np.log(p/(1-p))
df['prk']=df.pctr_rank_abs/df.n_in_search
g=df.groupby('search_id'); sstd=g.pctr.transform('std').fillna(0)+1e-3; slstd=g.lg.transform('std').fillna(0)+1e-2
out=pd.DataFrame(index=df.index)
for key,tag in [(['dg','item_id'],'d'),(['sp','item_id'],'p')]:
    gi=df.groupby(key)
    n=gi.pctr.transform('size').astype(np.float32)
    for c in ['pctr','lg','prk','e5']:
        s=gi[c].transform('sum'); mo=((s-df[c])/(n-1)).where(n>1)      # leave-one-out mean of other searches
        out[f'{tag}_loo_{c}']=(df[c]-mo).astype(np.float32)
    out[f'{tag}_loo_pctr_n']=(out[f'{tag}_loo_pctr']/sstd).astype(np.float32)
    out[f'{tag}_loo_lg_n']=(out[f'{tag}_loo_lg']/slstd).astype(np.float32)
    out[f'{tag}_abs_lg_n']=out[f'{tag}_loo_lg_n'].abs()
    out[f'{tag}_pctr_std']=gi.lg.transform('std').astype(np.float32)
    out[f'{tag}_lg_max_dev']=(df.lg-gi.lg.transform('max')).astype(np.float32)
    out[f'{tag}_lg_min_dev']=(df.lg-gi.lg.transform('min')).astype(np.float32)
    out[f'{tag}_n']=n
# within-search ranks of the deviation (regime-free)
for c in ['d_loo_lg','p_loo_lg','d_abs_lg_n']:
    df[c]=out[c].values; out[c+'_rk']=df.groupby('search_id')[c].rank(pct=True,na_option='keep').astype(np.float32)
print(out.groupby(df.day).std()[['d_loo_lg','d_loo_lg_n','p_loo_lg_n','d_abs_lg_n']].round(4))
print(out.groupby(df.day)[['d_loo_lg']].count().T)
out.to_parquet('feats5.pq'); print('done',time.time()-t0,out.shape)
