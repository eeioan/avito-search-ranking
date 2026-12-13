"""Directional relations: how the prod pctr of the same item changes in the same user's NEXT show.
Prod pctr reacts in real time to user actions, so a jump up after this show hints at a click here."""
import pandas as pd, numpy as np, time, zlib
t0=time.time()
c=['search_id','item_id','day','is_test','target','item_age_days','category','user_views_7d','user_logcat_views_7d','user_logcat_median_view_price_7d','pctr','pctr_rank_abs','n_in_search']
df=pd.read_parquet('feats.pq',columns=c)
q=pd.read_parquet('text.pq',columns=['query'])['query']; df['qh']=pd.util.hash_array(q.values.astype(object)).astype(np.int64)
sg=pd.Series(df.search_id.unique()); grp=dict(zip(sg,[zlib.crc32(x.encode())%3 for x in sg]))
df['gid']=np.where(df.is_test==1,9,df.search_id.map(grp).values)
df['dg']=df.day*10+df.gid
ok=(df.user_views_7d>0).values
df['uk']=pd.util.hash_pandas_object(df[['gid','day','user_views_7d','category','user_logcat_views_7d','user_logcat_median_view_price_7d']].fillna(-1),index=False).values.astype(np.int64)
df.loc[~ok,'uk']=-1
p=df.pctr.clip(1e-4,1-1e-4); df['lg']=np.log(p/(1-p)); df['prk']=df.pctr_rank_abs/df.n_in_search
out=pd.DataFrame(index=df.index)
def directional(sub,key,tag):
    d=sub.sort_values([key,'item_id','item_age_days'])
    same=(d[key].values[1:]==d[key].values[:-1])&(d.item_id.values[1:]==d.item_id.values[:-1])
    lg=d.lg.values; pr=d.prk.values
    nx=np.r_[np.where(same,lg[1:]-lg[:-1],np.nan),np.nan]
    out.loc[d.index,tag+'_next_dlg']=nx
    out.loc[d.index,tag+'_prev_dlg']=np.r_[np.nan,np.where(same,lg[1:]-lg[:-1],np.nan)]
    out.loc[d.index,tag+'_next_dprk']=np.r_[np.where(same,pr[1:]-pr[:-1],np.nan),np.nan]
    g=d.groupby([key,'item_id']).lg
    # max future lift and last-minus-now (cummax from the end)
    rev=d.iloc[::-1]
    fmax=rev.groupby([key,'item_id']).lg.cummax().iloc[::-1]
    hasn=~np.isnan(nx)
    out.loc[d.index,tag+'_fut_max_dlg']=np.where(hasn,fmax.values-lg,np.nan)
    out.loc[d.index,tag+'_last_dlg']=np.where(hasn,g.transform('last').values-lg,np.nan)
    if tag=='ui':
        qh=d.qh.values
        out.loc[d.index,'ui_next_sameq']=np.r_[np.where(same,(qh[1:]==qh[:-1]).astype(float),np.nan),np.nan]
directional(df[ok],'uk','ui')
# anonymous + everyone: same query within density group as a proxy for the same person
df['qk']=pd.util.hash_pandas_object(df[['dg','qh']],index=False).values.astype(np.int64)
directional(df,'qk','qi')
# relative to the search: a user's profile shift lifts all items; keep only this item's own lift
for tag in ['ui','qi']:
    col=tag+'_next_dlg'; df['_t']=out[col].values
    gs=df.groupby('search_id')['_t']
    med=gs.transform('median'); out[col+'_rel']=(out[col]-med)
    out[col+'_rk']=gs.rank(pct=True)
    out[tag+'_s_share_up']=gs.transform(lambda x:(x>0.05).mean())
out=out.astype(np.float32)
print(out.groupby(df.is_test).agg(['mean','std','count']).T.round(4).to_string())
tr=df.is_test.values==0; y=(df.target.values>0)
for col in ['ui_next_dlg_rel','qi_next_dlg','qi_next_dlg_rel','ui_fut_max_dlg']:
    m=out[tr].assign(y=y[tr]); m=m[m[col].notna()]
    print(col,m.groupby(pd.qcut(m[col],8,duplicates='drop'),observed=True).y.mean().round(4).to_dict())
out.to_parquet('feats9.pq'); print('done',time.time()-t0)
