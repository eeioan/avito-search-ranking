import pandas as pd, numpy as np, glob
DROP_PREFIX=['item_imp','item_nq','loc_imp','query_freq','user_views_7d','user_logcat_views_7d','user_logcat_hours','user_item_hours','user_history','user_known']
def load(emb=False):
    df=pd.read_parquet('feats.pq')
    if emb:
        for f in sorted(glob.glob('emb_*.pq')):
            e=pd.read_parquet(f); c=e.columns[0]; df[c]=e[c].values
            g=df.groupby('search_id')[c]; df[c+'_dm']=(df[c]-g.transform('mean')).astype('float32'); df[c+'_rk']=g.rank(pct=True,ascending=False).astype('float32')
    drop={'search_id','item_id','target','is_test','day'}
    feats=[c for c in df.columns if c not in drop and not any(c.startswith(p) for p in DROP_PREFIX)]
    df=df.sort_values(['search_id']).reset_index(drop=True)
    return df,feats
