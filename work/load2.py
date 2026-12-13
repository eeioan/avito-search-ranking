import warnings; warnings.filterwarnings('ignore')
import pandas as pd, numpy as np, glob, os, gc
from load import DROP_PREFIX
def _f32(d):
    fc=d.select_dtypes(['float64']).columns
    for c in fc: d[c]=d[c].astype('float32')
    ic=d.select_dtypes(['int64']).columns
    for c in ic:
        if c not in ('target',): d[c]=pd.to_numeric(d[c],downcast='integer')
    return d
def load2(emb=True, ridge=True, f2=True, f3=False, f4=False, f5=False, f6=False, f7=False, ce=False, f8=False, f9=False):
    base=pd.read_parquet('feats.pq')
    keep=[c for c in base.columns if not any(c.startswith(p) for p in DROP_PREFIX)]
    parts=[_f32(base[keep])]; del base; gc.collect()
    parts0_keys={c:parts[0][c].values for c in parts[0].columns if parts[0][c].dtype==object}
    for flag,fn in [(f2,'feats2.pq'),(f3,'feats3.pq'),(f4,'feats4.pq'),(f5,'feats5.pq'),(f6,'feats6.pq'),(f7,'feats7.pq'),(ce,'feats_ce.pq'),(f8,'feats8.pq'),(f9,'feats9.pq'),(ridge,'feats_ridge.pq')]:
        if flag and os.path.exists(fn):
            p=_f32(pd.read_parquet(fn)); parts.append(p[[c for c in p.columns if not any(c.startswith(x) for x in DROP_PREFIX)]])
    if emb:
        for fn in sorted(glob.glob('emb_*.pq')): parts.append(_f32(pd.read_parquet(fn)))
    # one preallocated float32 block instead of pd.concat: halves peak memory
    keyc=[c for c in parts[0].columns if parts[0][c].dtype==object]
    num=[(p,[c for c in p.columns if c not in keyc and p[c].dtype!=object]) for p in parts]
    cols=[c for _,cs in num for c in cs]; n=len(parts[0])
    M=np.empty((n,len(cols)),dtype=np.float32); j=0
    for i,(p,cs) in enumerate(num):
        for c in cs: M[:,j]=p[c].values; j+=1
        parts[i]=None; gc.collect()
    df=pd.DataFrame(M,columns=cols,copy=False)
    for c in keyc: df[c]=parts0_keys[c]
    del M; gc.collect()
    add={}
    sid=df.search_id
    for c in list(df.columns):
        if c.startswith('emb_') or c.startswith('rg_') or c=='ce':
            g=df.groupby('search_id')[c]; add[c+'_dm']=(df[c]-g.transform('mean')).astype('float32'); add[c+'_rk']=g.rank(pct=True,ascending=False).astype('float32')
    for k,v in add.items(): df[k]=v.values
    drop={'search_id','item_id','target','is_test','day'}
    feats=[c for c in df.columns if c not in drop]
    order=np.argsort(df.search_id.values,kind='stable')
    df=df.take(order); df.index=np.arange(len(df)); gc.collect()
    return df,feats
