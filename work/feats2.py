import pandas as pd, numpy as np, re, time, math
from collections import Counter
t0=time.time()
df=pd.read_parquet('feats.pq',columns=['search_id','item_id','day','is_test','target','pctr','price','category','location_id','user_views_7d','user_item_views_7d','user_logcat_views_7d','user_item_hours_since_view','user_logcat_hours_since_view','price_vs_user_logcat_median_7d','log_price'])
tx=pd.read_parquet('text.pq',columns=['query','title'])
df['query']=tx['query'].values; df['title']=tx['title'].values; del tx
out=pd.DataFrame(index=df.index)
# ---------- pctr transforms
p=df.pctr.clip(1e-4,1-1e-4); lg=np.log(p/(1-p)); df['lg']=lg
g=df.groupby('search_id')
out['pctr_logit']=lg.astype(np.float32)
out['pctr_logit_z']=((lg-g.lg.transform('mean'))/(g.lg.transform('std')+1e-6)).astype(np.float32)
rk=g.pctr.rank(ascending=False,method='first'); out['pctr_invrank']=(1/rk).astype(np.float32)
srt=df[['search_id','pctr']].sort_values(['search_id','pctr'],ascending=[True,False])
srt['r']=srt.groupby('search_id').cumcount()
for k in [1,3,5,10]:
    thr=srt[srt.r==k-1].set_index('search_id').pctr
    out[f'pctr_gap{k}']=(df.pctr-df.search_id.map(thr)).astype(np.float32)
for T in [0.5,1,2]:
    e=np.exp((lg-g.lg.transform('max'))/T); df['e']=e
    out[f'pctr_sm{T}']=(e/df.groupby('search_id').e.transform('sum')).astype(np.float32)
out['pctr_std_s']=g.pctr.transform('std').astype(np.float32)
# ---------- user shift-invariant
out['uiv_share']=(df.user_item_views_7d/df.user_views_7d.clip(lower=1)).astype(np.float32)
out['uiv_share_lc']=(df.user_item_views_7d/df.user_logcat_views_7d.clip(lower=1)).astype(np.float32)
out['hours_diff']=(df.user_item_hours_since_view-df.user_logcat_hours_since_view).astype(np.float32)
for c in ['user_item_hours_since_view','user_logcat_hours_since_view']:
    out[c+'_rk_s']=g[c].rank(pct=True).astype(np.float32)
    out[c+'_dm_s']=(df[c]-g[c].transform('min')).astype(np.float32)
ap=df.price_vs_user_logcat_median_7d.abs(); df['ap']=ap
out['abs_pvm']=ap.astype(np.float32); out['abs_pvm_rk']=df.groupby('search_id').ap.rank(pct=True).astype(np.float32)
out['uiv_rk']=g.user_item_views_7d.rank(pct=True,ascending=False).astype(np.float32)
print('pctr/user',time.time()-t0,flush=True)
# ---------- price patterns
pr=df.price.astype(np.int64)
out['p_r100']=(pr%100==0).astype(np.int8); out['p_r1000']=(pr%1000==0).astype(np.int8); out['p_r5000']=(pr%5000==0).astype(np.int8)
ps=pr.astype(str)
out['p_end9']=ps.str.endswith('9').astype(np.int8); out['p_end90']=(ps.str.endswith('90')|ps.str.endswith('99')|ps.str.endswith('990')).astype(np.int8)
out['p_nsig']=ps.str.rstrip('0').str.len().astype(np.int8)
out['p_le1']=(pr<=1).astype(np.int8)
trm=df.is_test==0
for keys,name in [(['category'],'cat'),(['category','location_id'],'catloc'),(['query'],'q')]:
    med=df[trm].groupby(keys).log_price.median().rename('m_'+name)
    m=df[keys].merge(med,left_on=keys,right_index=True,how='left')['m_'+name].values
    out['pdev_'+name]=(df.log_price.values-m).astype(np.float32)
print('price',time.time()-t0,flush=True)
# ---------- text
tok=re.compile(r'[a-zа-я0-9]+'); lat=re.compile(r'^[a-z]+$'); num=re.compile(r'^\d+$')
def toks(s): return tok.findall(s.replace('ё','е'))
# global idf over unique titles (stem5)
ut=pd.unique(df.title.values)
dfc=Counter()
tcache={}
for t in ut:
    tt=toks(t); st=[w[:5] for w in tt]; tcache[t]=(tt,st); dfc.update(set(st))
N=len(ut); idf={k:math.log(1+N/v) for k,v in dfc.items()}
qcache={}
for q in pd.unique(df['query'].values):
    qt=toks(q); qcache[q]=(qt,[w[:5] for w in qt])
print('tok',time.time()-t0,flush=True)
pairs=df[['query','title']].drop_duplicates().reset_index(drop=True)
R=np.zeros((len(pairs),9),np.float32)
for i,(q,t) in enumerate(zip(pairs['query'].values,pairs['title'].values)):
    qt,qs=qcache[q]; tt,ts=tcache[t]; qset=set(qs)
    fm=-1
    for j,s in enumerate(ts):
        if s in qset: fm=j; break
    matched=sum(1 for s in ts if s in qset)
    qn={w for w in qt if num.match(w)}; tn={w for w in tt if num.match(w)}
    ql={w for w in qt if lat.match(w)}; tl={w[:5] for w in tt if lat.match(w)}
    iq=sum(idf.get(s,10) for s in qset); im=sum(idf.get(s,10) for s in qset if s in set(ts))
    tsi=sum(idf.get(s,10) for s in set(ts))
    R[i]=[fm, fm/max(len(ts),1) if fm>=0 else 1.5, len(ts)-matched,
          len(qn&tn)/len(qn) if qn else -1, float(bool(qn) and bool(tn) and not (qn&tn)),
          len({w[:5] for w in ql}&tl)/len(ql) if ql else -1,
          im/iq if iq>0 else 0, im/tsi if tsi>0 else 0, len(qn)]
cols=['fm_pos','fm_rel','t_extra','num_match','num_conflict','lat_match','idf_recall','idf_prec','q_nnum']
pairs[cols]=R
m=df[['query','title']].merge(pairs,on=['query','title'],how='left')
for c in cols: out[c]=m[c].values
del m,pairs
print('pairs',time.time()-t0,flush=True)
# BM25 within search (idf within search)
bm=np.zeros(len(df),np.float32)
sid=df.search_id.values; order=np.argsort(sid,kind='stable')
qs_=df['query'].values; ts_=df.title.values
bounds=np.flatnonzero(np.r_[True,sid[order][1:]!=sid[order][:-1],True])
for a,b in zip(bounds[:-1],bounds[1:]):
    idx=order[a:b]; docs=[tcache[ts_[i]][1] for i in idx]; n=len(docs)
    avg=sum(len(d) for d in docs)/n or 1
    dfreq=Counter(); [dfreq.update(set(d)) for d in docs]
    qset=set(qcache[qs_[idx[0]]][1])
    for i,d in zip(idx,docs):
        c=Counter(d); L=len(d); s=0.
        for w in qset:
            f=c.get(w,0)
            if f: s+=math.log(1+(n-dfreq[w]+.5)/(dfreq[w]+.5))*f*2.5/(f+1.5*(.25+.75*L/avg))
        bm[i]=s
out['bm25']=bm; df['bm25']=bm
out['bm25_rk']=df.groupby('search_id').bm25.rank(pct=True,ascending=False).astype(np.float32)
out['bm25_norm']=(bm/(df.groupby('search_id').bm25.transform('max')+1e-6)).astype(np.float32)
out['title_dup_s']=df.groupby(['search_id','title']).item_id.transform('size').astype(np.int16)
for c in ['fm_rel','idf_recall','t_extra']:
    df[c]=out[c].values; out[c+'_rk']=df.groupby('search_id')[c].rank(pct=True).astype(np.float32)
out.to_parquet('feats2.pq')
print('done',time.time()-t0,out.shape)
