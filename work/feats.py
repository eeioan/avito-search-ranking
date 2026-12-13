import pandas as pd, numpy as np, re, time
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize
t0=time.time()
tr=pd.read_parquet('train.pq'); te=pd.read_parquet('test.pq'); te['target']=-1
df=pd.concat([tr,te],ignore_index=True); del tr,te
df['is_test']=(df.target<0).astype(np.int8)
df['query']=df['query'].fillna('').str.lower(); df['title']=df['title'].fillna('').str.lower()
# ---- text match
tok=re.compile(r'[a-zа-яё0-9]+')
def stems(s,k=5): return {w[:k] for w in tok.findall(s.replace('ё','е'))}
pairs=df[['query','title']].drop_duplicates()
print('uniq pairs',len(pairs))
qs={q:stems(q) for q in pairs['query'].unique()}
qf={q:set(tok.findall(q)) for q in pairs['query'].unique()}
res=np.zeros((len(pairs),6),np.float32)
for i,(q,t) in enumerate(zip(pairs['query'].values,pairs['title'].values)):
    a=qs[q]; b=stems(t); af=qf[q]; bf=set(tok.findall(t))
    inter=len(a&b)
    res[i]=[inter/len(a) if a else 0, inter/len(a|b) if a|b else 0, len(af&bf)/len(af) if af else 0,
            len(a), len(b), float(q in t)]
cols=['q_cov','q_jac','q_cov_full','q_ntok','t_ntok','q_substr']
pairs[cols]=res
# char ngram cosine
hv=HashingVectorizer(analyzer='char_wb',ngram_range=(3,4),n_features=2**20,alternate_sign=False,norm=None)
Q=normalize(hv.transform(pairs['query'].values)); T=normalize(hv.transform(pairs['title'].values))
pairs['q_char_cos']=np.asarray(Q.multiply(T).sum(1)).ravel().astype(np.float32)
df=df.merge(pairs,on=['query','title'],how='left')
print('text done',time.time()-t0)
df['t_len']=df.title.str.len().astype(np.int16); df['q_len']=df['query'].str.len().astype(np.int16)
df['t_hidden']=df.title.str.contains('[скрыто]',regex=False).astype(np.int8)
df['t_digits']=df.title.str.count(r'\d').astype(np.int16)
# ---- search-level
df['log_price']=np.log1p(df.price.clip(lower=0))
g=df.groupby('search_id')
df['n_in_search']=g.item_id.transform('size')
for c in ['pctr','log_price','item_age_days','q_cov','q_char_cos','q_jac','user_item_views_7d','price_vs_user_logcat_median_7d']:
    gc=g[c]
    df[c+'_rk']=gc.rank(pct=True,ascending=False).astype(np.float32)
    df[c+'_dm']=(df[c]-gc.transform('mean')).astype(np.float32)
df['pctr_dmax']=(df.pctr/g.pctr.transform('max')).astype(np.float32)
df['pctr_z']=((df.pctr-g.pctr.transform('mean'))/(g.pctr.transform('std')+1e-6)).astype(np.float32)
df['pctr_rank_abs']=g.pctr.rank(ascending=False,method='first').astype(np.float32)
df['price_med_ratio']=(df.log_price-g.log_price.transform('median')).astype(np.float32)
df['loc_share']=(df.groupby(['search_id','location_id']).item_id.transform('size')/df.n_in_search).astype(np.float32)
df['n_loc']=g.location_id.transform('nunique')
df['q_cov_max']=g.q_cov.transform('max')
# ---- per-period popularity (normalized by day total rows)
daytot=df.groupby('day').item_id.transform('size')
df['item_imp_day']=(df.groupby(['day','item_id']).item_id.transform('size')/daytot*1e5).astype(np.float32)
df['item_imp_split']=(df.groupby(['is_test','item_id']).item_id.transform('size')/df.groupby('is_test').item_id.transform('size')*1e6).astype(np.float32)
df['item_nq_split']=df.groupby(['is_test','item_id'])['query'].transform('nunique').astype(np.float32)
df['loc_imp']=(df.groupby(['is_test','location_id']).item_id.transform('size')/df.groupby('is_test').item_id.transform('size')*1e6).astype(np.float32)
df['query_freq']=(df.groupby(['is_test','query']).search_id.transform('nunique')).astype(np.float32)
df['day_of_week']=df.day%7
df.drop(columns=['query','title']).to_parquet('feats.pq')
df[['search_id','item_id','query','title']].to_parquet('text.pq')
print('done',time.time()-t0, df.shape)
