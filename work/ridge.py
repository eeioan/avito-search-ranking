import pandas as pd, numpy as np, time, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer, TfidfTransformer
from sklearn.linear_model import Ridge
t0=time.time()
df=pd.read_parquet('feats.pq',columns=['day','is_test','target','pctr','category'])
tx=pd.read_parquet('text.pq',columns=['query','title'])
title=tx.title.str.replace('ё','е').values; cat=df.category.astype(str).values
trm=(df.is_test==0).values
wv=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=300000,sublinear_tf=True,dtype=np.float32)
wv.fit(title[trm]); W=wv.transform(title)
cv=HashingVectorizer(analyzer='char_wb',ngram_range=(3,5),n_features=2**19,alternate_sign=False,norm=None,dtype=np.float32)
C=TfidfTransformer(sublinear_tf=True).fit(cv.transform(title[trm])).transform(cv.transform(title))
cw=[c+'_'+t for c,t in zip(cat,title)]
hv=HashingVectorizer(n_features=2**19,alternate_sign=False,norm='l2',dtype=np.float32,preprocessor=lambda s:s,tokenizer=lambda s:[s.split('_',1)[0]+'|'+w for w in s.split('_',1)[1].split()])
CW=hv.transform(cw)
X=sp.hstack([W,C*0.5,CW*0.5]).tocsr().astype(np.float32)
print('X',X.shape,time.time()-t0,flush=True)
y=df.target.values; ys={'rg_y1':(y>0).astype(np.float32),'rg_res':((y>0)-df.pctr.values).astype(np.float32)}
day=df.day.values
out=pd.DataFrame(index=df.index)
for name,yy in ys.items():
    o=np.zeros(len(df),np.float32)
    for d in range(5):
        tri=np.flatnonzero(trm&(day!=d)); m=Ridge(alpha=30,solver='lsqr',max_iter=60,tol=1e-4).fit(X[tri],yy[tri])
        o[day==d]=m.predict(X[day==d])
    m=Ridge(alpha=30,solver='lsqr',max_iter=60,tol=1e-4).fit(X[trm],yy[trm]); o[~trm]=m.predict(X[~trm])
    out[name]=o; print(name,time.time()-t0,flush=True)
out.to_parquet('feats_ridge.pq')
