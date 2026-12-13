import pandas as pd, numpy as np, glob
D='../DS Bootcamp Classic ML + LLM 27w1/'
ss=pd.read_csv(D+'sample_submission.csv',dtype={'search_id':str,'item_id':str})
fs=sorted(glob.glob('test_cb_YetiRank_s*.pq')); print(fs)
sc=None; raw=[]
for f in fs:
    d=ss[['search_id','item_id']].merge(pd.read_parquet(f),on=['search_id','item_id'],how='left',validate='one_to_one')
    assert d.score.notna().all()
    raw.append(d.score.values)
    r=d.groupby('search_id').score.rank(pct=True).values
    sc=r if sc is None else sc+r
print('corr between models', np.corrcoef(raw).round(3))
# tiny tie-break by mean raw score so ranks are strict
z=np.mean([(x-x.mean())/x.std() for x in raw],0)
ss['score']=sc/len(fs)+1e-6*z
assert np.isfinite(ss.score).all() and len(ss)==979632
ss.to_csv('submission.csv',index=False)
print(ss.head(), ss.score.describe())
