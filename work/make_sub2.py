import pandas as pd, numpy as np, glob
D='../DS Bootcamp Classic ML + LLM 27w1/'
ss=pd.read_csv(D+'sample_submission.csv',dtype={'search_id':str,'item_id':str})
fam={}
for f in sorted(glob.glob('v2/test_*_s*.pq')):
    d=ss[['search_id','item_id']].merge(pd.read_parquet(f),on=['search_id','item_id'],how='left',validate='one_to_one')
    assert d.score.notna().all()
    g=d.groupby('search_id').score
    z=((d.score-g.transform('mean'))/(g.transform('std')+1e-9)).fillna(0).values
    fam.setdefault(f.split('test_')[1].rsplit('_s',1)[0],[]).append(z)
print({k:len(v) for k,v in fam.items()})
fz={k:np.mean(v,0) for k,v in fam.items()}
print('corr',np.corrcoef(list(fz.values())).round(3))
ss['score']=np.mean(list(fz.values()),0)
assert np.isfinite(ss.score).all()
ss.to_csv('submission.csv',index=False)
