"""Бленд итоговых моделей в submission.csv: python make_sub3.py [предсказания.pq] [выход.csv]"""
import pandas as pd, numpy as np, sys
IN=sys.argv[1] if len(sys.argv)>1 else 'v2/final3.pq'; OUT=sys.argv[2] if len(sys.argv)>2 else 'submission.csv'
D='../DS Bootcamp Classic ML + LLM 27w1/'
ss=pd.read_csv(D+'sample_submission.csv',dtype={'search_id':str,'item_id':str})
d=ss[['search_id','item_id']].merge(pd.read_parquet(IN),on=['search_id','item_id'],how='left',validate='one_to_one')
def z(c):
    g=d.groupby('search_id')[c]; return ((d[c]-g.transform('mean'))/(g.transform('std')+1e-9)).fillna(0).values
assert d[['y0','y1','y2','q0']].notna().all().all()
Y=(z('y0')+z('y1')+z('y2'))/3
print('corr y0/y1/y2/q0', np.corrcoef([z('y0'),z('y1'),z('y2'),z('q0')]).round(3))
ss['score']=0.75*Y+0.25*z('q0')
assert np.isfinite(ss.score).all() and len(ss)==979632
ss.to_csv(OUT,index=False)
