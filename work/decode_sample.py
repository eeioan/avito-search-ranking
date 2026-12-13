import pandas as pd, numpy as np, base64, zlib
D='../DS Bootcamp Classic ML + LLM 27w1/'
lines=open(D+'packed_sample_submission.csv').read().split('\n')
idx=np.frombuffer(zlib.decompress(base64.b64decode(lines[2])),dtype='u1')
te=pd.read_parquet('test.pq',columns=['search_id','item_id','pctr','price','item_age_days']).sort_values(['search_id','item_id']).reset_index(drop=True)
te['pos']=te.groupby('search_id').cumcount()
print('packed len',len(idx))
def top(score,asc=False):
    r=te.assign(s=score).sort_values(['search_id','s','item_id'],ascending=[True,asc,True])
    return r[r.groupby('search_id').cumcount()<10].pos.values.astype('u1')
for name,sc in [('pctr',te.pctr),('zero',0*te.pctr),('price',te.price),('-age',-te.item_age_days)]:
    t=top(sc); print(name,len(t), (t==idx).mean() if len(t)==len(idx) else 'len diff')
