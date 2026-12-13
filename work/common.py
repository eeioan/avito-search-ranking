import numpy as np, pandas as pd
def ndcg10(df, score_col='score'):
    """Exact metric: sort by score desc, item_id asc; NDCG@10 over searches with target>0."""
    d = df[['search_id','item_id','target',score_col]].sort_values(['search_id',score_col,'item_id'],ascending=[True,False,True])
    d['pos'] = d.groupby('search_id').cumcount()
    disc = 1/np.log2(np.arange(2,12))
    top = d[d.pos<10]
    dcg = (top.target.values*disc[top.pos.values])
    dcg = pd.Series(dcg).groupby(top.search_id.values).sum()
    i = df[['search_id','target']].sort_values(['search_id','target'],ascending=[True,False])
    i['pos'] = i.groupby('search_id').cumcount()
    i = i[i.pos<10]
    idcg = pd.Series(i.target.values*disc[i.pos.values]).groupby(i.search_id.values).sum()
    m = idcg>0
    return (dcg.reindex(idcg.index)[m]/idcg[m]).mean()
