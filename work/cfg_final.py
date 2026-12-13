import numpy as np
F4=True; F5=True; F6=True; F7=True; F8=True
def prep(df,feats):
    g=df.groupby('search_id')
    for c in ['d_loo_lg','d_abs_lg_n']:
        df['s_mean_'+c]=g[c].transform('mean').astype('float32')
        df['s_max_'+c]=g[c].transform('max').astype('float32')
    df['s_n_dev']=g['d_abs_lg_n'].transform(lambda x:(x>0.5).sum()).astype('float32')
    df['d_loo_lg_vs_s']=(df.d_loo_lg-df.s_mean_d_loo_lg).astype('float32')
    new=['s_mean_d_loo_lg','s_max_d_loo_lg','s_mean_d_abs_lg_n','s_max_d_abs_lg_n','s_n_dev','d_loo_lg_vs_s']
    return df,[f for f in feats if f!='day_of_week']+new
CFGS=[dict(name='y0',seed=0),dict(name='y1',seed=1),dict(name='y2',seed=2),dict(name='q0',loss='QuerySoftMax',it=1000,lr=0.03)]
FINAL=CFGS
