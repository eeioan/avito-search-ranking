import pandas as pd, numpy as np
def add_te(df, keys, name, train_days, prior_w=20):
    """OOF-by-day target encoding. Rows in train_days get stats from other train_days; other rows get stats from all train_days."""
    lab=df[df.day.isin(train_days)]
    y1=(lab.target>0).astype(np.float32); y3=(lab.target==3).astype(np.float32)
    lab=lab[keys+['day']].assign(y1=y1.values,y3=y3.values,n=1)
    gm1=y1.mean(); gm3=y3.mean()
    tot=lab.groupby(keys)[['y1','y3','n']].sum()
    byd=lab.groupby(keys+['day'])[['y1','y3','n']].sum()
    out=np.full((len(df),3),np.nan,np.float32)
    # non-train rows
    m=~df.day.isin(train_days)
    j=df.loc[m,keys].merge(tot,left_on=keys,right_index=True,how='left')
    out[m.values]=j[['y1','y3','n']].fillna(0).values
    for d in train_days:
        md=(df.day==d)
        j=df.loc[md,keys].merge(tot,left_on=keys,right_index=True,how='left')[['y1','y3','n']].fillna(0).values
        jd=df.loc[md,keys].assign(day=d).merge(byd,left_on=keys+['day'],right_index=True,how='left')[['y1','y3','n']].fillna(0).values
        out[md.values]=j-jd
    s1,s3,n=out[:,0],out[:,1],out[:,2]
    df[name+'_te1']=(s1+prior_w*gm1)/(n+prior_w)
    df[name+'_te3']=(s3+prior_w*gm3)/(n+prior_w)
    df[name+'_n']=n
    return df
