import pandas as pd, numpy as np, torch, time, sys
from transformers import AutoTokenizer, AutoModel
torch.manual_seed(0); np.random.seed(0)
NAME='cointegrated/rubert-tiny2'
f=pd.read_parquet('feats.pq',columns=['search_id','day','is_test','target','price'])
t=pd.read_parquet('text.pq',columns=['query','title'])
day=f.day.values; lab=(f.is_test==0).values; y=f.target.values
haspos=f.groupby('search_id').target.transform('max').values>0
txt_a=t['query'].fillna('').values
txt_b=(t.title.fillna('')+' | '+f.price.astype(str)+' руб').values
tok=AutoTokenizer.from_pretrained(NAME)
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.b=AutoModel.from_pretrained(NAME); s.h=torch.nn.Linear(s.b.config.hidden_size,1)
    def forward(s,**k): return s.h(s.b(**k).last_hidden_state[:,0]).squeeze(-1)
def batches(idx,bs):
    for i in range(0,len(idx),bs):
        j=idx[i:i+bs]; yield j, tok(list(txt_a[j]),list(txt_b[j]),padding=True,truncation=True,max_length=64,return_tensors='pt')
def train(tr_idx,epochs=1,bs=256):
    m=M().cuda(); opt=torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=0.01)
    # balance: keep all positives, subsample negatives 1:8 from positive searches
    pos=tr_idx[y[tr_idx]>0]; neg=tr_idx[(y[tr_idx]==0)&haspos[tr_idx]]
    neg=np.random.choice(neg,min(len(neg),8*len(pos)),replace=False)
    idx=np.random.permutation(np.r_[pos,neg]); steps=len(idx)//bs*epochs
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=1e-4,total_steps=steps+5,pct_start=0.05)
    scaler=torch.cuda.amp.GradScaler(); m.train(); t0=time.time(); k=0
    for ep in range(epochs):
        for j,b in batches(np.random.permutation(idx),bs):
            b={a:v.cuda() for a,v in b.items()}
            yy=torch.tensor((y[j]>0).astype(np.float32)).cuda(); w=torch.tensor(np.where(y[j]==3,3.,1.).astype(np.float32)).cuda()
            with torch.autocast('cuda',dtype=torch.float16):
                out=m(**b)
            loss=(torch.nn.functional.binary_cross_entropy_with_logits(out.float(),yy,reduction='none')*w).mean()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step(); k+=1
            if k%500==0: print(f'step {k}/{steps} loss {loss.item():.4f} {time.time()-t0:.0f}s',flush=True)
    return m
@torch.no_grad()
def predict(m,idx,bs=1024):
    m.eval(); out=np.zeros(len(idx),np.float32); p=0
    order=idx[np.argsort([len(txt_b[i]) for i in idx],kind='stable')]
    res={}
    for j,b in batches(order,bs):
        b={a:v.cuda() for a,v in b.items()}
        with torch.autocast('cuda',dtype=torch.float16): o=m(**b).float().cpu().numpy()
        for a,v in zip(j,o): res[a]=v
    return np.array([res[i] for i in idx],np.float32)
ce=np.zeros(len(f),np.float32); test_idx=np.flatnonzero(~lab); tp=np.zeros(len(test_idx),np.float32)
for d in range(5):
    t0=time.time()
    m=train(np.flatnonzero(lab&(day!=d)))
    ce[day==d]=predict(m,np.flatnonzero(lab&(day==d)))
    tp+=predict(m,test_idx)/5
    print('fold',d,'done',round(time.time()-t0),flush=True)
    del m; torch.cuda.empty_cache()
    ce[test_idx]=tp*5/(d+1)
    pd.DataFrame({'ce':ce}).to_parquet('feats_ce.pq')
print('all done')
