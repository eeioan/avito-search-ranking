import pandas as pd, numpy as np, torch, sys, time
from transformers import AutoTokenizer, AutoModel
name=sys.argv[1]; tag=sys.argv[2]; prefq=sys.argv[3] if len(sys.argv)>3 else ''; preft=sys.argv[4] if len(sys.argv)>4 else ''
t=pd.read_parquet('text.pq')
tok=AutoTokenizer.from_pretrained(name); m=AutoModel.from_pretrained(name).half().cuda().eval()
def enc(texts,bs=1024):
    out=[]
    for i in range(0,len(texts),bs):
        b=tok(texts[i:i+bs],padding=True,truncation=True,max_length=48,return_tensors='pt').to('cuda')
        with torch.no_grad(): h=m(**b).last_hidden_state
        a=b['attention_mask'].unsqueeze(-1).half()
        e=(h*a).sum(1)/a.sum(1); e=torch.nn.functional.normalize(e.float(),dim=-1)
        out.append(e.half().cpu().numpy())
    return np.vstack(out)
t0=time.time()
uq=t['query'].unique(); ut=t['title'].unique()
Eq=enc([prefq+x for x in uq]); print('q',time.time()-t0,flush=True)
# sort titles by length for speed
order=np.argsort([len(x) for x in ut]); Et=np.empty((len(ut),Eq.shape[1]),np.float16)
Et[order]=enc([preft+ut[i] for i in order]); print('t',time.time()-t0,flush=True)
qi=pd.Index(uq).get_indexer(t['query']); ti=pd.Index(ut).get_indexer(t['title'])
cos=np.zeros(len(t),np.float32)
for i in range(0,len(t),500000):
    cos[i:i+500000]=(Eq[qi[i:i+500000]].astype(np.float32)*Et[ti[i:i+500000]].astype(np.float32)).sum(1)
pd.DataFrame({'emb_'+tag:cos}).to_parquet(f'emb_{tag}.pq')
# also store title embeddings PCA-ish? save small svd of titles for item-cluster features
print('done',time.time()-t0)
