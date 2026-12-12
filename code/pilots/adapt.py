"""Few-shot adaptation strategies on a saved federated model (held-out site)."""
import sys, json, copy, numpy as np, torch, torch.nn.functional as F
from fedsem import *
from run import build, CFG, RES
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
exp, method, held, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
others=[Site(s,seed) for s in SITES if s!=held]; full=Site(held,seed)
model=build(method,others+[full]); fed=torch.load(f'{RES}/state_{exp}_{method}_{held}_{seed}.pt'); 
out=[]
for k in [5,20,100]:
    s=Site(held,seed,kshot=k)
    # (1) frozen encoder: prototypes (nearest class mean, cosine)
    model.load_state_dict(fed); model.eval()
    with torch.no_grad():
        Htr=F.normalize(model.embed(s,s.Z[s.tr]),dim=-1); Hte=F.normalize(model.embed(s,s.Z[s.te]),dim=-1)
    ytr=s.y[s.tr]; P=torch.stack([Htr[ytr==c].mean(0) for c in range(s.c)])
    pred=(Hte@F.normalize(P,dim=-1).T).argmax(1).numpy()
    f1p=f1_score(s.y[s.te].numpy(),pred,average='macro')
    # (2) frozen encoder + logistic regression on embeddings
    lr=LogisticRegression(max_iter=2000,C=1.0).fit(Htr.numpy(),ytr.numpy()); f1l=f1_score(s.y[s.te].numpy(),lr.predict(Hte.numpy()),average='macro')
    # (3) head-only fine-tune (encoder+backbone frozen)
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    model.load_state_dict(fed)
    local_train(model,s,200,3e-3,min(128,len(s.tr)),0.0,rng,params=list(model.heads[held].parameters()))
    f1h=evaluate(model,s)['f1']
    # (4) raw-feature logistic regression baseline
    lr2=LogisticRegression(max_iter=2000).fit(s.Z[s.tr].numpy(),ytr.numpy()); f1r=f1_score(s.y[s.te].numpy(),lr2.predict(s.Z[s.te].numpy()),average='macro')
    r=dict(exp=exp+'_adapt',method=method,held=held,seed=seed,k=k,proto=f1p,emb_lr=f1l,head_ft=f1h,raw_lr=f1r)
    print({a:(round(b,3) if isinstance(b,float) else b) for a,b in r.items()}, flush=True); out.append(r)
with open(f'{RES}/{exp}_adapt.jsonl','a') as f:
    for r in out: f.write(json.dumps(r)+'\n')
