import sys, time, numpy as np, torch
from fedsem import *
site=sys.argv[1]; lr=float(sys.argv[2]); D=int(sys.argv[3]); bs=int(sys.argv[4])
torch.manual_seed(0); rng=np.random.default_rng(0)
s=Site(site,0); m=TokenModel("sem",[s],D=D,L=int(sys.argv[5]) if len(sys.argv)>5 else 2)
t=time.time()
for blk in range(6):
    local_train(m,s,250,lr,bs,0.5,rng)
    r=evaluate(m,s,'va'); print(site, lr, D, bs, (blk+1)*250, round(r['f1'],3), round(time.time()-t), flush=True)
