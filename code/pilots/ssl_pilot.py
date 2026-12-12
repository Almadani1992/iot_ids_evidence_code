"""Pilot: self-supervised pretraining on the site's own unlabelled training pool (labels never used),
then k-shot fine-tuning. Pretext task: feature-subset contrast (two random subsets of the flow's
feature tokens must map to nearby embeddings; other flows in the batch are negatives)."""
import sys, json, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from fedsem import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score


def ssl_pretrain(model, site, steps, lr, bs, rng, keep=0.6, tau=0.2):
    proj = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32))
    opt = torch.optim.AdamW(list(model.enc.parameters()) + list(model.bb.parameters()) + list(proj.parameters()),
                            lr=lr, weight_decay=1e-4)
    d = site.d
    for t in range(steps):
        idx = rng.choice(site.tr, bs, replace=False)
        z = site.Z[idx]
        tok = model.enc(z, site.M, site.Hn)  # [B, d, D]
        hs = []
        for _ in range(2):
            m = max(2, int(keep * d))
            sub = torch.tensor(rng.choice(d, m, replace=False))
            noise = tok[:, sub] + 0.05 * torch.randn_like(tok[:, sub])
            hs.append(F.normalize(proj(model.bb(noise)), dim=-1))
        logits = hs[0] @ hs[1].T / tau
        lab = torch.arange(bs)
        loss = (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def run(site_name, seed, kshots, ssl_steps=1500):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    full = Site(site_name, seed)
    model = TokenModel('sem', [full], D=32, L=1)
    init = copy.deepcopy(model.state_dict())
    ssl_pretrain(model, full, ssl_steps, 2e-3, 256, rng)
    pre = copy.deepcopy(model.state_dict())
    out = []
    for k in kshots:
        s = Site(site_name, seed, kshot=k)
        r = dict(site=site_name, seed=seed, k=k)
        for name, st in [('scratch', init), ('ssl', pre)]:
            model.load_state_dict(st)
            local_train(model, s, 200, 1e-3, min(128, len(s.tr)), 0.5, rng)
            r[name + '_ft'] = evaluate(model, s)['f1']
        model.load_state_dict(pre); model.eval()
        with torch.no_grad():
            Htr = model.embed(s, s.Z[s.tr]).numpy(); Hte = model.embed(s, s.Z[s.te]).numpy()
        r['ssl_probe'] = float(f1_score(s.y[s.te], LogisticRegression(max_iter=3000).fit(Htr, s.y[s.tr]).predict(Hte),
                                        average='macro'))
        r['raw_lr'] = float(f1_score(s.y[s.te], LogisticRegression(max_iter=3000).fit(s.Z[s.tr], s.y[s.tr]).predict(s.Z[s.te]),
                                     average='macro'))
        r['gbdt'] = gbdt_eval(s, seed)['f1']
        print(json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()}), flush=True)
        out.append(r)
    with open('results/pilots/ssl_pilot.jsonl', 'a') as f:
        for r in out: f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    for s in sys.argv[1].split(','):
        run(s, int(sys.argv[2]), [5, 20, 100])
