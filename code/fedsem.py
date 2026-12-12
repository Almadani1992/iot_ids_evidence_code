"""Schema-agnostic federated intrusion detection with semantic feature tokens.

Methods (all federated ones use FedAvg over the shared parameters):
  sem      : tokens built from ontology+name descriptors and FiLM-conditioned value encoders (ours)
  sem_noonto / sem_nohash / sem_nofilm / sem_nofam : ablations
  xtab     : per-site free feature embeddings kept local (XTab-style featurizers), shared transformer
  union    : zero-padded union-of-features MLP with presence mask (FedAvg), local native heads
  union_prox: same with FedProx (mu=0.01)
  local    : our model trained on each site alone
  central  : our model trained on the pooled data of all sites (non-federated reference)
  gbdt     : HistGradientBoosting per site (non-federated reference)
"""
import argparse, copy, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score

torch.set_num_threads(2)
DATA = 'data'
SITES = ['ciciot', 'edge', 'nbaiot', 'unsw', 'botiot', 'iot23']
FAMILIES = ['Benign', 'DoS', 'Recon', 'Web', 'BruteForce', 'Spoofing', 'Malware']
NF = len(FAMILIES)


# ------------------------------------------------------------------ data
class Site:
    def __init__(self, name, seed, label_frac=1.0, kshot=None, split=(0.6, 0.1, 0.3)):
        d = np.load(f'{DATA}/{name}.npz', allow_pickle=True)
        self.name = name
        X, y, fam = d['X'], d['y'], d['fam']
        self.feats = list(d['feats']); self.classes = list(d['classes'])
        self.M, self.Hn = torch.tensor(d['M']), torch.tensor(d['Hn'])
        rng = np.random.default_rng(1000 * seed + SITES.index(name) if name in SITES else seed)
        tr, va, te = [], [], []
        for c in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == c))
            n = len(idx); a = int(split[0] * n); b = a + int(split[1] * n)
            t = idx[:a]
            if kshot is not None:
                t = t[:kshot]
            elif label_frac < 1.0:
                t = t[:max(5, int(round(label_frac * len(t))))]
            tr.append(t); va.append(idx[a:b]); te.append(idx[b:])
        tr, va, te = map(np.concatenate, (tr, va, te))
        mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd < 1e-6] = 1.0
        Z = np.clip((X - mu) / sd, -10, 10).astype(np.float32)
        self.Z, self.y, self.fam = torch.tensor(Z), torch.tensor(y), torch.tensor(fam)
        self.tr, self.va, self.te = tr, va, te
        self.d, self.c = X.shape[1], len(self.classes)
        cnt = np.bincount(y[tr], minlength=self.c).astype(float) + 1
        cw = (cnt.sum() / cnt) ** 0.5
        self.cw = torch.tensor(cw / cw.mean(), dtype=torch.float32)  # inverse-sqrt class frequency (train split)

    def batch(self, idx):
        return self.Z[idx], self.y[idx], self.fam[idx]


# ------------------------------------------------------------------ models
class SemEncoder(nn.Module):
    """Maps a site's features to tokens using only their descriptors (shared across sites)."""

    def __init__(self, n_tags, n_hash, D, use_onto=True, use_hash=True, film=True, n_freq=8):
        super().__init__()
        self.use_onto, self.use_hash, self.film = use_onto, use_hash, film
        self.sem = nn.Sequential(nn.Linear(n_tags + n_hash, D), nn.GELU(), nn.Linear(D, D))
        self.freq = nn.Parameter(torch.randn(n_freq) * 0.5)
        self.val = nn.Linear(1 + 2 * n_freq, D)
        self.gb = nn.Linear(D, 2 * D)

    def feat_emb(self, M, Hn):
        m = M if self.use_onto else torch.zeros_like(M)
        h = Hn if self.use_hash else torch.zeros_like(Hn)
        return self.sem(torch.cat([m, h], -1))  # [d, D]

    def forward(self, z, M, Hn):  # z [B, d]
        s = self.feat_emb(M, Hn)  # [d, D]
        a = 2 * math.pi * z.unsqueeze(-1) * self.freq  # [B, d, k]
        psi = torch.cat([z.unsqueeze(-1), torch.sin(a), torch.cos(a)], -1)
        v = self.val(psi)  # [B, d, D]
        if self.film:
            g, b = self.gb(s).chunk(2, -1)
            v = v * (1 + g) + b
        return s.unsqueeze(0) + v


class FreeEncoder(nn.Module):
    """XTab-style data-specific featurizer: one free embedding per feature (kept local)."""

    def __init__(self, d, D, n_freq=8):
        super().__init__()
        self.emb = nn.Parameter(torch.randn(d, D) * 0.1)
        self.freq = nn.Parameter(torch.randn(n_freq) * 0.5)
        self.val = nn.Linear(1 + 2 * n_freq, D)
        self.gb = nn.Linear(D, 2 * D)

    def forward(self, z, M=None, Hn=None):
        s = self.emb
        a = 2 * math.pi * z.unsqueeze(-1) * self.freq
        v = self.val(torch.cat([z.unsqueeze(-1), torch.sin(a), torch.cos(a)], -1))
        g, b = self.gb(s).chunk(2, -1)
        return s.unsqueeze(0) + v * (1 + g) + b


class MAB(nn.Module):
    def __init__(self, D, H, drop):
        super().__init__()
        self.att = nn.MultiheadAttention(D, H, dropout=drop, batch_first=True)
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * D, D))

    def forward(self, q, kv):
        h = q + self.att(self.n1(q), kv, kv, need_weights=False)[0]
        return h + self.ff(self.n2(h))


class SetBackbone(nn.Module):
    """Set Transformer over feature tokens: induced-point attention blocks (ISAB) + attention pooling (PMA).
    Cost is linear in the number of features, and the output does not depend on feature order."""

    def __init__(self, D, L=2, H=4, m=8, drop=0.0):
        super().__init__()
        self.ind = nn.ParameterList([nn.Parameter(torch.randn(1, m, D) * 0.1) for _ in range(L)])
        self.mab1 = nn.ModuleList([MAB(D, H, drop) for _ in range(L)])
        self.mab2 = nn.ModuleList([MAB(D, H, drop) for _ in range(L)])
        self.seed = nn.Parameter(torch.randn(1, 1, D) * 0.1)
        self.pool = MAB(D, H, drop)
        self.norm = nn.LayerNorm(D)

    def forward(self, tok):
        x = tok
        for I, a, b in zip(self.ind, self.mab1, self.mab2):
            h = a(I.expand(x.shape[0], -1, -1), x)
            x = b(x, h)
        return self.norm(self.pool(self.seed.expand(x.shape[0], -1, -1), x)[:, 0])


class Backbone(nn.Module):
    def __init__(self, D, L=2, H=4, drop=0.1):
        super().__init__()
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        layer = nn.TransformerEncoderLayer(D, H, 2 * D, drop, activation='gelu', batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D)

    def forward(self, tok):
        x = torch.cat([self.cls.expand(tok.shape[0], -1, -1), tok], 1)
        return self.norm(self.tf(x)[:, 0])


class TokenModel(nn.Module):
    """Shared part = encoder (if semantic) + backbone + family head; local part = native head (+ free encoder)."""

    def __init__(self, kind, sites, D=32, L=2, bb='set', **kw):
        super().__init__()
        self.kind = kind
        if kind == 'sem':
            self.enc = SemEncoder(sites[0].M.shape[1], sites[0].Hn.shape[1], D, **kw)
        else:
            self.encs = nn.ModuleDict({s.name: FreeEncoder(s.d, D) for s in sites})
        self.bb = SetBackbone(D, L) if bb == 'set' else Backbone(D, L)
        self.fam_head = nn.Linear(D, NF)
        self.heads = nn.ModuleDict({s.name: nn.Linear(D, s.c) for s in sites})

    def embed(self, site, z):
        tok = self.enc(z, site.M, site.Hn) if self.kind == 'sem' else self.encs[site.name](z)
        return self.bb(tok)

    def forward(self, site, z):
        h = self.embed(site, z)
        return self.heads[site.name](h), self.fam_head(h)

    def local_keys(self):
        return [k for k in self.state_dict() if k.startswith('heads.') or k.startswith('encs.')]


class UnionMLP(nn.Module):
    def __init__(self, sites, hidden=128):
        super().__init__()
        cols = []
        for s in sites:
            for f in s.feats:
                key = ('NF:' + f) if s.name in ('unsw', 'botiot') else f'{s.name}:{f}'
                if key not in cols: cols.append(key)
        self.cols = cols
        self.idx = {}
        for s in sites:
            self.idx[s.name] = torch.tensor([cols.index(('NF:' + f) if s.name in ('unsw', 'botiot') else f'{s.name}:{f}')
                                             for f in s.feats])
        U = len(cols)
        self.net = nn.Sequential(nn.Linear(2 * U, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, hidden),
                                 nn.GELU())
        self.fam_head = nn.Linear(hidden, NF)
        self.heads = nn.ModuleDict({s.name: nn.Linear(hidden, s.c) for s in sites})
        self.U = U

    def embed(self, site, z):
        B = z.shape[0]
        x = torch.zeros(B, self.U); m = torch.zeros(B, self.U)
        x[:, self.idx[site.name]] = z; m[:, self.idx[site.name]] = 1
        return self.net(torch.cat([x, m], 1))

    def forward(self, site, z):
        h = self.embed(site, z)
        return self.heads[site.name](h), self.fam_head(h)

    def local_keys(self):
        return [k for k in self.state_dict() if k.startswith('heads.')]


# ------------------------------------------------------------------ training
CLASS_WEIGHT = True


def loss_fn(model, site, idx, lam):
    z, y, fam = site.batch(idx)
    out, fo = model(site, z)
    l = F.cross_entropy(out, y, weight=site.cw if CLASS_WEIGHT else None)
    if lam > 0:
        l = l + lam * F.cross_entropy(fo, fam)
    return l


@torch.no_grad()
def evaluate(model, site, part='te'):
    model.eval()
    idx = getattr(site, part)
    P, PF = [], []
    for i in range(0, len(idx), 2048):
        o, fo = model(site, site.Z[idx[i:i + 2048]])
        P.append(o.softmax(-1)); PF.append(fo.softmax(-1))
    P, PF = torch.cat(P).numpy(), torch.cat(PF).numpy()
    y, fam = site.y[idx].numpy(), site.fam[idx].numpy()
    pred = P.argmax(1)
    att_true = (fam != 0).astype(int)
    benign_cls = [i for i, c in enumerate(site.classes) if c.lower() in ('benign', 'normal')]
    att_score_native = 1 - P[:, benign_cls].sum(1) if benign_cls else None
    r = dict(f1=float(f1_score(y, pred, average='macro')), bacc=float(balanced_accuracy_score(y, pred)),
             acc=float((pred == y).mean()),
             fam_f1=float(f1_score(fam, PF.argmax(1), average='macro', labels=np.unique(fam))),
             auc_fam=float(roc_auc_score(att_true, 1 - PF[:, 0])) if 0 < att_true.mean() < 1 else None)
    if att_score_native is not None and 0 < att_true.mean() < 1:
        r['auc'] = float(roc_auc_score(att_true, att_score_native))
        bpred = (att_score_native > 0.5).astype(int)
        r['det_f1'] = float(f1_score(att_true, bpred)); r['fpr'] = float(bpred[att_true == 0].mean())
        r['dr'] = float(bpred[att_true == 1].mean())
    model.train()
    return r


def local_train(model, site, steps, lr, bs, lam, rng, prox=None, mu=0.0, params=None):
    opt = torch.optim.AdamW(params if params is not None else model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(steps):
        idx = rng.choice(site.tr, min(bs, len(site.tr)), replace=len(site.tr) < bs)
        l = loss_fn(model, site, idx, lam)
        if prox is not None and mu > 0:
            l = l + mu / 2 * sum(((p - prox[n]) ** 2).sum() for n, p in model.named_parameters() if n in prox)
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()


def fedavg(model, sites, rounds, steps, lr, bs, lam, rng, mu=0.0, log=None, eval_every=0):
    local_keys = set(model.local_keys())
    shared = {k: v.clone() for k, v in model.state_dict().items() if k not in local_keys}
    locals_ = {s.name: {k: v.clone() for k, v in model.state_dict().items() if k in local_keys} for s in sites}
    n = np.array([len(s.tr) for s in sites], float); w = n / n.sum()
    for r in range(rounds):
        new = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in shared.items()}
        for s, wi in zip(sites, w):
            sd = model.state_dict(); sd.update(shared); sd.update(locals_[s.name]); model.load_state_dict(sd)
            prox = {k: v.clone() for k, v in shared.items()} if mu > 0 else None
            local_train(model, s, steps, lr, bs, lam, rng, prox=prox, mu=mu)
            sd = model.state_dict()
            for k in shared: new[k] += wi * sd[k].float()
            locals_[s.name] = {k: sd[k].clone() for k in local_keys}
        shared = {k: v.to(shared[k].dtype) for k, v in new.items()}
        if log is not None and eval_every and (r + 1) % eval_every == 0:
            log.append(r + 1)
    return shared, locals_


def load_site(model, shared, locals_, site):
    sd = model.state_dict(); sd.update(shared); sd.update(locals_[site.name]); model.load_state_dict(sd)


def gbdt_eval(site, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    clf.fit(site.Z[site.tr].numpy(), site.y[site.tr].numpy())
    P = clf.predict_proba(site.Z[site.te].numpy())
    full = np.zeros((len(site.te), site.c)); full[:, clf.classes_] = P
    y, fam = site.y[site.te].numpy(), site.fam[site.te].numpy()
    att = (fam != 0).astype(int)
    b = [i for i, c in enumerate(site.classes) if c.lower() in ('benign', 'normal')]
    r = dict(f1=float(f1_score(y, full.argmax(1), average='macro')), acc=float((full.argmax(1) == y).mean()),
             bacc=float(balanced_accuracy_score(y, full.argmax(1))))
    if b and 0 < att.mean() < 1:
        sc = 1 - full[:, b].sum(1); r['auc'] = float(roc_auc_score(att, sc))
        bp = (sc > 0.5).astype(int); r['det_f1'] = float(f1_score(att, bp)); r['fpr'] = float(bp[att == 0].mean())
        r['dr'] = float(bp[att == 1].mean())
    return r
