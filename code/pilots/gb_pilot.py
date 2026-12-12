"""Pilot: label-efficient gradient boosting on one site.
gbdt_tuned : HistGB with small leaves (valid for k-shot)
self_train : gbdt_tuned + 2 rounds of confident pseudo-labels (p>=0.95) on the unlabelled pool
ssl_gbdt   : gbdt_tuned on [raw features, SSL embedding] (SSL trained on the unlabelled pool, no labels)
ssl_self   : both"""
import sys, json, copy, numpy as np, torch
from fedsem import *
from ssl_pilot import ssl_pretrain
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

POOL = 20000


def gb(seed):
    return HistGradientBoostingClassifier(max_iter=200, min_samples_leaf=2, learning_rate=0.1, random_state=seed)


def f1(clf, X, y, c):
    return float(f1_score(y, clf.predict(X), average='macro', labels=np.arange(c)))


def self_train(Xl, yl, Xu, seed, rounds=2, thr=0.95, cap_per_class=2000):
    clf = gb(seed).fit(Xl, yl)
    for _ in range(rounds):
        P = clf.predict_proba(Xu); conf = P.max(1); lab = clf.classes_[P.argmax(1)]
        keep = []
        for c in np.unique(lab):
            idx = np.flatnonzero((lab == c) & (conf >= thr))
            idx = idx[np.argsort(-conf[idx])][:cap_per_class]  # class-balanced cap on pseudo-labels
            keep.append(idx)
        keep = np.concatenate(keep) if keep else np.array([], int)
        clf = gb(seed).fit(np.vstack([Xl, Xu[keep]]), np.concatenate([yl, lab[keep]]))
    return clf


def run(site, seed, kshots):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    full = Site(site, seed)
    pool = full.tr if len(full.tr) <= POOL else rng.choice(full.tr, POOL, replace=False)
    model = TokenModel('sem', [full], D=32, L=1)
    ssl_pretrain(model, full, 1500, 2e-3, 256, rng); model.eval()
    with torch.no_grad():
        E = torch.cat([model.embed(full, full.Z[i:i + 4096]) for i in range(0, len(full.Z), 4096)]).numpy()
    Xraw = full.Z.numpy(); Xcat = np.hstack([Xraw, E])
    yte = full.y[full.te].numpy()
    out = []
    for k in kshots:
        s = Site(site, seed, kshot=k)  # same split; s.tr is the k-shot labelled subset
        L = s.tr; yl = full.y[L].numpy()
        U = np.setdiff1d(pool, L)
        r = dict(site=site, seed=seed, k=k)
        r['gbdt_tuned'] = f1(gb(seed).fit(Xraw[L], yl), Xraw[full.te], yte, full.c)
        r['self_train'] = f1(self_train(Xraw[L], yl, Xraw[U], seed), Xraw[full.te], yte, full.c)
        r['ssl_gbdt'] = f1(gb(seed).fit(Xcat[L], yl), Xcat[full.te], yte, full.c)
        r['ssl_self'] = f1(self_train(Xcat[L], yl, Xcat[U], seed), Xcat[full.te], yte, full.c)
        print(json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()}), flush=True)
        out.append(r)
    r = dict(site=site, seed=seed, k='full', gbdt_tuned=f1(gb(seed).fit(Xraw[full.tr], full.y[full.tr].numpy()),
                                                         Xraw[full.te], yte, full.c))
    print(json.dumps(r), flush=True); out.append(r)
    with open('results/pilots/gb_pilot.jsonl', 'a') as f:
        for r in out: f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    for s in sys.argv[1].split(','):
        run(s, int(sys.argv[2]), [5, 20, 100])
