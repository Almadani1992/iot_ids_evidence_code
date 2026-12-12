"""Pilot: label selection + label propagation under a small total labelling budget B (one site, centralised).
Selection is label-free; the oracle reveals labels only for the selected flows."""
import sys, json, time, numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.semi_supervised import LabelSpreading
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from fedsem import Site

POOL_MAX = 20000


def typical_select(Z, B, seed, knn=20):
    km = MiniBatchKMeans(n_clusters=B, random_state=seed, n_init=3, batch_size=4096).fit(Z)
    lab = km.labels_
    sel = []
    for c in range(B):
        idx = np.flatnonzero(lab == c)
        if len(idx) == 0: continue
        if len(idx) <= 2:
            sel.append(idx[0]); continue
        k = min(knn, len(idx) - 1)
        d, _ = NearestNeighbors(n_neighbors=k + 1).fit(Z[idx]).kneighbors(Z[idx])
        typ = 1.0 / (d[:, 1:].mean(1) + 1e-9)
        sel.append(idx[typ.argmax()])
    return np.array(sel)


def fit_eval(Xtr, ytr, Xte, yte, ncls, seed):
    if len(np.unique(ytr)) < 2:
        pred = np.full(len(yte), ytr[0])
    else:
        clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(Xtr, ytr)
        pred = clf.predict(Xte)
    return float(f1_score(yte, pred, average='macro', labels=np.arange(ncls)))


def run(site, seed, budgets):
    s = Site(site, seed)
    rng = np.random.default_rng(seed)
    pool = s.tr if len(s.tr) <= POOL_MAX else rng.choice(s.tr, POOL_MAX, replace=False)
    Z = s.Z[pool].numpy(); y = s.y[pool].numpy()
    Zte = s.Z[s.te].numpy(); yte = s.y[s.te].numpy()
    out = []
    full = fit_eval(Z, y, Zte, yte, s.c, seed)
    for B in budgets:
        sels = {'random': rng.choice(len(pool), B, replace=False), 'typical': typical_select(Z, B, seed)}
        for sname, sel in sels.items():
            r = dict(site=site, seed=seed, B=B, sel=sname, classes_hit=int(len(np.unique(y[sel]))), n_classes=s.c,
                     full=full)
            r['labeled_only'] = fit_eval(Z[sel], y[sel], Zte, yte, s.c, seed)
            yl = np.full(len(pool), -1); yl[sel] = y[sel]
            ls = LabelSpreading(kernel='knn', n_neighbors=10, alpha=0.2, max_iter=50).fit(Z, yl)
            yp = ls.transduction_
            r['prop_acc'] = float((yp == y).mean())
            r['propagated'] = fit_eval(Z, yp, Zte, yte, s.c, seed)
            out.append(r)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    return out


if __name__ == '__main__':
    site = sys.argv[1]; seeds = [int(x) for x in sys.argv[2].split(',')]
    for sd in seeds:
        for r in run(site, sd, [50, 100, 200, 500]):
            with open('results/pilots/pilot_al.jsonl', 'a') as f: f.write(json.dumps(r) + '\n')
