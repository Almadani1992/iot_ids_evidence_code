"""Data diagnostics added in the revision (all under the clean protocol of study.py).

e6  per-class analysis of every benchmark, 10 seeds:
    * GBDT (same configuration and split as e3) -> per-class F1, confusion matrix, error
    * k-nearest-neighbour class purity of every test flow (k = 10, training flows as reference)
    * 1-NN error and the Cover-Hart lower bound of the Bayes error it implies
e7  same-schema network-gap analysis, UNSW-NB15 vs BoT-IoT (NetFlow-v3), 5 seeds:
    * how well a classifier separates the two NETWORKS for the same traffic family
      (Benign, DoS, Recon) vs how well it separates attack from benign WITHIN a network
    * centroid-based network-gap ratio
    * a 2-D t-SNE map of a stratified subsample (seed 0) for the figure
Results -> results/study_e6.jsonl, results/study_e7.jsonl, results/tsne_netflow.npz
"""
import json, os, sys, time
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.manifold import TSNE
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study import gb, proba, RES, SITES as _S
from fedsem import Site, DATA, FAMILIES

SITES = ['ciciot', 'edge', 'nbaiot', 'unsw', 'botiot', 'iot23']


def done(exp):
    p = f'{RES}/study_{exp}.jsonl'
    return set() if not os.path.exists(p) else {json.loads(l)['key'] for l in open(p)}


def write(exp, rec):
    with open(f'{RES}/study_{exp}.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')


def cover_hart_lower(r1, c):
    """Lower bound of the Bayes error implied by the asymptotic 1-NN error r1 (Cover and Hart, 1967)."""
    r1 = min(r1, (c - 1) / c)
    return (c - 1) / c * (1 - np.sqrt(max(0.0, 1 - c / (c - 1) * r1)))


def e6(seeds=range(10), k=10):
    dk = done('e6')
    for seed in seeds:
        for site in SITES:
            key = f'{site}|{seed}'
            if key in dk: continue
            t0 = time.time()
            s = Site(site, seed)
            Xtr, ytr = s.Z[s.tr].numpy(), s.y[s.tr].numpy()
            Xte, yte = s.Z[s.te].numpy(), s.y[s.te].numpy()
            clf = gb(seed).fit(Xtr, ytr)
            pred = proba(clf, Xte, s.c).argmax(1)
            f1c = f1_score(yte, pred, average=None, labels=np.arange(s.c))
            cm = confusion_matrix(yte, pred, labels=np.arange(s.c))
            nn = NearestNeighbors(n_neighbors=k, n_jobs=2).fit(Xtr)
            _, ind = nn.kneighbors(Xte)
            same = (ytr[ind] == yte[:, None])
            purity_c = [float(same[yte == c].mean()) for c in range(s.c)]
            nn1 = ytr[ind[:, 0]]
            r1 = float((nn1 != yte).mean())
            r1_c = [float((nn1[yte == c] != c).mean()) for c in range(s.c)]
            rec = dict(key=key, site=site, seed=seed, classes=[str(c) for c in s.classes],
                       gbdt_f1_macro=float(f1c.mean()), gbdt_f1_class=f1c.tolist(), gbdt_err=float((pred != yte).mean()),
                       confusion=cm.tolist(), knn_k=k, knn_purity_class=purity_c, nn1_err=r1, nn1_err_class=r1_c,
                       bayes_lower=float(cover_hart_lower(r1, s.c)), n_test=int(len(yte)), secs=time.time() - t0)
            write('e6', rec)
            print(key, round(rec['gbdt_f1_macro'], 4), round(r1, 4), round(rec['bayes_lower'], 4), round(rec['gbdt_err'], 4), flush=True)


def load_raw(name):
    d = np.load(f'{DATA}/{name}.npz', allow_pickle=True)
    return d['X'], d['fam'], FAMILIES, [str(f) for f in d['feats']]


def sep_auc(A, B, seed):
    """5-fold out-of-fold AUROC of a GBDT that tells rows of A from rows of B (balanced by subsampling)."""
    rng = np.random.default_rng(seed); n = min(len(A), len(B), 3000)
    A = A[rng.permutation(len(A))[:n]]; B = B[rng.permutation(len(B))[:n]]
    X = np.vstack([A, B]); y = np.r_[np.zeros(n), np.ones(n)]
    sc = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        sc[te] = gb(seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, sc))


def e7(seeds=range(5)):
    dk = done('e7')
    Xu, fu, nu, cu = load_raw('unsw'); Xb, fb, nb, cb = load_raw('botiot')
    assert cu == cb, 'schemas differ'
    # joint standardisation (union of both sites): the most favourable case for transfer
    Xall = np.vstack([Xu, Xb]); mu, sd = Xall.mean(0), Xall.std(0); sd[sd < 1e-6] = 1
    Zu, Zb = np.clip((Xu - mu) / sd, -10, 10), np.clip((Xb - mu) / sd, -10, 10)
    # fam is an index into the shared family vocabulary FAMILIES
    fu_n = np.array(nu)[fu]; fb_n = np.array(nb)[fb]
    for seed in seeds:
        key = f'unsw_botiot|{seed}'
        if key in dk: continue
        r = dict(key=key, seed=seed)
        for fam in ['Benign', 'DoS', 'Recon']:
            r[f'site_auc_{fam}'] = sep_auc(Zu[fu_n == fam], Zb[fb_n == fam], seed)
        r['attack_auc_unsw'] = sep_auc(Zu[fu_n == 'Benign'], Zu[fu_n != 'Benign'], seed)
        r['attack_auc_botiot'] = sep_auc(Zb[fb_n == 'Benign'], Zb[fb_n != 'Benign'], seed)
        cub, cbb = Zu[fu_n == 'Benign'].mean(0), Zb[fb_n == 'Benign'].mean(0)
        cua, cba = Zu[fu_n != 'Benign'].mean(0), Zb[fb_n != 'Benign'].mean(0)
        r['gap_ratio_benign'] = float(np.linalg.norm(cub - cbb) / (0.5 * (np.linalg.norm(cua - cub) + np.linalg.norm(cba - cbb))))
        for fam in ['DoS', 'Recon']:
            cu_f, cb_f = Zu[fu_n == fam].mean(0), Zb[fb_n == fam].mean(0)
            r[f'gap_ratio_{fam}'] = float(np.linalg.norm(cu_f - cb_f) / (0.5 * (np.linalg.norm(cu_f - cub) + np.linalg.norm(cb_f - cbb))))
        write('e7', r); print(r, flush=True)
    # t-SNE map, seed 0, 600 flows per (site, family)
    out = f'{RES}/tsne_netflow.npz'
    if not os.path.exists(out):
        rng = np.random.default_rng(0); P, S, F = [], [], []
        for Z, fn, site in [(Zu, fu_n, 'UNSW-NB15'), (Zb, fb_n, 'BoT-IoT')]:
            for fam in ['Benign', 'DoS', 'Recon']:
                idx = rng.permutation(np.flatnonzero(fn == fam))[:600]
                P.append(Z[idx]); S += [site] * len(idx); F += [fam] * len(idx)
        P = np.vstack(P)
        E = TSNE(2, perplexity=40, init='pca', random_state=0).fit_transform(P)
        np.savez(out, E=E, site=np.array(S), fam=np.array(F))
        print('tsne saved', E.shape)


if __name__ == '__main__':
    which = sys.argv[1:] or ['e6', 'e7']
    if 'e6' in which: e6()
    if 'e7' in which: e7()
