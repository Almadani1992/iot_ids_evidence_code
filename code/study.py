"""Evidence-based study: all experiments, resumable. Results -> results/study_<exp>.jsonl

e2  leakage inflation: random split of raw (duplicate-preserving) samples vs the clean protocol
e3  in-site ceilings under the clean protocol (LR, RF, GBDT, MLP, Set-Transformer)
e5  label efficiency (k labelled flows per class + the site's unlabelled pool)
e4a same-schema transfer UNSW-NB15 <-> BoT-IoT (NetFlow-v3), family labels
e4b cross-schema federated transfer, leave-one-site-out (semantic Set-Transformer)
"""
import argparse, copy, json, os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, roc_auc_score, balanced_accuracy_score
from fedsem import *

RES = 'results'
AUD = 'audit'
SEEDS = list(range(10))


def done_keys(exp):
    p = f'{RES}/study_{exp}.jsonl'
    if not os.path.exists(p): return set()
    return {json.loads(l)['key'] for l in open(p)}


def write(exp, rec):
    with open(f'{RES}/study_{exp}.jsonl', 'a') as f: f.write(json.dumps(rec) + '\n')


def gb(seed, leaf=20):
    # lr 0.1 without regularisation diverged on Edge-IIoTset for some seeds; this setting was stable everywhere
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0,
                                          min_samples_leaf=leaf, random_state=seed)


def metrics(y, P, classes, fam=None):
    """P: class probabilities aligned to range(len(classes))."""
    pred = P.argmax(1)
    r = dict(f1=float(f1_score(y, pred, average='macro', labels=np.arange(len(classes)))),
             bacc=float(balanced_accuracy_score(y, pred)), acc=float((pred == y).mean()))
    b = [i for i, c in enumerate(classes) if str(c).lower() in ('benign', 'normal')]
    if b:
        att = (~np.isin(y, b)).astype(int)
        if 0 < att.mean() < 1:
            sc = 1 - P[:, b].sum(1)
            r['auc'] = float(roc_auc_score(att, sc))
            bp = (sc > 0.5).astype(int)
            r['det_f1'] = float(f1_score(att, bp)); r['fpr'] = float(bp[att == 0].mean()); r['dr'] = float(bp[att == 1].mean())
    return r


def proba(clf, X, c):
    P = np.zeros((len(X), c)); P[:, clf.classes_] = clf.predict_proba(X); return P


# ------------------------------------------------------------------ E2 leakage
def slog(x):
    return (np.sign(x) * np.log1p(np.abs(x))).astype(np.float32)


def e2(seeds):
    exp = 'e2'; dk = done_keys(exp)
    for ds in ['edge', 'nbaiot', 'unsw', 'botiot']:
        d = np.load(f'{AUD}/{ds}_rawsample.npz', allow_pickle=True)
        X = slog(np.nan_to_num(d['X'])); lab = d['lab'].astype(str)
        df = pd.DataFrame(X); df['_l'] = lab
        clean = df.drop_duplicates()
        amb = clean.duplicated(subset=list(range(X.shape[1])), keep=False)
        clean = clean[~amb]
        cnt = clean['_l'].value_counts(); classes = sorted([c for c, n in cnt.items() if n >= 100])
        fcols = list(range(X.shape[1]))
        conf_h = df.drop_duplicates().duplicated(subset=fcols, keep=False)
        conf_vecs = set(map(bytes, df.drop_duplicates()[conf_h][fcols].values))
        noconf = df[[bytes(r) not in conf_vecs for r in df[fcols].values]]
        for proto, D in [('raw_random_split', df), ('clean', clean), ('dups_kept_no_conflicts', noconf)]:
            D = D[D['_l'].isin(classes)]
            for seed in seeds:
                key = f'{ds}|{proto}|{seed}'
                if key in dk: continue
                rng = np.random.default_rng(seed)
                tr, te = [], []
                for c in classes:
                    idx = rng.permutation(np.flatnonzero(D['_l'].values == c))[:5000]
                    a = int(0.7 * len(idx)); tr.append(idx[:a]); te.append(idx[a:])
                tr, te = np.concatenate(tr), np.concatenate(te)
                Xa = D[list(range(X.shape[1]))].values; y = np.array([classes.index(c) for c in D['_l']])
                # share of test rows whose exact feature vector also occurs in the training rows
                trs = set(map(bytes, Xa[tr])); seen = float(np.mean([bytes(r) in trs for r in Xa[te]]))
                clf = gb(seed).fit(Xa[tr], y[tr])
                r = metrics(y[te], proba(clf, Xa[te], len(classes)), classes)
                write(exp, dict(key=key, ds=ds, proto=proto, seed=seed, n_classes=len(classes), classes=classes,
                                test_seen_in_train=seen, **r))
                print(key, round(r['f1'], 4), round(seen, 3), flush=True)


# ------------------------------------------------------------------ E3 in-site ceilings
def e3(seeds, methods):
    exp = 'e3'; dk = done_keys(exp)
    for seed in seeds:
        for site in SITES:
            s = None
            for m in methods:
                key = f'{site}|{m}|{seed}'
                if key in dk: continue
                s = s or Site(site, seed)
                Xtr, ytr, Xte, yte = s.Z[s.tr].numpy(), s.y[s.tr].numpy(), s.Z[s.te].numpy(), s.y[s.te].numpy()
                t0 = time.time()
                if m == 'settrans':
                    torch.manual_seed(seed); rng = np.random.default_rng(seed)
                    model = TokenModel('sem', [s], D=32, L=1)
                    local_train(model, s, 1600, 3e-3, 128, 0.5, rng)
                    model.eval()
                    with torch.no_grad():
                        P = torch.cat([model(s, s.Z[s.te][i:i + 4096])[0].softmax(-1) for i in range(0, len(s.te), 4096)]).numpy()
                else:
                    clf = {'lr': lambda: LogisticRegression(max_iter=3000),
                           'rf': lambda: RandomForestClassifier(200, n_jobs=2, random_state=seed),
                           'gbdt': lambda: gb(seed),
                           'mlp': lambda: MLPClassifier((128, 128), early_stopping=True, max_iter=200, random_state=seed)}[m]()
                    clf.fit(Xtr, ytr); P = proba(clf, Xte, s.c)
                r = metrics(yte, P, s.classes)
                write(exp, dict(key=key, site=site, method=m, seed=seed, secs=time.time() - t0, **r))
                print(key, round(r['f1'], 4), round(time.time() - t0, 1), flush=True)



def kview(full, site, seed, k):
    """Few-label view of a site: same rows and the SAME standardisation as `full`
    (statistics of the full training split, which needs no labels), training indices = k per class."""
    v = copy.copy(full)
    v.tr = Site(site, seed, kshot=k).tr
    cnt = np.bincount(full.y[v.tr].numpy(), minlength=full.c).astype(float) + 1
    cw = (cnt.sum() / cnt) ** 0.5
    v.cw = torch.tensor(cw / cw.mean(), dtype=torch.float32)
    return v

# ------------------------------------------------------------------ E5 label efficiency
POOL = 10000


def self_train(Xl, yl, Xu, seed, rounds=2, thr=0.95, cap=1000):
    clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, l2_regularization=1.0, min_samples_leaf=2, random_state=seed).fit(Xl, yl)
    for _ in range(rounds):
        P = clf.predict_proba(Xu); conf = P.max(1); lab = clf.classes_[P.argmax(1)]
        keep = [np.flatnonzero((lab == c) & (conf >= thr))[np.argsort(-conf[(lab == c) & (conf >= thr)])][:cap]
                for c in np.unique(lab)]
        keep = np.concatenate(keep) if keep else np.array([], int)
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, l2_regularization=1.0, min_samples_leaf=2, random_state=seed).fit(
            np.vstack([Xl, Xu[keep]]), np.concatenate([yl, lab[keep]]))
    return clf


def e5(seeds, kshots=(5, 20, 100)):
    from ssl_pilot import ssl_pretrain
    exp = 'e5'; dk = done_keys(exp)
    for seed in seeds:
        for site in SITES:
            if all(f'{site}|{k}|{seed}' in dk for k in kshots): continue
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            full = Site(site, seed)
            pool = full.tr if len(full.tr) <= POOL else rng.choice(full.tr, POOL, replace=False)
            model = TokenModel('sem', [full], D=32, L=1)
            init = copy.deepcopy(model.state_dict())
            t0 = time.time(); ssl_pretrain(model, full, 1500, 2e-3, 256, rng); t_ssl = time.time() - t0
            pre = copy.deepcopy(model.state_dict()); model.eval()
            with torch.no_grad():
                E = torch.cat([model.embed(full, full.Z[i:i + 4096]) for i in range(0, len(full.Z), 4096)]).numpy()
            Xr = full.Z.numpy(); Xc = np.hstack([Xr, E]); te = full.te; yte = full.y[te].numpy()
            for k in kshots:
                key = f'{site}|{k}|{seed}'
                if key in dk: continue
                s = kview(full, site, seed, k); L = s.tr; yl = full.y[L].numpy(); U = np.setdiff1d(pool, L)
                r = dict(key=key, site=site, k=k, seed=seed, ssl_secs=t_ssl, netfix=True)
                f = lambda clf, X: metrics(yte, proba(clf, X[te], full.c), full.classes)
                r['gbdt'] = f(gb(seed, 2).fit(Xr[L], yl), Xr)
                r['gbdt_self'] = f(self_train(Xr[L], yl, Xr[U], seed), Xr)
                r['gbdt_ssl'] = f(gb(seed, 2).fit(Xc[L], yl), Xc)
                r['gbdt_ssl_self'] = f(self_train(Xc[L], yl, Xc[U], seed), Xc)
                r['lr'] = f(LogisticRegression(max_iter=3000).fit(Xr[L], yl), Xr)
                for name, st in [('net_scratch', init), ('net_ssl', pre)]:
                    model.load_state_dict(st)
                    local_train(model, s, 200, 1e-3, min(128, len(L)), 0.5, rng)
                    model.eval()
                    with torch.no_grad():
                        P = torch.cat([model(full, full.Z[te][i:i + 4096])[0].softmax(-1) for i in range(0, len(te), 4096)]).numpy()
                    r[name] = metrics(yte, P, full.classes)
                write(exp, r)
                print(key, {m: round(r[m]['f1'], 3) for m in ['gbdt', 'gbdt_self', 'gbdt_ssl', 'gbdt_ssl_self', 'lr', 'net_scratch', 'net_ssl']},
                      flush=True)


# ------------------------------------------------------------------ E4a same-schema transfer
def e4a(seeds, kshots=(5, 20, 100)):
    exp = 'e4a'; dk = done_keys(exp)
    SH = ['Benign', 'DoS', 'Recon', 'Malware']
    for seed in seeds:
        S = {n: Site(n, seed) for n in ['unsw', 'botiot']}
        assert S['unsw'].feats == S['botiot'].feats
        for src, tgt in [('unsw', 'botiot'), ('botiot', 'unsw')]:
            a, b = S[src], S[tgt]
            # raw (unscaled) features so that both sites live in the same space; GBDT needs no scaling
            def raw(s, idx):
                return (s.Z[idx].numpy())  # per-site standardised; also evaluated below with shared scaling
            fa, fb = a.fam.numpy(), b.fam.numpy()
            ya = np.array([SH.index(FAMILIES[i]) for i in fa]); yb = np.array([SH.index(FAMILIES[i]) for i in fb])
            for scaling in ['per_site', 'source_stats']:
                key = f'{src}>{tgt}|{scaling}|{seed}'
                if key in dk: continue
                d_a = np.load(f'{DATA}/{src}.npz'); d_b = np.load(f'{DATA}/{tgt}.npz')
                if scaling == 'per_site':
                    Xa, Xb = a.Z.numpy(), b.Z.numpy()
                else:  # both sites standardised with the SOURCE training statistics (no target statistics used)
                    mu = d_a['X'][a.tr].mean(0); sd = d_a['X'][a.tr].std(0); sd[sd < 1e-6] = 1
                    Xa = np.clip((d_a['X'] - mu) / sd, -10, 10); Xb = np.clip((d_b['X'] - mu) / sd, -10, 10)
                tgt_cls = sorted(np.unique(yb[b.te])); names = [SH[i] for i in range(4)]
                r = dict(key=key, src=src, tgt=tgt, scaling=scaling, seed=seed)
                clf = gb(seed).fit(Xa[a.tr], ya[a.tr])
                P = proba(clf, Xb[b.te], 4)
                r['zero_shot'] = metrics(yb[b.te], P, names)
                r['zero_shot']['f1_shared'] = float(f1_score(yb[b.te], P.argmax(1), average='macro', labels=tgt_cls))
                clf = gb(seed).fit(Xb[b.tr], yb[b.tr]); P = proba(clf, Xb[b.te], 4)
                r['in_site'] = metrics(yb[b.te], P, names)
                r['in_site']['f1_shared'] = float(f1_score(yb[b.te], P.argmax(1), average='macro', labels=tgt_cls))
                for k in kshots:
                    rng = np.random.default_rng(seed)
                    Lk = np.concatenate([rng.permutation(b.tr[yb[b.tr] == c])[:k] for c in np.unique(yb[b.tr])])
                    c1 = gb(seed, 2).fit(Xb[Lk], yb[Lk]); P1 = proba(c1, Xb[b.te], 4)
                    c2 = gb(seed, 2).fit(np.vstack([Xa[a.tr], Xb[Lk]]), np.concatenate([ya[a.tr], yb[Lk]]))
                    P2 = proba(c2, Xb[b.te], 4)
                    r[f'k{k}_target_only'] = float(f1_score(yb[b.te], P1.argmax(1), average='macro', labels=tgt_cls))
                    r[f'k{k}_source_plus_target'] = float(f1_score(yb[b.te], P2.argmax(1), average='macro', labels=tgt_cls))
                write(exp, r)
                print(key, round(r['zero_shot']['auc'], 3), round(r['zero_shot']['f1_shared'], 3),
                      round(r['in_site']['f1_shared'], 3), flush=True)


# ------------------------------------------------------------------ E4b cross-schema federated LOSO
def e4b(seeds, kshots=(5, 20, 100)):
    from sklearn.linear_model import LogisticRegression as LR
    exp = 'e4b'; dk = done_keys(exp)
    for seed in seeds:
        for held in SITES:
            key0 = f'{held}|{seed}'
            if key0 in dk: continue
            torch.manual_seed(seed); rng = np.random.default_rng(seed)
            others = [Site(s, seed) for s in SITES if s != held]; full = Site(held, seed)
            model = TokenModel('sem', others + [full], D=32, L=1)
            init = copy.deepcopy(model.state_dict())
            t0 = time.time()
            shared, _ = fedavg(model, others, 25, 40, 3e-3, 128, 0.5, rng)
            sd = model.state_dict(); sd.update(shared); model.load_state_dict(sd); fed = copy.deepcopy(sd)
            t_fed = time.time() - t0
            z = evaluate(model, full)
            r = dict(key=key0, held=held, seed=seed, fed_secs=t_fed, zero_shot_auc_fam=z['auc_fam'], zero_shot_fam_f1=z['fam_f1'])
            te = full.te; yte = full.y[te].numpy()
            for k in kshots:
                s = kview(full, held, seed, k); L = s.tr; yl = full.y[L].numpy()
                for name, st in [('fed_ft', fed), ('scratch_ft', init)]:
                    model.load_state_dict(st)
                    local_train(model, s, 200, 1e-3, min(128, len(L)), 0.5, rng)
                    r[f'k{k}_{name}'] = evaluate(model, full)['f1']
                model.load_state_dict(fed); model.eval()
                with torch.no_grad():
                    Htr = model.embed(full, full.Z[L]).numpy(); Hte = model.embed(full, full.Z[te]).numpy()
                r[f'k{k}_fed_probe'] = float(f1_score(yte, LR(max_iter=3000).fit(Htr, yl).predict(Hte), average='macro',
                                                      labels=np.arange(full.c)))
                r[f'k{k}_gbdt'] = metrics(yte, proba(gb(seed, 2).fit(full.Z[L].numpy(), yl), full.Z[te].numpy(), full.c),
                                          full.classes)['f1']
            write(exp, r)
            print(key0, round(t_fed), {k: round(v, 3) for k, v in r.items() if isinstance(v, float) and (k.startswith('k') or k.startswith('zero'))}, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('exp'); ap.add_argument('--seeds', default='0-9')
    ap.add_argument('--methods', default='lr,rf,gbdt,mlp,settrans')
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split('-')) if '-' in a.seeds else (int(a.seeds), int(a.seeds))
    seeds = list(range(lo, hi + 1))
    dict(e2=lambda: e2(seeds), e3=lambda: e3(seeds, a.methods.split(',')), e5=lambda: e5(seeds),
         e4a=lambda: e4a(seeds), e4b=lambda: e4b(seeds))[a.exp]()
