"""E1 data audit: exact duplicate rows and conflicting labels in the raw releases we hold.
Also saves raw (duplicate-preserving) per-class samples for the leakage experiment (E2).

A row's identity is the exact tuple of its feature values (identifier columns excluded).
duplicate rows   = rows - distinct feature vectors (with label)
conflicting      = feature vectors that occur with more than one label (all their rows counted)
"""
import io, json, os, sys, tarfile, glob
import numpy as np, pandas as pd

OUT = 'audit'
os.makedirs(OUT, exist_ok=True)
SAMPLE = 20000
rng = np.random.default_rng(7)


def row_hash(X):
    X = np.ascontiguousarray(np.nan_to_num(X.astype(np.float64), nan=-9.99e300, posinf=9.99e300, neginf=-9.98e300))
    v = X.view(np.uint8).reshape(len(X), -1)
    # 64-bit hash of the raw bytes of every row (collision probability negligible at this scale)
    h = pd.util.hash_array(np.array([r.tobytes() for r in v], dtype=object))
    return h


def stats(h, lab):
    df = pd.DataFrame({'h': h, 'l': lab})
    n = len(df)
    n_dist = df.drop_duplicates().shape[0]
    per = df.drop_duplicates().groupby('h').l.nunique()
    conf_vec = per[per > 1].index
    conf_rows = int(df.h.isin(conf_vec).sum())
    return dict(rows=n, distinct_rows=n_dist, duplicate_rows=n - n_dist, duplicate_pct=100 * (n - n_dist) / n,
                conflicting_vectors=int(len(conf_vec)), rows_in_conflicting_vectors=conf_rows,
                conflicting_pct=100 * conf_rows / n)


def save_sample(name, X, lab, feats):
    keep = []
    for c in np.unique(lab):
        idx = np.flatnonzero(lab == c)
        keep.append(rng.choice(idx, min(SAMPLE, len(idx)), replace=False))
    keep = np.sort(np.concatenate(keep))
    np.savez_compressed(f'{OUT}/{name}_rawsample.npz', X=X[keep].astype(np.float32), lab=lab[keep], feats=np.array(feats))


def edge():
    df = pd.read_csv('raw/edge_ml.csv', low_memory=False)
    feats = [str(f) for f in np.load('raw/prepared/edge.npz', allow_pickle=True)['feature_names']]
    feats = [f for f in feats if f != 'udp.stream']  # identifier, excluded as in the site files
    for c in feats:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.factorize(df[c].astype(str))[0]
    X = df[feats].to_numpy(np.float64); lab = df['Attack_type'].astype(str).to_numpy()
    s = stats(row_hash(X), lab); s.update(dataset='Edge-IIoTset (ML release)', features=len(feats))
    per = {}
    for c in np.unique(lab):
        m = lab == c; per[c] = stats(row_hash(X[m]), lab[m])['duplicate_pct']
    s['duplicate_pct_per_class'] = per
    save_sample('edge', X, lab, feats)
    return s


def nbaiot():
    H, L, D = [], [], []
    samples = {}
    feats = None
    for tg in sorted(glob.glob('raw/nbaiot/*.tar.gz')):
        dev = os.path.basename(tg)[:-7]
        with tarfile.open(tg) as t:
            for m in t.getmembers():
                if not m.name.endswith('.csv'): continue
                base = os.path.basename(m.name)[:-4]
                if 'benign' in base: cls = 'benign'
                elif 'gafgyt' in m.name: cls = 'gafgyt_' + base
                elif 'mirai' in m.name: cls = 'mirai_' + base
                else: continue
                df = pd.read_csv(t.extractfile(m))
                feats = list(df.columns)
                X = df.to_numpy(np.float64)
                h = row_hash(X)
                H.append(h); L.append(np.array([cls] * len(h))); D.append(np.array([dev] * len(h)))
                k = min(len(X), 4000)
                idx = rng.choice(len(X), k, replace=False)
                samples.setdefault(cls, []).append(X[idx])
                print(dev, cls, len(X), flush=True)
    h = np.concatenate(H); lab = np.concatenate(L); dev = np.concatenate(D)
    s = stats(h, lab); s.update(dataset='N-BaIoT (9 devices)', features=len(feats))
    per = {}
    for c in np.unique(lab):
        m = lab == c; st = stats(h[m], lab[m])
        per[c] = dict(rows=st['rows'], distinct=st['distinct_rows'], duplicate_pct=st['duplicate_pct'])
    s['per_class'] = per
    # conflicts by label pair
    df = pd.DataFrame({'h': h, 'l': lab}).drop_duplicates()
    g = df.groupby('h').l.apply(lambda x: ' | '.join(sorted(x)) if len(x) > 1 else None).dropna()
    s['top_conflicting_label_sets'] = g.value_counts().head(8).to_dict()
    Xs, ls = [], []
    for c, arr in samples.items():
        A = np.vstack(arr); idx = rng.choice(len(A), min(SAMPLE, len(A)), replace=False)
        Xs.append(A[idx]); ls += [c] * len(idx)
    np.savez_compressed(f'{OUT}/nbaiot_rawsample.npz', X=np.vstack(Xs).astype(np.float32), lab=np.array(ls),
                        feats=np.array(feats))
    return s


def netflow(site):
    d = np.load(f'raw/netflow/{site}.npz', allow_pickle=True)
    X = d['X']; names = list(d['fam_names']); lab = np.array([names[i] for i in d['fam']])
    s = stats(row_hash(X), lab)
    j = json.load(open(f'raw/netflow/{site}.json'))
    s.update(dataset=f'{site} NF-v3 (uniform {j["keep"]} sample of {j["rows_in_release"]:,} rows; lower bound)',
             features=X.shape[1])
    per = {}
    for c in np.unique(lab):
        m = lab == c; per[c] = stats(row_hash(X[m]), lab[m])['duplicate_pct']
    s['duplicate_pct_per_class'] = per
    save_sample(site, X, lab, list(d['feats']))
    return s


if __name__ == '__main__':
    which = sys.argv[1]
    fn = dict(edge=edge, nbaiot=nbaiot, unsw=lambda: netflow('unsw'), botiot=lambda: netflow('botiot'))[which]
    s = fn()
    json.dump(s, open(f'{OUT}/audit_{which}.json', 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in s.items() if not isinstance(v, dict)}, indent=1, default=str))
