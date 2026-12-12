import tarfile, glob, os, numpy as np, pandas as pd, json, collections
H, L = [], []
for tg in sorted(glob.glob('raw/nbaiot/*.tar.gz')):
    with tarfile.open(tg) as t:
        for m in t.getmembers():
            if not m.name.endswith('.csv'): continue
            base = os.path.basename(m.name)[:-4]
            cls = 'benign' if 'benign' in base else ('gafgyt_' if 'gafgyt' in m.name else 'mirai_') + base
            X = pd.read_csv(t.extractfile(m)).to_numpy(np.float64).astype(np.float32)
            h = pd.util.hash_array(np.array([r.tobytes() for r in X], dtype=object))
            H.append(h); L.append(np.full(len(h), cls, dtype=object))
h = np.concatenate(H); lab = np.concatenate(L)
df = pd.DataFrame({'h': h, 'l': lab})
n = len(df); nd = len(df.drop_duplicates())
per = df.drop_duplicates().groupby('h').l.nunique()
conf = set(per[per > 1].index)
cr = df.h.isin(conf)
out = dict(rows=n, distinct_rows_float32=int(df.h.nunique()), duplicate_pct_float32=100 * (n - df.h.nunique()) / n,
           rows_in_conflicting_vectors_float32=int(cr.sum()), conflicting_pct_float32=100 * cr.mean(),
           conflicting_rows_by_class={c: int(v) for c, v in df[cr].l.value_counts().items()})
json.dump(out, open('audit/nbaiot_float32.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
