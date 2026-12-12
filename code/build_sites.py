"""Build the six multi-schema sites.

Output per site: data/<site>.npz with
  X      float32 [n, d]  signed-log transformed feature values (no scaling yet)
  y      int     [n]     native label index (site's own taxonomy)
  fam    int     [n]     shared family index (FAMILIES)
  feats  str     [d]     native feature names
  M      float32 [d, T]  ontology multi-hot descriptor per feature
  Hn     float32 [d, 64] hashed name descriptor per feature
  classes str    [c]     native class names
Rows are de-duplicated on (features, native label); feature vectors that carry
more than one native label are removed; at most CAP rows per native class are kept.
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from ontology import TAGGERS, descriptor, TAGS

FAMILIES = ['Benign', 'DoS', 'Recon', 'Web', 'BruteForce', 'Spoofing', 'Malware']
CAP = 5000
MIN_CLASS = 100
OUT = 'data'
rng = np.random.default_rng(2026)

FAMMAP = {
    'ciciot': {'Benign': 'Benign', 'DDoS': 'DoS', 'DoS': 'DoS', 'Recon': 'Recon', 'Web': 'Web',
               'BruteForce': 'BruteForce', 'Spoofing': 'Spoofing', 'Mirai': 'DoS'},
    'edge': {'Normal': 'Benign', 'Backdoor': 'Malware', 'DDoS_HTTP': 'DoS', 'DDoS_ICMP': 'DoS', 'DDoS_TCP': 'DoS',
             'DDoS_UDP': 'DoS', 'Fingerprinting': 'Recon', 'MITM': 'Spoofing', 'Password': 'BruteForce',
             'Port_Scanning': 'Recon', 'Ransomware': 'Malware', 'SQL_injection': 'Web', 'Uploading': 'Web',
             'Vulnerability_scanner': 'Recon', 'XSS': 'Web'},
    'nbaiot': {'benign': 'Benign', 'gafgyt_combo': 'DoS', 'gafgyt_junk': 'DoS', 'gafgyt_scan': 'Recon',
               'gafgyt_tcp': 'DoS', 'gafgyt_udp': 'DoS', 'mirai_ack': 'DoS', 'mirai_scan': 'Recon',
               'mirai_syn': 'DoS', 'mirai_udp': 'DoS', 'mirai_udpplain': 'DoS'},
    'unsw': {'Benign': 'Benign', 'DoS': 'DoS', 'Reconnaissance': 'Recon', 'Analysis': 'Recon', 'Exploits': 'Malware',
             'Backdoor': 'Malware', 'Shellcode': 'Malware', 'Worms': 'Malware', 'Fuzzers': 'Malware',
             'Generic': 'Malware'},
    'botiot': {'Benign': 'Benign', 'DDoS': 'DoS', 'DoS': 'DoS', 'Reconnaissance': 'Recon', 'Theft': 'Malware'},
    'iot23': {'Benign': 'Benign', 'PortScan': 'Recon', 'DDoS': 'DoS', 'C&C': 'Malware', 'Okiru': 'Malware',
              'Attack': 'Malware', 'FileDownload': 'Malware'},
}
DROP = {'edge': ['udp.stream']}  # stream index is an identifier, not a behaviour


def slog(x):
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return (np.sign(x) * np.log1p(np.abs(x))).astype(np.float32)


def finish(site, X, labels, feats, note):
    feats = list(feats)
    keep_f = [i for i, f in enumerate(feats) if f not in DROP.get(site, [])]
    X = X[:, keep_f]; feats = [feats[i] for i in keep_f]
    df = pd.DataFrame(X); df['_y'] = labels
    n0 = len(df)
    df = df.drop_duplicates()
    fcols = list(range(X.shape[1]))
    amb = df.duplicated(subset=fcols, keep=False)
    df = df[~amb]
    n1 = len(df)
    counts = df['_y'].value_counts()
    classes = sorted([c for c, n in counts.items() if n >= MIN_CLASS])
    df = df[df['_y'].isin(classes)]
    parts = []
    for c in classes:
        idx = np.flatnonzero(df['_y'].values == c)
        if len(idx) > CAP:
            idx = rng.choice(idx, CAP, replace=False)
        parts.append(idx)
    sel = np.sort(np.concatenate(parts))
    df = df.iloc[sel]
    X = df[fcols].values.astype(np.float32)
    # drop features that are constant on this site
    var = X.std(0) > 0
    X = X[:, var]; feats = [f for f, v in zip(feats, var) if v]
    y = np.array([classes.index(c) for c in df['_y']])
    fam = np.array([FAMILIES.index(FAMMAP[site][c]) for c in df['_y']])
    tag = TAGGERS[site]
    D = [descriptor(f, tag(f)) for f in feats]
    M = np.stack([d[0] for d in D]); Hn = np.stack([d[1] for d in D])
    np.savez_compressed(f'{OUT}/{site}.npz', X=X, y=y, fam=fam, feats=np.array(feats), M=M, Hn=Hn,
                        classes=np.array(classes))
    info = dict(site=site, note=note, rows_in=int(n0), rows_after_dedup_and_ambiguity=int(n1), rows_kept=int(len(y)),
                n_features=len(feats), classes={c: int((y == i).sum()) for i, c in enumerate(classes)},
                families={FAMILIES[k]: int((fam == k).sum()) for k in np.unique(fam)})
    json.dump(info, open(f'{OUT}/{site}.json', 'w'), indent=1)
    print(site, X.shape, info['classes'])


def from_npz(site, path, already_log=True):
    d = np.load(path, allow_pickle=True)
    X = d['X'].astype(np.float32)
    cls = list(d['class_names'])
    labels = np.array([cls[i] for i in d['y_mc']])
    finish(site, X, labels, d['feature_names'], f'from {os.path.basename(path)} (signed-log already applied)')


def netflow(site, path):
    d = np.load(path, allow_pickle=True)
    X = d['X']; fam = d['fam']; names = list(d['fam_names'])
    labels = np.array([names[i] for i in fam])
    # pre-cap per class before de-duplication to keep memory small (4x CAP)
    keep = []
    for c in np.unique(fam):
        idx = np.flatnonzero(fam == c)
        if len(idx) > 4 * CAP:
            idx = rng.choice(idx, 4 * CAP, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    finish(site, slog(X[keep]), labels[keep], d['feats'], f'NetFlow-v3 thinned release from Paper 5 ({path})')


def iot23(path):
    d = np.load(path)
    feats = list(d['feats']); labels = d['family']; Xall = d['X']
    keep = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if len(idx) > 4 * CAP:
            idx = rng.choice(idx, 4 * CAP, replace=False)
        keep.append(idx)
    keep = np.sort(np.concatenate(keep))
    finish('iot23', slog(Xall[keep]), labels[keep], feats, 'IoT-23 cleaned Zeek conn logs (arpangl/IoT2026), ports dropped')


if __name__ == '__main__':
    from_npz('ciciot', 'raw/prepared/ciciot.npz')
    from_npz('edge', 'raw/prepared/edge.npz')
    from_npz('nbaiot', 'raw/prepared/nbaiot.npz')
    netflow('unsw', 'raw/netflow/unsw.npz')
    netflow('botiot', 'raw/netflow/botiot.npz')
    iot23('raw/iot23_raw.npz')
    print('tags', len(TAGS))
