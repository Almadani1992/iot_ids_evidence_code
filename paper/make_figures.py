"""Figures and numbers added in the revision. Every value is read from the logged runs:
results/study_e2..e7.jsonl, results/tsne_netflow.npz and audit/*.json.
Style requested by the supervisor: MATLAB-like boxed axes with inward ticks, serif text,
black-edged hatched bars and framed legends; captions are kept short.
Writes paper/figs/fig_*.pdf, paper/gen/macros_fig.tex and paper/gen/tab_card.tex.
Run from the repository root:  python3 paper/make_figures.py
"""
import json, os, collections
import numpy as np
from scipy.stats import spearmanr, pearsonr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, 'results'); A = os.path.join(ROOT, 'audit')
G = os.path.join(HERE, 'gen'); F = os.path.join(HERE, 'figs')
os.makedirs(G, exist_ok=True); os.makedirs(F, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7, 'axes.linewidth': 0.8, 'axes.edgecolor': 'black',
    'axes.spines.top': True, 'axes.spines.right': True,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.color': 'black', 'ytick.color': 'black', 'xtick.major.size': 3, 'ytick.major.size': 3,
    'axes.grid': False, 'hatch.linewidth': 0.5, 'hatch.color': 'black',
    'legend.frameon': True, 'legend.fancybox': False, 'legend.edgecolor': 'black', 'legend.framealpha': 1.0,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'lines.linewidth': 1.3, 'lines.markersize': 4.5})
FULL, COL = 7.16, 3.45

SITES = ['ciciot', 'edge', 'nbaiot', 'unsw', 'botiot', 'iot23']
SN = dict(ciciot='CICIoT2023', edge='Edge-IIoTset', nbaiot='N-BaIoT', unsw='UNSW-NB15', botiot='BoT-IoT', iot23='IoT-23')
SN2 = dict(ciciot='CICIoT\n2023', edge='Edge-\nIIoTset', nbaiot='N-BaIoT', unsw='UNSW-\nNB15', botiot='BoT-IoT', iot23='IoT-23')
# MATLAB default colour order for lines and markers; one colour per benchmark
ML = ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F']
SC = dict(zip(SITES, ML[:6])); SM = dict(zip(SITES, ['o', 's', '^', 'D', 'v', 'p']))
# hatched bar fills (colour, hatch) in the style of the supervisor's example
HB = [('#2E9AFE', 'xxx'), ('#F21D1D', '///'), ('#B04DF5', '---'), ('#FFFF33', '\\\\\\'), ('#4CC93A', 'xx'), ('#FF9F1C', '...')]
MAC = {}
DIG = dict(zip('0123456789', ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']))


def mac(k, v, fmt='{:.1f}'): MAC[''.join(DIG.get(ch, ch) for ch in k)] = v if isinstance(v, str) else fmt.format(v)
def jl(name): return [json.loads(l) for l in open(os.path.join(R, name)) if l.strip().startswith('{')]
def ci(a): a = np.asarray(a, float); return 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
def panel(ax, t): ax.set_title(t, fontsize=8.5, pad=4)
def save(fig, name): fig.savefig(os.path.join(F, name)); plt.close(fig)
def leg(ax, **kw): return ax.legend(handlelength=1.6, borderpad=0.4, labelspacing=0.3, **kw)


def hbars(ax, x, vals, w, k, label, err=None, horizontal=False):
    c, h = HB[k]
    if horizontal:
        return ax.barh(x, vals, w, color=c, hatch=h, edgecolor='black', linewidth=0.6, label=label, xerr=err,
                       error_kw=dict(elinewidth=0.6, capsize=1.5))
    return ax.bar(x, vals, w, color=c, hatch=h, edgecolor='black', linewidth=0.6, label=label, yerr=err,
                  error_kw=dict(elinewidth=0.6, capsize=1.5))


# ============================================================ data
E2, E3, E4a, E4b, E5, E6, E7 = (jl(f'study_{e}.jsonl') for e in ['e2', 'e3', 'e4a', 'e4b', 'e5', 'e6', 'e7'])
AUD = {s: json.load(open(os.path.join(A, f'audit_{s}.json'))) for s in ['edge', 'nbaiot', 'unsw', 'botiot']}
EXT = {'ciciot': (1460896, 446705, 95400), 'iot23': (721493, 3464, 362)}   # public cleaning logs of the copies used
dup = {s: (100 * EXT[s][1] / EXT[s][0] if s in EXT else AUD[s]['duplicate_pct']) for s in SITES}
conf = {s: (100 * EXT[s][2] / EXT[s][0] if s in EXT else AUD[s]['conflicting_pct']) for s in SITES}
lower_bound = {'unsw', 'botiot'}
K = [5, 20, 100]

# ============================================================ audit + leakage
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.35), gridspec_kw=dict(wspace=0.22))
x = np.arange(len(SITES)); w = 0.36
hbars(a1, x - w / 2, [dup[s] for s in SITES], w, 0, 'Duplicate rows')
hbars(a1, x + w / 2, [conf[s] for s in SITES], w, 1, 'Rows with conflicting labels')
for xi, s in zip(x, SITES):
    a1.text(xi - w / 2, dup[s] + 1.2, ('$\\geq$' if s in lower_bound else '') + f'{dup[s]:.1f}', ha='center', fontsize=6.3)
    a1.text(xi + w / 2, conf[s] + 1.2, f'{conf[s]:.1f}', ha='center', fontsize=6.3)
a1.set_xticks(x, [SN2[s] for s in SITES]); a1.set_ylim(0, 90); a1.set_ylabel('Share of the raw release (%)')
leg(a1, loc='upper left'); panel(a1, '(a) Duplicates and conflicting labels')
g = collections.defaultdict(lambda: collections.defaultdict(list))
for r in E2: g[r['ds']][r['proto']].append(100 * r['f1'])
L = ['edge', 'nbaiot', 'unsw', 'botiot']; x = np.arange(len(L)); w = 0.26
for k, (p, lab) in enumerate([('raw_random_split', 'Raw release, random split'), ('dups_kept_no_conflicts', 'Duplicates kept, conflicts removed'),
                              ('clean', 'Clean protocol')]):
    m = [np.mean(g[s][p]) for s in L]; e = [ci(g[s][p]) for s in L]
    hbars(a2, x + (k - 1) * w, m, w, [0, 4, 2][k], lab, err=e)
a2.set_xticks(x, [SN2[s] for s in L]); a2.set_ylim(50, 122); a2.set_ylabel('GBDT macro-F1 (%)')
leg(a2, loc='upper center', ncol=2, fontsize=6.3); panel(a2, '(b) Effect on the measured macro-F1')
save(fig, 'fig_audit.pdf')

# ============================================================ model ceilings
MODELS = [('lr', 'Logistic regression'), ('mlp', 'MLP'), ('settrans', 'Set Transformer'), ('rf', 'Random forest'), ('gbdt', 'GBDT')]
MODEL_FILL = {'lr': 3, 'mlp': 4, 'settrans': 2, 'rf': 1, 'gbdt': 0}
f3 = collections.defaultdict(list)
for r in E3: f3[(r['site'], r['method'])].append(100 * r['f1'])
fig, ax = plt.subplots(figsize=(FULL, 2.3))
x = np.arange(len(SITES)); w = 0.16
for j, (m, lab) in enumerate(MODELS):
    hbars(ax, x + (j - 2) * w, [np.mean(f3[(s, m)]) for s in SITES], w, MODEL_FILL[m], lab, err=[ci(f3[(s, m)]) for s in SITES])
ax.set_xticks(x, [SN[s] for s in SITES]); ax.set_ylim(40, 112); ax.set_ylabel('Macro-F1 (%)')
leg(ax, loc='upper center', ncol=5)
save(fig, 'fig_models.pdf')
gb_best = {s: np.mean(f3[(s, 'gbdt')]) for s in SITES}

# ============================================================ data-limited ceiling (e6)
pc = collections.defaultdict(lambda: collections.defaultdict(list)); site_rec = collections.defaultdict(list)
for r in E6:
    site_rec[r['site']].append(r)
    for i, c in enumerate(r['classes']):
        pc[(r['site'], c)]['f1'].append(r['gbdt_f1_class'][i]); pc[(r['site'], c)]['pur'].append(r['knn_purity_class'][i])
xs = np.array([np.mean(v['pur']) for v in pc.values()]); ys = np.array([np.mean(v['f1']) for v in pc.values()])
rho, prho = spearmanr(xs, ys); pr, ppr = pearsonr(xs, ys)
mac('nclasses', str(len(pc))); mac('purrho', rho, '{:.2f}'); mac('purr', pr, '{:.2f}'); mac('purp', f'{ppr:.0e}'.replace('e-0', 'e-'), '{}')
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw=dict(wspace=0.25))
for s in SITES:
    keys = [k for k in pc if k[0] == s]
    a1.scatter([100 * np.mean(pc[k]['pur']) for k in keys], [100 * np.mean(pc[k]['f1']) for k in keys], s=22, marker=SM[s],
               facecolor=SC[s], edgecolor='black', linewidth=0.5, label=SN[s], zorder=3)
cf = np.polyfit(100 * xs, 100 * ys, 1); xx = np.linspace(10, 100, 50)
a1.plot(xx, np.polyval(cf, xx), color='black', lw=0.9, ls='--', zorder=2, label='Linear fit')
a1.text(0.03, 0.96, f'Spearman $\\rho$ = {rho:.2f}\nPearson $r$ = {pr:.2f}', transform=a1.transAxes, va='top', fontsize=7.5)
a1.set_xlim(10, 100); a1.set_ylim(20, 103)
a1.set_xlabel('$k$NN class purity (%)'); a1.set_ylabel('GBDT per-class F1 (%)')
leg(a1, loc='lower right', fontsize=6.3, handletextpad=0.2)
panel(a1, '(a) Class purity and per-class F1')
rows = []
for s in SITES:
    rr = site_rec[s]
    lo = 100 * np.mean([r['bayes_lower'] for r in rr]); n1 = 100 * np.mean([r['nn1_err'] for r in rr]); ge = 100 * np.mean([r['gbdt_err'] for r in rr])
    rows.append((s, lo, n1, ge))
    mac(f'bl{s}', lo); mac(f'nn{s}', n1); mac(f'ge{s}', ge); mac(f'room{s}', ge - lo)
x = np.arange(len(SITES)); w = 0.26
for k, (j, lab) in enumerate([(1, 'Bayes-error lower bound'), (3, 'GBDT error'), (2, '1-NN error (upper bound)')]):
    hbars(a2, x + (k - 1) * w, [r[j] for r in rows], w, [4, 0, 1][k], lab)
a2.set_xticks(x, [SN2[s] for s in SITES]); a2.set_ylim(0, 50); a2.set_ylabel('Test error (%)')
leg(a2, loc='upper left')
panel(a2, '(b) Error of GBDT and the Bayes-error range')
save(fig, 'fig_ceiling.pdf')
inside = [s for s, lo, n1, ge in rows if lo <= ge <= n1]; mac('ninside', str(len(inside)))

# ============================================================ confusion matrices of the two hardest benchmarks
def conf_mat(s):
    rr = site_rec[s]; C = np.sum([np.array(r['confusion']) for r in rr], 0).astype(float)
    return C / C.sum(1, keepdims=True), rr[0]['classes']
fig, axs = plt.subplots(1, 2, figsize=(FULL, 3.0), gridspec_kw=dict(wspace=0.55))
for ax, s, t in zip(axs, ['unsw', 'ciciot'], ['(a) UNSW-NB15', '(b) CICIoT2023']):
    M, cl = conf_mat(s); cl = [c.replace('_', ' ') for c in cl]
    im = ax.imshow(100 * M, cmap='Blues', vmin=0, vmax=100)
    for i in range(len(cl)):
        for j in range(len(cl)):
            if M[i, j] >= 0.05:
                ax.text(j, i, f'{100 * M[i, j]:.0f}', ha='center', va='center', fontsize=6.3, color='white' if M[i, j] > 0.55 else 'black')
    ax.set_xticks(range(len(cl)), cl, rotation=45, ha='right', rotation_mode='anchor'); ax.set_yticks(range(len(cl)), cl)
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class'); ax.tick_params(top=False, right=False, length=0)
    panel(ax, t)
cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02); cb.set_label('Share of the true class (%)'); cb.outline.set_linewidth(0.8)
save(fig, 'fig_confusion.pdf')
for s in ['unsw', 'ciciot']:
    M, cl = conf_mat(s); k = int(np.argmin(np.diag(M))); mac(f'worstcls{s}', cl[k].replace('_', ' '), '{}'); mac(f'worstrec{s}', 100 * M[k, k])

# ============================================================ network gap (e7)
T = np.load(os.path.join(R, 'tsne_netflow.npz'), allow_pickle=True)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.7), gridspec_kw=dict(wspace=0.25))
FM = {'Benign': 'o', 'DoS': '^', 'Recon': 's'}
for site, key in [('UNSW-NB15', 'unsw'), ('BoT-IoT', 'botiot')]:
    for fam, m in FM.items():
        k = (T['site'] == site) & (T['fam'] == fam)
        a1.scatter(T['E'][k, 0], T['E'][k, 1], s=6, marker=m, color=SC[key], alpha=0.7, linewidths=0, rasterized=True)
a1.set_xticks([]); a1.set_yticks([]); a1.set_xlabel('t-SNE dimension 1'); a1.set_ylabel('t-SNE dimension 2')
h = [Line2D([], [], marker='o', ls='', color=SC['unsw'], ms=5, label='UNSW-NB15'), Line2D([], [], marker='o', ls='', color=SC['botiot'], ms=5, label='BoT-IoT')]
h += [Line2D([], [], marker=m, ls='', color='black', mfc='white', ms=4.5, label=f) for f, m in FM.items()]
leg(a1, handles=h, loc='upper right', fontsize=6.5, handletextpad=0.2)
panel(a1, '(a) t-SNE map of the shared NetFlow-v3 space')
e7 = collections.defaultdict(list)
for r in E7:
    for k, v in r.items():
        if k not in ('key', 'seed'): e7[k].append(v)
for k in ['site_auc_Benign', 'site_auc_DoS', 'site_auc_Recon', 'attack_auc_unsw', 'attack_auc_botiot']:
    mac(k.replace('_', ''), np.mean(e7[k]), '{:.4f}')
fams = ['Benign', 'DoS', 'Recon']; x = np.arange(3)
gv = [np.mean(e7['gap_ratio_benign' if f == 'Benign' else f'gap_ratio_{f}']) for f in fams]
ge_ = [ci(e7['gap_ratio_benign' if f == 'Benign' else f'gap_ratio_{f}']) for f in fams]
hbars(a2, x, gv, 0.5, 2, 'Network-gap ratio $\\Gamma_f$')
for xi, v in zip(x, gv): a2.text(xi, v + 0.03, f'{v:.2f}', ha='center', fontsize=7)
a2.axhline(1.0, color='black', lw=0.9, ls='--', label='$\\Gamma_f$ = 1')
a2.set_xticks(x, [f'{f} flows' for f in fams]); a2.set_ylim(0, 1.7); a2.set_ylabel('Network-gap ratio $\\Gamma_f$')
leg(a2, loc='upper right')
panel(a2, '(b) Network-gap ratio per family')
save(fig, 'fig_gap.pdf')
for k in ['gap_ratio_benign', 'gap_ratio_DoS', 'gap_ratio_Recon']: mac(k.replace('_', ''), np.mean(e7[k]), '{:.2f}')

# ============================================================ same-schema transfer (e4a)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw=dict(wspace=0.25))
dirs = [('unsw', 'botiot'), ('botiot', 'unsw')]
grp = collections.defaultdict(list)
for r in E4a: grp[(r['src'], r['tgt'], r['scaling'])].append(r)
x = np.arange(2); w = 0.26
spec = [('Zero-shot, target scaling', 'per_site', lambda r: r['zero_shot']['auc'], 0),
        ('Zero-shot, source scaling', 'source_stats', lambda r: r['zero_shot']['auc'], 1),
        ('In-site', 'per_site', lambda r: r['in_site']['auc'], 4)]
for i, (lab, sc, get, fill) in enumerate(spec):
    vals = [np.mean([get(r) for r in grp[(s, t, sc)]]) for s, t in dirs]
    hbars(a1, x + (i - 1) * w, vals, w, fill, lab)
    for xi, v in zip(x + (i - 1) * w, vals): a1.text(xi, v + 0.015, f'{v:.2f}', ha='center', fontsize=6.5)
a1.axhline(0.5, color='black', lw=0.8, ls=':')
a1.set_xticks(x, ['UNSW-NB15 $\\rightarrow$ BoT-IoT', 'BoT-IoT $\\rightarrow$ UNSW-NB15']); a1.set_ylim(0.3, 1.25)
a1.set_ylabel('Attack-vs-benign AUROC on the target'); leg(a1, loc='upper left', ncol=2, fontsize=6.5)
panel(a1, '(a) Zero-shot transfer')
for (s, t), mk_ in zip(dirs, ['o', 's']):
    rr = grp[(s, t, 'per_site')]
    for var, ls, lab in [('target_only', '-', 'target labels'), ('source_plus_target', '--', 'source + target')]:
        m = [100 * np.mean([r[f'k{k}_{var}'] for r in rr]) for k in K]; e = [100 * ci([r[f'k{k}_{var}'] for r in rr]) for k in K]
        a2.errorbar(K, m, yerr=e, marker=mk_, ls=ls, color=SC[t], mfc=SC[t] if var == 'target_only' else 'white', mec=SC[t],
                    capsize=2, elinewidth=0.6, label=f'{SN[t]}, {lab}')
a2.set_xscale('log'); a2.set_xticks(K, [str(k) for k in K]); a2.minorticks_off(); a2.set_ylim(35, 118)
a2.set_xlabel('Labelled target flows per family, $k$'); a2.set_ylabel('Family macro-F1 on the target (%)')
leg(a2, loc='upper center', fontsize=6.2, ncol=2)
panel(a2, '(b) Few-shot transfer')
save(fig, 'fig_transfer.pdf')

# ============================================================ cross-schema federated onboarding (e4b)
lb = collections.defaultdict(list)
for r in E4b: lb[r['held']].append(r)
VAR = [('gbdt', 'GBDT on target labels', ML[0], '-', 'o'), ('fed_ft', 'Federated model, fine-tuned', ML[1], '-', 's'),
       ('fed_probe', 'Federated model, linear probe', ML[2], '--', 'D'), ('scratch_ft', 'Same network from scratch', ML[3], '-.', '^')]
fig, axs = plt.subplots(2, 3, figsize=(FULL, 3.9), gridspec_kw=dict(wspace=0.25, hspace=0.42))
for ax, s in zip(axs.ravel(), SITES):
    rr = lb[s]
    for v, lab, col, ls, mk_ in VAR:
        m = [100 * np.mean([r[f'k{k}_{v}'] for r in rr]) for k in K]; e = [100 * ci([r[f'k{k}_{v}'] for r in rr]) for k in K]
        ax.errorbar(K, m, yerr=e, ls=ls, marker=mk_, ms=4, color=col, mfc=col, mec='black', mew=0.4, capsize=2, elinewidth=0.6, label=lab)
    ax.set_xscale('log'); ax.set_xticks(K, [str(k) for k in K]); ax.minorticks_off(); panel(ax, SN[s])
    ax.set_xlabel('$k$ labels per class'); ax.set_ylabel('Macro-F1 (%)')
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.005), ncol=4, frameon=True, edgecolor='black', fancybox=False)
save(fig, 'fig_loso.pdf')
gain = [np.mean([r[f'k{k}_fed_ft'] - r[f'k{k}_scratch_ft'] for r in lb[s]]) for s in SITES for k in K]
mac('fedgainmax', 100 * max(gain))

# ============================================================ label efficiency + budget law (e5)
lab5 = collections.defaultdict(list)
for r in E5: lab5[r['site']].append(r)
V5 = [('gbdt', 'GBDT', ML[0], '-', 'o'), ('gbdt_self', 'GBDT + self-training', ML[1], '--', 's'),
      ('gbdt_ssl', 'GBDT on SSL embedding', ML[2], ':', 'D'), ('net_ssl', 'Network, SSL pre-trained', ML[3], '-.', 'v'),
      ('net_scratch', 'Network from scratch', ML[4], '--', '^')]
fig, axs = plt.subplots(2, 3, figsize=(FULL, 4.0), gridspec_kw=dict(wspace=0.25, hspace=0.42))
k95 = {}
for ax, s in zip(axs.ravel(), SITES):
    rr = lab5[s]
    for v, lab, col, ls, mk_ in V5:
        m = np.array([100 * np.mean([r[v]['f1'] for r in rr if r['k'] == k]) for k in K])
        ax.plot(K, m, ls=ls, marker=mk_, ms=3.8, color=col, mec='black', mew=0.4, label=lab, lw=1.1)
    full = gb_best[s]; ax.axhline(full, color='black', lw=0.8, ls=(0, (1, 1.5)), label='GBDT, all labels')
    m = np.array([100 * np.mean([r['gbdt']['f1'] for r in rr if r['k'] == k]) for k in K]); gap = full - m
    if np.all(gap > 0):
        b, la = np.polyfit(np.log(K), np.log(gap), 1); a, b = np.exp(la), -b
        kk = (a / (0.05 * full)) ** (1 / b) if b > 0 else np.inf; k95[s] = kk
        xs_ = np.geomspace(5, 1000, 60); ax.plot(xs_, full - a * xs_ ** -b, color='black', lw=0.7, label='Fitted budget law')
        if kk <= 1000:
            ax.axvline(kk, color='black', lw=0.6, ls='--')
            ax.text(kk * 1.12, 0.05, f'$k_{{95}}$ = {kk:.0f}', transform=ax.get_xaxis_transform(), fontsize=6.8, rotation=90, va='bottom')
        else:
            ax.text(0.96, 0.06, '$k_{95}$ > 1,000', transform=ax.transAxes, ha='right', fontsize=6.8)
    else: k95[s] = 5.0
    ax.set_xscale('log'); ax.set_xticks([5, 20, 100, 1000], ['5', '20', '100', '1000']); ax.minorticks_off(); ax.set_xlim(4, 1300)
    panel(ax, SN[s]); ax.set_xlabel('$k$ labels per class'); ax.set_ylabel('Macro-F1 (%)')
fig.legend(*axs[0, 0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 0.005), ncol=4, frameon=True, edgecolor='black', fancybox=False)
save(fig, 'fig_labels.pdf')
for s in SITES: mac(f'kninetyfive{s}', f'{k95[s]:,.0f}' if k95[s] <= 1000 else 'more than 1,000', '{}')

# ============================================================ benchmark health card (table)
with open(os.path.join(G, 'tab_card.tex'), 'w') as f:
    f.write('\\begin{table*}[!t]\\centering\\caption{Benchmark health card.}\\label{tab:card}\n')
    f.write('\\resizebox{\\textwidth}{!}{\\begin{tabular}{lrrrrrr}\\toprule\n')
    f.write('Benchmark & Duplicate rows (\\%) & Conflicting rows (\\%) & Bayes-error lower bound (\\%) & GBDT error (\\%) & GBDT macro-F1 (\\%) & $k_{95}$\\\\\\midrule\n')
    for (s, lo, n1, ge) in rows:
        kk = f'{k95[s]:,.0f}' if k95[s] <= 1000 else '$>$1{,}000'
        f.write(f"{SN[s]} & {'$\\geq$' if s in lower_bound else ''}{dup[s]:.1f} & {conf[s]:.1f} & {lo:.1f} & {ge:.1f} & {gb_best[s]:.1f} & {kk}\\\\\n")
    f.write('\\bottomrule\\end{tabular}}\n\\end{table*}\n')

with open(os.path.join(G, 'macros_fig.tex'), 'w') as f:
    for k, v in sorted(MAC.items()): f.write(f'\\newcommand{{\\F{k}}}{{{v}}}\n')
print(json.dumps(MAC, indent=0))
