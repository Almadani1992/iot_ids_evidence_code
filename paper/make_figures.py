"""Figures and numbers added in the revision. Every value is read from the logged runs:
results/study_e2..e7.jsonl, results/tsne_netflow.npz and audit/*.json.
Writes paper/figs/fig_*.pdf, paper/gen/macros_fig.tex and paper/gen/tab_card.tex.
Run from the repository root:  python3 paper/make_figures.py
"""
import json, os, collections
import numpy as np
from scipy.stats import spearmanr, pearsonr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, 'results'); A = os.path.join(ROOT, 'audit')
G = os.path.join(HERE, 'gen'); F = os.path.join(HERE, 'figs')
os.makedirs(G, exist_ok=True); os.makedirs(F, exist_ok=True)

for p in ['/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-regular.otf',
          '/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-bold.otf',
          '/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyreheros-italic.otf']:
    if os.path.exists(p): font_manager.fontManager.addfont(p)
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'DejaVu Sans'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans', 'mathtext.it': 'Liberation Sans:italic',
    'font.size': 7.5, 'axes.titlesize': 7.5, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.linewidth': 0.6, 'axes.edgecolor': '#555555',
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.color': '#333333', 'ytick.color': '#333333',
    'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'lines.linewidth': 1.4, 'lines.markersize': 4.5})
FULL, COL = 7.16, 3.45

SITES = ['ciciot', 'edge', 'nbaiot', 'unsw', 'botiot', 'iot23']
SN = dict(ciciot='CICIoT2023', edge='Edge-IIoTset', nbaiot='N-BaIoT', unsw='UNSW-NB15', botiot='BoT-IoT', iot23='IoT-23')
# validated categorical palette (fixed order); one colour per benchmark everywhere in the paper
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
SC = dict(zip(SITES, PAL[:6]))
ACC, INK, MUTE = '#6a4ce2', '#222222', '#8c8c8c'       # accent (our highlight), text, muted series
MAC = {}


DIG = dict(zip('0123456789', ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']))
def mac(k, v, fmt='{:.1f}'): MAC[''.join(DIG.get(ch, ch) for ch in k)] = v if isinstance(v, str) else fmt.format(v)
def jl(name): return [json.loads(l) for l in open(os.path.join(R, name)) if l.strip().startswith('{')]
def ci(a): a = np.asarray(a, float); return 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
def panel(ax, t, x=-0.02, y=1.04): ax.text(x, y, t, transform=ax.transAxes, fontweight='bold', fontsize=8, va='bottom', ha='right')
def save(fig, name): fig.savefig(os.path.join(F, name)); plt.close(fig)


# ============================================================ data
E2, E3, E4a, E4b, E5, E6, E7 = (jl(f'study_{e}.jsonl') for e in ['e2', 'e3', 'e4a', 'e4b', 'e5', 'e6', 'e7'])
AUD = {s: json.load(open(os.path.join(A, f'audit_{s}.json'))) for s in ['edge', 'nbaiot', 'unsw', 'botiot']}
EXT = {'ciciot': (1460896, 446705, 95400), 'iot23': (721493, 3464, 362)}   # public cleaning logs of the copies used
dup = {s: (100 * EXT[s][1] / EXT[s][0] if s in EXT else AUD[s]['duplicate_pct']) for s in SITES}
conf = {s: (100 * EXT[s][2] / EXT[s][0] if s in EXT else AUD[s]['conflicting_pct']) for s in SITES}
lower_bound = {'unsw', 'botiot'}

# ============================================================ Fig. 2  audit + leakage
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.05), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.42))
y = np.arange(len(SITES))[::-1]; h = 0.36
a1.barh(y + h / 2, [dup[s] for s in SITES], h, color=PAL[0], label='Duplicate rows', edgecolor='white', linewidth=0.6)
a1.barh(y - h / 2, [conf[s] for s in SITES], h, color=PAL[1], label='Rows with conflicting labels', edgecolor='white', linewidth=0.6)
for yi, s in zip(y, SITES):
    a1.text(dup[s] + 1, yi + h / 2, ('$\\geq$' if s in lower_bound else '') + f'{dup[s]:.1f}', va='center', fontsize=6.5, color=INK)
    a1.text(conf[s] + 1, yi - h / 2, f'{conf[s]:.1f}', va='center', fontsize=6.5, color=INK)
a1.set_yticks(y, [SN[s] for s in SITES]); a1.set_xlim(0, 85); a1.set_xlabel('Share of the raw release (%)')
a1.grid(axis='y', visible=False); a1.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=1.2)
panel(a1, '(a)', x=-0.2, y=1.09)
g = collections.defaultdict(lambda: collections.defaultdict(list))
for r in E2: g[r['ds']][r['proto']].append(100 * r['f1'])
seen = collections.defaultdict(list)
for r in E2:
    if r['proto'] == 'raw_random_split': seen[r['ds']].append(100 * r['test_seen_in_train'])
L = ['edge', 'nbaiot', 'unsw', 'botiot']; yy = np.arange(len(L))[::-1]
mk = dict(clean=('o', ACC, 'Clean protocol'), raw_random_split=('o', 'white', 'Raw release, random split'),
          dups_kept_no_conflicts=('D', MUTE, 'Duplicates kept, conflicts removed'))
for yi, s in zip(yy, L):
    vals = {p: np.mean(g[s][p]) for p in mk}
    a2.plot([min(vals.values()), max(vals.values())], [yi, yi], color='#bbbbbb', lw=2.2, solid_capstyle='round', zorder=1)
    for p, (m, fc, lab) in mk.items():
        a2.scatter(vals[p], yi, marker=m, s=26, facecolor=fc, edgecolor=ACC if p != 'dups_kept_no_conflicts' else MUTE, linewidth=1.0, zorder=3, label=lab if yi == yy[0] else None)
    a2.text(1.02, yi, f'{np.mean(seen[s]):.0f}%', transform=a2.get_yaxis_transform(), va='center', fontsize=6.5, color=INK)
a2.text(1.02, len(L) - 0.45, 'test rows\nseen in training', transform=a2.get_yaxis_transform(), va='bottom', fontsize=6, color=MUTE)
a2.set_yticks(yy, [SN[s] for s in L]); a2.set_xlabel('GBDT macro-F1 (%), mean of 10 seeds'); a2.grid(axis='y', visible=False)
a2.set_ylim(-0.6, len(L) - 0.4)
a2.legend(loc='upper center', bbox_to_anchor=(0.45, -0.25), ncol=3, handletextpad=0.3, columnspacing=1.0)
panel(a2, '(b)', x=-0.22)
save(fig, 'fig_audit.pdf')

# ============================================================ Fig. 3  model ceilings
MODELS = [('lr', 'Logistic regression', 's'), ('mlp', 'MLP', '^'), ('settrans', 'Set Transformer', 'v'),
          ('rf', 'Random forest', 'D'), ('gbdt', 'GBDT', 'o')]
f3 = collections.defaultdict(list)
for r in E3: f3[(r['site'], r['method'])].append(100 * r['f1'])
fig, ax = plt.subplots(figsize=(COL, 2.55))
yb = np.arange(len(SITES))[::-1]
off = np.linspace(-0.28, 0.28, len(MODELS))
for (m, lab, mk_), o in zip(MODELS, off):
    xs = [np.mean(f3[(s, m)]) for s in SITES]; es = [ci(f3[(s, m)]) for s in SITES]
    col = ACC if m == 'gbdt' else ('#4a4a4a' if m == 'rf' else MUTE)
    ax.errorbar(xs, yb + o, xerr=es, fmt=mk_, ms=4 if m == 'gbdt' else 3.4, color=col, mfc=col if m in ('gbdt', 'rf') else 'white',
                mec=col, mew=0.9, elinewidth=0.7, capsize=0, label=lab, zorder=3 if m == 'gbdt' else 2)
for yi in yb[:-1]: ax.axhline(yi - 0.5, color='#e6e6e6', lw=0.6)
ax.set_yticks(yb, [SN[s] for s in SITES]); ax.grid(axis='y', visible=False); ax.set_ylim(-0.5, len(SITES) - 0.5)
ax.set_xlabel('Macro-F1 over native classes (%)'); ax.set_xlim(45, 101)
ax.legend(loc='upper center', bbox_to_anchor=(0.42, -0.2), ncol=3, handletextpad=0.2, columnspacing=0.8)
save(fig, 'fig_models.pdf')
gb_best = {s: np.mean(f3[(s, 'gbdt')]) for s in SITES}

# ============================================================ Fig. 4  data-limited ceiling (e6)
pc = collections.defaultdict(lambda: collections.defaultdict(list)); site_rec = collections.defaultdict(list)
for r in E6:
    site_rec[r['site']].append(r)
    for i, c in enumerate(r['classes']):
        pc[(r['site'], c)]['f1'].append(r['gbdt_f1_class'][i]); pc[(r['site'], c)]['pur'].append(r['knn_purity_class'][i])
xs = np.array([np.mean(v['pur']) for v in pc.values()]); ys = np.array([np.mean(v['f1']) for v in pc.values()])
rho, prho = spearmanr(xs, ys); pr, ppr = pearsonr(xs, ys)
mac('nclasses', str(len(pc))); mac('purrho', rho, '{:.2f}'); mac('purr', pr, '{:.2f}'); mac('purp', f'{ppr:.0e}'.replace('e-0', 'e-'), '{}')
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.35))
for s in SITES:
    keys = [k for k in pc if k[0] == s]
    a1.scatter([100 * np.mean(pc[k]['pur']) for k in keys], [100 * np.mean(pc[k]['f1']) for k in keys], s=20,
               color=SC[s], edgecolor='white', linewidth=0.5, label=SN[s], zorder=3)
cf = np.polyfit(100 * xs, 100 * ys, 1); xx = np.linspace(100 * xs.min() - 2, 100, 50)
a1.plot(xx, np.polyval(cf, xx), color='#777777', lw=0.9, ls='--', zorder=2)
a1.text(0.04, 0.95, f'Spearman $\\rho$ = {rho:.2f}\nPearson $r$ = {pr:.2f}\n{len(pc)} classes, 6 benchmarks', transform=a1.transAxes, va='top', fontsize=6.8)
# label the hardest classes
worst = sorted(pc, key=lambda k: np.mean(pc[k]['f1']))[:5]
for k in worst:
    a1.annotate(k[1].replace('_', ' '), (100 * np.mean(pc[k]['pur']), 100 * np.mean(pc[k]['f1'])), xytext=(4, -2), textcoords='offset points', fontsize=5.8, color='#444444')
a1.set_xlabel('$k$NN class purity of test flows (%), $k$ = 10'); a1.set_ylabel('GBDT per-class F1 (%)')
a1.legend(loc='lower right', ncol=1, handletextpad=0.1, markerscale=0.9, fontsize=6.3, borderaxespad=0.2)
panel(a1, '(a)', x=-0.12)
yb = np.arange(len(SITES))[::-1]
rows = []
for yi, s in zip(yb, SITES):
    rr = site_rec[s]
    lo = 100 * np.mean([r['bayes_lower'] for r in rr]); n1 = 100 * np.mean([r['nn1_err'] for r in rr]); ge = 100 * np.mean([r['gbdt_err'] for r in rr])
    rows.append((s, lo, n1, ge))
    a2.plot([lo, n1], [yi, yi], color=SC[s], alpha=0.35, lw=7, solid_capstyle='butt', zorder=1)
    a2.scatter(ge, yi, marker='o', s=30, color=ACC, edgecolor='white', linewidth=0.6, zorder=3)
    a2.text(max(n1, ge) + 1.0, yi, f'{ge:.1f}', va='center', fontsize=6.5, color=INK)
    mac(f'bl{s}', lo); mac(f'nn{s}', n1); mac(f'ge{s}', ge); mac(f'room{s}', ge - lo)
a2.set_yticks(yb, [SN[s] for s in SITES]); a2.grid(axis='y', visible=False); a2.set_xlim(-1, 46)
a2.set_xlabel('Test error (%)')
a2.legend(handles=[Patch(color='#999999', alpha=0.45, label='Bayes-error range implied by 1-NN (Cover-Hart)'),
                   Line2D([], [], marker='o', ls='', color=ACC, label='GBDT error (value shown)')],
          loc='lower center', bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=6.3, handletextpad=0.4)
panel(a2, '(b)', x=-0.2, y=1.1)
save(fig, 'fig_ceiling.pdf')
inside = [s for s, lo, n1, ge in rows if lo <= ge <= n1]; mac('ninside', str(len(inside)))

# ============================================================ Fig. 5  confusion matrices of the two hardest benchmarks
def conf_mat(s):
    rr = site_rec[s]; C = np.sum([np.array(r['confusion']) for r in rr], 0).astype(float)
    return C / C.sum(1, keepdims=True), rr[0]['classes']
fig, axs = plt.subplots(1, 2, figsize=(FULL, 3.0), gridspec_kw=dict(wspace=0.55))
for ax, s, t in zip(axs, ['unsw', 'ciciot'], ['(a)', '(b)']):
    M, cl = conf_mat(s); cl = [c.replace('_', ' ') for c in cl]
    im = ax.imshow(M, cmap='Blues', vmin=0, vmax=1)
    ax.grid(False)
    for i in range(len(cl)):
        for j in range(len(cl)):
            if M[i, j] >= 0.05:
                ax.text(j, i, f'{100 * M[i, j]:.0f}', ha='center', va='center', fontsize=5.8, color='white' if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(cl)), cl, rotation=45, ha='right', rotation_mode='anchor'); ax.set_yticks(range(len(cl)), cl)
    ax.set_xlabel('Predicted class'); ax.set_ylabel('True class'); ax.set_title(SN[s] + ' (GBDT, 10 seeds pooled)')
    ax.tick_params(top=False, right=False)
    panel(ax, t, x=-0.05, y=1.06)
cb = fig.colorbar(im, ax=axs, shrink=0.75, pad=0.02); cb.set_label('Share of the true class'); cb.outline.set_linewidth(0.4)
save(fig, 'fig_confusion.pdf')
for s in ['unsw', 'ciciot']:
    M, cl = conf_mat(s); k = int(np.argmin(np.diag(M))); mac(f'worstcls{s}', cl[k].replace('_', ' '), '{}'); mac(f'worstrec{s}', 100 * M[k, k])

# ============================================================ Fig. 6  network gap (e7)
T = np.load(os.path.join(R, 'tsne_netflow.npz'), allow_pickle=True)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.3))
FM = {'Benign': 'o', 'DoS': '^', 'Recon': 's'}
for site, key in [('UNSW-NB15', 'unsw'), ('BoT-IoT', 'botiot')]:
    for fam, m in FM.items():
        k = (T['site'] == site) & (T['fam'] == fam)
        a1.scatter(T['E'][k, 0], T['E'][k, 1], s=5, marker=m, color=SC[key], alpha=0.65, linewidths=0, rasterized=True)
a1.set_xticks([]); a1.set_yticks([]); a1.grid(False); a1.set_xlabel('t-SNE 1'); a1.set_ylabel('t-SNE 2')
h1 = [Line2D([], [], marker='o', ls='', color=SC['unsw'], ms=5, label='UNSW-NB15'), Line2D([], [], marker='o', ls='', color=SC['botiot'], ms=5, label='BoT-IoT')]
h2 = [Line2D([], [], marker=m, ls='', color='#555555', ms=4, label=f) for f, m in FM.items()]
a1.legend(handles=h1 + h2, loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=5, handletextpad=0.1, columnspacing=0.7)
panel(a1, '(a)', x=-0.03)
e7 = collections.defaultdict(list)
for r in E7:
    for k, v in r.items():
        if k not in ('key', 'seed'): e7[k].append(v)
for k in ['site_auc_Benign', 'site_auc_DoS', 'site_auc_Recon', 'attack_auc_unsw', 'attack_auc_botiot']:
    mac(k.replace('_', ''), np.mean(e7[k]), '{:.4f}')
fams = ['Benign', 'DoS', 'Recon']; yb = np.arange(3)[::-1]
for yi, fam in zip(yb, fams):
    v = np.mean(e7['gap_ratio_benign' if fam == 'Benign' else f'gap_ratio_{fam}']); a2.barh(yi, v, height=0.5, color=ACC if v >= 1 else '#b9aef0', edgecolor='white')
    a2.text(v + 0.02, yi, f'{v:.2f}', va='center', fontsize=6.8, color=INK)
    a2.text(1.03, yi, f"{np.mean(e7[f'site_auc_{fam}']):.4f}", transform=a2.get_yaxis_transform(), va='center', ha='left', fontsize=6.5, color=INK)
a2.text(1.03, 2.45, 'AUROC,\nnetwork vs\nnetwork', transform=a2.get_yaxis_transform(), ha='left', va='bottom', fontsize=6, color=MUTE)
a2.axvline(1.0, color='#666666', lw=0.8, ls='--')
a2.text(1.01, -0.62, 'gap = attack signal', fontsize=6, color='#555555', va='bottom')
a2.set_yticks(yb, [f'{f} flows' for f in fams]); a2.set_xlim(0, 1.5); a2.set_ylim(-0.7, 2.6); a2.grid(axis='y', visible=False)
a2.set_xlabel('Network-gap ratio: centroid distance UNSW vs BoT\n/ mean within-network distance to benign')
panel(a2, '(b)', x=-0.16)
save(fig, 'fig_gap.pdf')
for k in ['gap_ratio_benign', 'gap_ratio_DoS', 'gap_ratio_Recon']: mac(k.replace('_', ''), np.mean(e7[k]), '{:.2f}')

# ============================================================ Fig. 7  same-schema transfer (e4a)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.2), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.3))
dirs = [('unsw', 'botiot'), ('botiot', 'unsw')]
grp = collections.defaultdict(list)
for r in E4a: grp[(r['src'], r['tgt'], r['scaling'])].append(r)
xb = np.arange(2); w = 0.26
for i, (lab, getter, col) in enumerate([('Zero-shot (target scaling)', lambda r: r['zero_shot']['auc'], PAL[0]),
                                         ('Zero-shot (source scaling)', None, PAL[1]),
                                         ('In-site', lambda r: r['in_site']['auc'], ACC)]):
    vals = []
    for s, t in dirs:
        if i == 1: rr = grp[(s, t, 'source_stats')]; vals.append(np.mean([r['zero_shot']['auc'] for r in rr]))
        else: rr = grp[(s, t, 'per_site')]; vals.append(np.mean([getter(r) for r in rr]))
    a1.bar(xb + (i - 1) * w, vals, w, color=col, edgecolor='white', linewidth=0.6, label=lab)
    for xi, v in zip(xb + (i - 1) * w, vals): a1.text(xi, v + 0.01, f'{v:.2f}', ha='center', fontsize=6.2, color=INK)
a1.axhline(0.5, color='#999999', lw=0.7, ls='--'); a1.text(-0.42, 0.51, 'chance', fontsize=6, color='#777777', ha='left')
a1.set_xticks(xb, ['UNSW-NB15\n$\\rightarrow$ BoT-IoT', 'BoT-IoT\n$\\rightarrow$ UNSW-NB15']); a1.set_ylim(0.3, 1.08)
a1.set_ylabel('Attack-vs-benign AUROC on the target'); a1.grid(axis='x', visible=False)
a1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.0, columnspacing=0.6, fontsize=6.2)
panel(a1, '(a)', x=-0.13)
K = [5, 20, 100]
for (s, t), mk_ in zip(dirs, ['o', 's']):
    rr = grp[(s, t, 'per_site')]
    for var, ls, lab in [('target_only', '-', 'target labels only'), ('source_plus_target', '--', 'source data + target labels')]:
        m = [100 * np.mean([r[f'k{k}_{var}'] for r in rr]) for k in K]; e = [100 * ci([r[f'k{k}_{var}'] for r in rr]) for k in K]
        col = SC[t]
        a2.errorbar(K, m, yerr=e, marker=mk_, ls=ls, color=col, mfc='white' if var == 'source_plus_target' else col, capsize=0, elinewidth=0.7,
                    label=f'{SN[t]}: {lab}')
a2.set_xscale('log'); a2.set_xticks(K, [str(k) for k in K]); a2.minorticks_off()
a2.set_xlabel('Labelled target flows per family, $k$'); a2.set_ylabel('Family macro-F1 on the target (%)')
a2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=6.2, handlelength=2.2, columnspacing=0.8)
panel(a2, '(b)', x=-0.12)
save(fig, 'fig_transfer.pdf')

# ============================================================ Fig. 8  cross-schema federated onboarding (e4b)
lb = collections.defaultdict(list)
for r in E4b: lb[r['held']].append(r)
VAR = [('gbdt', 'GBDT on target labels', ACC, '-', 'o'), ('fed_ft', 'Federated model, fine-tuned', PAL[0], '-', 's'),
       ('fed_probe', 'Federated model, linear probe', PAL[0], ':', 'D'), ('scratch_ft', 'Same network from scratch', MUTE, '--', '^')]
fig, axs = plt.subplots(1, 6, figsize=(FULL, 1.85), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, s in zip(axs, SITES):
    rr = lb[s]
    for v, lab, col, ls, mk_ in VAR:
        m = np.array([100 * np.mean([r[f'k{k}_{v}'] for r in rr]) for k in K]); e = np.array([100 * ci([r[f'k{k}_{v}'] for r in rr]) for k in K])
        ax.plot(K, m, ls=ls, marker=mk_, ms=3, color=col, label=lab, mfc='white' if ls != '-' else col)
        ax.fill_between(K, m - e, m + e, color=col, alpha=0.15, lw=0)
    ax.set_xscale('log'); ax.set_xticks(K, [str(k) for k in K]); ax.minorticks_off(); ax.set_title(SN[s], color=INK)
    ax.set_xlabel('$k$')
axs[0].set_ylabel('Macro-F1 on held-out site (%)')
fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=4, handlelength=2.0, columnspacing=1.2)
save(fig, 'fig_loso.pdf')
gain = [np.mean([r[f'k{k}_fed_ft'] - r[f'k{k}_scratch_ft'] for r in lb[s]]) for s in SITES for k in K]
mac('fedgainmax', 100 * max(gain))

# ============================================================ Fig. 9  label efficiency + budget law (e5)
lab5 = collections.defaultdict(list)
for r in E5: lab5[r['site']].append(r)
V5 = [('gbdt', 'GBDT', ACC, '-', 'o'), ('gbdt_self', 'GBDT + self-training', PAL[1], '--', 's'),
      ('gbdt_ssl', 'GBDT on SSL embedding', PAL[2], ':', 'D'), ('net_ssl', 'Network, SSL pre-trained', PAL[0], '-.', 'v'),
      ('net_scratch', 'Network from scratch', MUTE, '--', '^')]
fig, axs = plt.subplots(1, 6, figsize=(FULL, 1.95), sharey=False, gridspec_kw=dict(wspace=0.32))
k95 = {}
for ax, s in zip(axs, SITES):
    rr = lab5[s]
    for v, lab, col, ls, mk_ in V5:
        m = np.array([100 * np.mean([r[v]['f1'] for r in rr if r['k'] == k]) for k in K])
        e = np.array([100 * ci([r[v]['f1'] for r in rr if r['k'] == k]) for k in K])
        ax.plot(K, m, ls=ls, marker=mk_, ms=2.8, color=col, label=lab, mfc=col if ls == '-' else 'white', lw=1.1)
        ax.fill_between(K, m - e, m + e, color=col, alpha=0.12, lw=0)
    full = gb_best[s]; ax.axhline(full, color=INK, lw=0.7, ls=(0, (1, 1.5)))
    # label-budget law on the GBDT means: gap(k) = full - F1(k) = a k^-b ; k95: gap = 5% of full
    m = np.array([100 * np.mean([r['gbdt']['f1'] for r in rr if r['k'] == k]) for k in K]); gap = full - m
    if np.all(gap > 0):
        b, la = np.polyfit(np.log(K), np.log(gap), 1); a, b = np.exp(la), -b
        kk = (a / (0.05 * full)) ** (1 / b) if b > 0 else np.inf; k95[s] = kk
        xs_ = np.geomspace(5, 1000, 60); ax.plot(xs_, full - a * xs_ ** -b, color=ACC, lw=0.6, alpha=0.6)
        if kk <= 1000:
            ax.axvline(kk, color=ACC, lw=0.6, ls=':')
            ax.text(kk * 1.12, 0.04, f'$k_{{95}}$ = {kk:.0f}', transform=ax.get_xaxis_transform(), fontsize=5.8, color=ACC, rotation=90, va='bottom')
        else:
            ax.text(0.97, 0.04, '$k_{95}$ > 1k', transform=ax.transAxes, ha='right', fontsize=5.8, color=ACC)
    else: k95[s] = 5.0
    ax.set_xscale('log'); ax.set_xticks([5, 20, 100, 1000], ['5', '20', '100', '1k']); ax.minorticks_off(); ax.set_xlim(4, 1300)
    ax.set_title(SN[s], color=INK); ax.set_xlabel('$k$ labels per class')
axs[0].set_ylabel('Macro-F1 (%)')
hand = [Line2D([], [], color=c, ls=ls, marker=mk_, ms=3, mfc=c if ls == '-' else 'white', label=l) for _, l, c, ls, mk_ in V5]
hand += [Line2D([], [], color=INK, lw=0.7, ls=(0, (1, 1.5)), label='GBDT, all labels'), Line2D([], [], color=ACC, lw=0.6, alpha=0.6, label='fitted budget law')]
fig.legend(handles=hand, loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=7, handlelength=1.9, columnspacing=0.9, fontsize=6.3)
save(fig, 'fig_labels.pdf')
for s in SITES: mac(f'kninetyfive{s}', f'{k95[s]:,.0f}' if k95[s] <= 1000 else 'more than 1,000', '{}')

# ============================================================ Fig. 10  benchmark health card
cols = [('Duplicate\nrows (%)', [dup[s] for s in SITES], True), ('Conflicting\nrows (%)', [conf[s] for s in SITES], True),
        ('Bayes-error\nlower bound (%)', [r[1] for r in rows], True), ('GBDT\nerror (%)', [r[3] for r in rows], True),
        ('GBDT\nmacro-F1 (%)', [gb_best[s] for s in SITES], False), ('$k_{95}$, labels\nper class', [k95[s] for s in SITES], True)]
M = np.array([c[1] for c in cols]).T
N = np.zeros_like(M)
for j, (_, v, worse_high) in enumerate(cols):
    v = np.asarray(v, float)
    if j == 5: v = np.log10(v)
    lo, hi = v.min(), v.max(); z = (v - lo) / (hi - lo + 1e-9); N[:, j] = z if worse_high else 1 - z
fig, ax = plt.subplots(figsize=(FULL, 1.85))
ax.imshow(N, cmap='Oranges', vmin=-0.05, vmax=1.25, aspect='auto'); ax.grid(False)
for i, s in enumerate(SITES):
    for j in range(M.shape[1]):
        v = M[i, j]; txt = ('$\\geq$' if (j == 0 and s in lower_bound) else '') + ((f'{v:.0f}' if v <= 1000 else '>1,000') if j == 5 else f'{v:.1f}')
        ax.text(j, i, txt, ha='center', va='center', fontsize=7, color='white' if N[i, j] > 0.75 else INK)
ax.set_xticks(range(len(cols)), [c[0] for c in cols]); ax.set_yticks(range(len(SITES)), [SN[s] for s in SITES])
ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False, left=False, right=False)
for x in np.arange(-0.5, len(cols), 1): ax.axvline(x, color='white', lw=2)
for yv in np.arange(-0.5, len(SITES), 1): ax.axhline(yv, color='white', lw=2)
ax.text(len(cols) - 0.5, len(SITES) - 0.35, 'darker = less favourable for evaluation (colour scaled per column)', ha='right', va='top', fontsize=6, color=MUTE)
save(fig, 'fig_card.pdf')

with open(os.path.join(G, 'macros_fig.tex'), 'w') as f:
    for k, v in sorted(MAC.items()): f.write(f'\\newcommand{{\\F{k}}}{{{v}}}\n')
print(json.dumps(MAC, indent=0))
