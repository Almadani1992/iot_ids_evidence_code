"""Build all tables (gen/*.tex), macros (gen/macros.tex) and figures (figs/*.pdf) from the logged runs."""
import json, os, collections
import numpy as np
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = 'results'; A = 'audit'; G = 'paper/gen'; F = 'paper/figs'
os.makedirs(G, exist_ok=True); os.makedirs(F, exist_ok=True)
SITES = ['ciciot', 'edge', 'nbaiot', 'unsw', 'botiot', 'iot23']
SN = dict(ciciot='CICIoT2023', edge='Edge-IIoTset', nbaiot='N-BaIoT', unsw='UNSW-NB15', botiot='BoT-IoT', iot23='IoT-23')
MAC = {}


def load(exp):
    p = f'{R}/study_{exp}.jsonl'
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def mac(name, val, fmt='{:.1f}'):
    MAC[name] = fmt.format(val) if not isinstance(val, str) else val


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * ps[j]); adj[j] = min(1, run)
    return adj


plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
                     'font.size': 8.5, 'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'legend.frameon': True,
                     'legend.edgecolor': 'black', 'legend.fancybox': False, 'legend.framealpha': 1.0,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
MC = ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F']


def mfc(c): return dict(markerfacecolor='white', markeredgecolor=c, markeredgewidth=1.0)


# ---------------------------------------------------------------- RQ1 audit table
def rq1():
    rows = []
    ext = {  # public cleaning logs of the copies we use (not re-measured by us)
        'ciciot': dict(rows=1460896, dup=446705, conf=95400, note='a'),
        'iot23': dict(rows=721493, dup=3464, conf=362, note='b'),
    }
    for s in SITES:
        if s in ('ciciot', 'iot23'):
            e = ext[s]
            rows.append((SN[s], f"{e['rows']:,}", f"{100 * e['dup'] / e['rows']:.1f}", f"{100 * e['conf'] / e['rows']:.1f}", e['note']))
            continue
        j = json.load(open(f'{A}/audit_{s}.json'))
        lb = '$\\geq$' if s in ('unsw', 'botiot') else ''
        rows.append((SN[s], f"{j['rows']:,}", f"{lb}{j['duplicate_pct']:.1f}", f"{j['conflicting_pct']:.1f}", 'c' if s in ('unsw', 'botiot') else ('d' if s == 'nbaiot' else '')))
        mac(f'dup{s}', j['duplicate_pct']); mac(f'conf{s}', j['conflicting_pct'])
    pr = json.load(open(f'{A}/nbaiot_precision.json'))
    for c in ['gafgyt_tcp', 'gafgyt_udp']:
        mac(f'{c.replace("_", "")}rows', f"{pr[c]['rows']:,}", '{}'); mac(f'{c.replace("_", "")}dsixtyfour', f"{pr[c]['distinct_float64']:,}", '{}')
        mac(f'{c.replace("_", "")}dthirtytwo', f"{pr[c]['distinct_float32']:,}", '{}')
    with open(f'{G}/tab_audit.tex', 'w') as f:
        f.write('\\begin{table}[!htb]\\centering\\caption{Exact duplicates and conflicting labels in the raw releases (double precision). Notes: a, from the public cleaning log of the copy we use (Merged01--02); b, IoT-23 rows are distinct flows sampled from 325 million raw flows (at most 50{,}000 per capture and label), so most duplicates were removed by the sampling; c, lower bound measured on a uniformly thinned copy (60\\% and 8.5\\% of the release); d, in single precision 67.7\\% of the rows are duplicates and 13.7\\% carry conflicting labels.}\\label{tab:audit}\n')
        f.write('\\resizebox{\\linewidth}{!}{\\begin{tabular}{lrrrl}\\toprule\n')
        f.write('Benchmark & Rows & Duplicate rows (\\%) & Rows with conflicting labels (\\%) & Note\\\\\\midrule\n')
        for r in rows: f.write(' & '.join(r) + '\\\\\n')
        f.write('\\bottomrule\\end{tabular}}\n\\end{table}\n')


# ---------------------------------------------------------------- RQ1 leakage
def rq1_leak():
    E = load('e2')
    if not E: return
    g = collections.defaultdict(dict)
    for r in E: g[r['ds']][(r['proto'], r['seed'])] = r
    lines = []
    for ds in ['edge', 'nbaiot', 'unsw', 'botiot']:
        d = g[ds]; protos = sorted({p for p, _ in d})
        get = lambda p, key: np.array([d[(p, s)][key] for s in range(10) if (p, s) in d])
        raw, cl = get('raw_random_split', 'f1'), get('clean', 'f1')
        seen = get('raw_random_split', 'test_seen_in_train').mean()
        row = [SN[ds], f'{100 * seen:.1f}', f'{100 * raw.mean():.1f}$\\pm${100 * raw.std():.1f}', f'{100 * cl.mean():.1f}$\\pm${100 * cl.std():.1f}']
        if 'dups_kept_no_conflicts' in protos:
            nc = get('dups_kept_no_conflicts', 'f1'); sn = get('dups_kept_no_conflicts', 'test_seen_in_train').mean()
            row += [f'{100 * nc.mean():.1f}$\\pm${100 * nc.std():.1f}', f'{100 * (nc.mean() - cl.mean()):+.1f}', f'{100 * (raw.mean() - nc.mean()):+.1f}']
            mac(f'leakdup{ds}', 100 * (nc.mean() - cl.mean()), '{:+.1f}'); mac(f'leakconf{ds}', 100 * (raw.mean() - nc.mean()), '{:+.1f}')
            mac(f'seennc{ds}', 100 * sn)
        mac(f'seen{ds}', 100 * seen); mac(f'leakraw{ds}', 100 * raw.mean()); mac(f'leakclean{ds}', 100 * cl.mean())
        lines.append(row)
    ncol = len(lines[0])
    with open(f'{G}/tab_leak.tex', 'w') as f:
        f.write('\\begin{table*}[!t]\\centering\\caption{Effect of duplicates and conflicting labels on the measured macro-F1 (GBDT, 10 seeds, same classes in every protocol).}\\label{tab:leak}\n')
        f.write('\\resizebox{\\textwidth}{!}{\\begin{tabular}{l' + 'r' * (ncol - 1) + '}\\toprule\n')
        hdr = ['Benchmark', 'Test rows seen in training (\\%)', 'Raw split', 'Clean']
        if ncol > 4: hdr += ['Duplicates kept, conflicts removed', 'Effect of duplicates', 'Effect of conflicts']
        f.write(' & '.join(hdr) + '\\\\\\midrule\n')
        for r in lines: f.write(' & '.join(r) + '\\\\\n')
        f.write('\\bottomrule\\end{tabular}}\n\\end{table*}\n')


# ---------------------------------------------------------------- RQ2 in-site
def rq2():
    E = load('e3')
    if not E: return
    M = ['lr', 'mlp', 'settrans', 'rf', 'gbdt']; MN = dict(lr='Logistic regression', mlp='MLP', settrans='Set Transformer', rf='Random forest', gbdt='GBDT')
    g = collections.defaultdict(dict)
    for r in E: g[(r['site'], r['method'])][r['seed']] = r
    with open(f'{G}/tab_insite.tex', 'w') as f:
        f.write('\\begin{table*}[!t]\\centering\\caption{In-site results under the clean protocol: macro-F1 over native classes (\\%) and attack-vs-benign AUROC, mean over 10 seeds.}\\label{tab:insite}\n')
        f.write('\\resizebox{\\textwidth}{!}{\\begin{tabular}{l' + 'cc' * len(SITES) + '}\\toprule\n')
        f.write('Model & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{SN[s]}}}' for s in SITES) + '\\\\\n')
        f.write(' & ' + ' & '.join(['F1 & AUROC'] * len(SITES)) + '\\\\\\midrule\n')
        best = {s: max(M, key=lambda m: np.mean([x['f1'] for x in g[(s, m)].values()]) if g[(s, m)] else -1) for s in SITES}
        for m in M:
            cells = []
            for s in SITES:
                v = list(g[(s, m)].values())
                if not v: cells += ['--', '--']; continue
                f1 = 100 * np.mean([x['f1'] for x in v]); auc = np.mean([x.get('auc', np.nan) for x in v])
                c = f'{f1:.1f}'; cells += [f'\\textbf{{{c}}}' if m == best[s] else c, f'{auc:.3f}']
                mac(f'insite{m}{s}', f1); mac(f'insiteauc{m}{s}', auc, '{:.3f}')
            f.write(MN[m] + ' & ' + ' & '.join(cells) + '\\\\\n')
        f.write('\\bottomrule\\end{tabular}}\n\\end{table*}\n')
    # GBDT vs others, paired over (site, seed)
    out = []
    for m in ['settrans', 'mlp', 'rf', 'lr']:
        a, b = [], []
        for s in SITES:
            for sd in range(10):
                if sd in g[(s, 'gbdt')] and sd in g[(s, m)]:
                    a.append(g[(s, 'gbdt')][sd]['f1']); b.append(g[(s, m)][sd]['f1'])
        a, b = np.array(a), np.array(b)
        out.append((m, 100 * (a - b).mean(), wilcoxon(a, b).pvalue if len(a) > 5 else 1.0, (a > b).mean()))
    adj = holm([o[2] for o in out])
    for (m, d, p, w), pa in zip(out, adj):
        mac(f'gbdtvs{m}', d, '{:+.1f}'); mac(f'gbdtvs{m}p', pa, '{:.1g}'); mac(f'gbdtvs{m}win', 100 * w, '{:.0f}')


# ---------------------------------------------------------------- RQ3a same-schema
def rq3a():
    E = load('e4a')
    if not E: return
    g = collections.defaultdict(list)
    for r in E: g[(r['src'], r['tgt'], r['scaling'])].append(r)
    with open(f'{G}/tab_samechema.tex', 'w') as f:
        f.write('\\begin{table*}[!t]\\centering\\caption{Same-schema transfer between UNSW-NB15 and BoT-IoT (NetFlow-v3, GBDT, 10 seeds). Family macro-F1 (\\%) on the target site; $k$: labelled target flows per family.}\\label{tab:sameschema}\n')
        f.write('\\begin{tabular}{llcccccccc}\\toprule\n')
        f.write('Direction & Scaling & \\multicolumn{4}{c}{Source model applied unchanged} & In-site & \\multicolumn{3}{c}{Target-only / source+target}\\\\\n')
        f.write(' & & AUROC & DR & FPR & F1 & F1 & $k=5$ & $k=20$ & $k=100$\\\\\\midrule\n')
        for (src, tgt, sc), v in sorted(g.items()):
            z = lambda key: np.mean([x['zero_shot'][key] for x in v])
            ins = np.mean([x['in_site']['f1_shared'] for x in v])
            ks = []
            for k in [5, 20, 100]:
                a = np.mean([x[f'k{k}_target_only'] for x in v]); b = np.mean([x[f'k{k}_source_plus_target'] for x in v])
                ks.append(f'{100 * a:.1f} / {100 * b:.1f}')
            f.write(f'{SN[src]} $\\rightarrow$ {SN[tgt]} & {"target" if sc == "per_site" else "source"} & {z("auc"):.3f} & {100 * z("dr"):.1f} & {100 * z("fpr"):.1f} & {100 * z("f1_shared"):.1f} & {100 * ins:.1f} & ' + ' & '.join(ks) + '\\\\\n')
            tag = f'{src}{tgt}{"ps" if sc == "per_site" else "ss"}'
            mac(f'ssauc{tag}', z('auc'), '{:.2f}'); mac(f'ssfpr{tag}', 100 * z('fpr'), '{:.0f}'); mac(f'ssfone{tag}', 100 * z('f1_shared'))
            mac(f'ssins{tag}', 100 * ins)
        f.write('\\bottomrule\\end{tabular}\n\\end{table*}\n')


# ---------------------------------------------------------------- RQ3b cross-schema federated LOSO
def rq3b():
    E = load('e4b')
    if not E: return
    g = collections.defaultdict(list)
    for r in E: g[r['held']].append(r)
    meth = [('fed_ft', 'Federated init., fine-tuned'), ('fed_probe', 'Federated encoder, frozen + logistic'),
            ('scratch_ft', 'Same network from scratch'), ('gbdt', 'GBDT on the $k$ labels')]
    with open(f'{G}/tab_loso.tex', 'w') as f:
        f.write('\\begin{table*}[!t]\\centering\\caption{Cross-schema federated transfer: leave-one-site-out onboarding. Native macro-F1 (\\%) on the held-out site, mean over seeds; zero-shot: attack-vs-benign AUROC of the federated family head without any target label.}\\label{tab:loso}\n')
        f.write('\\resizebox{\\textwidth}{!}{\\begin{tabular}{ll' + 'c' * len(SITES) + 'c}\\toprule\n')
        f.write('$k$ & Method & ' + ' & '.join(SN[s] for s in SITES) + ' & Mean\\\\\\midrule\n')
        zs = [np.mean([x['zero_shot_auc_fam'] for x in g[s]]) if g[s] else np.nan for s in SITES]
        f.write('0 & Zero-shot AUROC & ' + ' & '.join(f'{v:.2f}' for v in zs) + f' & {np.nanmean(zs):.2f}\\\\\\midrule\n')
        mac('losozsmean', np.nanmean(zs), '{:.2f}'); mac('losozsmax', np.nanmax(zs), '{:.2f}'); mac('losozsmin', np.nanmin(zs), '{:.2f}')
        for k in [5, 20, 100]:
            for i, (m, mn) in enumerate(meth):
                vals = [100 * np.mean([x[f'k{k}_{m}'] for x in g[s]]) if g[s] else np.nan for s in SITES]
                f.write((f'{k}' if i == 0 else '') + f' & {mn} & ' + ' & '.join(f'{v:.1f}' for v in vals) + f' & {np.nanmean(vals):.1f}\\\\\n')
                mac(f'loso{m.replace("_", "")}k{k}', np.nanmean(vals))
            if k != 100: f.write('\\midrule\n')
        f.write('\\bottomrule\\end{tabular}}\n\\end{table*}\n')
    # paired tests fed_ft vs scratch / gbdt over (site, seed)
    for k in [5, 20, 100]:
        for other in ['scratch_ft', 'gbdt']:
            a = np.array([x[f'k{k}_fed_ft'] for s in SITES for x in g[s]]); b = np.array([x[f'k{k}_{other}'] for s in SITES for x in g[s]])
            if len(a) > 5:
                mac(f'losofedvs{other.replace("_", "")}k{k}', 100 * (a - b).mean(), '{:+.1f}')
                mac(f'losofedvs{other.replace("_", "")}k{k}p', wilcoxon(a, b).pvalue, '{:.2g}')


# ---------------------------------------------------------------- RQ4 label efficiency
def rq4():
    E = load('e5'); E3 = load('e3')
    if not E: return
    M = [('gbdt', 'GBDT'), ('gbdt_self', 'GBDT + self-training'), ('gbdt_ssl', 'GBDT + SSL features'),
         ('gbdt_ssl_self', 'GBDT + SSL + self-training'), ('lr', 'Logistic regression'), ('net_scratch', 'Set Transformer'),
         ('net_ssl', 'Set Transformer + SSL')]
    g = collections.defaultdict(list)
    for r in E: g[(r['site'], r['k'])].append(r)
    full = {s: 100 * np.mean([x['f1'] for x in E3 if x['site'] == s and x['method'] == 'gbdt']) for s in SITES} if E3 else {}
    with open(f'{G}/tab_label.tex', 'w') as f:
        f.write('\\begin{table*}[!t]\\centering\\caption{Label efficiency: native macro-F1 (\\%) with $k$ labelled flows per class and the rest of the training split unlabelled (10 seeds). Last row: GBDT with all training labels.}\\label{tab:label}\n')
        f.write('\\resizebox{\\textwidth}{!}{\\begin{tabular}{ll' + 'c' * len(SITES) + 'c}\\toprule\n')
        f.write('$k$ & Method & ' + ' & '.join(SN[s] for s in SITES) + ' & Mean\\\\\\midrule\n')
        for k in [5, 20, 100]:
            for i, (m, mn) in enumerate(M):
                vals = [100 * np.mean([x[m]['f1'] for x in g[(s, k)]]) if g[(s, k)] else np.nan for s in SITES]
                f.write((f'{k}' if i == 0 else '') + f' & {mn} & ' + ' & '.join(f'{v:.1f}' for v in vals) + f' & {np.nanmean(vals):.1f}\\\\\n')
                mac(f'lab{m.replace("_", "")}k{k}', np.nanmean(vals))
            f.write('\\midrule\n')
        if full:
            f.write(' all & GBDT & ' + ' & '.join(f'{full[s]:.1f}' for s in SITES) + f' & {np.mean(list(full.values())):.1f}\\\\\n')
            mac('labfull', np.mean(list(full.values())))
        f.write('\\bottomrule\\end{tabular}}\n\\end{table*}\n')
    # paired tests vs GBDT (all sites x seeds), Holm over methods x k
    tests = []
    for k in [5, 20, 100]:
        for m, _ in M[1:]:
            a = np.array([x[m]['f1'] for s in SITES for x in g[(s, k)]]); b = np.array([x['gbdt']['f1'] for s in SITES for x in g[(s, k)]])
            if len(a) > 5: tests.append((k, m, 100 * (a - b).mean(), wilcoxon(a, b).pvalue, (a > b).mean()))
    adj = holm([t[3] for t in tests]) if tests else []
    with open(f'{G}/tab_label_stats.tex', 'w') as f:
        f.write('\\begin{table}[!htb]\\centering\\caption{Paired comparison with GBDT on the same $k$ labels over all (site, seed) pairs: mean difference in macro-F1 points, share of pairs won, Holm-adjusted Wilcoxon $p$.}\\label{tab:labelstats}\n')
        f.write('\\resizebox{\\linewidth}{!}{\\begin{tabular}{llrrr}\\toprule $k$ & Method & $\\Delta$ & Win (\\%) & $p_{\\mathrm{Holm}}$\\\\\\midrule\n')
        for (k, m, d, p, w), pa in zip(tests, adj):
            f.write(f'{k} & {dict(M)[m]} & {d:+.1f} & {100 * w:.0f} & {pa:.2g}\\\\\n')
            mac(f'labd{m.replace("_", "")}k{k}', d, '{:+.1f}'); mac(f'labp{m.replace("_", "")}k{k}', pa, '{:.2g}')
        f.write('\\bottomrule\\end{tabular}}\n\\end{table}\n')
    # figure: macro-F1 vs k, per site (GBDT, best-SSL variant, set transformer +ssl), with full-label line
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.0), sharex=True)
    ks = [5, 20, 100]
    sty = [('gbdt', 'GBDT', MC[0], 'o', '-'), ('gbdt_self', 'GBDT + self-training', MC[1], 's', '--'),
           ('gbdt_ssl', 'GBDT + SSL features', MC[4], '^', '-.'), ('net_ssl', 'Set Transformer + SSL', MC[3], 'd', ':'),
           ('net_scratch', 'Set Transformer', MC[6], 'v', (0, (5, 1, 1, 1, 1, 1)))]
    for ax, s in zip(axs.ravel(), SITES):
        for m, n, c, mk, ls in sty:
            y = [100 * np.mean([x[m]['f1'] for x in g[(s, k)]]) if g[(s, k)] else np.nan for k in ks]
            ax.plot(ks, y, ls=ls, marker=mk, color=c, label=n, ms=4.5, **mfc(c))
        if full: ax.axhline(full[s], color='k', lw=0.8, ls='--', label='GBDT, all labels')
        ax.set_xscale('log'); ax.set_xticks(ks); ax.set_xticklabels(ks); ax.set_title(SN[s], fontsize=8)
    for ax in axs[1]: ax.set_xlabel('Labelled flows per class $k$')
    for ax in axs[:, 0]: ax.set_ylabel('Macro-F1 (%)')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f'{F}/label_eff.pdf'); plt.close(fig)


def tab_data():
    ext = dict(ciciot='CICIoT window statistics', edge='Wireshark packet fields', nbaiot='Kitsune damped windows',
               unsw='NetFlow-v3', botiot='NetFlow-v3', iot23='Zeek conn.log')
    with open(f'{G}/tab_data.tex', 'w') as f:
        f.write('\\begin{table}[!htb]\\centering\\caption{Benchmarks after the clean protocol.}\\label{tab:data}\n')
        f.write('\\resizebox{\\linewidth}{!}{\\begin{tabular}{llrrr}\\toprule Benchmark & Features from & $d$ & Classes & Rows\\\\\\midrule\n')
        for s in SITES:
            j = json.load(open(f'data/{s}.json'))
            f.write(f"{SN[s]} & {ext[s]} & {j['n_features']} & {len(j['classes'])} & {j['rows_kept']:,}\\\\\n")
        f.write('\\bottomrule\\end{tabular}}\n\\end{table}\n')


if __name__ == '__main__':
    for fn in [tab_data, rq1, rq1_leak, rq2, rq3a, rq3b, rq4]:
        try: fn()
        except Exception as e: print(fn.__name__, 'ERROR', e)
    with open(f'{G}/macros.tex', 'w') as f:
        for k, v in sorted(MAC.items()):
            W = dict(zip('0123456789', ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine']))
            name = ''.join(W.get(ch, ch) for ch in k if ch.isalnum())
            f.write(f'\\newcommand{{\\R{name}}}{{{v}}}\n')
    print(len(MAC), 'macros')
