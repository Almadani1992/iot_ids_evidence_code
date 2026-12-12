"""Experiment runner. Every result line is appended to results/<exp>.jsonl.

  insite : all sites federated; native-label metrics on each site's test split
           (methods: sem, xtab, union, union_prox, local, central, gbdt, ablations)
  loso   : leave-one-site-out onboarding: federate the other sites, then evaluate the
           held-out site zero-shot (family head) and after k-shot fine-tuning.
"""
import argparse, copy, json, os, time
import numpy as np, torch
from fedsem import *

RES = 'results'
CFG = dict(D=32, L=1, rounds=30, steps=40, bs=128, lr=3e-3, lam=0.5, ft_steps=200, ft_lr=1e-3)


def build(method, sites):
    kw = {}
    if method == 'sem_noonto': kw = dict(use_onto=False)
    if method == 'sem_nohash': kw = dict(use_hash=False)
    if method == 'sem_nofilm': kw = dict(film=False)
    if method.startswith('sem') or method in ('local', 'central'):
        return TokenModel('sem', sites, D=CFG['D'], L=CFG['L'], **kw)
    if method == 'xtab':
        return TokenModel('free', sites, D=CFG['D'], L=CFG['L'])
    if method.startswith('union'):
        return UnionMLP(sites)
    raise ValueError(method)


def write(exp, rec):
    with open(f'{RES}/{exp}.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')


def run_insite(method, seed, frac, exp):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    sites = [Site(s, seed, label_frac=frac) for s in SITES]
    t0 = time.time()
    if method == 'gbdt':
        for s in sites:
            write(exp, dict(exp=exp, method=method, seed=seed, frac=frac, site=s.name, **gbdt_eval(s, seed),
                            secs=time.time() - t0))
        return
    lam = 0.0 if method == 'sem_nofam' else CFG['lam']
    model = build(method, sites)
    if method == 'local':
        init = copy.deepcopy(model.state_dict())
        for s in sites:
            model.load_state_dict(init)
            local_train(model, s, CFG['rounds'] * CFG['steps'], CFG['lr'], CFG['bs'], lam, rng)
            write(exp, dict(exp=exp, method=method, seed=seed, frac=frac, site=s.name, **evaluate(model, s),
                            secs=time.time() - t0))
        return
    if method == 'central':
        # pooled training: every step draws a batch from each site in turn (same number of steps per site)
        opt = torch.optim.AdamW(model.parameters(), lr=CFG['lr'], weight_decay=1e-4)
        for _ in range(CFG['rounds'] * CFG['steps']):
            l = 0
            for s in sites:
                idx = rng.choice(s.tr, min(CFG['bs'], len(s.tr)), replace=len(s.tr) < CFG['bs'])
                l = l + loss_fn(model, s, idx, lam)
            opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        for s in sites:
            write(exp, dict(exp=exp, method=method, seed=seed, frac=frac, site=s.name, **evaluate(model, s),
                            secs=time.time() - t0))
        return
    mu = 0.01 if method == 'union_prox' else 0.0
    shared, locals_ = fedavg(model, sites, CFG['rounds'], CFG['steps'], CFG['lr'], CFG['bs'], lam, rng, mu=mu)
    n_shared = sum(v.numel() for v in shared.values())
    for s in sites:
        load_site(model, shared, locals_, s)
        write(exp, dict(exp=exp, method=method, seed=seed, frac=frac, site=s.name, **evaluate(model, s),
                        shared_params=n_shared, secs=time.time() - t0))


def finetune(model, site, steps, lr, lam, rng, only=None):
    params = None
    if only is not None:
        params = [p for n, p in model.named_parameters() if any(n.startswith(o) for o in only)]
    local_train(model, site, steps, lr, min(CFG['bs'], len(site.tr)), lam, rng, params=params)


def run_loso(method, seed, held, kshots, exp):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    others = [Site(s, seed) for s in SITES if s != held]
    new_full = Site(held, seed)
    allsites = others + [new_full]
    t0 = time.time()
    if method == 'gbdt':
        for k in kshots:
            s = Site(held, seed, kshot=k)
            write(exp, dict(exp=exp, method=method, seed=seed, held=held, k=k, **gbdt_eval(s, seed)))
        return
    model = build(method if method != 'scratch' else 'sem', allsites)
    init = copy.deepcopy(model.state_dict())
    if method != 'scratch':
        shared, locals_ = fedavg(model, others, CFG['rounds'], CFG['steps'], CFG['lr'], CFG['bs'], CFG['lam'], rng)
        sd = model.state_dict(); sd.update(shared); model.load_state_dict(sd)
        fed_state = copy.deepcopy(model.state_dict())
        torch.save(fed_state, f'{RES}/state_{exp}_{method}_{held}_{seed}.pt')
        # zero-shot: family head on the unseen site, no labels and no training on it
        z = evaluate(model, new_full)
        write(exp, dict(exp=exp, method=method, seed=seed, held=held, k=0, auc_fam=z['auc_fam'],
                        fam_f1=z['fam_f1'], secs=time.time() - t0))
    else:
        fed_state = init
    for k in kshots:
        s = Site(held, seed, kshot=k)
        model.load_state_dict(fed_state)
        finetune(model, s, CFG['ft_steps'], CFG['ft_lr'], CFG['lam'], rng)
        r = evaluate(model, s)
        write(exp, dict(exp=exp, method=method, seed=seed, held=held, k=k, **r, secs=time.time() - t0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True)
    ap.add_argument('--methods', required=True)
    ap.add_argument('--seeds', default='0')
    ap.add_argument('--frac', type=float, default=1.0)
    ap.add_argument('--held', default='')
    ap.add_argument('--kshots', default='5,20,100')
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(',')]
    for seed in seeds:
        for m in a.methods.split(','):
            t = time.time()
            if a.exp.startswith('loso'):
                for h in a.held.split(','):
                    run_loso(m, seed, h, [int(k) for k in a.kshots.split(',')], a.exp)
            else:
                run_insite(m, seed, a.frac, a.exp)
            print(a.exp, m, seed, f'{time.time() - t:.0f}s', flush=True)
