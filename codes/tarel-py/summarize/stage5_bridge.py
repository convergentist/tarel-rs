import argparse
import glob
import json
import math
import os
import random
import statistics
import struct
from collections import defaultdict
import msgpack
STAT_WEIGHTS = {'Ks': 0.4, 'Hierarchical': 0.3, 'Hill': 0.3}
STAB_WEIGHTS = {'em_gap': 0.25, 'gp_penalty': 0.25, 'mode_coverage': 0.25, 'curvature': 0.25}

def rank_norm(values):
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[order[k]] = avg
        i = j
    return [r / n for r in ranks]

def spearman(x, y):
    rx, ry = (rank_norm(x), rank_norm(y))
    mx, my = (statistics.mean(rx), statistics.mean(ry))
    sxy = sum(((a - mx) * (b - my) for a, b in zip(rx, ry)))
    sxx = sum(((a - mx) ** 2 for a in rx))
    syy = sum(((b - my) ** 2 for b in ry))
    if sxx == 0 or syy == 0:
        return float('nan')
    return sxy / math.sqrt(sxx * syy)

def perm_test(x, y, b, seed):
    rho = spearman(x, y)
    rng = random.Random(seed)
    y2 = list(y)
    ge = 0
    for _ in range(b):
        rng.shuffle(y2)
        if spearman(x, y2) >= rho:
            ge += 1
    return (rho, (1 + ge) / (b + 1))

def population_stationarity(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, 'stage_one', 'stationarity_raws', '*.json')))
    cells = [os.path.splitext(os.path.basename(f))[0] for f in files]
    groups = defaultdict(list)
    for cell, f in zip(cells, files):
        for r in json.load(open(f)):
            v = r['value']
            if v is None or not math.isfinite(v):
                continue
            groups[r['clock_idx'], r['scalar_idx'], r['component']].append((cell, v))
    per = defaultdict(list)
    for (_, _, comp), cv in groups.items():
        rn = rank_norm([v for _, v in cv])
        for (cell, _), x in zip(cv, rn):
            per[cell, comp].append(x)
    out = []
    for cell in cells:
        means = {c: statistics.mean(per[cell, c]) if per[cell, c] else float('nan') for c in STAT_WEIGHTS}
        score = sum((STAT_WEIGHTS[c] * means[c] for c in STAT_WEIGHTS if math.isfinite(means[c])))
        out.append({'cell': cell, 'score': score, 'component_means': means})
    return out

def read_diag(path):
    em, gp, gn, mc, cv = ([], [], [], [], [])
    with open(path, 'rb') as f:
        while True:
            h = f.read(4)
            if not h:
                break
            n, = struct.unpack('<I', h)
            c = msgpack.unpackb(f.read(n), raw=False)
            em.extend((s['rolling100'] for s in c['em_gap']))
            gp.extend((s['gp'] for s in c['gp']))
            gn.extend((s.get('grad_norm', float('nan')) for s in c['gp']))
            mc.extend((m['coverage_count'] for m in c['mode_coverage']))
            cv.extend((x['curvature'] for x in c['curvature'] if x['curvature'] == x['curvature']))
    return (em, gp, gn, mc, cv)

def population_stability(run_dir):
    runs = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(run_dir, 'stage_two', '*', '*', '*', 'diagnostics.msgpack'))):
        parts = path.split(os.sep)
        cell, seed, clock = (parts[-4], parts[-3], parts[-2])
        em, gp, gn, mc, cv = read_diag(path)
        gn = [g for g in gn if g == g]
        runs[cell].append({'seed': seed, 'clock': clock, 'em_final': statistics.mean(em[-100:]) if len(em) >= 100 else float('nan'), 'gp_mean': statistics.mean(gp) if gp else float('nan'), 'grad_norm_mean': statistics.mean(gn) if gn else float('nan'), 'mode_cov_mean': statistics.mean(mc) if mc else float('nan'), 'curv_mean': statistics.mean(cv) if cv else float('nan'), 'n_mode_checkpoints': len(mc)})

    def fin(xs):
        return [x for x in xs if x == x]

    def sd(xs):
        xs = fin(xs)
        return statistics.stdev(xs) if len(xs) >= 2 else float('nan')
    stats = {}
    for cell, rs in runs.items():
        stats[cell] = {'em_gap': -sd([r['em_final'] for r in rs]), 'gp_penalty': -(statistics.median(fin([r['gp_mean'] for r in rs])) if fin([r['gp_mean'] for r in rs]) else float('nan')), 'mode_coverage': statistics.mean(fin([r['mode_cov_mean'] for r in rs])) if fin([r['mode_cov_mean'] for r in rs]) else float('nan'), 'curvature': -sd([r['curv_mean'] for r in rs]), 'grad_norm_mean': statistics.mean(fin([r['grad_norm_mean'] for r in rs])) if fin([r['grad_norm_mean'] for r in rs]) else float('nan'), 'n_runs': len(rs)}
    cells = sorted(stats)
    rns = {c: {} for c in cells}
    for axis in STAB_WEIGHTS:
        idx = [i for i, c in enumerate(cells) if math.isfinite(stats[c][axis])]
        vals = [stats[cells[i]][axis] for i in idx]
        for i, r in zip(idx, rank_norm(vals) if vals else []):
            rns[cells[i]][axis] = r
    out = []
    for c in cells:
        used = {a: rns[c][a] for a in STAB_WEIGHTS if a in rns[c]}
        wsum = sum((STAB_WEIGHTS[a] for a in used))
        score = sum((STAB_WEIGHTS[a] * v for a, v in used.items())) / wsum if wsum else float('nan')
        out.append({'cell': c, 'score': score, 'axes_used': sorted(used), 'rank_norms': used, 'raw_statistics': stats[c], 'runs': runs[c]})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir')
    ap.add_argument('--perms', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out_dir = os.path.join(a.run_dir, 'stage_five')
    os.makedirs(out_dir, exist_ok=True)
    stat = population_stationarity(a.run_dir)
    stab = population_stability(a.run_dir)
    json.dump(stat, open(os.path.join(out_dir, 'stationarity_population.json'), 'w'), indent=2)
    json.dump(stab, open(os.path.join(out_dir, 'stability_population.json'), 'w'), indent=2)
    s1 = {d['cell']: d['score'] for d in stat}
    s2 = {d['cell']: d['score'] for d in stab}
    cells = sorted((c for c in s1 if c in s2 and math.isfinite(s1[c]) and math.isfinite(s2[c])))
    x = [s1[c] for c in cells]
    y = [s2[c] for c in cells]
    res = {'n_cells': len(cells), 'cells': cells, 'perms': a.perms, 'perm_seed': a.seed, 'alternative': 'rho > 0 (one-sided)'}
    if len(cells) >= 3:
        rho, p = perm_test(x, y, a.perms, a.seed)
        rho_inv, p_inv = perm_test([1 - v for v in x], y, a.perms, a.seed)
        res.update({'rho': rho, 'p': p, 'rho_one_minus_stat': rho_inv, 'p_one_minus_stat': p_inv})
    res['s_stat'] = s1
    res['s_stab'] = s2
    json.dump(res, open(os.path.join(out_dir, 'bridge.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k not in ('s_stat', 's_stab')}, indent=2))
    for c in cells:
        print(f'{c:28s}  S_stat={s1[c]:.4f}  S_stab={s2[c]:.4f}')
if __name__ == '__main__':
    main()
