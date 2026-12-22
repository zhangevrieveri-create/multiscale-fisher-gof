# -*- coding: utf-8 -*-
"""( 0.20, n = 2,000) T_S Stein : 3,000 sample (centre , ), . 
 , new . stein_aggregate.stats_all : T_S , ; p ( ) ; 5% . 
orig_split 57.0 52.3, swap_first_two 56.2 58.9. : p . 
 : python -B fs_c1_resplit.py <n_resplits>"""
import sys, os, json, numpy as np
C = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); J = lambda p: json.load(open(p))
def cell(role, c):
    s = [J(f'{C}/stein_blocks/S_{role}_2000_{c}_{b:03d}.json') for b in range(20)]; k = [J(f'{C}/stein_blocks/K_{role}_2000_{c}_{b:03d}.json') for b in range(20)]
    return np.array(sum((d['S'] for d in s), [])), np.array(sum((d['KSDc'] for d in k), []))
N = [cell(r, '-') for r in ('null1', 'null2', 'size')]; X = cell('alt', 'w_double_n2000'); assert all(len(a[0]) == len(a[1]) == 1000 for a in N + [X])
def rates(S1, K1, S2, K2):
    mu, sd = S1.mean(0), S1.std(0, ddof=1); T = lambda S: ((S - mu) / sd).max(1); B = len(K1); srt = np.sort(K1, 0); pr = (np.arange(B) + .5) / B; m = K1.shape[1]
    A = lambda K: -np.stack([1 - np.interp(K[:, j], srt[:, j], pr) for j in range(m)], 1).min(1)
    A2 = lambda K: -np.min([(1 + B - np.searchsorted(srt[:, j], K[:, j], side='left')) / (B + 1) for j in range(m)], 0)
    q = lambda v: np.quantile(v, .95); return 100 * (T(X[0]) > q(T(S2))).mean(), 100 * (A(X[1]) > q(A(K2))).mean(), 100 * (A2(X[1]) > q(A2(K2))).mean()
o = rates(*N[0], *N[1]); w = rates(*N[1], *N[0]); st = J(C + '/results/stein_confirm.json')['part1']['w_double_n2000']; print('orig_split %.1f %.1f; swap_first_two %.1f %.1f' % (*o[:2], *w[:2]))
assert max(abs(o[0] - 100 * st['reject']['T_S']), abs(o[1] - 100 * st['reject']['Agg']), abs(w[0] - 100 * st['reject_swapped']['T_S']), abs(w[1] - 100 * st['reject_swapped']['Agg'])) < 1e-9
S = np.concatenate([a[0] for a in N]); K = np.concatenate([a[1] for a in N]); rng = np.random.default_rng([20261222, 1905]); R = int(sys.argv[1]); D = np.empty((R, 2))
for r in range(R): p = rng.permutation(3000); a, b = p[:1000], p[1000:2000]; t, g, h = rates(S[a], K[a], S[b], K[b]); D[r] = t - g, t - h
f = lambda d: dict(diff_mean=float(d.mean()), diff_sd=float(d.std(ddof=1)), share_TS_higher=float((d > 0).mean()), quantiles_2p5_50_97p5=[float(q) for q in np.quantile(d, [.025, .5, .975])])
out = dict(orig_split=o[:2], swap_first_two=w[:2], n_resplits=R, paper_method=f(D[:, 0]), check_count_method=f(D[:, 1])); json.dump(out, open(C + '/results/fix_2026-12-22/fs_c1_resplit.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(out['paper_method']); print(out['check_count_method'])
