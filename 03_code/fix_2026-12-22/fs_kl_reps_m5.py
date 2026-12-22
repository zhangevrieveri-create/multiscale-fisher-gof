# -*- coding: utf-8 -*-
"""4.2 mean : n = 2,000, 4.1 (M = 5 mean, K = 10 , 5% 95% gpd_tail)recomputed 100 sample, 
 ( 1,000 sample, 5 mean, ../spike_lib.py raw()). 
 import duet_lib/i12_gpd.py, ; , mean . 
 centre tails median (spectrum_kde_mom), 3.2 . 
 ( B1): tails , , . 
 : python -B fs_kl_reps_m5.py <A2|A3> <n_samples> [ ] ( sample jsonl), , ."""
import sys, os, json, time, numpy as np
C = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = C + '/results/fix_2026-12-22/'
if not hasattr(np, 'trapz'): np.trapz = np.trapezoid
sys.path.insert(0, C + '/duet_lib'); import i12_full_lib as L, i12_gpd as G
SIG, GRID, H, M = L.SIG, G.GRID, G.H, 5; NAME = dict(A2='A2_bimodal', A3='A3_t5_heavy')
def score_direct(ld, y, s):
    """d/dy log Σ_x exp{ld(x) − (y−x)²/2s²}: , , ,"""
    out = np.empty(len(y)); w = int(round(12 * s / H))
    for i, v in enumerate(y):
        c = int(round((v + G.L) / H)); a, b = max(0, c - w), min(len(GRID), c + w + 1); x = GRID[a:b]; l = ld[a:b] - 0.5 * ((v - x) / s) ** 2; e = np.exp(l - l.max()); out[i] = -(e * (v - x)).sum() / e.sum() / s ** 2
    return out
def tail_direct(z, q, rng):
    """spectrum_hybrid , tails ; tails"""
    n = len(z); a, b, e = np.array_split(rng.permutation(n), 3); A, B, E = z[a], z[b], z[e]; dA, dB = G.spliced_density(A)[0], G.spliced_density(B)[0]; lo, hi = np.quantile(np.concatenate([A, B]), [.05, .95]); T = []
    with np.errstate(divide='ignore'): lA, lB = np.log(dA), np.log(dB)
    for s in SIG:
        y = E + s * rng.standard_normal(len(E)); t = (y < lo) | (y > hi); nc = int((~t).sum())
        if nc >= 10: rng.permutation(nc)
        yt = y[t]; m = q(yt, s); T.append(float(((m - score_direct(lA, yt, s)) * (m - score_direct(lB, yt, s))).sum() / len(y)))
    return T
if __name__ == '__main__':
    a, R = sys.argv[1], int(sys.argv[2]); LIM = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9; f = O + f'fs_kl_m5_{a}.jsonl'; done = {json.loads(l)['rep'] for l in open(f)} if os.path.exists(f) else set(); t0 = time.time()
    for k in range(R):
        if k in done: continue
        if time.time() - t0 > LIM: print(' ', a, k, flush=True); sys.exit(0)
        rng = np.random.default_rng([20261222, int(a[1]), k]); x = L.ALTS[NAME[a]](2000, rng); r = dict(rep=k, F=[], Fc=[], Ft=[], direct={})
        for m in range(M):
            st = rng.bit_generator.state; F, Fc, Ft = G.spectrum_hybrid(x, L.qs, SIG, rng, return_bins=True); r['F'].append(F.tolist()); r['Fc'].append(Fc.tolist()); r['Ft'].append(Ft.tolist())
            if (np.abs(Ft[SIG >= 0.5]) > 0.25).any() or (np.abs(Ft) > 3).any(): rr = np.random.default_rng(); rr.bit_generator.state = st; r['direct'][m] = tail_direct(x, L.qs, rr)
        if a == 'A3':
            rg = np.random.default_rng([20261222, 93, k]); r['mom'] = [G.spectrum_kde_mom(x, L.qs, SIG, rg).tolist() for _ in range(M)]
        with open(f, 'a') as h: h.write(json.dumps(r) + '\n')
        if k % 10 == 9: print(a, k + 1, '%.0f ' % (time.time() - t0), flush=True)
    print('DONE', a, flush=True)
