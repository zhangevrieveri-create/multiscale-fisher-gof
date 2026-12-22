# -*- coding: utf-8 -*-
"""2 (GJR, AR(1), t): 146, 157 sample , exact_value. 
 : i12_gpd.smoothed_score_table, lev_lib2.q_score_tgt(emp_i12_ast_lib.q_score_fn ) fftconvolve , 1e-16; , . 
 : score_direct(), exp( − (y−x)²/2σ²) , , . , tails , old . 
 : , , , centre lev_worker2.boot_block , orig_value archived . 
 numpy 1.26.2, scipy 1.15.1( archived ). : python -B fs_exact_two.py <146|157>( , )→ fs_exact_< >.json"""
import sys, os, json, time, numpy as np
C = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = C + '/results/fix_2026-12-22/'; sys.path.insert(0, C); import lev_lib2 as L; sys.path.insert(0, C + '/duet_lib'); import i12_gpd as G
SIG, GRID, H, NM = L.SIG, G.GRID, G.H, 'GJR_TGT_AR1'; fs = json.load(open(f'{C}/lev_blocks/fit_{NM}.json')); th0, par0, N = np.array(fs['th0']), fs['par0'], fs['n']; T0 = time.time()
def score_direct(ld, y, s):
    out = np.empty(len(y)); w = int(round(12 * s / H))
    for i, v in enumerate(y):
        c = int(round((v + G.L) / H)); a, b = max(0, c - w), min(len(GRID), c + w + 1); x = GRID[a:b]; l = ld[a:b] - 0.5 * ((v - x) / s) ** 2; e = np.exp(l - l.max()); out[i] = -(e * (v - x)).sum() / e.sum() / s ** 2
    return out
def skip(x, rng, M=5):      # sample
    for _ in range(M):
        a, b, e = np.array_split(rng.permutation(len(x)), 3); lo, hi = np.quantile(np.concatenate([x[a], x[b]]), [.05, .95])
        for s in SIG:
            y = x[e] + s * rng.standard_normal(len(e)); m = int(((y >= lo) & (y <= hi)).sum())
            if m >= 10: rng.permutation(m)
def both(z, q, lm, rng):
    st = rng.bit_generator.state; Fp, Cp, Tp = G.spectrum_hybrid(z, q, SIG, rng, return_bins=True); end = rng.bit_generator.state; rng.bit_generator.state = st
    a, b, e = np.array_split(rng.permutation(len(z)), 3); A, B, E = z[a], z[b], z[e]; dA, dB = G.spliced_density(A)[0], G.spliced_density(B)[0]; lo, hi = np.quantile(np.concatenate([A, B]), [.05, .95]); T = []
    with np.errstate(divide='ignore'): lA, lB = np.log(dA), np.log(dB)
    for s in SIG:
        y = E + s * rng.standard_normal(len(E)); t = (y < lo) | (y > hi); nc = int((~t).sum())
        if nc >= 10: rng.permutation(nc)
        yt = y[t]; m = score_direct(lm, yt, s); T.append(((m - score_direct(lA, yt, s)) * (m - score_direct(lB, yt, s))).sum() / len(y))
    assert rng.bit_generator.state == end; return Fp, Cp, Tp, np.array(T)
idx = int(sys.argv[1]); b, i0 = divmod(idx, 10); blk = json.load(open(f'{C}/lev_blocks/{NM}_b{b:02d}.json'))['recs']
rr = np.random.default_rng(np.random.SeedSequence([2026122031, 1]).spawn(60)[40 + b]); jr = np.random.default_rng(np.random.SeedSequence([2026122031, 3]).spawn(60)[40 + b])
for i in range(i0 + 1):
    xs = L.simulate(par0, N, 4, rr); th, p, z, ok = L.fit(xs, 'gjr_ar1', 4, list(th0))
    if p is None or not ok:
        th2, p2, z2, ok2 = L.fit(xs, 'gjr_ar1', 4, list(th0 + 0.1 * jr.standard_normal(len(th0))))
        if p2 is not None and (p is None or ok2 or p2['nll'] < p['nll']): th, p, z, ok = th2, p2, z2, ok2
    if i < i0: skip(z, rr)
S = [both(z, L.qfn(4, p), L.tgt_logpdf(GRID, p['pshape'], p['qL'], p['qR']), rr) for _ in range(5)]; Fp, Cp, Tp, Tx = [np.mean([u[j] for u in S], 0) for j in range(4)]
r = dict(sample=idx, fit_converged=bool(ok), nll_diff=float(p['nll'] - blk[i0]['nll']), max_diff_orig_vs_archived=float(np.max(np.abs(Fp - np.array(blk[i0]['F'])))), F_orig=Fp.tolist(), F_exact=(Cp + Tx).tolist(), Fc=Cp.tolist(), Ft_exact=Tx.tolist())
assert r['nll_diff'] == 0 and r['max_diff_orig_vs_archived'] == 0; json.dump(r, open(f'{O}fs_exact_{idx}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(idx, ' ', ok, 'orig_value archived ', r['max_diff_orig_vs_archived'], '\n ', np.round(Fp, 4).tolist(), '\n ', np.round(Cp + Tx, 4).tolist(), '%.0f ' % (time.time() - T0))
