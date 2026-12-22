# -*- coding: utf-8 -*-
"""2 KL : recomputed , new . 
 (GJR, AR(1), t): 146, 157 sample , fs_exact_two.py exact_value( , fs_exact_146.json, fs_exact_157.json). 
 old 0.0029, 0.0015, 0.0014 199 sample: 146 , 157 ; new 200 , exact_value. 
 : , 198 . 
 recomputed, archived lev_agg_*.json . 
 : python -B fs_numbers.py <n_reps> 12-22 ( 77, 100 ), fs_kl_reps.json , fs_kl_reps_m5.py fs_b3.py."""
import sys, os, json, time, numpy as np
C = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = C + '/results/fix_2026-12-22/'; np.trapz = getattr(np, 'trapz', None) or np.trapezoid
SIG = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]); t = SIG ** 2; out = {}
kl = lambda F: 0.5 * (np.trapz(np.asarray(F) * t, np.log(t), axis=-1) + np.asarray(F)[..., -1] * t[-1])
def load(nm):
    fs = json.load(open(f'{C}/lev_blocks/fit_{nm}.json')); rec = []
    for b in range(20): rec += json.load(open(f'{C}/lev_blocks/{nm}_b{b:02d}.json'))['recs']
    assert len(rec) == 200 and not any(r['failed'] for r in rec); return rec, {k: np.array([r[k] for r in rec]) for k in ('F', 'Fc', 'Ft')}, {k: np.array(fs['obs20'][k]) for k in ('F', 'Fc', 'Ft')}
def three(O_, N, m=None): m = np.ones(len(N['F']), bool) if m is None else m; return [float(np.median(kl(O_[k] - N[k][m].mean(0)))) for k in ('F', 'Fc', 'Ft')]
rec, N, Ob = load('GJR_TGT_AR1'); cv = np.array([r['converged'] for r in rec]); E = {k: v.copy() for k, v in N.items()}; keep = np.ones(200, bool); info = {}
for i in (146, 157):
    x = json.load(open(f'{O}fs_exact_{i}.json', encoding='utf-8')); assert x['sample'] == i and x['max_diff_orig_vs_archived'] == 0 and np.array_equal(x['Fc'], N['Fc'][i])
    E['F'][i], E['Ft'][i] = x['F_exact'], x['Ft_exact']; keep[i] = False; info[i] = dict(fit_converged=bool(cv[i]), orig_value=N['F'][i].tolist(), exact_value=x['F_exact'])
assert (~cv).sum() == 1 and not cv[146]
out['ar1_row'] = dict(note='old 199 sample( 146 ); new 200 , 146, 157 exact_value', old_drop_146=three(Ob, N, cv), new_exact_two_samples=three(Ob, E), check_drop_two=three(Ob, N, keep), replaced_samples=info)
for nm in ('ctrl_GARCH_t', 'GJR_t', 'GJR_skt', 'GJR_AT', 'EGARCH_t', 'EGARCH_skt', 'EGARCH_AT', 'GJR_TGT', 'EGARCH_TGT'):
    r, n, o = load(nm); a = json.load(open(f'{C}/results/lev_agg_{nm}.json')); s = [a['KL20_med'][k] for k in ('total', 'center', 'tail')]; v = three(o, n); d = float(max(abs(x - y) for x, y in zip(v, s))); assert d < 1e-12, nm
    out.setdefault('table2_other_rows', {})[nm] = dict(recomputed=v, archived=s, diff=d)
json.dump(out, open(O + 'fs_numbers.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print({k: v for k, v in out['ar1_row'].items() if k != 'replaced_samples'}, ' ', max(v['diff'] for v in out['table2_other_rows'].values()))
if len(sys.argv) > 1:   # ( , )
    sys.path.insert(0, C + '/duet_stein_agg/duet_lib'); import i12_full_lib as L, i12_gpd as G
    rng = np.random.default_rng(77); R = {'A2_bimodal': [], 'A3_t5_heavy': []}; t0 = time.time()
    for k in range(int(sys.argv[1])):
        for a in R: R[a].append(float(kl(G.spectrum_hybrid(L.ALTS[a](2000, rng), L.qs, SIG, rng))))
    res = {a: dict(reps=len(v), mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / len(v) ** .5), mean_first10=float(np.mean(v[:10])), values=v) for a, v in R.items()}
    json.dump(res, open(O + 'fs_kl_reps.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print({a: {k: x for k, x in v.items() if k != 'values'} for a, v in res.items()}, '%.0f ' % (time.time() - t0))
