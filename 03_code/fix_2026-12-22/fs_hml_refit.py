# -*- coding: utf-8 -*-
"""3 ＋ new : ( 4831.712), (4829.448), recomputed. 
 emp_i12_final.py ( 33+20261220, 200 , 20 median, mean ), : 
 sample 20 archived , archived 0.015642, 0.004520, 0.010675, null_F . 
p p ../results/steinapp_refit_check.json( T_S sample); new 200 . 
 Fama–French , . 
 : python -B fs_hml_refit.py draw < > ( , 40 )→ fs_hml_refit_draws.json
 python -B fs_hml_refit.py import (verify/fs v12_A, v12_D, v19_0, v19_1, v17) , recomputed
 python -B fs_hml_refit.py check < > < > , draws 
 python -B fs_hml_refit.py sum → fs_hml_refit.json"""
import sys, os, json, time, pickle, numpy as np
C = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = C + '/results/fix_2026-12-22/'; DR = O + 'fs_hml_refit_draws.json'; V = O + 'verify/'
DUET = os.path.dirname(os.path.dirname(C)) + '/first_round/empirical/'
if not hasattr(np, 'trapz'): np.trapz = np.trapezoid
sys.path.insert(0, C + '/duet_lib'); import emp_i12_ast_lib as E, i12_gpd as G
SIG = E.SIG; q = E.q_score_fn(0, {}); T0 = time.time(); w = sys.argv[1]; F3 = lambda z, rng: [u.tolist() for u in G.spectrum_hybrid(z, q, SIG, rng, return_bins=True)]
def fits():
    x = E.read_col(3); a = E.fit(x, 0); b = a
    for _ in range(6):
        c = E.fit(x, 0, start=list(b[0]))
        if c[1]['nll'] <= b[1]['nll']: b = c
    return x, a, b
def rng_of(state): r = np.random.default_rng(); r.bit_generator.state = state; return r
if w == 'draw':
    x, a, b = fits(); D = json.load(open(DR)) if os.path.exists(DR) else dict(boot=[], state=None, obs0=[], obs1=[]); lim = float(sys.argv[2])
    rng = rng_of(D['state']) if D['state'] else np.random.default_rng(33 + 20261220)
    while len(D['boot']) < 200 and time.time() - T0 < lim: xs = E.simulate(a[1], len(x), 0, rng); zb = E.fit(xs, 0, start=a[0])[2]; D['boot'].append(F3(zb, rng)); D['state'] = rng.bit_generator.state
    if len(D['boot']) == 200:
        for k, z in (('obs0', a[2]), ('obs1', b[2])):
            r = rng_of(D['state']); [F3(z, r) for _ in range(len(D[k]))]
            while len(D[k]) < 20 and time.time() - T0 < lim: D[k].append(F3(z, r))
    json.dump(D, open(DR + '.tmp', 'w')); os.replace(DR + '.tmp', DR); print(len(D['boot']), len(D['obs0']), len(D['obs1']))
if w == 'import':
    L = lambda f: pickle.load(open(V + f, 'rb')); l3 = lambda A: [[np.asarray(u).tolist() for u in a] for a in A]; A, st = L('v12_A.pkl'); B = L('v12_D.pkl')[0]
    D = dict(source='verify/fs v12_hml_kl.py, v19_obs.py, v17_ts.py ( )', boot=l3(A), state=st, obs0=l3(L('v19_0.pkl')[2]), obs1=l3(L('v19_1.pkl')[2]), boot_refit=l3(B), S_boot_refit=[np.asarray(r).tolist() for r in L('v17.pkl')[0]])
    json.dump(D, open(DR, 'w')); print({k: len(v) for k, v in D.items() if isinstance(v, list)})
if w == 'check':
    D = json.load(open(DR)); x, a, b = fits(); rng = np.random.default_rng(33 + 20261220); nb, no = int(sys.argv[2]), int(sys.argv[3]); print('nll %.6f %.6f' % (a[1]['nll'], b[1]['nll']), flush=True)
    for i in range(nb): xs = E.simulate(a[1], len(x), 0, rng); zb = E.fit(xs, 0, start=a[0])[2]; print(' ', i, ' %.1e' % np.max(np.abs(np.array(F3(zb, rng)) - np.array(D['boot'][i]))), '%.0f ' % (time.time() - T0), flush=True)
    for k, z in (('obs0', a[2]), ('obs1', b[2])):
        r = rng_of(D['state'])
        for i in range(no): print(k, i, ' %.1e' % np.max(np.abs(np.array(F3(z, r)) - np.array(D[k][i]))), '%.0f ' % (time.time() - T0), flush=True)
if w == 'sum':
    D = json.load(open(DR)); J = json.load(open(DUET + 'emp_i12_final_HML.json'))['models']['normal']; h = json.load(open(C + '/results/steinapp_refit_check.json'))['HML_normal']; s = SIG.tolist()
    A = np.array(D['boot']); dn = float(np.max(np.abs(A[:, 0] - np.array(J['null_F'])))); assert A.shape == (200, 3, 10) and dn < 1e-9
    med = lambda o, N: [float(np.median([G.kl_int(np.array(r[k]) - N[:, k].mean(0), SIG) for r in D[o]])) for k in range(3)]
    old = med('obs0', A); arc = [J[k][0] for k in ('KL_med_q25_q75', 'KL_center', 'KL_tail')]; assert max(abs(u - v) for u, v in zip(old, arc)) < 1e-9
    rg = lambda p: [s[i] for i, v in enumerate(p) if v <= .05]; r0, r1 = rg(h['p_by_sigma_ref']), rg(h['p_by_sigma_refit'])
    out = dict(nll_orig=h['nll_ref'], nll_converged=h['nll_refit'], orig_total_centre_tail=old, converged_total_centre_tail=med('obs1', A), p_orig=h['p_ref'], p_converged=h['p_refit'], pointwise_rej_orig=r0, pointwise_rej_converged=r1, last_col_orig_lo=r0[0], last_col_orig_hi=r0[-1], last_col_converged_lo=r1[0], last_col_converged_hi=r1[-1], pointwise_p_sigma3_orig=h['p_by_sigma_ref'][-1], pointwise_p_sigma3_converged=h['p_by_sigma_refit'][-1], max_diff_boot_vs_archived=dn)
    if 'boot_refit' in D:
        B = np.array(D['S_boot_refit']); S0 = np.array(h['S_refit']); mu, sd = B.mean(0), B.std(0, ddof=1); pb = [float((1 + (B[:, k] >= S0[k]).sum()) / (len(B) + 1)) for k in range(10)]
        out['check_refit_boot200'] = dict(total_centre_tail=med('obs1', np.array(D['boot_refit'])), p=float((1 + (((B - mu) / sd).max(1) >= ((S0 - mu) / sd).max()).sum()) / (len(B) + 1)), pointwise_rej=rg(pb), pointwise_p_sigma3=pb[-1])
    json.dump(out, open(O + 'fs_hml_refit.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False, indent=0))
