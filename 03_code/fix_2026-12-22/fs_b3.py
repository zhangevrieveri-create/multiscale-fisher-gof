# -*- coding: utf-8 -*-
"""4.2 , fs_b3.json. , . 
 , : fs_kl_reps_m5.py 100 sample(n = 2,000, sample 5 mean, 4.1 M = 5 ); mean, 12-22 77 100 . 
 : 1,000 sample blocks/alt_2000_main_n2000_*.json; spike_lib.raw() sample 5 mean( sample : 5 mean 1e-14, 0.6 ). 
 mean n_reps , , newold . 
 : duet i12_batch3.json, 10 ; 1,000 , mean, gpd_tail, sample . 
 3.2 : spectrum_kde_mom(centre tails median ) mean."""
import os, json, glob, numpy as np
C = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = C + '/results/fix_2026-12-22/'; D = os.path.dirname(os.path.dirname(C)) + '/first_round/simulation/I1-2/'; V = O + 'verify/'
S = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]); t = S ** 2; trapz = getattr(np, 'trapezoid', None) or np.trapz
kl = lambda F: 0.5 * (trapz(np.asarray(F) * t, np.log(t), axis=-1) + np.asarray(F)[..., -1] * t[-1])
st = lambda v: dict(n_reps=int(len(v)), mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / len(v) ** .5), median=float(np.median(v)))
o5 = json.load(open(D + 'i12_batch5_gpd_sim.json')); net = json.load(open(D + 'i12_batch3.json')); r77 = json.load(open(O + 'fs_kl_reps.json')); out = {}
for a, nm in (('A2', 'A2_bimodal'), ('A3', 'A3_t5_heavy'), ('A4', 'A4_narrow_spike')):
    T = o5[nm]['KL_true']; r = dict(truth=T, old_10_single_split=st(o5[nm]['hybrid']))
    if a == 'A4':
        fl = sorted(glob.glob(C + '/blocks/alt_2000_main_n2000_*.json')); v = kl(np.array(sum((json.load(open(f))['F'] for f in fl), []))); assert len(fl) == 20 and len(v) == 1000 == len(np.unique(v))
    else:
        R = [json.loads(l) for l in open(O + f'fs_kl_m5_{a}.jsonl')]; assert len({x['rep'] for x in R}) == len(R); F = np.array([x['F'] for x in R]); assert F.shape[1:] == (5, 10) and np.isfinite(F).all()
        for x in R:      # : ,
            for m, tx in x['direct'].items(): i = x['rep']; print(' ', nm, i, m, ' ', round(float(kl(x['Ft'][int(m)])), 5), ' ', round(float(kl(tx)), 5))
        Q = np.array([[kl(np.array(x['Fc'][m]) + np.array(x['direct'][str(m)])) if str(m) in x['direct'] else kl(x['F'][m]) for m in range(5)] for x in R]); v = Q.mean(1)
        r['check_same_batch_single_split'] = st(Q.ravel()) | dict(note='500 , se '); r['check_single_split_100_seed77'] = st(r77[nm]['values']); r['far_tail_recomputed_splits'] = sum(len(x['direct']) for x in R)
        if a == 'A3':
            m5 = kl(np.array([x['mom'] for x in R])); chk = [x for i in (1, 2, 3, 4) for x in json.load(open(V + f'v8_{i}.json'))] + [json.loads(l)[4] for l in open(V + 'v5_a.jsonl')]
            f = lambda w: dict(n_reps=int(len(w)), mean_over_truth=float(np.mean(w) / T), se_over_truth=float(np.std(w, ddof=1) / len(w) ** .5 / T), median_over_truth=float(np.median(w) / T), share_above_half=float(np.mean(np.asarray(w) > T / 2)))
            out['sec32_all_mom'] = dict(truth=T, old_10reps=f(o5[nm]['kde_mom']), current_5split_mean=f(m5.mean(1)), current_first_split=f(m5[:, 0]), auditor_single_split_270=f(chk), merged_single_split=f(np.r_[m5[:, 0], chk]))
            u, h = m5.mean(1), v; e = lambda w: dict(mean_over_truth=float(w.mean() / T), median_over_truth=float(np.median(w) / T), rmse_over_truth=float(np.sqrt(((w - T) ** 2).mean()) / T))
            out['sec32_all_mom']['matched_sample_5split_mean'] = dict(n_samples=len(u), all_mom=e(u), gpd_tail=e(h), share_gpd_closer_to_truth=float(np.mean(np.abs(h - T) < np.abs(u - T))))
    r['new'] = st(v); r['new_rel_truth'] = r['new']['mean'] / T - 1; r['new_se_from_truth'] = (r['new']['mean'] - T) / r['new']['se']; r['old_rel_truth'] = r['old_10_single_split']['mean'] / T - 1; r['old_se_from_truth'] = (r['old_10_single_split']['mean'] - T) / r['old_10_single_split']['se']
    n = net['alts']['d1_n2000_' + nm]; r['neural_net_10reps'] = st(n['net']['KL_each']) | dict(share_of_truth=n['net']['KL_mean'] / T); r['same_script_kde_plain_mean'] = n['kde']['KL_mean']; out[nm] = r
json.dump(out, open(O + 'fs_b3.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
for k, r in out.items():
    if 'new' in r: print(k, 'truth %.5f | old %.4f(%+.0f%%, %.1f se)| new %.5f ± %.5f, %d sample(%+.1f%%, %.1f se)' % (r['truth'], r['old_10_single_split']['mean'], 100 * r['old_rel_truth'], r['old_se_from_truth'], r['new']['mean'], r['new']['se'], r['new']['n_reps'], 100 * r['new_rel_truth'], r['new_se_from_truth']), '| ', *[round(r[x]['mean'], 4) for x in r if x.startswith(' ')], '| %.4f ± %.4f' % (r['neural_net_10reps']['mean'], r['neural_net_10reps']['se']), '| mean %.3f' % r['same_script_kde_plain_mean'])
    else: [print(k, a, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in b.items()}) for a, b in r.items() if isinstance(b, dict)]
