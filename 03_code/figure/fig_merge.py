"""19 T_S ( , ). 
 1: new KL centre tails (duet json, ), p T_S (results/steinapp.json). 
 2: --(a) , (b) T_S (results/stein_confirm.json). 
 : python fig_merge.py <duet_litmap >"""
import sys, json, numpy as np
from style import *
plt.rcParams.update({'font.family': 'Liberation Sans'})
DUET = sys.argv[1]
A = load('steinapp.json'); S = load('stein_confirm.json')
MODELS = [('normal', 'Normal', 'normal'), ('t', 't', 't'), ('skewed_t', 'Skewed t', 'skt'), ('two_piece_t', 'Two-piece t', 'AT')]
def ptxt(p): return 'p ≤ 0.005' if p <= 0.0051 else ('p = %.3f' % p if p < 0.0995 else 'p = %.2f' % p)
# ---------- 1 ----------
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5), gridspec_kw=dict(wspace=0.38, left=0.085, right=0.99, bottom=0.2, top=0.86))
out = {}
for a, fac, lab in zip(ax, ['Mkt-RF', 'SMB', 'HML'], ['Market', 'Size (SMB)', 'Value (HML)']):
    F = json.load(open(f'{DUET}/empirical/emp_i12_final_{fac}.json'))['models']
    x = np.arange(4); c = [max(F[m]['KL_center'][0], 0) for m, _, _ in MODELS]; t = [max(F[m]['KL_tail'][0], 0) for m, _, _ in MODELS]
    p = [A[f'{fac}_{k}']['all']['p'] for _, _, k in MODELS]
    a.bar(x, c, color=C['deep'], width=0.62, label='centre'); a.bar(x, t, bottom=c, color=C['srose'], width=0.62, label='tails')
    top = max(ci + ti for ci, ti in zip(c, t))
    for xi, ci, ti, pi in zip(x, c, t, p): a.text(xi, ci + ti + 0.03 * top, ptxt(pi), ha='center', fontsize=6, color=C['ink'])
    a.set_xticks(x); a.set_xticklabels([n for _, n, _ in MODELS], rotation=20, ha='right'); a.set_title(lab, fontsize=7.5); a.set_ylim(0, top * 1.18)
    out[fac] = dict(center=c, tail=t, p_TS=p)
ax[0].set_ylabel('Smoothed KL divergence'); ax[0].legend(fontsize=6.5, loc='upper right', bbox_to_anchor=(1.0, 0.86))
for a, s in zip(ax, 'abc'): tag(a, s, dx=-0.22)
save(fig, 'fig1_factors_TS'); json.dump(out, open(os.path.join(OUT, 'fig1_TS_data.json'), 'w'), indent=1)
# ---------- 2 ----------
P1, P2 = S['part1'], S['part2']
cells = [('Spike 0.10\nn = 1,000', P1['n1000']), ('Spike 0.10\nn = 2,000', P1['main_n2000']), ('Spike 0.10\nn = 4,000', P1['n4000']), ('Spike 0.05\nn = 2,000', P1['w_half_n2000']),
         ('Spike 0.20\nn = 2,000', P1['w_double_n2000']), ('Heavy tails\nn = 500', P2['t5']), ('Skewed\nn = 500', P2['skew']), ('Bimodal\nn = 500', P2['bimodal'])]
ms = [('T_S', r'$T_S$', C['deep']), ('Agg', 'Aggregated KSD', C['rose']), ('KSD', 'KSD, c = 1', C['srose']), ('Spec', 'Spectrum statistic', C['light']), ('AD', 'Anderson–Darling', C['lgrey'])]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw=dict(wspace=0.36, left=0.07, right=0.985, bottom=0.2, top=0.9, width_ratios=[1.75, 1]))
x = np.arange(len(cells)); w = 0.165
for i, (k, lab, col) in enumerate(ms):
    ax[0].bar(x + (i - 2) * w, [c[1]['reject'][k] for c in cells], width=w, color=col, label=lab)
ax[0].set_xticks(x); ax[0].set_xticklabels([c[0] for c in cells], fontsize=5.6); ax[0].set_ylabel('Rejection rate at the 5% level'); ax[0].set_ylim(0, 1.24); ax[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax[0].legend(fontsize=6.0, ncol=5, loc='upper center', columnspacing=0.8, handlelength=1.0, handletextpad=0.35)
SIG = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3]
rows = [('Spike 0.05', P1['w_half_n2000']), ('Spike 0.10', P1['main_n2000']), ('Spike 0.20', P1['w_double_n2000']), ('Bimodal', P2['bimodal']), ('Skewed', P2['skew']), ('Heavy tails', P2['t5'])]
M = np.array([np.array(r[1]['argmax_sigma_among_rejected']) / sum(r[1]['argmax_sigma_among_rejected']) for r in rows])
ax[1].imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if M[i, j] >= 0.095: ax[1].text(j, i, '%.0f' % (100 * M[i, j]), ha='center', va='center', fontsize=5.6, color='white' if M[i, j] > 0.5 else C['ink'])
ax[1].set_xticks(range(10)); ax[1].set_xticklabels(['%g' % s for s in SIG], fontsize=6); ax[1].set_yticks(range(len(rows))); ax[1].set_yticklabels([r[0] for r in rows])
ax[1].set_xlabel('Most significant noise level σ'); ax[1].tick_params(length=0)
for sp in ax[1].spines.values(): sp.set_visible(False)
tag(ax[0], 'a', dx=-0.085); tag(ax[1], 'b', dx=-0.33)
save(fig, 'fig2_simulation_TS')
json.dump(dict(reject={c[0].replace('\n', ' '): c[1]['reject'] for c in cells}, argmax_share={r[0]: M[i].tolist() for i, r in enumerate(rows)}), open(os.path.join(OUT, 'fig2_TS_data.json'), 'w'), indent=1)
