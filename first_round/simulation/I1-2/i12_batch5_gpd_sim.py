"""I1-2 simulation: tails GPD , 「 ＋ 」 . 
 , q = N(0,1), n = 2000, A2 , A3 t5 , A4 , 10 . truth ( )."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, numpy as np
sys.path.insert(0, _HERE)
from i12_gpd import spectrum_hybrid, spectrum_kde_mom, kl_int
src = open(_os.path.join(_HERE, "i12_batch3.py")).read(); src = src[:src.index('res = {"sigmas"')]
OUT = sys.argv[1]; sys.argv = [sys.argv[0], OUT]
ns = {}; exec(compile(src, "lib", "exec"), ns)
SIG, exact1, ALTS1 = ns["SIG"], ns["exact1"], ns["ALTS1"]
rng = np.random.default_rng(5150)
qs = lambda y, s: -y / (1 + s**2)
res = {}
for name, (pdf, rvs) in ALTS1.items():
    kl_true = exact1(pdf, SIG[0]**2)[1]
    H, K, Ft, Fc = [], [], [], []
    for r in range(10):
        x = rvs(2000, rng)
        F, fc, ft = spectrum_hybrid(x, qs, SIG, rng, return_bins=True)
        H.append(kl_int(F, SIG)); Fc.append(kl_int(fc, SIG)); Ft.append(kl_int(ft, SIG))
        K.append(kl_int(spectrum_kde_mom(x, qs, SIG, rng), SIG))
    res[name] = dict(KL_true=kl_true, hybrid=H, kde_mom=K, hybrid_center=Fc, hybrid_tail=Ft)
    print(f"{name}: truth {kl_true:.4f} | GPD {np.mean(H):.4f}±{np.std(H,ddof=1):.4f}（centre {np.mean(Fc):.4f} tails {np.mean(Ft):.4f})| + {np.mean(K):.4f}±{np.std(K,ddof=1):.4f}", flush=True)
json.dump(res, open(f"{OUT}/i12_batch5_gpd_sim.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE")
