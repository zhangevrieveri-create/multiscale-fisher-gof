"""I1-2 : mean (MS-avg5) KSD, AD . 

 : i12_avg_sim.py F(σ) 5 mean , n = 2000 0.46 0.73, 
 KSD( simulation KSD 0.46 0.55); 7.3%(R = 300) , 
 simulation . : 
- MS-avg5(M = 5), MS-single( ), KSD(IMQ), AD; (B ) 95% . 
- : A0 (R0 ); A2 , A3 t5, A4 , A5 ( Ra ). A1 1, . 
- , MS-avg5 KSD 「 」 (McNemar ) p . 
 : python3 i12_avg_final.py n B R0 Ra"""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time
import numpy as np
from scipy import stats
OUT = sys.argv[1]; n, B, R0, Ra = (int(v) for v in sys.argv[2:6])
src = open(_os.path.join(_HERE, "i12_full.py")).read(); src = src[:src.index("res = {")]
src = src.replace('OUT = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 200; B = int(sys.argv[3]) if len(sys.argv) > 3 else 300', '')
src = src.replace("np.random.default_rng(1231)", f"np.random.default_rng({90000 + n})")
ns = {"__name__": "lib"}; exec(src, ns)
spectrum_hybrid, qs, SIG, rng, ALTS, ksd_imq, ad_stat = (ns[k] for k in ["spectrum_hybrid", "qs", "SIG", "rng", "ALTS", "ksd_imq", "ad_stat"])
M = 5; t0 = time.time()
def raw(x):
    S = np.array([spectrum_hybrid(x, qs, SIG, rng) for _ in range(M)]); return S.mean(0), S[0], ksd_imq(x), ad_stat(x)
null = [raw(rng.standard_normal(n)) for _ in range(B)]
NA = np.array([u[0] for u in null]); N1 = np.array([u[1] for u in null])
mA, sA, m1, s1 = NA.mean(0), NA.std(0, ddof=1), N1.mean(0), N1.std(0, ddof=1)
def score(u): return dict(MS_avg5=((u[0] - mA) / sA).max(), MS_single=((u[1] - m1) / s1).max(), KSD=u[2], AD=u[3])
crit = {k: float(np.quantile([score(u)[k] for u in null], .95)) for k in ["MS_avg5", "MS_single", "KSD", "AD"]}
print(f"n={n} B={B} t={time.time()-t0:.0f}s ={crit}", flush=True)
res = dict(n=n, B=B, M=M, crit=crit, alts={})
for name, R in [("A0_null", R0), ("A2_bimodal", Ra), ("A3_t5_heavy", Ra), ("A4_narrow_spike", Ra), ("A5_skewed", Ra)]:
    rej = {k: 0 for k in crit}; only_avg = only_ksd = 0
    for _ in range(R):
        u = raw(ALTS[name](n, rng)); sc = score(u); d = {k: sc[k] > crit[k] for k in crit}
        for k in crit: rej[k] += d[k]
        only_avg += d["MS_avg5"] and not d["KSD"]; only_ksd += d["KSD"] and not d["MS_avg5"]
    disc = only_avg + only_ksd
    pval = float(stats.binomtest(int(only_avg), int(disc), 0.5).pvalue) if disc > 0 else 1.0
    res["alts"][name] = dict(R=R, reject={k: float(v) / R for k, v in rej.items()}, only_avg5=int(only_avg), only_ksd=int(only_ksd), paired_p=pval)
    print(f"  n={n} {name}（R={R}）: " + " ".join(f"{k}={v/R:.3f}" for k, v in rej.items()) +
          f" | avg5 ={only_avg} KSD ={only_ksd} p={pval:.3f} t={time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/i12_avg_final_n{n}.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
