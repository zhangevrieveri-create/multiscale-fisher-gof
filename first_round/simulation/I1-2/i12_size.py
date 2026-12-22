"""I1-2 ( 5.4 ): A0 R = 1000 , n ∈ {500, 2000}. 
 , i12_full.py ( ), B = 1000, 
 . 1% 10% ."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time
import numpy as np
OUT = sys.argv[1]; R = int(sys.argv[2]); B = int(sys.argv[3])
src = open(_os.path.join(_HERE, "i12_full.py")).read()
src = src[:src.index("res = {")]
src = src.replace('OUT = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 200; B = int(sys.argv[3]) if len(sys.argv) > 3 else 300', '')
src = src.replace("np.random.default_rng(1231)", "np.random.default_rng(20261220)")
ns = {"__name__": "lib"}; exec(src, ns)
all_stats, kl_int, SIG, rng = ns["all_stats"], ns["kl_int"], ns["SIG"], ns["rng"]
res = {"R": R, "B": B, "levels": [0.01, 0.05, 0.10], "by_n": {}}; t0 = time.time()
for n in [500, 2000]:
    def stat_vec(x):
        F, _, _, k_, a_, c_ = all_stats(x); return F, k_, a_, c_
    nullF, oth = [], []
    for _ in range(B):
        F, k_, a_, c_ = stat_vec(rng.standard_normal(n)); nullF.append(F); oth.append([k_, a_, c_])
    nullF = np.array(nullF); oth = np.array(oth); mu0, sd0 = nullF.mean(0), nullF.std(0, ddof=1)
    nullS = np.column_stack([((nullF - mu0) / sd0).max(1), [kl_int(f - mu0, SIG) for f in nullF], oth])
    print(f"n={n} B={B} t={time.time()-t0:.0f}s", flush=True)
    S = []
    for r in range(R):
        F, k_, a_, c_ = stat_vec(rng.standard_normal(n))
        S.append([((F - mu0) / sd0).max(), kl_int(F - mu0, SIG), k_, a_, c_])
        if (r + 1) % 200 == 0: print(f"  n={n} r={r+1} t={time.time()-t0:.0f}s", flush=True)
    S = np.array(S); names = ["MS", "KL", "KSD", "AD", "CvM"]; out = {}
    for j, nm in enumerate(names):
        out[nm] = {str(a): float(np.mean(S[:, j] > np.quantile(nullS[:, j], 1 - a))) for a in res["levels"]}
    res["by_n"][str(n)] = out
    print(f"n={n} (5%): " + " ".join(f"{k}={v['0.05']:.3f}" for k, v in out.items()), flush=True)
    json.dump(res, open(f"{OUT}/i12_size.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
