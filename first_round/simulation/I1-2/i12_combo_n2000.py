"""I1-2 : (Cauchy combination, ACAT ) , KSD . 

 : simulation (MS) KSD. MS , ; 
 p , p , . 
 ( , q ): 
 MS ( )
 CC 10 p : T = mean_k tan((0.5 - p_k) * pi)
 CC+KSD 10 p KSD p ( 1/2, KSD 1/2)
 KSD, AD 
p : (B1 = 400) KSD ; 
 (B2 = 400) 95% . , p . 
 n simulation; R = 200."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time, math
import numpy as np
sys.path.insert(0, _HERE)
src = open(_os.path.join(_HERE, "i12_full.py")).read(); src = src[:src.index("res = {")]
OUT = sys.argv[1]; sys.argv = [sys.argv[0], OUT, "200", "300"]
ns = {}; exec(compile(src, "lib", "exec"), ns)
SIG, ALTS, all_stats, kl_int = ns["SIG"], ns["ALTS"], ns["all_stats"], ns["kl_int"]
ns["rng"] = np.random.default_rng(4242)   # all_stats
rng = np.random.default_rng(4343)
R, B1, B2 = 200, 400, 400

def pvals(F, k, nullF, nullK):
    pF = (1 + (nullF >= F[None, :]).sum(0)) / (len(nullF) + 1)
    pK = (1 + (nullK >= k).sum()) / (len(nullK) + 1)
    return pF, pK

def cc(p, w=None):
    p = np.clip(p, 1e-15, 1 - 1e-15); w = np.full(len(p), 1 / len(p)) if w is None else w
    return float(np.sum(w * np.tan((0.5 - p) * np.pi)))

def combos(F, k, a, nullF, nullK, mu0, sd0):
    pF, pK = pvals(F, k, nullF, nullK)
    return dict(MS=float(((F - mu0) / sd0).max()), CC=cc(pF),
                CCK=cc(np.append(pF, pK), np.append(np.full(len(pF), 0.5 / len(pF)), 0.5)), KSD=k, AD=a), pF

res = {"sigmas": SIG.tolist(), "R": R, "B1": B1, "B2": B2, "by_n": {}}
t0 = time.time()
for n in [2000]:   # : n = 2000(n = 500 json)
    S1 = [all_stats(rng.standard_normal(n)) for _ in range(B1)]
    nullF = np.array([s[0] for s in S1]); nullK = np.array([s[3] for s in S1])
    mu0, sd0 = nullF.mean(0), nullF.std(0, ddof=1)
    S2 = [all_stats(rng.standard_normal(n)) for _ in range(B2)]
    cal = [combos(s[0], s[3], s[4], nullF, nullK, mu0, sd0)[0] for s in S2]
    crit = {m: float(np.quantile([c[m] for c in cal], .95)) for m in cal[0]}
    print(f"n={n} t={time.time()-t0:.0f}s {crit}", flush=True)
    out = {}
    alts = ALTS if n == 500 else {k: v for k, v in ALTS.items() if k in ("A0_null", "A3_t5_heavy", "A4_narrow_spike", "A5_skewed")}
    for name, rvs in alts.items():
        rej = {m: 0 for m in crit}; minp_sig = []
        for _ in range(R):
            s = all_stats(rvs(n, rng)); c, pF = combos(s[0], s[3], s[4], nullF, nullK, mu0, sd0)
            for m in crit: rej[m] += c[m] > crit[m]
            minp_sig.append(float(SIG[np.argmin(pF)]))
        v, cnt = np.unique(minp_sig, return_counts=True)
        out[name] = dict(power={m: rej[m] / R for m in rej}, modal_sigma_minp=float(v[np.argmax(cnt)]))
        print(f"  n={n} {name}: " + " ".join(f"{m}={rej[m]/R:.2f}" for m in rej) + f" | p ={out[name]['modal_sigma_minp']} t={time.time()-t0:.0f}s", flush=True)
        res["by_n"][str(n)] = out
        json.dump(res, open(f"{OUT}/i12_combo_n2000.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
