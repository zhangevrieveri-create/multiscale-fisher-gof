"""I1-2 simulation: p (20 p , p = 2 × ) . 

empirical , truth ( ): 
- n = 2000, q = N(0,1); B = 300 , ( empirical ). 
- simulation M = 20 , 20 p ; 5% : 
 ( p , ), p ≤ 0.05, p = 2 × ≤ 0.05. 
- : A0 (R = 300), A3 t5 (R = 100), A5 (R = 100), A4 (R = 100)."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time
import numpy as np
OUT = sys.argv[1]
src = open(_os.path.join(_HERE, "i12_full.py")).read(); src = src[:src.index("res = {")]
src = src.replace('OUT = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 200; B = int(sys.argv[3]) if len(sys.argv) > 3 else 300', '')
src = src.replace("np.random.default_rng(1231)", "np.random.default_rng(424242)")
ns = {"__name__": "lib"}; exec(src, ns)
spectrum_hybrid, qs, SIG, rng, ALTS = ns["spectrum_hybrid"], ns["qs"], ns["SIG"], ns["rng"], ns["ALTS"]
n, B, M = 2000, 300, 20; t0 = time.time()
N = np.array([spectrum_hybrid(rng.standard_normal(n), qs, SIG, rng) for _ in range(B)]); mu0, sd0 = N.mean(0), N.std(0, ddof=1)
nmax = ((N - mu0) / sd0).max(1)
print(f" t={time.time()-t0:.0f}s", flush=True)
res = dict(n=n, B=B, M=M, alts={})
for name, R in [("A0_null", 300), ("A3_t5_heavy", 100), ("A5_skewed", 100), ("A4_narrow_spike", 100)]:
    single = med = agg = 0; spread = []
    for _ in range(R):
        x = ALTS[name](n, rng)
        ps = np.array([(1 + (nmax >= ((spectrum_hybrid(x, qs, SIG, rng) - mu0) / sd0).max()).sum()) / (B + 1) for _ in range(M)])
        single += ps[0] <= 0.05; med += np.median(ps) <= 0.05; agg += min(1, 2 * np.median(ps)) <= 0.05
        spread.append(float(np.quantile(ps, .9) - np.quantile(ps, .1)))
    res["alts"][name] = dict(R=R, reject_single=single / R, reject_median=med / R, reject_agg=agg / R, p_spread_10_90_median=float(np.median(spread)))
    print(f"  {name}: ={single/R:.3f} ={med/R:.3f} ={agg/R:.3f} p 10%–90% ={np.median(spread):.3f} t={time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/i12_derand.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
