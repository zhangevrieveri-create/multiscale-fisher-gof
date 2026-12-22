"""I1-2 simulation: 「mean」 (M = 5), mean . 

 : (20 p ) 1.3%, 0%, . 
 : M = 5 , F(σ) 5 mean, MS; 
 5 mean, . ( ) , 
 ( ). 
n = 2000; B = 300; A0(R = 300), A3 t5, A5 , A4 ( R = 100). ."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time
import numpy as np
OUT = sys.argv[1]
src = open(_os.path.join(_HERE, "i12_full.py")).read(); src = src[:src.index("res = {")]
src = src.replace('OUT = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 200; B = int(sys.argv[3]) if len(sys.argv) > 3 else 300', '')
src = src.replace("np.random.default_rng(1231)", "np.random.default_rng(515151)")
ns = {"__name__": "lib"}; exec(src, ns)
spectrum_hybrid, qs, SIG, rng, ALTS = ns["spectrum_hybrid"], ns["qs"], ns["SIG"], ns["rng"], ns["ALTS"]
n, B, M = 2000, 300, 5; t0 = time.time()
def stats5(x): return np.array([spectrum_hybrid(x, qs, SIG, rng) for _ in range(M)])
N5 = np.array([stats5(rng.standard_normal(n)) for _ in range(B)])          # B × M × len(SIG)
Navg, N1 = N5.mean(1), N5[:, 0]
mA, sA = Navg.mean(0), Navg.std(0, ddof=1); m1, s1 = N1.mean(0), N1.std(0, ddof=1)
cA = np.quantile(((Navg - mA) / sA).max(1), .95); c1 = np.quantile(((N1 - m1) / s1).max(1), .95)
print(f" t={time.time()-t0:.0f}s", flush=True)
res = dict(n=n, B=B, M=M, alts={})
for name, R in [("A0_null", 300), ("A3_t5_heavy", 100), ("A5_skewed", 100), ("A4_narrow_spike", 100)]:
    r1 = rA = 0; locs = []
    for _ in range(R):
        S = stats5(ALTS[name](n, rng)); zA = (S.mean(0) - mA) / sA
        rA += zA.max() > cA; r1 += ((S[0] - m1) / s1).max() > c1; locs.append(float(SIG[np.argmax(zA)]))
    v, c = np.unique(locs, return_counts=True)
    res["alts"][name] = dict(R=R, reject_single=r1 / R, reject_avg5=rA / R, modal_sigma_avg5=float(v[np.argmax(c)]))
    print(f"  {name}: ={r1/R:.3f} mean={rA/R:.3f} sigma ={v[np.argmax(c)]} t={time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/i12_avg_sim.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
