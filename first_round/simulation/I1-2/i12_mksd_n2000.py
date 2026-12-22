"""I1-2 : Stein (multiscale KSD, MKSD). 

 ( p , KSD ) KSD: 0.98 0.99, t5 0.81 0.85. 
 : F(sigma) 「 」, ; KSD , . 
new : sigma , y = x + sigma*e, q_sigma KSD
( q_sigma , normal , ). 
 Stein , KSD_sigma = || E_{p_sigma}[(s_q,sigma - s_p,sigma)(Y) k(Y, .)] ||^2, F(sigma) , 
 「 」 , . 
 ( , , B1 = 400 , B2 = 400 ): 
 KSD sigma = 0 KSD(IMQ , c = 1)
 MK-max sigma ∈ {0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0} KSD_sigma 
 MK-CC sigma p 
 AD 
 sigma : c_sigma = sqrt(1 + sigma^2), . sigma 3 mean, ."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time, math
import numpy as np
from scipy import stats
OUT = sys.argv[1]
src = open(_os.path.join(_HERE, "i12_full.py")).read(); src = src[src.index("def mix_rvs"):src.index("def ksd_imq")]
ns = {"np": np, "math": math, "stats": stats}; exec(src, ns); ALTS = ns["ALTS"]
SIGK = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
rng = np.random.default_rng(777)
R, B1, B2, M = 200, 400, 400, 3

def ksd_u(y, sq, c, beta=-0.5):
    d = y[:, None] - y[None, :]; base = c**2 + d**2; k = base**beta
    dkx = 2 * beta * d * base**(beta - 1)
    dkxy = -2 * beta * base**(beta - 1) - 4 * beta * (beta - 1) * d**2 * base**(beta - 2)
    u = sq[:, None] * sq[None, :] * k - sq[:, None] * dkx + sq[None, :] * dkx + dkxy
    np.fill_diagonal(u, 0); n = len(y)
    return u.sum() / (n * (n - 1))

def q_score(y, s): return -y / (1 + s**2)

def mksd(x):
    out = []
    for s in SIGK:
        if s == 0: out.append(ksd_u(x, q_score(x, 0), 1.0)); continue
        v = 0
        for _ in range(M):
            y = x + s * rng.standard_normal(len(x)); v += ksd_u(y, q_score(y, s), math.sqrt(1 + s**2))
        out.append(v / M)
    return np.array(out)

def ad_stat(x):
    u = np.sort(stats.norm.cdf(x)); u = np.clip(u, 1e-12, 1 - 1e-12); n = len(u); i = np.arange(1, n + 1)
    return -n - np.mean((2 * i - 1) * (np.log(u) + np.log(1 - u[::-1])))

def cc(p):
    p = np.clip(p, 1e-15, 1 - 1e-15); return float(np.mean(np.tan((0.5 - p) * np.pi)))

res = {"sigmas": SIGK.tolist(), "by_n": {}}; t0 = time.time()
for n in [2000]:   # : n = 2000(n = 500 json)
    N1 = np.array([mksd(rng.standard_normal(n)) for _ in range(B1)]); mu0, sd0 = N1.mean(0), N1.std(0, ddof=1)
    def comb(K, a):
        p = (1 + (N1 >= K[None, :]).sum(0)) / (B1 + 1)
        return dict(KSD=K[0], MKmax=float(((K - mu0) / sd0).max()), MKCC=cc(p), AD=a), p
    cal = []
    for _ in range(B2):
        x = rng.standard_normal(n); cal.append(comb(mksd(x), ad_stat(x))[0])
    crit = {m: float(np.quantile([c[m] for c in cal], .95)) for m in cal[0]}
    print(f"n={n} t={time.time()-t0:.0f}s", flush=True)
    out = {}
    alts = ALTS if n == 500 else {k: v for k, v in ALTS.items() if k in ("A0_null", "A3_t5_heavy", "A4_narrow_spike")}
    for name, rvs in alts.items():
        rej = {m: 0 for m in crit}; locs = []
        for _ in range(R):
            x = rvs(n, rng); K = mksd(x); c, p = comb(K, ad_stat(x))
            for m in crit: rej[m] += c[m] > crit[m]
            locs.append(float(SIGK[np.argmax((K - mu0) / sd0)]))
        v, cnt = np.unique(locs, return_counts=True)
        out[name] = dict(power={m: rej[m] / R for m in rej}, modal_sigma=float(v[np.argmax(cnt)]), sigma_dist={str(a): int(b) for a, b in zip(v, cnt)})
        print(f"  n={n} {name}: " + " ".join(f"{m}={rej[m]/R:.2f}" for m in rej) + f" | sigma {out[name]['sigma_dist']} t={time.time()-t0:.0f}s", flush=True)
        res["by_n"][str(n)] = out; json.dump(res, open(f"{OUT}/i12_mksd_n2000.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
