"""I1-2 simulation: (centre ＋ , tails GPD) , , . 

 q = N(0,1). : 
 A0 ( )
 A1 N(0.3, 1) ( )
 A2 ( 1) ( )
 A3 t5( 1) (tails)
 A4 5% ( 1) ( )
 A5 : normal( 1.25, 0.75, 0, 1)( , tails )
n ∈ {500, 2000}, R = 200; q (B = 300). 
 : 
 MS ( )
 KL KL ( , sigma )
 KSD IMQ Stein 
 AD Anderson-Darling( N(0,1))
 CvM Cramér-von Mises( )
 : MS sigma, KL tails ."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time, math
import numpy as np
from scipy import stats
sys.path.insert(0, _HERE)
from i12_gpd import spectrum_hybrid, kl_int
OUT = sys.argv[1]; R = int(sys.argv[2]) if len(sys.argv) > 2 else 200; B = int(sys.argv[3]) if len(sys.argv) > 3 else 300
SIG = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
rng = np.random.default_rng(1231)
qs = lambda y, s: -y / (1 + s**2)

def mix_rvs(n, w, m, s, r):
    k = r.choice(len(w), size=n, p=w); return r.normal(np.array(m)[k], np.array(s)[k])
b = 0.8; sb = math.sqrt(1 - b**2); eps, sw = 0.05, 0.1; s_main = math.sqrt((1 - eps * sw**2) / (1 - eps)); nu = 5; tsc = math.sqrt((nu - 2) / nu)
sl, sr = 1.25, 0.75
tp_mean = 0.5 * math.sqrt(2 / math.pi) * (sr - sl)
tp_var = (sl**2 + sr**2) / 2 - tp_mean**2   # normal( )
def two_piece(n, r):
    z = np.abs(r.standard_normal(n)); sgn = r.random(n) < 0.5
    x = np.where(sgn, -sl * z, sr * z)
    return (x - tp_mean) / math.sqrt(tp_var)
ALTS = {
    "A0_null": lambda n, r: r.standard_normal(n),
    "A1_location_shift": lambda n, r: r.normal(0.3, 1, n),
    "A2_bimodal": lambda n, r: mix_rvs(n, [.5, .5], [-b, b], [sb, sb], r),
    "A3_t5_heavy": lambda n, r: tsc * r.standard_t(nu, n),
    "A4_narrow_spike": lambda n, r: mix_rvs(n, [1 - eps, eps], [0, 0], [s_main, sw], r),
    "A5_skewed": two_piece,
}

def ksd_imq(x, c=1.0, beta=-0.5):
    out = 0.0; n = len(x); sq = -x
    for i in range(0, n, 1000):
        d = x[i:i + 1000, None] - x[None, :]; base = c**2 + d**2; k = base**beta
        dkx = 2 * beta * d * base**(beta - 1); dky = -dkx
        dkxy = -2 * beta * base**(beta - 1) - 4 * beta * (beta - 1) * d**2 * base**(beta - 2)
        u = sq[i:i + 1000, None] * sq[None, :] * k + sq[i:i + 1000, None] * dky + sq[None, :] * dkx + dkxy
        jj = np.arange(i, min(i + 1000, n)); u[jj - i, jj] = 0
        out += u.sum()
    return out / (n * (n - 1))

def ad_stat(x):
    u = np.sort(stats.norm.cdf(x)); u = np.clip(u, 1e-12, 1 - 1e-12); n = len(u); i = np.arange(1, n + 1)
    return -n - np.mean((2 * i - 1) * (np.log(u) + np.log(1 - u[::-1])))

def cvm_stat(x):
    u = np.sort(stats.norm.cdf(x)); n = len(u); i = np.arange(1, n + 1)
    return 1 / (12 * n) + np.sum((u - (2 * i - 1) / (2 * n)) ** 2)

def all_stats(x):
    F, Fc, Ft = spectrum_hybrid(x, qs, SIG, rng, return_bins=True)
    return F, Fc, Ft, ksd_imq(x), ad_stat(x), cvm_stat(x)

res = {"sigmas": SIG.tolist(), "R": R, "B": B, "by_n": {}}
t0 = time.time()
for n in [500, 2000]:
    nullF = []; nK = []; nA = []; nC = []
    for _ in range(B):
        F, _, _, k_, a_, c_ = all_stats(rng.standard_normal(n)); nullF.append(F); nK.append(k_); nA.append(a_); nC.append(c_)
    nullF = np.array(nullF); mu0, sd0 = nullF.mean(0), nullF.std(0, ddof=1)
    nullMS = ((nullF - mu0) / sd0).max(1); nullKL = np.array([kl_int(f - mu0, SIG) for f in nullF])
    crit = dict(MS=np.quantile(nullMS, .95), KL=np.quantile(nullKL, .95), KSD=np.quantile(nK, .95), AD=np.quantile(nA, .95), CvM=np.quantile(nC, .95))
    print(f"n={n} t={time.time()-t0:.0f}s", flush=True)
    out = {}
    for name, rvs in ALTS.items():
        rej = {k: 0 for k in crit}; locs = []; tails = []; kls = []
        for _ in range(R):
            F, Fc, Ft, k_, a_, c_ = all_stats(rvs(n, rng))
            z = (F - mu0) / sd0; kl = kl_int(F - mu0, SIG)
            rej["MS"] += z.max() > crit["MS"]; rej["KL"] += kl > crit["KL"]; rej["KSD"] += k_ > crit["KSD"]
            rej["AD"] += a_ > crit["AD"]; rej["CvM"] += c_ > crit["CvM"]
            locs.append(float(SIG[np.argmax(z)])); kls.append(kl)
            tc = kl_int(Fc, SIG); tt = kl_int(Ft, SIG); tails.append(tt / (tc + tt) if (tc + tt) > 0 else np.nan)
        v, c = np.unique(locs, return_counts=True)
        out[name] = dict(power={k: v_ / R for k, v_ in rej.items()}, modal_sigma=float(v[np.argmax(c)]),
                         sigma_dist={str(a): int(b_) for a, b_ in zip(v, c)}, tail_share_median=float(np.nanmedian(tails)),
                         KL_mean=float(np.mean(kls)))
        print(f"  n={n} {name}: " + " ".join(f"{k}={v_/R:.2f}" for k, v_ in rej.items()) +
              f" | sigma={out[name]['modal_sigma']} tails ={out[name]['tail_share_median']:.2f} t={time.time()-t0:.0f}s", flush=True)
        res["by_n"][str(n)] = out
        json.dump(res, open(f"{OUT}/i12_full.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
