"""I1-2 empirical : GARCH, tails GPD . 

 emp_i12.py : 
1. 「 GARCH simulation ( 500 )→ new GARCH → →
 new q 」, , p . B = 200. 
2. i12_gpd.spectrum_hybrid(centre ＋ , tails GPD ). 
 tails , simulation t5 KL 0.022 0.038(truth 0.047). 
3. GARCH (scipy.signal.lfilter) . 
 : sigma p , p , KL( mean) centre／tails ."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, math, time
import numpy as np
from scipy import stats, optimize
from scipy.signal import lfilter
sys.path.insert(0, _HERE)
from i12_gpd import spectrum_hybrid, kl_int, GRID, H
from scipy.signal import fftconvolve
OUT, DATA = sys.argv[1], sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 200
rng = np.random.default_rng(271828)
SIG = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])

rows = []
for line in open(DATA):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: rows.append((int(p[0]), float(p[1])))
d = np.array([q[0] for q in rows]); r = np.array([q[1] for q in rows]); m = (d >= 20061101) & (d <= 20261030); r = r[m]

def hfilt(e, w, a, b):
    u = np.empty_like(e); u[0] = e.var(); u[1:] = w + a * e[:-1] ** 2
    h = lfilter([1.0], [1.0, -b], u)   # h_t = u_t + b h_{t-1}, h_0 =
    return h

def unpack(th, tdist):
    mu, lw, la, lb = th[:4]
    w, a, b = math.exp(lw), 1 / (1 + math.exp(-la)), 1 / (1 + math.exp(-lb))
    nu = 2.05 + math.exp(th[4]) if tdist else None
    return mu, w, a, b, nu

def nll(th, x, tdist):
    mu, w, a, b, nu = unpack(th, tdist)
    if a + b >= 0.999: return 1e10
    e = x - mu; h = hfilt(e, w, a, b)
    if np.any(h <= 0): return 1e10
    if not tdist: return 0.5 * np.sum(np.log(2 * np.pi * h) + e**2 / h)
    sc = h * (nu - 2) / nu
    return -np.sum(stats.t.logpdf(e / np.sqrt(sc), nu) - 0.5 * np.log(sc))

def fit(x, tdist, start=None):
    if start is None:
        start = [x.mean(), math.log(0.02 * x.var()), math.log(0.1 / 0.9), math.log(0.85 / 0.15)] + ([math.log(4.0)] if tdist else [])
    f = optimize.minimize(nll, start, args=(x, tdist), method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-5, fatol=1e-4))
    mu, w, a, b, nu = unpack(f.x, tdist)
    z = (x - mu) / np.sqrt(hfilt(x - mu, w, a, b))
    return f.x, dict(mu=mu, omega=w, alpha=a, beta=b, nu=nu), z

def simulate(par, n, tdist, rr, burn=500):
    w, a, b, nu, mu = par["omega"], par["alpha"], par["beta"], par["nu"], par["mu"]
    N = n + burn
    z = rr.standard_t(nu, N) * math.sqrt((nu - 2) / nu) if tdist else rr.standard_normal(N)
    h = w / (1 - a - b); e = np.empty(N)
    for t in range(N):
        e[t] = math.sqrt(h) * z[t]; h = w + a * e[t] ** 2 + b * h
    return mu + e[burn:]

_cache = {}
def q_score_fn(tdist, nu):
    """q( normal 1 t) ."""
    if not tdist: return lambda y, s: -y / (1 + s**2)
    key = round(nu, 3)
    if key not in _cache:
        c = math.sqrt((nu - 2) / nu); base = stats.t.pdf(GRID / c, nu) / c; tabs = {}
        for s in SIG:
            kx = np.arange(-10 * s, 10 * s + H / 2, H)
            pv = np.maximum(fftconvolve(base, stats.norm.pdf(kx, 0, s) * H, mode="same"), 1e-300)
            tabs[float(s)] = np.gradient(np.log(pv), H)
        _cache[key] = tabs
    tabs = _cache[key]
    return lambda y, s: np.interp(y, GRID, tabs[float(s)])

res = dict(n=len(r), B=B, sigmas=SIG.tolist(), models={})
t0 = time.time()
for name, tdist in [("M1_normal", False), ("M2_t", True)]:
    th0, par0, z0 = fit(r, tdist)
    q0 = q_score_fn(tdist, par0["nu"])
    F0, Fc0, Ft0 = spectrum_hybrid(z0, q0, SIG, rng, return_bins=True)
    nullF, nullC, nullT = [], [], []
    for bi in range(B):
        xs = simulate(par0, len(r), tdist, rng)
        _, pb, zb = fit(xs, tdist, start=th0)
        F, Fc, Ft = spectrum_hybrid(zb, q_score_fn(tdist, pb["nu"]), SIG, rng, return_bins=True)
        nullF.append(F); nullC.append(Fc); nullT.append(Ft)
        if bi % 25 == 0: print(f"  {name} boot{bi} t={time.time()-t0:.0f}s", flush=True)
    nullF, nullC, nullT = map(np.array, (nullF, nullC, nullT))
    mu0, sd0 = nullF.mean(0), nullF.std(0, ddof=1)
    z = (F0 - mu0) / sd0; nmax = ((nullF - mu0) / sd0).max(1)
    out = dict(params=par0, p_by_sigma=[float((1 + (nullF[:, k] >= F0[k]).sum()) / (B + 1)) for k in range(len(SIG))],
               p_multiscale_max=float((1 + (nmax >= z.max()).sum()) / (B + 1)), most_signif_sigma=float(SIG[np.argmax(z)]),
               F_minus_null=(F0 - mu0).tolist(), KL_est=kl_int(F0 - mu0, SIG),
               KL_center=kl_int(Fc0 - nullC.mean(0), SIG), KL_tail=kl_int(Ft0 - nullT.mean(0), SIG),
               KL_null_sd=float(np.std([kl_int(f - mu0, SIG) for f in nullF], ddof=1)))
    res["models"][name] = out
    print(f"{name}: {dict((k, round(v,4)) for k,v in par0.items() if v is not None)} | p={out['p_multiscale_max']:.3f} sigma={out['most_signif_sigma']} "
          f"KL={out['KL_est']:.4f}（centre {out['KL_center']:.4f}、tails {out['KL_tail']:.4f}; KL {out['KL_null_sd']:.4f}）t={time.time()-t0:.0f}s", flush=True)
    print(" sigma p ", np.round(out["p_by_sigma"], 3).tolist(), flush=True)
    json.dump(res, open(f"{OUT}/emp_i12_boot.json", "w"), ensure_ascii=False, indent=1, default=float)
print("ALL DONE", flush=True)
