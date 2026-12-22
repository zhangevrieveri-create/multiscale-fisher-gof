"""I1-2 empirical: Fama-French (Mkt-RF, SMB, HML)× GARCH(1,1) new (normal, t, t). 

 emp_i12_boot.py( GARCH, B = 200; centre ＋ , tails GPD ), 
new : 
- t new : Fernández-Steel ( gamma > 1 , < 1 ), 0, 1. 
- ; , p , KL(centre , tails ), GPD . 
 2006-11-01 2026-10-30."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, math, time
import numpy as np
from scipy import stats, optimize
from scipy.signal import lfilter
sys.path.insert(0, _HERE)
from i12_gpd import spectrum_hybrid, kl_int, GRID, H
from scipy.signal import fftconvolve
OUT, DATA = sys.argv[1], sys.argv[2]
COL = None
B = int(sys.argv[3]) if len(sys.argv) > 3 else 200
rng = np.random.default_rng(271828)
SIG = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])


from scipy.special import gammaln
def read_col(j):
    rows = []
    for line in open(DATA):
        p = line.strip().split(",")
        if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8: rows.append((int(p[0]), float(p[j])))
    d = np.array([q[0] for q in rows]); v = np.array([q[1] for q in rows]); m = (d >= 20061101) & (d <= 20261030)
    return v[m]

def hfilt(e, w, a, b):
    u = np.empty_like(e); u[0] = e.var(); u[1:] = w + a * e[:-1] ** 2
    return lfilter([1.0], [1.0, -b], u)

def st_moments(nu, g):
    M1 = 2 * math.sqrt(nu) * math.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / (math.sqrt(math.pi) * (nu - 1))
    M2 = nu / (nu - 2)
    mean = M1 * (g - 1 / g); ex2 = M2 * (g**3 + 1 / g**3) / (g + 1 / g)
    return mean, math.sqrt(ex2 - mean**2)

def skt_logpdf(z, nu, g):
    """1, 0 Fernández-Steel t."""
    mean, sd = st_moments(nu, g); x = mean + sd * z
    core = np.where(x >= 0, stats.t.logpdf(x / g, nu), stats.t.logpdf(x * g, nu))
    return math.log(2 / (g + 1 / g)) + core + math.log(sd)

KIND = {"normal": 0, "t": 1, "skewed_t": 2}
def unpack(th, kind):
    mu, lw, la, lb = th[:4]
    w, a, b = math.exp(lw), 1 / (1 + math.exp(-la)), 1 / (1 + math.exp(-lb))
    nu = 2.05 + math.exp(th[4]) if kind >= 1 else None
    g = math.exp(th[5]) if kind == 2 else None
    return mu, w, a, b, nu, g

def nll(th, x, kind):
    mu, w, a, b, nu, g = unpack(th, kind)
    if a + b >= 0.999: return 1e10
    e = x - mu; h = hfilt(e, w, a, b)
    if np.any(h <= 0): return 1e10
    if kind == 0: return 0.5 * np.sum(np.log(2 * np.pi * h) + e**2 / h)
    z = e / np.sqrt(h)
    if kind == 1:
        sc = (nu - 2) / nu
        return -np.sum(stats.t.logpdf(z / math.sqrt(sc), nu) - 0.5 * math.log(sc) - 0.5 * np.log(h))
    return -np.sum(skt_logpdf(z, nu, g) - 0.5 * np.log(h))

def fit(x, kind, start=None):
    if start is None:
        start = [x.mean(), math.log(0.02 * x.var()), math.log(0.1 / 0.9), math.log(0.85 / 0.15)] + ([math.log(4.0)] if kind >= 1 else []) + ([0.0] if kind == 2 else [])
    f = optimize.minimize(nll, start, args=(x, kind), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-4))
    mu, w, a, b, nu, g = unpack(f.x, kind)
    z = (x - mu) / np.sqrt(hfilt(x - mu, w, a, b))
    return f.x, dict(mu=mu, omega=w, alpha=a, beta=b, nu=nu, gamma=g, nll=float(f.fun)), z

def draw_innov(par, kind, N, rr):
    if kind == 0: return rr.standard_normal(N)
    nu = par["nu"]
    if kind == 1: return rr.standard_t(nu, N) * math.sqrt((nu - 2) / nu)
    g = par["gamma"]; t = np.abs(rr.standard_t(nu, N)); pos = rr.random(N) < g**2 / (1 + g**2)
    x = np.where(pos, g * t, -t / g); mean, sd = st_moments(nu, g)
    return (x - mean) / sd

def simulate(par, n, kind, rr, burn=500):
    w, a, b, mu = par["omega"], par["alpha"], par["beta"], par["mu"]
    N = n + burn; z = draw_innov(par, kind, N, rr)
    h = w / (1 - a - b); e = np.empty(N)
    for t in range(N):
        e[t] = math.sqrt(h) * z[t]; h = w + a * e[t] ** 2 + b * h
    return mu + e[burn:]

_cache = {}
def q_score_fn(kind, par):
    if kind == 0: return lambda y, s: -y / (1 + s**2)
    key = (kind, round(par["nu"], 3), round(par["gamma"] or 1.0, 3))
    if key not in _cache:
        if kind == 1:
            c = math.sqrt((par["nu"] - 2) / par["nu"]); base = stats.t.pdf(GRID / c, par["nu"]) / c
        else:
            base = np.exp(skt_logpdf(GRID, par["nu"], par["gamma"]))
        tabs = {}
        for s in SIG:
            kx = np.arange(-10 * s, 10 * s + H / 2, H)
            pv = np.maximum(fftconvolve(base, stats.norm.pdf(kx, 0, s) * H, mode="same"), 1e-300)
            tabs[float(s)] = np.gradient(np.log(pv), H)
        _cache[key] = tabs
    tabs = _cache[key]
    return lambda y, s: np.interp(y, GRID, tabs[float(s)])

from i12_gpd import spliced_density
res = dict(B=B, sigmas=SIG.tolist(), factors={})
t0 = time.time()
for fname, col in [("Mkt-RF", 1), ("SMB", 2), ("HML", 3)]:
    r = read_col(col); res["factors"][fname] = dict(n=len(r), models={})
    for mname, kind in KIND.items():
        th0, par0, z0 = fit(r, kind)
        q0 = q_score_fn(kind, par0)
        F0, Fc0, Ft0 = spectrum_hybrid(z0, q0, SIG, rng, return_bins=True)
        _, (lo, hi), gpd = spliced_density(z0)
        nullF, nullC, nullT = [], [], []
        for bi in range(B):
            xs = simulate(par0, len(r), kind, rng)
            _, pb, zb = fit(xs, kind, start=th0)
            F, Fc, Ft = spectrum_hybrid(zb, q_score_fn(kind, pb), SIG, rng, return_bins=True)
            nullF.append(F); nullC.append(Fc); nullT.append(Ft)
        nullF, nullC, nullT = map(np.array, (nullF, nullC, nullT))
        mu0, sd0 = nullF.mean(0), nullF.std(0, ddof=1)
        z = (F0 - mu0) / sd0; nmax = ((nullF - mu0) / sd0).max(1)
        out = dict(params={k: (None if v is None else float(v)) for k, v in par0.items()},
                   p_multiscale_max=float((1 + (nmax >= z.max()).sum()) / (B + 1)), most_signif_sigma=float(SIG[np.argmax(z)]),
                   p_by_sigma=[float((1 + (nullF[:, k] >= F0[k]).sum()) / (B + 1)) for k in range(len(SIG))],
                   KL_est=kl_int(F0 - mu0, SIG), KL_center=kl_int(Fc0 - nullC.mean(0), SIG), KL_tail=kl_int(Ft0 - nullT.mean(0), SIG),
                   KL_null_sd=float(np.std([kl_int(f - mu0, SIG) for f in nullF], ddof=1)),
                   resid_skew=float(stats.skew(z0)), gpd=gpd)
        res["factors"][fname]["models"][mname] = out
        print(f"{fname} {mname}: nll={par0['nll']:.1f} nu={par0['nu']} gamma={par0['gamma']} | p={out['p_multiscale_max']:.3f} sigma*={out['most_signif_sigma']} "
              f"KL={out['KL_est']:.4f}（centre {out['KL_center']:.4f} tails {out['KL_tail']:.4f}, {out['KL_null_sd']:.4f}）"
              f" ={out['resid_skew']:.2f} ={gpd['scale_left']:.2f}/{gpd['scale_right']:.2f} t={time.time()-t0:.0f}s", flush=True)
        json.dump(res, open(f"{OUT}/emp_i12_full.json", "w"), ensure_ascii=False, indent=1, default=float)
print("ALL DONE", flush=True)
