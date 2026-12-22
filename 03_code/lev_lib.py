""": . new , q_score_fn, duet emp_i12_ast( duet_lib/emp_i12_ast_lib.py); 
 GJR-GARCH(1,1), EGARCH(1,1). vk: 'garch' | 'gjr' | 'egarch'; ik: 1=t, 2=skewed_t, 3= t. 
 th = [mu, (3 ), new (ik : t 1 , skewed_t 2 , AT 3 ), (gjr/egarch 1 )]."""
import sys, os, math, json
import numpy as np
from scipy import stats, optimize
from scipy.signal import lfilter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "duet_lib"))
import emp_i12_ast_lib as E
from emp_i12_ast_lib import (SIG, read_col, skt_logpdf, at_logpdf, at_consts, st_moments, q_score_fn, hfilt)
from i12_gpd import spectrum_hybrid, kl_int, spliced_density
NS = {1: 1, 2: 2, 3: 3}          #
sig = lambda v: 1 / (1 + math.exp(-v))

def shape_of(th, ik):
    if ik == 1: return (2.05 + math.exp(th[4]),)
    if ik == 2: return (2.05 + math.exp(th[4]), math.exp(th[5]))
    return (2.05 + math.exp(th[4]), 2.05 + math.exp(th[5]), sig(th[6]))

def innov_lp(z, ik, sh):
    if ik == 1:
        nu = sh[0]; sc = (nu - 2) / nu
        return stats.t.logpdf(z / math.sqrt(sc), nu) - 0.5 * math.log(sc)
    if ik == 2: return skt_logpdf(z, sh[0], sh[1])
    return at_logpdf(z, *sh)

_eabs_cache = {}
_S = np.linspace(-12, 12, 6001); _Z = 0.05 * np.sinh(_S); _W = 0.05 * np.cosh(_S) * (_S[1] - _S[0])
def e_abs(ik, sh):
    key = (ik,) + tuple(round(v, 8) for v in sh)
    if key not in _eabs_cache:
        if len(_eabs_cache) > 5000: _eabs_cache.clear()
        _eabs_cache[key] = float(np.sum(np.abs(_Z) * np.exp(innov_lp(_Z, ik, sh)) * _W))
    return _eabs_cache[key]

def var_params(th, vk):
    mu = th[0]
    if vk == "egarch": return mu, th[1], th[2], sig(th[3])
    return mu, math.exp(th[1]), sig(th[2]), sig(th[3])

def filt(x, th, vk, ik):
    """(h, z); None."""
    mu, p1, p2, p3 = var_params(th, vk); e = x - mu; n = len(e)
    if vk == "garch":
        if p2 + p3 >= 0.999: return None
        h = hfilt(e, p1, p2, p3)
    elif vk == "gjr":
        g = th[-1]
        if p2 + g < 0 or p2 + p3 + 0.5 * g >= 0.999: return None
        u = np.empty_like(e); u[0] = e.var(); u[1:] = p1 + (p2 + g * (e[:-1] < 0)) * e[:-1] ** 2
        h = lfilter([1.0], [1.0, -p3], u)
    else:
        sh = shape_of(th, ik); ez = e_abs(ik, sh); w, a, b, g = p1, p2, p3, th[-1]
        lh = math.log(e.var()); ev = e.tolist(); hs = [0.0] * n; zs = [0.0] * n
        for t in range(n):
            if lh > 30 or lh < -30: return None
            h_ = math.exp(lh); hs[t] = h_; z_ = ev[t] / math.sqrt(h_); zs[t] = z_
            lh = w + b * lh + a * (abs(z_) - ez) + g * z_
        return np.array(hs), np.array(zs)
    if np.any(h <= 0) or not np.all(np.isfinite(h)): return None
    return h, e / np.sqrt(h)

def nll(th, x, vk, ik):
    try:
        f = filt(x, th, vk, ik)
        if f is None: return 1e10
        h, z = f
        v = -np.sum(innov_lp(z, ik, shape_of(th, ik)) - 0.5 * np.log(h))
        return float(v) if np.isfinite(v) else 1e10
    except (OverflowError, ValueError, ZeroDivisionError):
        return 1e10     # :

def pars(th, vk, ik, fun, z):
    mu, p1, p2, p3 = var_params(th, vk); sh = shape_of(th, ik)
    d = dict(vk=vk, mu=mu, omega=p1, alpha=p2, beta=p3, nll=float(fun), nu=None, gamma=None, nuL=None, nuR=None, p_left=None, lev_gamma=(th[-1] if vk != "garch" else None))
    if ik == 1: d["nu"] = sh[0]
    elif ik == 2: d["nu"], d["gamma"] = sh
    else: d["nuL"], d["nuR"], d["p_left"] = sh
    return {k: (v if isinstance(v, str) or v is None else float(v)) for k, v in d.items()}

def default_start(x, vk, ik):
    s = [x.mean()]
    s += [math.log(0.02 * x.var()), math.log(0.1 / 0.9), math.log(0.85 / 0.15)] if vk != "egarch" else [0.0, 0.1, math.log(0.97 / 0.03)]
    s += {1: [math.log(4.0)], 2: [math.log(4.0), 0.0], 3: [math.log(4.0), math.log(1.95), 0.0]}[ik]   # duet AT
    if vk != "garch": s += [0.0]
    return s

def fit(x, vk, ik, start=None):
    """; (th, par, z, converged). converged = Nelder-Mead maxiter ."""
    if start is None: start = default_start(x, vk, ik)
    f = optimize.minimize(nll, start, args=(x, vk, ik), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-4))
    try: r = filt(x, f.x, vk, ik)
    except (OverflowError, ValueError, ZeroDivisionError): r = None
    if r is None or f.fun >= 1e9: return f.x, None, None, False
    return f.x, pars(f.x, vk, ik, f.fun, r[1]), r[1], bool(f.success)

def fit_restart(x, vk, ik, start):
    """, , (duet t, AT )."""
    a = fit(x, vk, ik, list(start)); b = fit(x, vk, ik, list(a[0]))
    if b[1] is not None and (a[1] is None or b[1]["nll"] < a[1]["nll"]): return b
    return a

# ---- ----
def draw_innov(par, ik, N, rr):
    if ik == 1: return rr.standard_t(par["nu"], N) * math.sqrt((par["nu"] - 2) / par["nu"])
    if ik == 3:
        nuL, nuR, p = par["nuL"], par["nuR"], par["p_left"]; sR, mean, sd = at_consts(nuL, nuR, p)
        left = rr.random(N) < p
        x = np.where(left, -np.abs(rr.standard_t(nuL, N)), sR * np.abs(rr.standard_t(nuR, N)))
        return (x - mean) / sd
    nu, g = par["nu"], par["gamma"]; t = np.abs(rr.standard_t(nu, N)); pos = rr.random(N) < g**2 / (1 + g**2)
    x = np.where(pos, g * t, -t / g); mean, sd = st_moments(nu, g)
    return (x - mean) / sd

def sh_of_par(par, ik):
    return (par["nu"],) if ik == 1 else ((par["nu"], par["gamma"]) if ik == 2 else (par["nuL"], par["nuR"], par["p_left"]))

def simulate(par, n, ik, rr, burn=500):
    vk = par["vk"]; w, a, b, mu = par["omega"], par["alpha"], par["beta"], par["mu"]
    N = n + burn; z = draw_innov(par, ik, N, rr).tolist(); e = np.empty(N)
    if vk == "egarch":
        g = par["lev_gamma"]; ez = e_abs(ik, sh_of_par(par, ik)); lh = w / (1 - b)
        for t in range(N):
            lh = min(max(lh, -30.0), 30.0); zt = z[t]; e[t] = math.exp(0.5 * lh) * zt
            lh = w + b * lh + a * (abs(zt) - ez) + g * zt
    else:
        g = par["lev_gamma"] if vk == "gjr" else 0.0
        h = w / (1 - a - b - 0.5 * g)
        for t in range(N):
            e[t] = math.sqrt(h) * z[t]; h = w + (a + (g if e[t] < 0 else 0.0)) * e[t] ** 2 + b * h
    return mu + e[burn:]

def qfn(ik, par):
    return q_score_fn({1: 1, 2: 2, 3: 3}[ik], par)

def avg5(z, q, rng, M=5):
    S = [spectrum_hybrid(z, q, SIG, rng, return_bins=True) for _ in range(M)]
    return tuple(np.mean([u[j] for u in S], 0) for j in range(3))
