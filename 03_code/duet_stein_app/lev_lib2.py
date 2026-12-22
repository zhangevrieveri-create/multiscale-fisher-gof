"""(centre ): lev_lib , new ik=4 TGT( t, p, q_L, q_R) AR(1)(vk _ar1). 
 note: : . new , q_score_fn, duet emp_i12_ast( duet_lib/emp_i12_ast_lib.py); 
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
from i12_gpd import spectrum_hybrid, kl_int, spliced_density, GRID, H
from scipy.signal import fftconvolve
from scipy.special import betaln, gammaln
NS = {1: 1, 2: 2, 3: 3, 4: 3}          #
def sig(v):
    v = max(min(v, 700.0), -700.0); return 1 / (1 + math.exp(-v))
P_LO, P_HI = 0.7, 3.0; PQ_LO, PQ_HI = 2.05, 200.0     # p [0.7, 3]; p*q_s (2.05, 200](2.05 p*q > 2 )

# ---- TGT: t ----
def tgt_pq(th3):
    p = P_LO + (P_HI - P_LO) * sig(th3[0]); pqL = PQ_LO + (PQ_HI - PQ_LO) * sig(th3[1]); pqR = PQ_LO + (PQ_HI - PQ_LO) * sig(th3[2])
    return p, pqL / p, pqR / p
def _lI(p, q): return math.log(q) / p - math.log(p) + betaln(1 / p, q)       # log ∫_0^∞ (1+x^p/q)^-(q+1/p) dx
def _mk(p, q, k): return math.exp(k * math.log(q) / p + betaln((1 + k) / p, q - k / p) - betaln(1 / p, q))   # E[x^k]
def tgt_consts(p, qL, qR):
    lL, lR = _lI(p, qL), _lI(p, qR); m = max(lL, lR); lZ = m + math.log(math.exp(lL - m) + math.exp(lR - m))
    wL, wR = math.exp(lL - lZ), math.exp(lR - lZ)
    mean = wR * _mk(p, qR, 1) - wL * _mk(p, qL, 1); ex2 = wL * _mk(p, qL, 2) + wR * _mk(p, qR, 2)
    return lZ, wL, mean, math.sqrt(ex2 - mean ** 2)
def tgt_logpdf(z, p, qL, qR):
    lZ, wL, mean, sd = tgt_consts(p, qL, qR); x = mean + sd * np.asarray(z); a = np.abs(x) ** p
    q = np.where(x < 0, qL, qR)
    return -(q + 1 / p) * np.log1p(a / q) - lZ + math.log(sd)
def tgt_draw(p, qL, qR, N, rr):
    lZ, wL, mean, sd = tgt_consts(p, qL, qR); left = rr.random(N) < wL
    q = np.where(left, qL, qR); Bt = rr.beta(1 / p, q); x = q ** (1 / p) * (Bt / (1 - Bt)) ** (1 / p)
    return (np.where(left, -x, x) - mean) / sd

def shape_of(th, ik):
    if ik == 4: return tgt_pq(th[4:7])
    if ik == 1: return (2.05 + math.exp(th[4]),)
    if ik == 2: return (2.05 + math.exp(th[4]), math.exp(th[5]))
    return (2.05 + math.exp(th[4]), 2.05 + math.exp(th[5]), sig(th[6]))

def innov_lp(z, ik, sh):
    if ik == 1:
        nu = sh[0]; sc = (nu - 2) / nu
        return stats.t.logpdf(z / math.sqrt(sc), nu) - 0.5 * math.log(sc)
    if ik == 2: return skt_logpdf(z, sh[0], sh[1])
    if ik == 4: return tgt_logpdf(z, *sh)
    return at_logpdf(z, *sh)

_eabs_cache = {}
_S = np.linspace(-12, 12, 6001); _Z = 0.05 * np.sinh(_S); _W = 0.05 * np.cosh(_S) * (_S[1] - _S[0])
def e_abs(ik, sh):
    key = (ik,) + tuple(round(v, 8) for v in sh)
    if key not in _eabs_cache:
        if len(_eabs_cache) > 5000: _eabs_cache.clear()
        _eabs_cache[key] = float(np.sum(np.abs(_Z) * np.exp(innov_lp(_Z, ik, sh)) * _W))
    return _eabs_cache[key]

def base_vk(vk): return vk.split("_")[0]
def is_ar(vk): return vk.endswith("_ar1")
def lev_of(th, vk): return th[-2] if is_ar(vk) else th[-1]
def phi_of(th, vk): return th[-1] if is_ar(vk) else 0.0
def var_params(th, vk):
    vk = base_vk(vk); mu = th[0]
    if vk == "egarch": return mu, th[1], th[2], sig(th[3])
    return mu, math.exp(th[1]), sig(th[2]), sig(th[3])

def filt(x, th, vk, ik):
    """(h, z); None."""
    mu, p1, p2, p3 = var_params(th, vk)
    if is_ar(vk):
        phi = th[-1]
        if abs(phi) >= 0.98: return None
        e = np.empty_like(x); e[0] = x[0] - mu / (1 - phi); e[1:] = x[1:] - mu - phi * x[:-1]
    else: e = x - mu
    n = len(e); vk0 = vk; vk = base_vk(vk)
    if vk == "garch":
        if p2 + p3 >= 0.999: return None
        h = hfilt(e, p1, p2, p3)
    elif vk == "gjr":
        g = lev_of(th, vk0)
        if p2 + g < 0 or p2 + p3 + 0.5 * g >= 0.999: return None
        u = np.empty_like(e); u[0] = e.var(); u[1:] = p1 + (p2 + g * (e[:-1] < 0)) * e[:-1] ** 2
        h = lfilter([1.0], [1.0, -p3], u)
    else:
        sh = shape_of(th, ik); ez = e_abs(ik, sh); w, a, b, g = p1, p2, p3, lev_of(th, vk0)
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
    mu, p1, p2, p3 = var_params(th, vk); sh = shape_of(th, ik); vk0 = vk; vk = base_vk(vk)
    d = dict(vk=vk0, phi=phi_of(th, vk0), pshape=None, qL=None, qR=None, mu=mu, omega=p1, alpha=p2, beta=p3, nll=float(fun), nu=None, gamma=None, nuL=None, nuR=None, p_left=None, lev_gamma=(lev_of(th, vk0) if vk != "garch" else None))
    if ik == 1: d["nu"] = sh[0]
    elif ik == 2: d["nu"], d["gamma"] = sh
    elif ik == 4: d["pshape"], d["qL"], d["qR"] = sh
    else: d["nuL"], d["nuR"], d["p_left"] = sh
    return {k: (v if isinstance(v, str) or v is None else float(v)) for k, v in d.items()}

def default_start(x, vk, ik):
    vk0 = vk; vk = base_vk(vk); s = [x.mean()]
    s += [math.log(0.02 * x.var()), math.log(0.1 / 0.9), math.log(0.85 / 0.15)] if vk != "egarch" else [0.0, 0.1, math.log(0.97 / 0.03)]
    s += {1: [math.log(4.0)], 2: [math.log(4.0), 0.0], 3: [math.log(4.0), math.log(1.95), 0.0], 4: [0.0, 0.0, 0.0]}[ik]   # duet AT
    if vk != "garch": s += [0.0]
    if is_ar(vk0): s += [0.0]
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
    if ik == 4: return tgt_draw(par["pshape"], par["qL"], par["qR"], N, rr)
    if ik == 3:
        nuL, nuR, p = par["nuL"], par["nuR"], par["p_left"]; sR, mean, sd = at_consts(nuL, nuR, p)
        left = rr.random(N) < p
        x = np.where(left, -np.abs(rr.standard_t(nuL, N)), sR * np.abs(rr.standard_t(nuR, N)))
        return (x - mean) / sd
    nu, g = par["nu"], par["gamma"]; t = np.abs(rr.standard_t(nu, N)); pos = rr.random(N) < g**2 / (1 + g**2)
    x = np.where(pos, g * t, -t / g); mean, sd = st_moments(nu, g)
    return (x - mean) / sd

def sh_of_par(par, ik):
    if ik == 4: return (par["pshape"], par["qL"], par["qR"])
    return (par["nu"],) if ik == 1 else ((par["nu"], par["gamma"]) if ik == 2 else (par["nuL"], par["nuR"], par["p_left"]))

def simulate(par, n, ik, rr, burn=500):
    vk0 = par["vk"]; vk = base_vk(vk0); w, a, b, mu = par["omega"], par["alpha"], par["beta"], par["mu"]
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
    if is_ar(vk0):
        phi = par["phi"]; xs = np.empty(N); prev = mu / (1 - phi)
        for t in range(N): prev = mu + phi * prev + e[t]; xs[t] = prev
        return xs[burn:]
    return mu + e[burn:]

_qc = {}
def q_score_tgt(par):
    """emp_i12_ast_lib.q_score_fn ( GRID , ), TGT."""
    key = (round(par["pshape"], 4), round(par["qL"], 4), round(par["qR"], 4))
    if key not in _qc:
        base = np.exp(tgt_logpdf(GRID, par["pshape"], par["qL"], par["qR"])); tabs = {}
        for s in SIG:
            kx = np.arange(-10 * s, 10 * s + H / 2, H)
            pv = np.maximum(fftconvolve(base, stats.norm.pdf(kx, 0, s) * H, mode="same"), 1e-300)
            tabs[float(s)] = np.gradient(np.log(pv), H)
        if len(_qc) > 3000: _qc.clear()
        _qc[key] = tabs
    tabs = _qc[key]
    return lambda y, s: np.interp(y, GRID, tabs[float(s)])
def qfn(ik, par):
    if ik == 4: return q_score_tgt(par)
    return q_score_fn({1: 1, 2: 2, 3: 3}[ik], par)

def avg5(z, q, rng, M=5):
    S = [spectrum_hybrid(z, q, SIG, rng, return_bins=True) for _ in range(M)]
    return tuple(np.mean([u[j] for u in S], 0) for j in range(3))
