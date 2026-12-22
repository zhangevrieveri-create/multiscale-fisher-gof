"""I1-2 empirical : new ( 5.4 ). 

 : t(Fernández–Steel, , ) , , . 
 t , 「 」 . t(AT): 
 X: pi -|T_L|(T_L ~ t(nu_L)), 1 - pi s_R |T_R|(T_R ~ t(nu_R)), 
 s_R 0 : pi t_{nu_L}(0) = (1 - pi) t_{nu_R}(0) / s_R; 0, 1. 
 (nu_L, nu_R, pi); nu_L = nu_R, pi = 1/2 t. ( Zhu Galbraith t, . )
 emp_i12_full.py : GARCH(1,1), GARCH, B = 200, . 
 , t ( t, AT)."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, math, time
import numpy as np
from scipy import stats, optimize
from scipy.signal import lfilter
from i12_gpd import spectrum_hybrid, kl_int, GRID, H
from scipy.signal import fftconvolve
DATA = _os.path.join(_HERE, "..", "..", "..", "first_round", "first_round", "duet_litmap", "data", "F-F_Research_Data_Factors_daily.csv")
COL = None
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

def tdens0(nu): return math.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / math.sqrt(nu * math.pi)
def M1(nu): return 2 * math.sqrt(nu) * math.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / (math.sqrt(math.pi) * (nu - 1))
def at_consts(nuL, nuR, p):
    sR = (1 - p) * tdens0(nuR) / (p * tdens0(nuL))
    mean = -p * M1(nuL) + (1 - p) * sR * M1(nuR)
    ex2 = p * nuL / (nuL - 2) + (1 - p) * sR**2 * nuR / (nuR - 2)
    return sR, mean, math.sqrt(ex2 - mean**2)
def at_logpdf(z, nuL, nuR, p):
    sR, mean, sd = at_consts(nuL, nuR, p); x = mean + sd * np.asarray(z)
    lp = np.where(x < 0, math.log(2 * p) + stats.t.logpdf(x, nuL), math.log(2 * (1 - p) / sR) + stats.t.logpdf(x / sR, nuR))
    return lp + math.log(sd)

KIND = {"t": 1, "two_piece_t": 3}
def unpack(th, kind):
    mu, lw, la, lb = th[:4]
    w, a, b = math.exp(lw), 1 / (1 + math.exp(-la)), 1 / (1 + math.exp(-lb))
    nu = 2.05 + math.exp(th[4]) if kind >= 1 else None
    g = math.exp(th[5]) if kind == 2 else None
    if kind == 3:
        return mu, w, a, b, (2.05 + math.exp(th[4]), 2.05 + math.exp(th[5]), 1 / (1 + math.exp(-th[6]))), None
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
    if kind == 3: return -np.sum(at_logpdf(z, *nu) - 0.5 * np.log(h))
    return -np.sum(skt_logpdf(z, nu, g) - 0.5 * np.log(h))

def fit(x, kind, start=None):
    if start is None:
        start = [x.mean(), math.log(0.02 * x.var()), math.log(0.1 / 0.9), math.log(0.85 / 0.15)] + ([math.log(4.0)] if kind >= 1 else []) + ([0.0] if kind == 2 else []) + ([math.log(1.95), 0.0] if kind == 3 else [])
    f = optimize.minimize(nll, start, args=(x, kind), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-4))
    mu, w, a, b, nu, g = unpack(f.x, kind)
    z = (x - mu) / np.sqrt(hfilt(x - mu, w, a, b))
    if kind == 3:
        return f.x, dict(mu=mu, omega=w, alpha=a, beta=b, nu=None, gamma=None, nuL=nu[0], nuR=nu[1], p_left=nu[2], nll=float(f.fun)), z
    return f.x, dict(mu=mu, omega=w, alpha=a, beta=b, nu=nu, gamma=g, nll=float(f.fun)), z

def draw_innov(par, kind, N, rr):
    if kind == 0: return rr.standard_normal(N)
    nu = par["nu"]
    if kind == 3:
        nuL, nuR, p = par["nuL"], par["nuR"], par["p_left"]; sR, mean, sd = at_consts(nuL, nuR, p)
        left = rr.random(N) < p
        x = np.where(left, -np.abs(rr.standard_t(nuL, N)), sR * np.abs(rr.standard_t(nuR, N)))
        return (x - mean) / sd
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
    key = (kind, round(par["nu"], 3), round(par["gamma"] or 1.0, 3)) if kind != 3 else (3, round(par["nuL"], 3), round(par["nuR"], 3), round(par["p_left"], 4))
    if key not in _cache:
        if kind == 1:
            c = math.sqrt((par["nu"] - 2) / par["nu"]); base = stats.t.pdf(GRID / c, par["nu"]) / c
        elif kind == 3:
            base = np.exp(at_logpdf(GRID, par["nuL"], par["nuR"], par["p_left"]))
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

