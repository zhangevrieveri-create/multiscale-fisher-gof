"""Stein ( ), new , 22 / / . numpy, scipy. 

 : z_i, new f( 0, 1), s(z) = d log f(z)/dz; 
 k(x, y) = exp{-(x-y)^2/(2 h^2)}, h^2 = 2 sigma^2; Stein U 
S(sigma) = [n(n-1)]^-1 sum_{i != j} { s_i s_j k + s_i d_y k + s_j d_x k + d_x d_y k }
( stein_lib.py ; new , s = -z )."""
import sys, os, math
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "duet_lib"))
import emp_i12_ast_lib as E
import lev_lib2 as L
from emp_i12_ast_lib import st_moments, at_consts, read_col
from lev_lib2 import tgt_consts, tgt_logpdf

SIG = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
MAIN_SEED = 2026122071
B_TOTAL, BB = 200, 10
NB = B_TOTAL // BB

# ----------------------------------------------------------------
def _dlogt(u, nu):
    """t(nu)( ) ."""
    return -(nu + 1) * u / (nu + u * u)

def score_innov(fam, sh):
    """s(z): 0, 1 new ( ). 
 fam: 'norm' | 't' | 'skt' | 'at' | 'tgt'; sh: 
 t:(nu,) skt:(nu,g) at:(nuL,nuR,p_left) tgt:(p,qL,qR)"""
    if fam == "norm":
        return lambda z: -np.asarray(z, float)
    if fam == "t":
        nu = sh[0]
        return lambda z: -(nu + 1) * np.asarray(z, float) / (nu - 2 + np.asarray(z, float) ** 2)
    if fam == "skt":
        nu, g = sh; mean, sd = st_moments(nu, g)
        def s(z):
            x = mean + sd * np.asarray(z, float); pos = x >= 0
            u = np.where(pos, x / g, x * g); d = _dlogt(u, nu)
            return sd * np.where(pos, d / g, d * g)
        return s
    if fam == "at":
        nuL, nuR, p = sh; sR, mean, sd = at_consts(nuL, nuR, p)
        def s(z):
            x = mean + sd * np.asarray(z, float); left = x < 0
            dl = _dlogt(x, nuL); dr = _dlogt(x / sR, nuR) / sR
            return sd * np.where(left, dl, dr)
        return s
    if fam == "tgt":
        p, qL, qR = sh; lZ, wL, mean, sd = tgt_consts(p, qL, qR)
        def s(z):
            x = mean + sd * np.asarray(z, float); ax = np.abs(x); q = np.where(x < 0, qL, qR)
            with np.errstate(divide="ignore", invalid="ignore"):
                d = -(q + 1 / p) * (p * ax ** (p - 1) * np.sign(x) / q) / (1 + ax ** p / q)
            d = np.where(ax == 0, 0.0, d)
            return sd * d
        return s
    raise ValueError(fam)

def logpdf_innov(fam, sh):
    """( centre )."""
    if fam == "norm": return lambda z: stats.norm.logpdf(z)
    if fam == "at": return lambda z: E.at_logpdf(z, *sh)
    if fam == "skt": return lambda z: E.skt_logpdf(np.asarray(z, float), *sh)
    if fam == "tgt": return lambda z: tgt_logpdf(z, *sh)
    return lambda z: L.innov_lp(np.asarray(z, float), 1, sh)

# ---------------------------------------------------------------- Stein
def stein_direct(z, s, sigmas=SIG, rows=400):
    """O(n^2): u_ij = k [ s_i s_j + (s_i - s_j) d/h^2 + 1/h^2 - d^2/h^4 ], d = z_i - z_j, h^2 = 2 sigma^2; n(n-1)."""
    z = np.asarray(z, float); s = np.asarray(s, float); n = len(z); out = np.zeros(len(sigmas))
    for q, sg in enumerate(sigmas):
        h2 = 2 * sg * sg; tot = 0.0
        for i in range(0, n, rows):
            d = z[i:i + rows, None] - z[None, :]; d2 = d * d
            u = np.exp(-d2 / (2 * h2)) * (s[i:i + rows, None] * s[None, :] + (s[i:i + rows, None] - s[None, :]) * d / h2 + 1 / h2 - d2 / h2 ** 2)
            jj = np.arange(i, min(i + rows, n)); u[jj - i, jj] = 0.0
            tot += float(u.sum())
        out[q] = tot / (n * (n - 1))
    return out

def stein_grid(z, s, sigmas=SIG, ratio=8.0, ext=8.0, chunk=400):
    """. a_i(t) = phi_sigma(t - z_i) (s_i + (t - z_i)/sigma^2)(Stein phi_sigma(. - t)), 
 k = 2 sigma sqrt(pi) int phi phi dt, sum_ij u_ij = 2 sigma sqrt(pi) int (sum_i a_i(t))^2 dt; u_ii = s_i^2 + 1/(2 sigma^2) . 
 , <= sigma/ratio, [min - ext sigma, max + ext sigma]."""
    z = np.asarray(z, float); s = np.asarray(s, float); n = len(z); out = []; ss = float((s * s).sum())
    for sg in sigmas:
        m = int(math.ceil((z.max() - z.min() + 2 * ext * sg) / (sg / ratio))) + 1
        t = np.linspace(z.min() - ext * sg, z.max() + ext * sg, m); dt = t[1] - t[0]; tot = 0.0
        for i in range(0, m, chunk):
            tt = t[i:i + chunk]; dd = tt[:, None] - z[None, :]
            ph = np.exp(-dd * dd / (2 * sg * sg)) / (sg * math.sqrt(2 * math.pi))
            a = (ph * (s[None, :] + dd / (sg * sg))).sum(1)
            tot += float((a * a).sum())
        tot *= dt
        out.append((2 * sg * math.sqrt(math.pi) * tot - ss - n / (2 * sg * sg)) / (n * (n - 1)))
    return np.array(out)

# ----------------------------------------------------------------
FACTORS = {"Mkt-RF": 1, "SMB": 2, "HML": 3}
FAC_KIND = [("normal", 0), ("t", 1), ("skt", 2), ("AT", 3)]
LEV = [("ctrl_GARCH_t", "garch", 1), ("GJR_t", "gjr", 1), ("GJR_skt", "gjr", 2), ("GJR_AT", "gjr", 3),
       ("EGARCH_t", "egarch", 1), ("EGARCH_skt", "egarch", 2), ("EGARCH_AT", "egarch", 3),
       ("GJR_TGT", "gjr", 4), ("EGARCH_TGT", "egarch", 4), ("GJR_TGT_AR1", "gjr_ar1", 4)]
MODELS = []   # dict(name, group, col, kind | vk, ik)
for f, col in FACTORS.items():
    for nm, k in FAC_KIND: MODELS.append(dict(name=f"{f}_{nm}", group="fac", col=col, kind=k))
for nm, vk, ik in LEV: MODELS.append(dict(name=nm, group="lev", col=1, vk=vk, ik=ik))
IDX = {m["name"]: i for i, m in enumerate(MODELS)}
_X = {}
def data(col):
    if col not in _X: _X[col] = read_col(col)
    return _X[col]

def fam_of(m):
    if m["group"] == "fac": return ["norm", "t", "skt", "at"][m["kind"]]
    return {1: "t", 2: "skt", 3: "at", 4: "tgt"}[m["ik"]]

def sh_of(m, par):
    f = fam_of(m)
    if f == "norm": return ()
    if f == "t": return (par["nu"],)
    if f == "skt": return (par["nu"], par["gamma"])
    if f == "at": return (par["nuL"], par["nuR"], par["p_left"])
    return (par["pshape"], par["qL"], par["qR"])

def fit_fac(x, kind, start=None):
    """emp_i12_ast_lib.fit ( Nelder-Mead ), success. (th, par, z, ok); par=None."""
    if start is None:
        start = [x.mean(), math.log(0.02 * x.var()), math.log(0.1 / 0.9), math.log(0.85 / 0.15)] + ([math.log(4.0)] if kind >= 1 else []) + ([0.0] if kind == 2 else []) + ([math.log(1.95), 0.0] if kind == 3 else [])
    from scipy import optimize
    f = optimize.minimize(E.nll, start, args=(x, kind), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-5, fatol=1e-4))
    if f.fun >= 1e9: return f.x, None, None, False
    mu, w, a, b, nu, g = E.unpack(f.x, kind)
    h = E.hfilt(x - mu, w, a, b)
    if np.any(h <= 0) or not np.all(np.isfinite(h)): return f.x, None, None, False
    z = (x - mu) / np.sqrt(h)
    if kind == 3: par = dict(mu=mu, omega=w, alpha=a, beta=b, nu=None, gamma=None, nuL=nu[0], nuR=nu[1], p_left=nu[2], nll=float(f.fun))
    else: par = dict(mu=mu, omega=w, alpha=a, beta=b, nu=nu, gamma=g, nll=float(f.fun))
    return f.x, par, z, bool(f.success)

def fit_model(m, x, start):
    if m["group"] == "fac": return fit_fac(x, m["kind"], list(start))
    return L.fit(x, m["vk"], m["ik"], list(start))

def simulate_model(m, par, n, rr):
    if m["group"] == "fac": return E.simulate(par, n, m["kind"], rr)
    return L.simulate(par, n, m["ik"], rr)

def stein_of(m, par, z, fast=True):
    s = score_innov(fam_of(m), sh_of(m, par))(z)
    return (stein_grid if fast else stein_direct)(z, s)

# ---- ( ref_fits.json; , )
def observed_fit_fac(f, kind_name_list=None):
    """(emp_i12_avg5.py): , t ; t, AT t , . {kind: (th, par, z)}."""
    x = data(FACTORS[f]); out = {}
    th0, p0, z0, _ = fit_fac(x, 0); out[0] = (th0, p0, z0)
    tht, pt, zt, _ = fit_fac(x, 1); out[1] = (tht, pt, zt)
    for kind in (2, 3):
        st = list(tht[:5]) + ([0.0] if kind == 2 else [tht[4], 0.0])
        a = fit_fac(x, kind, st); b = fit_fac(x, kind, list(a[0]))
        out[kind] = (b[0], b[1], b[2]) if b[1]["nll"] < a[1]["nll"] else (a[0], a[1], a[2])
    return out
