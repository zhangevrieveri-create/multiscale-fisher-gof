"""I1-2 empirical: (Fama/French Mkt-RF, ) GARCH , , . 

 : F-F_Research_Data_Factors_daily.csv( 12-19 ), 2006-11-01 2026-10-30, 20 . 
 : 
 M1 GARCH(1,1), normalnew → N(0,1)
 M2 GARCH(1,1), t new ( )→ t_nu
 ( ): ( = sigma)＋ ＋ , 
 . mean (centre |z|<1, shoulders 1~2, tails >2). 
 : -- q , B , sigma mean , 
 p . : GARCH , , p ."""
import json, sys, math, time
import numpy as np
from scipy import stats, optimize
from scipy.signal import fftconvolve
OUT = sys.argv[1]; DATA = sys.argv[2]
B = int(sys.argv[3]) if len(sys.argv) > 3 else 200
rng = np.random.default_rng(20261219)
SIG = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
BINS = [(0, 1), (1, 2), (2, np.inf)]

# ---------- ----------
rows = []
for line in open(DATA):
    p = line.strip().split(",")
    if len(p) == 5 and p[0].isdigit() and len(p[0]) == 8:
        rows.append((int(p[0]), float(p[1])))
d = np.array([r[0] for r in rows]); r = np.array([x[1] for x in rows])
m = (d >= 20061101) & (d <= 20261030)
r = r[m]; d = d[m]
print("n_obs", len(r), "date_range", d[0], d[-1], flush=True)

# ---------- GARCH(1,1) ----------
def garch_filter(par, x):
    w, a, b = par
    h = np.empty_like(x); h[0] = x.var()
    for t in range(1, len(x)):
        h[t] = w + a * x[t - 1] ** 2 + b * h[t - 1]
    return h

def nll_normal(th, x):
    mu, lw, la, lb = th
    w, a, b = math.exp(lw), 1 / (1 + math.exp(-la)), 1 / (1 + math.exp(-lb))
    if a + b >= 0.999: return 1e10
    e = x - mu; h = garch_filter((w, a, b), e)
    return 0.5 * np.sum(np.log(2 * np.pi * h) + e**2 / h)

def nll_t(th, x):
    mu, lw, la, lb, lnu = th
    w, a, b, nu = math.exp(lw), 1 / (1 + math.exp(-la)), 1 / (1 + math.exp(-lb)), 2.05 + math.exp(lnu)
    if a + b >= 0.999: return 1e10
    e = x - mu; h = garch_filter((w, a, b), e)
    z = e / np.sqrt(h * (nu - 2) / nu)
    return -np.sum(stats.t.logpdf(z, nu) - 0.5 * np.log(h * (nu - 2) / nu))

x0 = [r.mean(), math.log(0.02 * r.var()), math.log(0.08 / 0.92), math.log(0.9 / 0.1)]
f1 = optimize.minimize(nll_normal, x0, args=(r,), method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-6))
mu, lw, la, lb = f1.x; par1 = (math.exp(lw), 1 / (1 + math.exp(-la)), 1 / (1 + math.exp(-lb)))
z1 = (r - mu) / np.sqrt(garch_filter(par1, r - mu))
f2 = optimize.minimize(nll_t, list(f1.x) + [math.log(6)], args=(r,), method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-6, fatol=1e-6))
mu2, lw2, la2, lb2, lnu = f2.x; par2 = (math.exp(lw2), 1 / (1 + math.exp(-la2)), 1 / (1 + math.exp(-lb2))); nu = 2.05 + math.exp(lnu)
z2 = (r - mu2) / np.sqrt(garch_filter(par2, r - mu2))   # 1
print(f"M1 normal GARCH: omega={par1[0]:.4f} alpha={par1[1]:.4f} beta={par1[2]:.4f} nll={f1.fun:.1f}", flush=True)
print(f"M2 t GARCH: omega={par2[0]:.4f} alpha={par2[1]:.4f} beta={par2[2]:.4f} nu={nu:.2f} nll={f2.fun:.1f}", flush=True)
print("residual_kurtosis_normal_3", round(stats.kurtosis(z1, fisher=False), 2), round(stats.kurtosis(z2, fisher=False), 2), flush=True)

# ---------- q ( ) ----------
L, h = 60.0, 0.002; grid = np.arange(-L, L + h / 2, h)
def q_tables(pdf):
    tab = {}
    for s in SIG:
        sd = s; kx = np.arange(-10 * sd, 10 * sd + h / 2, h)
        pv = np.maximum(fftconvolve(pdf(grid), stats.norm.pdf(kx, 0, sd) * h, mode="same"), 1e-300)
        tab[float(s)] = np.gradient(np.log(pv), h)
    return tab
Q = {"M1_normal": (lambda g: stats.norm.pdf(g), lambda n, rr: rr.standard_normal(n)),
     "M2_t": (lambda g: stats.t.pdf(g / math.sqrt((nu - 2) / nu), nu) / math.sqrt((nu - 2) / nu),
              lambda n, rr: rr.standard_t(nu, n) * math.sqrt((nu - 2) / nu))}

def score_kde(y, x, s):
    out = np.empty(len(y))
    for i in range(0, len(y), 1000):
        dd = y[i:i + 1000, None] - x[None, :]; lw = -0.5 * (dd / s) ** 2
        w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        out[i:i + 1000] = -(w * dd).sum(1) / s**2
    return out

def mom(v, rr, K=10):
    return float(np.median([b.mean() for b in np.array_split(rr.permutation(v), K)]))

def spectrum(z, qtab, rr):
    n = len(z); perm = rr.permutation(n); thirds = np.array_split(perm, 3)
    A, Bh, E = z[thirds[0]], z[thirds[1]], z[thirds[2]]
    Fm, Fo, Fb = [], [], []
    for s in SIG:
        y = E + s * rr.standard_normal(len(E))
        sq = np.interp(y, grid, qtab[float(s)])
        dd = (sq - score_kde(y, A, s)) * (sq - score_kde(y, Bh, s))
        Fm.append(dd.mean()); Fo.append(mom(dd, rr))
        zz = np.abs(y) / math.sqrt(1 + s**2)
        Fb.append([float(dd[(zz >= a) & (zz < b)].sum() / len(dd)) for a, b in BINS])
    return np.array(Fm), np.array(Fo), np.array(Fb)

def kl_int(F):
    t = SIG**2; return float(0.5 * (np.trapezoid(F * t, np.log(t)) + F[-1] * t[-1]))

res = dict(n=len(r), start=int(d[0]), end=int(d[-1]), garch_normal=dict(omega=par1[0], alpha=par1[1], beta=par1[2]),
           garch_t=dict(omega=par2[0], alpha=par2[1], beta=par2[2], nu=nu), sigmas=SIG.tolist(), B=B, models={})
t0 = time.time()
for (name, (pdf, rvs)), z in zip(Q.items(), [z1, z2]):
    qtab = q_tables(pdf)
    Fm, Fo, Fb = spectrum(z, qtab, rng)
    null_o = []; null_b = []
    for bi in range(B):
        _, fo, fb = spectrum(rvs(len(z), rng), qtab, rng); null_o.append(fo); null_b.append(fb)
    null_o = np.array(null_o); null_b = np.array(null_b)
    mu0, sd0 = null_o.mean(0), null_o.std(0, ddof=1)
    zst = (Fo - mu0) / sd0
    null_max = ((null_o - mu0) / sd0).max(1)
    p_max = float((1 + (null_max >= zst.max()).sum()) / (B + 1))
    p_sig = [float((1 + (null_o[:, k] >= Fo[k]).sum()) / (B + 1)) for k in range(len(SIG))]
    bin_kl = [kl_int(Fb[:, j] - null_b[:, :, j].mean(0)) for j in range(3)]
    out = dict(F_mean=Fm.tolist(), F_mom=Fo.tolist(), F_mom_minus_null=(Fo - mu0).tolist(), z_by_sigma=zst.tolist(),
               p_by_sigma=p_sig, p_multiscale_max=p_max, most_signif_sigma=float(SIG[np.argmax(zst)]),
               KL_smoothed_est=kl_int(Fo - mu0), KL_by_bin_center_shoulder_tail=bin_kl)
    res["models"][name] = out
    print(f"{name}: p={p_max:.3f} sigma={SIG[np.argmax(zst)]} KL ={out['KL_smoothed_est']:.4f} "
          f" KL(centre/shoulders/tails)={np.round(bin_kl,4).tolist()} t={time.time()-t0:.0f}s", flush=True)
    print(" sigma p ", np.round(p_sig, 3).tolist(), flush=True)
    print(" F_mom − mean", np.round(Fo - mu0, 4).tolist(), flush=True)
    json.dump(res, open(f"{OUT}/emp_i12.json", "w"), ensure_ascii=False, indent=1)
print("ALL DONE", flush=True)
