"""I1-2 simulation: Fisher F(sigma). 

 numpy/scipy. , q N(0,1)( ), 
 p , . 

E1 : F(t)(t = sigma^2), 0.5 * int_0^inf F(t) dt = KL(p||q). 
E2 : 0.5 * t * F(t)( log t 「KL 」), . 
E3 : y_j = x_j + sigma z_j, ( = sigma), 
 F_hat . 
E4 : H0: p = q. (a) F_hat, (b) KL( t ), 
 (c) IMQ KSD(Liu-Lee-Jordan 2016). q ."""
import json, sys, time
import numpy as np
from scipy import stats
from scipy.signal import fftconvolve

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
rng = np.random.default_rng(20261219)

# ---------- ( 0, 1, A1 ) ----------
def mix_pdf(x, w, m, s):
    return sum(wi * stats.norm.pdf(x, mi, si) for wi, mi, si in zip(w, m, s))

def mix_rvs(n, w, m, s, rng):
    k = rng.choice(len(w), size=n, p=w)
    return rng.normal(np.array(m)[k], np.array(s)[k])

b = 0.8; sb = np.sqrt(1 - b**2)          # , 1
eps, sw = 0.05, 0.1                       #
s_main = np.sqrt((1 - eps * sw**2) / (1 - eps))
nu = 5; tsc = np.sqrt((nu - 2) / nu)      # t5 1

ALTS = {
    "A1_location_shift": dict(pdf=lambda x: stats.norm.pdf(x, 0.3, 1.0),
                     rvs=lambda n, r: r.normal(0.3, 1.0, n), note="coarse_scale_misfit"),
    "A2_bimodal": dict(pdf=lambda x: mix_pdf(x, [.5, .5], [-b, b], [sb, sb]),
                  rvs=lambda n, r: mix_rvs(n, [.5, .5], [-b, b], [sb, sb], r), note="medium_scale_misfit"),
    "A3_t5_heavy": dict(pdf=lambda x: stats.t.pdf(x / tsc, nu) / tsc,
                    rvs=lambda n, r: tsc * r.standard_t(nu, n), note="tail_misfit"),
    "A4_narrow_spike": dict(pdf=lambda x: mix_pdf(x, [1 - eps, eps], [0, 0], [s_main, sw]),
                    rvs=lambda n, r: mix_rvs(n, [1 - eps, eps], [0, 0], [s_main, sw], r), note="fine_scale_misfit"),
}
q_pdf = lambda x: stats.norm.pdf(x)

# ---------- F(t) ----------
L, h = 40.0, 0.002
grid = np.arange(-L, L + h / 2, h)

def smooth_logpdf_score(pdf_vals, t):
    if t == 0:
        dens = pdf_vals
    else:
        sd = np.sqrt(t)
        kx = np.arange(-min(10 * sd, L), min(10 * sd, L) + h / 2, h)
        ker = stats.norm.pdf(kx, 0, sd) * h
        dens = fftconvolve(pdf_vals, ker, mode="same")
    dens = np.maximum(dens, 1e-300)
    logd = np.log(dens)
    return dens, np.gradient(logd, h)

def exact_F(p_vals, q_vals, t):
    pd, sp = smooth_logpdf_score(p_vals, t)
    sq = -grid / (1 + t)   # q = N(0,1), , tails
    mask = pd > 1e-14
    return float(np.sum((pd * (sq - sp) ** 2)[mask]) * h)

def exact_KL(p_vals, q_vals, t=0.0):
    pd, _ = smooth_logpdf_score(p_vals, t)
    logq = stats.norm.logpdf(grid, 0, np.sqrt(1 + t))
    m = pd > 1e-14
    return float(np.sum(pd[m] * (np.log(pd[m]) - logq[m])) * h)

t_grid = np.logspace(-5, 2, 141)
res = {"t_grid": t_grid.tolist(), "alts": {}}
qv = q_pdf(grid)
t0 = time.time()
for name, A in ALTS.items():
    pv = A["pdf"](grid)
    F = np.array([exact_F(pv, qv, t) for t in t_grid])
    # 0.5 * int F dt, log : dt = t dlog t
    half_int = 0.5 * (np.trapezoid(F * t_grid, np.log(t_grid)) + F[0] * t_grid[0] + F[-1] * t_grid[-1])  # : t , t 1/t^2
    kl = exact_KL(pv, qv)
    dens_scale = 0.5 * t_grid * F
    res["alts"][name] = dict(note=A["note"], F=F.tolist(), KL=kl, half_int_F=half_int,
                             rel_err=(half_int - kl) / kl,
                             peak_sigma=float(np.sqrt(t_grid[np.argmax(dens_scale)])),
                             scale_density=dens_scale.tolist())
    print(f"E1/E2 {name}: KL={kl:.5f} 0.5∫F={half_int:.5f} rel_err={(half_int-kl)/kl:+.2%} "
          f"peak sigma={np.sqrt(t_grid[np.argmax(dens_scale)]):.3f}", flush=True)
print("E1/E2 done", time.time() - t0, flush=True)

# ---------- ----------
SIG = np.array([0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])  # n=500 sigma<0.2 ,

def _mix_score(y, x, s, rows=None, cols=None):
    d = y[:, None] - x[None, :]
    logw = -0.5 * (d / s) ** 2
    if rows is not None:
        logw[rows, cols] = -np.inf               #
    m = logw.max(axis=1, keepdims=True)
    w = np.exp(logw - m); w /= w.sum(axis=1, keepdims=True)
    return -(w * d).sum(axis=1) / s**2

def F_hat(x, sig, r, crossfit=True):
    """crossfit=True: , (s_q-s^A)(s_q-s^B) . 
 crossfit=False: ( )."""
    n = len(x)
    perm = r.permutation(n); A, B = perm[: n // 2], perm[n // 2:]
    inA = np.zeros(n, bool); inA[A] = True
    pos = np.empty(n, int); pos[A] = np.arange(len(A)); pos[B] = np.arange(len(B))
    ja, jb = np.where(inA)[0], np.where(~inA)[0]
    out = np.empty(len(sig))
    for k, s in enumerate(sig):
        y = x + s * r.standard_normal(n)
        s_q = -y / (1 + s**2)
        if crossfit:
            sA = _mix_score(y, x[A], s, ja, pos[ja]); sB = _mix_score(y, x[B], s, jb, pos[jb])
            out[k] = np.mean((s_q - sA) * (s_q - sB))
        else:
            sl = _mix_score(y, x, s, np.arange(n), np.arange(n))
            out[k] = np.mean((s_q - sl) ** 2)
    return out

def kl_from_Fhat(Fh, sig):
    """0.5 * int_{sigma_min^2}^inf F dt: KL(p_{sigma_min} || q_{sigma_min})."""
    t = sig**2
    return 0.5 * (np.trapezoid(Fh * t, np.log(t)) + Fh[-1] * t[-1])

def ksd_imq(x, c=1.0, beta=-0.5):
    """IMQ KSD U , q = N(0,1), s_q(x) = -x."""
    sq = -x
    d = x[:, None] - x[None, :]
    base = c**2 + d**2
    k = base**beta
    dkx = 2 * beta * d * base**(beta - 1)            # d/dx k(x,y)
    dky = -dkx
    dkxy = -2 * beta * base**(beta - 1) - 4 * beta * (beta - 1) * d**2 * base**(beta - 2)
    u = sq[:, None] * sq[None, :] * k + sq[:, None] * dky + sq[None, :] * dkx + dkxy
    np.fill_diagonal(u, 0)
    n = len(x)
    return u.sum() / (n * (n - 1))

def stats_all(x, r):
    Fh = F_hat(x, SIG, r)
    return Fh, kl_from_Fhat(Fh, SIG), ksd_imq(x)

n = 500
B = 1000   # (q , n , )
R = 500   #

t0 = time.time()
null_F = np.empty((B, len(SIG))); null_kl = np.empty(B); null_ksd = np.empty(B)
for bi in range(B):
    x0 = rng.standard_normal(n)
    null_F[bi], null_kl[bi], null_ksd[bi] = stats_all(x0, rng)
mu0, sd0 = null_F.mean(0), null_F.std(0, ddof=1)
null_max = ((null_F - mu0) / sd0).max(1)
crit = dict(max=np.quantile(null_max, .95), kl=np.quantile(null_kl, .95), ksd=np.quantile(null_ksd, .95))
print("null done", time.time() - t0, crit, flush=True)

# : H0 , 5%
size = {"max": 0, "kl": 0, "ksd": 0}
for _ in range(R):
    x0 = rng.standard_normal(n)
    Fh, kl, ks = stats_all(x0, rng)
    size["max"] += ((Fh - mu0) / sd0).max() > crit["max"]
    size["kl"] += kl > crit["kl"]
    size["ksd"] += ks > crit["ksd"]
size = {k: v / R for k, v in size.items()}
print("size", size, flush=True)

res["E3_E4"] = dict(n=n, B=B, R=R, sigmas=SIG.tolist(), size=size,
                    null_mean_F=mu0.tolist(), null_sd_F=sd0.tolist(), alts={})
for name, A in ALTS.items():
    allF = np.empty((R, len(SIG))); rej = {"max": 0, "kl": 0, "ksd": 0}
    argmax_sig = []; klv = []
    for rr in range(R):
        x = A["rvs"](n, rng)
        Fh, kl, ks = stats_all(x, rng)
        allF[rr] = Fh; klv.append(kl)
        z = (Fh - mu0) / sd0
        rej["max"] += z.max() > crit["max"]
        rej["kl"] += kl > crit["kl"]
        rej["ksd"] += ks > crit["ksd"]
        argmax_sig.append(float(SIG[np.argmax(z)]))
    pv = A["pdf"](grid)
    F_true = np.array([exact_F(pv, qv, s**2) for s in SIG])
    kl_smooth_true = exact_KL(pv, qv, SIG[0]**2)
    vals, cnts = np.unique(argmax_sig, return_counts=True)
    res["E3_E4"]["alts"][name] = dict(
        power={k: v / R for k, v in rej.items()},
        F_true=F_true.tolist(), F_hat_mean=allF.mean(0).tolist(), F_hat_sd=allF.std(0, ddof=1).tolist(),
        # H0 mean ( )
        F_hat_debiased_mean=(allF.mean(0) - mu0).tolist(),
        KL_smoothed_true=kl_smooth_true, KL_hat_mean_debiased=float(np.mean(klv) - null_kl.mean()),
        most_signif_sigma={str(v): int(c) for v, c in zip(vals, cnts)})
    print(name, "power", {k: v / R for k, v in rej.items()},
          " ", dict(zip(vals.tolist(), cnts.tolist())), time.time() - t0, flush=True)

json.dump(res, open(f"{OUT}/i12_batch1_v2.json", "w"), ensure_ascii=False)
print("ALL DONE", flush=True)
