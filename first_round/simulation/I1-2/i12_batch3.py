"""I1-2 : , 5 . 

 : 3000 , , n=2000 (KL ). 
 : 
- 10000 , 5 20000 , 1e-3( 3000 , EDM q , F , ); 10% , 500 ( sigma , 
 ), . 
- : A2 , A3 t5 , A4 , n=2000, 10 ( , ). 
- 5 : p = , 4 normal; q = N(0, I). , 
 . F KL 20 (p ). 
 : , , ."""
import json, sys, time, math, copy
import numpy as np, torch, torch.nn as nn
from scipy import stats
from scipy.signal import fftconvolve
torch.set_num_threads(2)
OUT = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 10
rng = np.random.default_rng(20261219 + 3)
SIG = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])

class Den(nn.Module):
    def __init__(self, d, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + 16, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, d))
        g = torch.Generator().manual_seed(0); self.register_buffer("fr", torch.randn(8, generator=g) * 2)
    def forward(self, y, sig):
        cs = 1 / (sig**2 + 1); co = sig / torch.sqrt(sig**2 + 1); ci = 1 / torch.sqrt(sig**2 + 1)
        a = torch.log(sig)[:, None] * self.fr[None, :]
        Fo = self.net(torch.cat([y * ci[:, None], torch.sin(a), torch.cos(a)], 1))
        return cs[:, None] * y + co[:, None] * Fo

def dsm_loss(m, x0, sig, z):
    y = x0 + sig[:, None] * z
    return ((((sig**2 + 1) / sig**2)[:, None]) * (m(y, sig) - x0) ** 2).mean()

def train(x, seed, steps=8000):
    torch.manual_seed(seed)
    X = torch.tensor(x, dtype=torch.float32)
    if X.ndim == 1: X = X[:, None]
    nv = max(len(X) // 10, 50); perm = torch.randperm(len(X)); Xv, Xt = X[perm[:nv]], X[perm[nv:]]
    g = torch.Generator().manual_seed(seed + 999)
    rep = 20
    Xv_r = Xv.repeat(rep, 1)
    sv = torch.exp(torch.empty(len(Xv_r)).uniform_(math.log(0.02), math.log(5.0), generator=g))
    zv = torch.randn(Xv_r.shape, generator=g)
    m = Den(X.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, best_state = float("inf"), None
    for it in range(steps):
        x0 = Xt[torch.randint(0, len(Xt), (512,))]
        sig = torch.exp(torch.empty(512).uniform_(math.log(0.02), math.log(5.0)))
        loss = dsm_loss(m, x0, sig, torch.randn_like(x0))
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if (it + 1) % 500 == 0:
            with torch.no_grad():
                vl = float(dsm_loss(m, Xv_r, sv, zv))
            if vl < best: best, best_state = vl, copy.deepcopy(m.state_dict())
    m.load_state_dict(best_state)
    return m

def score_net(m, y, s):
    with torch.no_grad():
        Y = torch.tensor(y, dtype=torch.float32)
        if Y.ndim == 1: Y = Y[:, None]
        S = torch.full((len(Y),), s)
        out = ((m(Y, S) - Y) / s**2).numpy().astype(float)
    return out[:, 0] if np.ndim(y) == 1 else out

def score_kde(y, x, s):
    Y = y if y.ndim == 2 else y[:, None]; Xx = x if x.ndim == 2 else x[:, None]
    d2 = ((Y[:, None, :] - Xx[None, :, :]) ** 2).sum(-1)
    lw = -0.5 * d2 / s**2
    w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    out = (w @ Xx - Y) / s**2
    return out[:, 0] if y.ndim == 1 else out

def kl_int(F, sig):
    t = sig**2; return 0.5 * (np.trapezoid(F * t, np.log(t)) + F[-1] * t[-1])

# ---------- ( ) ----------
def mix_rvs(n, w, m, s, r):
    k = r.choice(len(w), size=n, p=w); return r.normal(np.array(m)[k], np.array(s)[k])
def mix_pdf(x, w, m, s): return sum(wi * stats.norm.pdf(x, mi, si) for wi, mi, si in zip(w, m, s))
b = 0.8; sb = math.sqrt(1 - b**2); eps, sw = 0.05, 0.1; s_main = math.sqrt((1 - eps * sw**2) / (1 - eps))
nu = 5; tsc = math.sqrt((nu - 2) / nu)
ALTS1 = {
    "A2_bimodal": (lambda x: mix_pdf(x, [.5, .5], [-b, b], [sb, sb]), lambda n, r: mix_rvs(n, [.5, .5], [-b, b], [sb, sb], r)),
    "A3_t5_heavy": (lambda x: stats.t.pdf(x / tsc, nu) / tsc, lambda n, r: tsc * r.standard_t(nu, n)),
    "A4_narrow_spike": (lambda x: mix_pdf(x, [1 - eps, eps], [0, 0], [s_main, sw]), lambda n, r: mix_rvs(n, [1 - eps, eps], [0, 0], [s_main, sw], r)),
}
L, h = 60.0, 0.002; grid = np.arange(-L, L + h / 2, h)
def exact1(pdf, t):
    pv = pdf(grid)
    if t > 0:
        sd = math.sqrt(t); kx = np.arange(-10 * sd, 10 * sd + h / 2, h)
        pv = fftconvolve(pv, stats.norm.pdf(kx, 0, sd) * h, mode="same")
    pv = np.maximum(pv, 1e-300); sp = np.gradient(np.log(pv), h); sq = -grid / (1 + t); mk = pv > 1e-14
    return float(np.sum((pv * (sq - sp) ** 2)[mk]) * h), float(np.sum((pv * (np.log(pv) - stats.norm.logpdf(grid, 0, math.sqrt(1 + t))))[mk]) * h)

# ---------- 5 ----------
D5 = 5
def rvs5(n, r):
    x = r.standard_normal((n, D5)); x[:, 0] = mix_rvs(n, [.5, .5], [-b, b], [sb, sb], r); return x
def score_logp5(y, t):
    """p t ( , normal)."""
    v0 = sb**2 + t
    l1 = stats.norm.logpdf(y[:, 0], -b, math.sqrt(v0)); l2 = stats.norm.logpdf(y[:, 0], b, math.sqrt(v0))
    mx = np.maximum(l1, l2); w1 = np.exp(l1 - mx); w2 = np.exp(l2 - mx); den = w1 + w2
    s = -y / (1 + t)
    s[:, 0] = (w1 * (-(y[:, 0] + b) / v0) + w2 * (-(y[:, 0] - b) / v0)) / den
    logp = mx + np.log(0.5 * den) + stats.norm.logpdf(y[:, 1:], 0, math.sqrt(1 + t)).sum(1)
    return s, logp
def exact5(t, r, M=200000):
    y = rvs5(M, r) + math.sqrt(t) * r.standard_normal((M, D5))
    sp, lp = score_logp5(y, t); sq = -y / (1 + t)
    lq = stats.norm.logpdf(y, 0, math.sqrt(1 + t)).sum(1)
    return float(((sq - sp) ** 2).sum(1).mean()), float((lp - lq).mean())

def run(name, rvs, truth, n, dim, reps=None):
    reps = reps or R
    Ft = np.array([a for a, _ in truth]); KLs = truth[0][1]
    est = {"net": [], "kde": []}
    for rr in range(reps):
        x = rvs(n, rng); perm = rng.permutation(n); A, B = x[perm[: n // 2]], x[perm[n // 2:]]
        st = 10000 if dim == 1 else 20000
        mA, mB = train(A, 2 * rr, st), train(B, 2 * rr + 1, st)
        Fn, Fk = [], []
        for s in SIG:
            xe = rvs(n // 2, rng); y = xe + s * rng.standard_normal(xe.shape); sq = -y / (1 + s**2)
            prod = lambda a, c: np.mean((sq - a) * (sq - c)) if dim == 1 else np.mean(((sq - a) * (sq - c)).sum(1))
            Fn.append(prod(score_net(mA, y, s), score_net(mB, y, s)))
            Fk.append(prod(score_kde(y, A, s), score_kde(y, B, s)))
        est["net"].append(Fn); est["kde"].append(Fk)
        print(f"  {name} rep{rr}: net KL={kl_int(np.array(Fn), SIG):.4f} kde KL={kl_int(np.array(Fk), SIG):.4f} t={time.time()-t0:.0f}s", flush=True)
    out = {"F_true": Ft.tolist(), "KL_smoothed_true": KLs}
    for k, v in est.items():
        v = np.array(v); kls = [kl_int(f, SIG) for f in v]
        out[k] = dict(F_mean=v.mean(0).tolist(), F_sd=v.std(0, ddof=1).tolist(), KL_each=kls,
                      KL_mean=float(np.mean(kls)), KL_sd=float(np.std(kls, ddof=1)))
    print(f"{name}: KL_true={KLs:.4f} net={out['net']['KL_mean']:.4f}±{out['net']['KL_sd']:.4f} kde={out['kde']['KL_mean']:.4f}±{out['kde']['KL_sd']:.4f}", flush=True)
    print("   F_true", np.round(Ft, 4).tolist()); print("   net   ", np.round(out['net']['F_mean'], 4).tolist()); print("   kde   ", np.round(out['kde']['F_mean'], 4).tolist(), flush=True)
    return out

res = {"sigmas": SIG.tolist(), "R": R, "alts": {}}
t0 = time.time()
r5 = np.random.default_rng(5)
truth5 = [exact5(s**2, r5) for s in SIG]
print("5D truth", [round(a, 4) for a, _ in truth5], "KL(0.05)", round(truth5[0][1], 4), flush=True)
res["alts"]["d5_n2000_axis1_bimodal"] = run("d5_n2000_axis1_bimodal", rvs5, truth5, 2000, 5, reps=4)  # 5 , 4
json.dump(res, open(f"{OUT}/i12_batch3.json", "w"), ensure_ascii=False)
for name, (pdf, rvs) in ALTS1.items():
    res["alts"][f"d1_n2000_{name}"] = run(f"d1_n2000_{name}", rvs, [exact1(pdf, s**2) for s in SIG], 2000, 1)
    json.dump(res, open(f"{OUT}/i12_batch3.json", "w"), ensure_ascii=False)
print("ALL DONE", flush=True)
