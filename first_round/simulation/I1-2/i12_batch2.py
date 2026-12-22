"""I1-2 : ( ), . 

 ( = sigma) : sigma < 0.5 , t5 . 
 : , sigma , 
 s_hat(y, sigma) = (D(y, sigma) - y) / sigma^2, 
F_hat(sigma) = mean_j (s_q - s_A)(s_q - s_B), y_j ( ). 
 : ( ). 
 ( , , KL), ( , )."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time, math
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, _HERE)
OUT = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 20
torch.set_num_threads(4)
from scipy import stats
from scipy.signal import fftconvolve

SIG = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
rng = np.random.default_rng(7)

def mix_pdf(x, w, m, s): return sum(wi * stats.norm.pdf(x, mi, si) for wi, mi, si in zip(w, m, s))
def mix_rvs(n, w, m, s, r):
    k = r.choice(len(w), size=n, p=w); return r.normal(np.array(m)[k], np.array(s)[k])
b = 0.8; sb = math.sqrt(1 - b**2); eps, sw = 0.05, 0.1; s_main = math.sqrt((1 - eps * sw**2) / (1 - eps))
nu = 5; tsc = math.sqrt((nu - 2) / nu)
ALTS = {
    "A0_null": (lambda x: stats.norm.pdf(x), lambda n, r: r.standard_normal(n)),
    "A2_bimodal": (lambda x: mix_pdf(x, [.5, .5], [-b, b], [sb, sb]), lambda n, r: mix_rvs(n, [.5, .5], [-b, b], [sb, sb], r)),
    "A3_t5_heavy": (lambda x: stats.t.pdf(x / tsc, nu) / tsc, lambda n, r: tsc * r.standard_t(nu, n)),
    "A4_narrow_spike": (lambda x: mix_pdf(x, [1 - eps, eps], [0, 0], [s_main, sw]), lambda n, r: mix_rvs(n, [1 - eps, eps], [0, 0], [s_main, sw], r)),
}
L, h = 60.0, 0.002
grid = np.arange(-L, L + h / 2, h)
def exact(pdf, t):
    pv = pdf(grid)
    if t > 0:
        sd = math.sqrt(t); kx = np.arange(-10 * sd, 10 * sd + h / 2, h)
        pv = fftconvolve(pv, stats.norm.pdf(kx, 0, sd) * h, mode="same")
    pv = np.maximum(pv, 1e-300); sp = np.gradient(np.log(pv), h); sq = -grid / (1 + t)
    m = pv > 1e-14
    F = float(np.sum((pv * (sq - sp) ** 2)[m]) * h)
    KL = float(np.sum((pv * (np.log(pv) - stats.norm.logpdf(grid, 0, math.sqrt(1 + t))))[m]) * h)
    return F, KL

class Den(nn.Module):
    def __init__(self, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1 + 16, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        g = torch.Generator().manual_seed(0); self.register_buffer("fr", torch.randn(8, generator=g) * 2)
    def forward(self, y, sig):
        cs = 1 / (sig**2 + 1); co = sig / torch.sqrt(sig**2 + 1); ci = 1 / torch.sqrt(sig**2 + 1)
        a = torch.log(sig)[:, None] * self.fr[None, :]
        Fo = self.net(torch.cat([y[:, None] * ci[:, None], torch.sin(a), torch.cos(a)], 1))[:, 0]
        return cs * y + co * Fo

def train(x, seed, steps=3000):
    torch.manual_seed(seed); X = torch.tensor(x, dtype=torch.float32)
    m = Den(); opt = torch.optim.Adam(m.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x0 = X[torch.randint(0, len(X), (512,))]
        sig = torch.exp(torch.empty(512).uniform_(math.log(0.02), math.log(5.0)))
        y = x0 + sig * torch.randn_like(x0)
        loss = (((sig**2 + 1) / sig**2) * (m(y, sig) - x0) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m

def score_net(m, y, s):
    with torch.no_grad():
        Y = torch.tensor(y, dtype=torch.float32); S = torch.full_like(Y, s)
        return ((m(Y, S) - Y) / s**2).numpy().astype(float)

def score_kde(y, x, s):
    d = y[:, None] - x[None, :]; lw = -0.5 * (d / s) ** 2
    w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    return -(w * d).sum(1) / s**2

def kl_int(F, sig):
    t = sig**2; return 0.5 * (np.trapezoid(F * t, np.log(t)) + F[-1] * t[-1])

res = {"sigmas": SIG.tolist(), "R": R, "alts": {}}
t0 = time.time()
for n in [500, 2000]:
    for name, (pdf, rvs) in ALTS.items():
        truth = [exact(pdf, s**2) for s in SIG]
        Ft = np.array([a for a, _ in truth]); KLs = truth[0][1]
        est = {"net": [], "kde": []}
        for rr in range(R):
            x = rvs(n, rng); perm = rng.permutation(n); A, B = x[perm[: n // 2]], x[perm[n // 2:]]
            mA, mB = train(A, 2 * rr), train(B, 2 * rr + 1)
            Fn, Fk = [], []
            for s in SIG:
                # n/2 ( : A, B , )
                xe = rvs(n // 2, rng); y = xe + s * rng.standard_normal(len(xe)); sq = -y / (1 + s**2)
                Fn.append(np.mean((sq - score_net(mA, y, s)) * (sq - score_net(mB, y, s))))
                Fk.append(np.mean((sq - score_kde(y, A, s)) * (sq - score_kde(y, B, s))))
            est["net"].append(Fn); est["kde"].append(Fk)
        out = {"F_true": Ft.tolist(), "KL_smoothed_true": KLs}
        for k, v in est.items():
            v = np.array(v)
            out[k] = dict(F_mean=v.mean(0).tolist(), F_sd=v.std(0, ddof=1).tolist(),
                          KL_mean=float(np.mean([kl_int(f, SIG) for f in v])),
                          KL_sd=float(np.std([kl_int(f, SIG) for f in v], ddof=1)))
        res["alts"][f"n{n}_{name}"] = out
        print(f"n={n} {name} t={time.time()-t0:.0f}s KL_true(sigma=0.05)={KLs:.4f} "
              f"net KL={out['net']['KL_mean']:.4f}±{out['net']['KL_sd']:.4f} kde KL={out['kde']['KL_mean']:.4f}±{out['kde']['KL_sd']:.4f}", flush=True)
        print("   F_true", np.round(Ft, 4).tolist(), flush=True)
        print("   net   ", np.round(out['net']['F_mean'], 4).tolist(), flush=True)
        print("   kde   ", np.round(out['kde']['F_mean'], 4).tolist(), flush=True)
        json.dump(res, open(f"{OUT}/i12_batch2.json", "w"), ensure_ascii=False)
print("ALL DONE", flush=True)
