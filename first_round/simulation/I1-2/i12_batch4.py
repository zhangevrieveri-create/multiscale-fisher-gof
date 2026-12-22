"""I1-2 : , ( 12-19 ). 

 , : (1) t5 KL ; (2) ; (3) q, 0. 
 : 
 ( d_j = (s_q - s_A)(s_q - s_B) ): 
 mean mean( )
 mom ( 10 , mean, )
 : 
 net1 ( )
 bag3 ( , ), 
 kde ( )
 : y q_sigma |y|/sqrt(1+sigma^2) centre(<1), shoulders(1~2), tails(>2), 
 F , , tail_misfit . 
 : , n = 2000, A2 , A3 t5 , A4 , 6 ; 8000 , ."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time, math
import numpy as np, torch
torch.set_num_threads(4)
OUT = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 6
src = open(_os.path.join(_HERE, "i12_batch3.py")).read(); src = src[:src.index('res = {"sigmas"')]
sys.argv = [sys.argv[0], OUT]
ns = {}; exec(compile(src, "i12_batch3_lib", "exec"), ns)
SIG, train, score_net, score_kde, kl_int, exact1, ALTS1 = (ns[k] for k in ["SIG", "train", "score_net", "score_kde", "kl_int", "exact1", "ALTS1"])
from scipy import stats
from scipy.signal import fftconvolve
rng = np.random.default_rng(20261219 + 4)
BINS = [(0, 1), (1, 2), (2, np.inf)]
BIN_NAMES = ["centre", "shoulders", "tails"]

def mom(d, K=10):
    blocks = np.array_split(rng.permutation(d), K)
    return float(np.median([b.mean() for b in blocks]))

def binned(d, y, s):
    z = np.abs(y) / math.sqrt(1 + s**2)
    return [float(np.sum(d[(z >= a) & (z < b)]) / len(d)) for a, b in BINS]

L, h = 60.0, 0.002; grid = np.arange(-L, L + h / 2, h)
def exact_binned(pdf, t):
    pv = pdf(grid)
    if t > 0:
        sd = math.sqrt(t); kx = np.arange(-10 * sd, 10 * sd + h / 2, h)
        pv = fftconvolve(pv, stats.norm.pdf(kx, 0, sd) * h, mode="same")
    pv = np.maximum(pv, 1e-300); sp = np.gradient(np.log(pv), h); sq = -grid / (1 + t)
    integ = pv * (sq - sp) ** 2; integ[pv < 1e-14] = 0
    z = np.abs(grid) / math.sqrt(1 + t)
    return [float(np.sum(integ[(z >= a) & (z < b)]) * h) for a, b in BINS]

def train_bag(x, seed):
    nets = [train(x, seed, 8000)]
    for j in (1, 2):
        xb = x[np.random.default_rng(seed * 10 + j).integers(0, len(x), len(x))]
        nets.append(train(xb, seed * 10 + j, 8000))
    return nets

res = {"sigmas": SIG.tolist(), "R": R, "bins": BIN_NAMES, "alts": {}}
t0 = time.time()
n = 2000
for name, (pdf, rvs) in ALTS1.items():
    truth = [exact1(pdf, s**2) for s in SIG]
    Ft = np.array([a for a, _ in truth]); KLs = truth[0][1]
    Fbin_t = np.array([exact_binned(pdf, s**2) for s in SIG])
    est = {f"{src}_{agg}": [] for src in ["net1", "bag3", "kde"] for agg in ["mean", "mom"]}
    binned_est = {"bag3": [], "kde": []}
    for rr in range(R):
        x = rvs(n, rng); perm = rng.permutation(n); A, B = x[perm[: n // 2]], x[perm[n // 2:]]
        NA, NB = train_bag(A, 2 * rr + 1), train_bag(B, 2 * rr + 2)
        cur = {k: [] for k in est}; cb = {k: [] for k in binned_est}
        for s in SIG:
            xe = rvs(n // 2, rng); y = xe + s * rng.standard_normal(len(xe)); sq = -y / (1 + s**2)
            sA = [score_net(m, y, s) for m in NA]; sB = [score_net(m, y, s) for m in NB]
            D = {"net1": (sq - sA[0]) * (sq - sB[0]),
                 "bag3": (sq - np.median(sA, 0)) * (sq - np.median(sB, 0)),
                 "kde": (sq - score_kde(y, A, s)) * (sq - score_kde(y, B, s))}
            for src, d in D.items():
                cur[f"{src}_mean"].append(float(d.mean())); cur[f"{src}_mom"].append(mom(d))
            cb["bag3"].append(binned(D["bag3"], y, s)); cb["kde"].append(binned(D["kde"], y, s))
        for k in est: est[k].append(cur[k])
        for k in binned_est: binned_est[k].append(cb[k])
        print(f"  {name} rep{rr}: " + " ".join(f"{k}={kl_int(np.array(v), SIG):.4f}" for k, v in cur.items()) + f" t={time.time()-t0:.0f}s", flush=True)
    out = {"F_true": Ft.tolist(), "KL_smoothed_true": KLs, "F_binned_true": Fbin_t.tolist()}
    for k, v in est.items():
        v = np.array(v); kls = [kl_int(f, SIG) for f in v]
        out[k] = dict(F_mean=v.mean(0).tolist(), KL_each=kls, KL_mean=float(np.mean(kls)), KL_sd=float(np.std(kls, ddof=1)))
    for k, v in binned_est.items():
        v = np.array(v)  # (R, nsig, 3)
        out[f"binned_{k}"] = v.mean(0).tolist()
        out[f"binned_{k}_KL"] = [float(np.mean([kl_int(v[r, :, j], SIG) for r in range(R)])) for j in range(3)]
    out["binned_true_KL"] = [float(kl_int(Fbin_t[:, j], SIG)) for j in range(3)]
    res["alts"][name] = out
    print(f"{name}: KL_true={KLs:.4f} | " + " | ".join(f"{k} {out[k]['KL_mean']:.4f}±{out[k]['KL_sd']:.4f}" for k in est), flush=True)
    print(f" KL(centre/shoulders/tails)truth {np.round(out['binned_true_KL'],4).tolist()} bag3 {np.round(out['binned_bag3_KL'],4).tolist()} kde {np.round(out['binned_kde_KL'],4).tolist()}", flush=True)
    json.dump(res, open(f"{OUT}/i12_batch4.json", "w"), ensure_ascii=False)
print("ALL DONE", flush=True)
