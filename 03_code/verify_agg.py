""": KSD(IMQ p ) T_S, stein_aggregate.py. 
 p (1 + #{null1 >= x}) / (N + 1)( ), . results/verify_agg.json."""
import json, glob, re, numpy as np
from scipy import stats
from verify_stein import ld
def K(name):
    k, nb = ld("stein_blocks", "K_" + name, ["KSDc"]); assert nb == 20, (name, nb); return k["KSDc"]
def S1(name):
    a, nb = ld("blocks", name, ["KSD"]); s, ns = ld("stein_blocks", "S_" + name, ["S"]); assert nb == ns == 20; return s["S"], a["KSD"]
def S2(name):
    g = ld("stein_blocks", "p2_" + name, ["KSD", "S"])[0]; return g["S"], g["KSD"]
def minp(ref, X):
    srt = np.sort(ref, axis=0); N = len(srt)
    p = np.stack([(1 + N - np.searchsorted(srt[:, c], X[:, c], side="left")) / (N + 1) for c in range(10)], 1)
    return p.min(1), p.argmin(1)
out = {}
def report(tag, names, part):
    get = S1 if part == 1 else S2; pre = "" if part == 1 else "p2_"
    (s1, k1), (s2, k2), (sz, kz), (sa, ka) = [get(n) for n in names]
    K1, K2, KZ, KA = [K(pre + n) for n in names]
    c1 = 6   # c = 1 7
    for a, b in ((K1, k1), (K2, k2), (KZ, kz), (KA, ka)): assert np.max(np.abs(a[:, c1] - b)) < 1e-9
    mu, sd = s1.mean(0), s1.std(0, ddof=1); T = lambda X: ((X - mu) / sd).max(1)
    cT = np.quantile(T(s2), .95); q = np.quantile(minp(K1, K2)[0], .05)
    rT = T(sa) > cT; mp, am = minp(K1, KA); rA = mp < q; rK = ka > np.quantile(k2, .95)
    x, y = int((rT & ~rA).sum()), int((rA & ~rT).sum()); p = stats.binomtest(x, x + y, .5).pvalue if x + y else 1.0
    size = float((minp(K1, KZ)[0] < q).mean())
    single = [(KA[:, c] > np.quantile(K2[:, c], .95)).mean() for c in range(10)]
    out[tag] = dict(T_S=float(rT.mean()), Agg=float(rA.mean()), KSD_c1=float(rK.mean()), only_TS=x, only_Agg=y, p=float(p), size_Agg=size,
                    Agg_argmin_width_among_rejected=np.bincount(am[rA], minlength=10).tolist(), single_width_power=[float(v) for v in single])
    print(f"{tag:20s} T_S {rT.mean():.3f} KSD {rA.mean():.3f}  KSD(c=1) {rK.mean():.3f} | T_S / {x}/{y} p={p:.1e} | {size:.3f} | " + " ".join(f"{v:.2f}" for v in single))
for tag, n, alt in [("spike n=1000", 1000, "alt_1000_n1000"), ("spike n=2000 main", 2000, "alt_2000_main_n2000"), ("spike w0.05 n=2000", 2000, "alt_2000_w_half_n2000"),
                    ("spike w0.2 n=2000", 2000, "alt_2000_w_double_n2000"), ("spike n=4000", 4000, "alt_4000_n4000")]:
    report(tag, [f"null1_{n}_-", f"null2_{n}_-", f"size_{n}_-", alt], 1)
for tag, alt in [("t5 n=500", "alt_500_t5"), ("skew n=500", "alt_500_skew"), ("bimodal n=500", "alt_500_bimodal")]:
    report(tag, ["null1_500_-", "null2_500_-", "size_500_-", alt], 2)
json.dump(out, open("results/verify_agg.json", "w"), indent=1)
