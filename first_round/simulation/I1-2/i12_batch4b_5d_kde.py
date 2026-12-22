"""I1-2 : 5 + ( , ). 
 5 , mean KL 19(truth 0.038), 0. ."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, math, numpy as np
src = open(_os.path.join(_HERE, "i12_batch3.py")).read(); src = src[:src.index('res = {"sigmas"')]
OUT = sys.argv[1]; sys.argv = [sys.argv[0], OUT]
ns = {}; exec(compile(src, "lib", "exec"), ns)
SIG, score_kde, kl_int, rvs5, exact5 = ns["SIG"], ns["score_kde"], ns["kl_int"], ns["rvs5"], ns["exact5"]
rng = np.random.default_rng(55)
def mom(d, K=10):
    return float(np.median([b.mean() for b in np.array_split(rng.permutation(d), K)]))
truth = [exact5(s**2, np.random.default_rng(5)) for s in SIG]
out = {"F_true": [a for a, _ in truth], "KL_true": truth[0][1], "reps": []}
for n in [2000, 8000]:
    for rr in range(6):
        x = rvs5(n, rng); perm = rng.permutation(n); A, B = x[perm[: n // 2]], x[perm[n // 2:]]
        Fm, Fo = [], []
        for s in SIG:
            xe = rvs5(min(n // 2, 2000), rng); y = xe + s * rng.standard_normal(xe.shape); sq = -y / (1 + s**2)
            d = ((sq - score_kde(y, A, s)) * (sq - score_kde(y, B, s))).sum(1)
            Fm.append(d.mean()); Fo.append(mom(d))
        r = dict(n=n, KL_mean=kl_int(np.array(Fm), SIG), KL_mom=kl_int(np.array(Fo), SIG), F_mom=Fo)
        out["reps"].append(r); print(n, rr, round(r["KL_mean"], 4), round(r["KL_mom"], 4), np.round(Fo, 4).tolist(), flush=True)
print("KL_true", round(out["KL_true"], 4), "F_true", np.round(out["F_true"], 4).tolist())
json.dump(out, open(f"{OUT}/i12_batch4b_5d_kde.json", "w"), ensure_ascii=False)
print("ALL DONE")
