""": , recomputed ."""
import json, glob, re, sys
import numpy as np
from scipy import stats

def load(prefix):
    F, K, A = [], [], []
    fs = sorted(f for f in glob.glob(f"blocks/{prefix}_*.json") if re.fullmatch(rf"blocks/{re.escape(prefix)}_\d+\.json", f))
    for f in fs:
        d = json.load(open(f)); F += d["F"]; K += d["KSD"]; A += d["AD"]
    return np.array(F), np.array(K), np.array(A), len(fs)

print("== ==")
cells = {"n1000": (1000, "alt_1000_n1000"), "main_n2000": (2000, "alt_2000_main_n2000"), "w_half_n2000": (2000, "alt_2000_w_half_n2000"),
         "w_double_n2000": (2000, "alt_2000_w_double_n2000"), "n4000": (4000, "alt_4000_n4000")}
ref = json.load(open("results/spike_confirm.json"))["cells"]
for c, (n, pre) in cells.items():
    F1, K1, A1, b1 = load(f"null1_{n}_-"); F2, K2, A2, b2 = load(f"null2_{n}_-"); Fs, Ks, As, bs = load(f"size_{n}_-"); F, K, A, nb = load(pre)
    mu, sd = F1.mean(0), F1.std(0, ddof=1); T = lambda X: ((X - mu) / sd).max(1)
    cT, cK, cA = np.quantile(T(F2), .95), np.quantile(K2, .95), np.quantile(A2, .95)
    rT, rK, rA = T(F) > cT, K > cK, A > cA
    a, b = int((rT & ~rK).sum()), int((rK & ~rT).sum())
    p = stats.binomtest(a, a + b, .5).pvalue
    arg = np.bincount(((F - mu) / sd).argmax(1)[rT], minlength=F.shape[1])
    out = dict(R=len(F), nulls=(len(F1), len(F2), len(Fs)), rej=(rT.mean(), rK.mean(), rA.mean()), only=(a, b), p=p,
               size=((T(Fs) > cT).mean(), (Ks > cK).mean(), (As > cA).mean()))
    r = ref[c]
    ok = (abs(r["reject"]["MS_avg5"] - rT.mean()) < 1e-12 and abs(r["reject"]["KSD"] - rK.mean()) < 1e-12 and abs(r["reject"]["AD"] - rA.mean()) < 1e-12
          and r["only_avg5_vs_KSD"] == a and r["only_KSD_vs_avg5"] == b and abs(r["size"]["MS_avg5"] - out["size"][0]) < 1e-12)
    a2, b2_ = int((rT & ~rA).sum()), int((rA & ~rT).sum())
    print(c, out, " AD only:", (a2, b2_), " ( sample):", arg.tolist(), " " if ok else "!! ")

print("== ==")
SIG = None
for name in ["ctrl_GARCH_t", "GJR_t", "GJR_skt", "GJR_AT", "EGARCH_t", "EGARCH_skt", "EGARCH_AT"]:
    fit = json.load(open(f"lev_blocks/fit_{name}.json")); agg = json.load(open(f"results/lev_agg_{name}.json"))
    recs = []
    for f in sorted(glob.glob(f"lev_blocks/{name}_b*.json")):
        recs += json.load(open(f))["recs"]
    ok = [r for r in recs if not r["failed"]]
    nF = np.array([r["F"] for r in ok]); mu, sd = nF.mean(0), nF.std(0, ddof=1); nmax = ((nF - mu) / sd).max(1)
    F0 = np.array(fit["obs5"][0]) if isinstance(fit["obs5"][0], list) else np.array(fit["obs5"])
    z = (F0 - mu) / sd; p = (1 + (nmax >= z.max()).sum()) / (len(ok) + 1)
    pk = [(1 + (nF[:, k] >= F0[k]).sum()) / (len(ok) + 1) for k in range(nF.shape[1])]
    same = abs(p - agg["p"]) < 1e-12 and np.allclose(pk, agg["p_by_sigma"])
    print(name, "B=", len(recs), "ok=", len(ok), "nll=", round(fit["par0"]["nll"], 3), "p=", round(float(p), 4), "argmax=", int(z.argmax()),
          "p_by_sigma=", [round(float(v), 3) for v in pk], "KL20=", {k: round(v, 4) for k, v in agg["KL20_med"].items()} , " " if same else "!! ")
