""": , stein_blocks/ blocks/ recomputed , ."""
import json, glob, re, numpy as np
from scipy import stats
def ld(dirn, prefix, keys):
    out = {k: [] for k in keys}
    fs = sorted(f for f in glob.glob(f"{dirn}/{prefix}_*.json") if re.fullmatch(rf"{re.escape(dirn)}/{re.escape(prefix)}_\d+\.json", f))
    for f in fs:
        d = json.load(open(f))
        for k in keys: out[k] += d[k]
    return {k: np.array(v) for k, v in out.items()}, len(fs)
def part1(n, alt):
    def get(name):
        a, nb = ld("blocks", name, ["F", "KSD", "AD"]); s, ns = ld("stein_blocks", "S_" + name, ["S"]); assert nb == ns, (name, nb, ns); a["S"] = s["S"]; return a
    return get(f"null1_{n}_-"), get(f"null2_{n}_-"), get(f"size_{n}_-"), get(alt)
def part2(alt):
    g = lambda name: ld("stein_blocks", "p2_" + name, ["F", "KSD", "AD", "S"])[0]
    return g("null1_500_-"), g("null2_500_-"), g("size_500_-"), g(alt)
def report(tag, n1, n2, sz, al):
    def T(key, X):
        mu, sd = n1[key].mean(0), n1[key].std(0, ddof=1); return ((X - mu) / sd).max(1)
    cS, cF, cK, cA = np.quantile(T("S", n2["S"]), .95), np.quantile(T("F", n2["F"]), .95), np.quantile(n2["KSD"], .95), np.quantile(n2["AD"], .95)
    rS, rF, rK, rA = T("S", al["S"]) > cS, T("F", al["F"]) > cF, al["KSD"] > cK, al["AD"] > cA
    def pair(a, b):
        x, y = int((a & ~b).sum()), int((b & ~a).sum()); return x, y, (stats.binomtest(x, x + y, .5).pvalue if x + y else 1.0)
    size = ((T("S", sz["S"]) > cS).mean(), (T("F", sz["F"]) > cF).mean(), (sz["KSD"] > cK).mean(), (sz["AD"] > cA).mean())
    swap = (T("S", n2["S"]) > np.quantile(T("S", sz["S"]), .95)).mean()
    mu, sd = n1["S"].mean(0), n1["S"].std(0, ddof=1); arg = np.bincount(((al["S"] - mu) / sd).argmax(1)[rS], minlength=10)
    print(f"{tag:22s} R={len(rS)} T_S {rS.mean():.3f} {rF.mean():.3f} KSD {rK.mean():.3f} AD {rA.mean():.3f} | KSD {pair(rS, rK)[:2]} p={pair(rS, rK)[2]:.1e} | {pair(rS, rF)[:2]} p={pair(rS, rF)[2]:.1e} | T_S {size[0]:.3f}( {swap:.3f}) {size[1]:.3f} KSD {size[2]:.3f} AD {size[3]:.3f} | {arg.tolist()}")
if __name__ == "__main__":
    for tag, n, alt in [(" n=1000", 1000, "alt_1000_n1000"), (" n=2000 ", 2000, "alt_2000_main_n2000"), (" 0.05 n=2000", 2000, "alt_2000_w_half_n2000"),
                        (" 0.2 n=2000", 2000, "alt_2000_w_double_n2000"), (" n=4000", 4000, "alt_4000_n4000")]:
        report(tag, *part1(n, alt))
    for tag, alt in [("t5 n=500", "alt_500_t5"), (" n=500", "alt_500_skew"), (" n=500", "alt_500_bimodal")]:
        report(tag, *part2(alt))
