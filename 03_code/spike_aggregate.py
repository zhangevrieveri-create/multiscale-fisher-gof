import json, os, sys
import numpy as np
from scipy import stats
from spike_lib import *
def load(role, n, cell):
    F, K, A, nb = [], [], [], 0
    for j in CANON:
        if j[0] == role and j[1] == n and j[2] == cell:
            f = os.path.join(BLK, jid(j) + ".json")
            if os.path.exists(f):
                d = json.load(open(f)); F += d["F"]; K += d["KSD"]; A += d["AD"]; nb += 1
    return np.array(F), np.array(K), np.array(A), nb
res = dict(seed="SeedSequence(2026122019)", M=M, eps=EPS, sw0=SW0, cells={}); complete = True
for n in (1000, 2000, 4000):
    F1, K1, A1, b1 = load("null1", n, "-"); F2, K2, A2, b2 = load("null2", n, "-"); Fs, Ks, As, bs = load("size", n, "-")
    if min(b1, b2, bs) < NREP // BS: complete = False
    if b1 == 0 or b2 == 0: continue
    mA, sA = F1.mean(0), F1.std(0, ddof=1); ms = lambda F: ((F - mA) / sA).max(1)
    crit = dict(MS_avg5=float(np.quantile(ms(F2), .95)), KSD=float(np.quantile(K2, .95)), AD=float(np.quantile(A2, .95)))
    sz = dict(R=len(Fs), **{k: float(np.mean(v > crit[k])) for k, v in [("MS_avg5", ms(Fs) if len(Fs) else []), ("KSD", Ks), ("AD", As)]}) if len(Fs) else None
    for cell, (nn, sw) in CELLS.items():
        if nn != n: continue
        F, K, A, nb = load("alt", n, cell)
        if nb < NREP // BS: complete = False
        if nb == 0: continue
        rej = dict(MS_avg5=ms(F) > crit["MS_avg5"], KSD=K > crit["KSD"], AD=A > crit["AD"])
        oa = int(np.sum(rej["MS_avg5"] & ~rej["KSD"])); ok = int(np.sum(rej["KSD"] & ~rej["MS_avg5"])); d = oa + ok
        oa_ad = int(np.sum(rej["MS_avg5"] & ~rej["AD"])); ok_ad = int(np.sum(rej["AD"] & ~rej["MS_avg5"]))
        res["cells"][cell] = dict(n=n, sw=sw, R=len(F), B_null1=len(F1), B_null2=len(F2), crit=crit, size=sz,
                                  reject={k: float(v.mean()) for k, v in rej.items()}, only_avg5_vs_KSD=oa, only_KSD_vs_avg5=ok,
                                  paired_p_vs_KSD=float(stats.binomtest(oa, d, .5).pvalue) if d else 1.0,
                                  only_avg5_vs_AD=oa_ad, only_AD_vs_avg5=ok_ad, paired_p_vs_AD=float(stats.binomtest(oa_ad, oa_ad + ok_ad, .5).pvalue) if oa_ad + ok_ad else 1.0)
res["complete"] = complete
json.dump(res, open("results/spike_confirm.json", "w"), ensure_ascii=False, indent=1)
fp = lambda p: f"{p:.3f}" if p >= 0.001 else f"{p:.2e}"
L = ["# : ( )", "", f" 1,000 , 1,000 , 1,000 : {' ' if complete else ' ( , R )'}。", "",
     "| | n | sd | R | mean | KSD | AD | mean | KSD | p( KSD) | mean /KSD/AD |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for c, v in res["cells"].items():
    s = v["size"]; sz = f"{s['MS_avg5']:.3f} / {s['KSD']:.3f} / {s['AD']:.3f}（R={s['R']}）" if s else "—"
    L.append(f"| {c} | {v['n']} | {v['sw']:g} | {v['R']} | {v['reject']['MS_avg5']:.3f} | {v['reject']['KSD']:.3f} | {v['reject']['AD']:.3f} | {v['only_avg5_vs_KSD']} | {v['only_KSD_vs_avg5']} | {fp(v['paired_p_vs_KSD'])} | {sz} |")
m = res["cells"].get("main_n2000")
if m:
    a, k, p = m["reject"]["MS_avg5"], m["reject"]["KSD"], m["paired_p_vs_KSD"]
    concl = " " if (a > k and p < 0.05) else (" , " if a > k else " ")
    L += ["", f" ( sw0, n = 2000, R = {m['R']}): mean {a:.3f}，KSD {k:.3f}, p = {fp(p)}. : **{concl}**。"]
open("results/spike_confirm_ .md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
