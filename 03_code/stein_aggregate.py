""": blocks/( , KSD, AD) stein_blocks/(Stein, KSD ) , results/stein_confirm.json _ .md. ."""
import json, os, sys
import numpy as np
from scipy import stats
import spike_lib as SL
from stein_worker import CANON2, jid2, CS, OUT
SIGMA = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
def rd(f):
    return json.load(open(f)) if os.path.exists(f) else None

def load1(role, n, cell):
    F, K, A, S, KC = [], [], [], [], []; nb = nbs = nbk = 0
    for j in SL.CANON:
        if (j[0], j[1], j[2]) != (role, n, cell): continue
        b = rd(os.path.join(SL.BLK, SL.jid(j) + ".json")); s = rd(os.path.join(OUT, "S_" + SL.jid(j) + ".json")); k = rd(os.path.join(OUT, "K_" + SL.jid(j) + ".json"))
        if b is None: continue
        nb += 1
        if s is not None:
            nbs += 1; F += b["F"]; K += b["KSD"]; A += b["AD"]; S += s["S"]
            if k is not None: nbk += 1; KC += k["KSDc"]
            else: KC += [[np.nan] * 10] * len(b["KSD"])
    return dict(F=np.array(F), K=np.array(K), A=np.array(A), S=np.array(S), KC=np.array(KC).reshape(-1, 10), nbS=nbs, nbK=nbk)

def load2(role, cell):
    F, K, A, S, KC = [], [], [], [], []; nb = 0
    for j in CANON2:
        if (j[0], j[2]) != (role, cell): continue
        d = rd(os.path.join(OUT, jid2(j) + ".json"))
        if d is None: continue
        nb += 1; F += d["F"]; K += d["KSD"]; A += d["AD"]; S += d["S"]
        k = rd(os.path.join(OUT, "K_" + jid2(j) + ".json"))   # KSD duet ( p2 KSDc )
        if k is not None: KC += k["KSDc"]
        else: KC += [[np.nan] * 10] * len(d["KSD"])
    return dict(F=np.array(F), K=np.array(K), A=np.array(A), S=np.array(S), KC=np.array(KC).reshape(-1, 10), nbS=nb, nbK=nb)

def stats_all(N1, N2, X, with_agg):
    """sample X : dict -> ( ), N1/N2 ."""
    def fit(N1):
        mS, sS = N1["S"].mean(0), N1["S"].std(0, ddof=1); mF, sF = N1["F"].mean(0), N1["F"].std(0, ddof=1)
        srt = np.sort(N1["KC"], axis=0) if with_agg else None
        return mS, sS, mF, sF, srt
    P = fit(N1)
    def ev(X):
        mS, sS, mF, sF, srt = P; zS = (X["S"] - mS) / sS
        out = {"T_S": zS.max(1), "Spec": ((X["F"] - mF) / sF).max(1), "KSD": X["K"], "AD": X["A"]}
        if with_agg:
            N = srt.shape[0]; pr = (np.arange(N) + 0.5) / N
            pv = np.stack([1 - np.interp(X["KC"][:, c], srt[:, c], pr) for c in range(10)], 1)
            out["Agg"] = -pv.min(1)
        out["_zS"] = zS; out["_pv"] = None
        return out
    return ev

def analyse(N1, N2, SZ, ALT):
    with_agg = all(np.isfinite(D["KC"]).all() and len(D["KC"]) > 0 for D in (N1, N2, SZ)) and (ALT is None or np.isfinite(ALT["KC"]).all())
    ev = stats_all(N1, N2, None, with_agg); e2 = ev(N2); es = ev(SZ)
    crit = {k: float(np.quantile(v, .95)) for k, v in e2.items() if not k.startswith("_")}
    res = dict(agg=bool(with_agg), size={k: float((es[k] > crit[k]).mean()) for k in crit}, R_size=len(SZ["S"]), crit=crit)
    # :
    cs_ = np.quantile(e2["_zS"], .95, axis=0)
    res["size_by_sigma"] = (es["_zS"] > cs_).mean(0).tolist()
    #
    evb = stats_all(N2, N1, None, with_agg); e1b = evb(N1); esb = evb(SZ); critb = {k: float(np.quantile(v, .95)) for k, v in e1b.items() if not k.startswith("_")}
    res["size_swapped"] = {k: float((esb[k] > critb[k]).mean()) for k in critb}
    if ALT is not None:
        ea = ev(ALT); rej = {k: ea[k] > crit[k] for k in crit}
        res["R"] = len(ALT["S"]); res["reject"] = {k: float(v.mean()) for k, v in rej.items()}
        res["paired"] = {}
        for k in crit:
            if k == "T_S": continue
            a = int((rej["T_S"] & ~rej[k]).sum()); b = int((rej[k] & ~rej["T_S"]).sum())
            res["paired"][k] = dict(only_TS=a, only_other=b, p=float(stats.binomtest(a, a + b, .5).pvalue) if a + b else 1.0)
        res["argmax_sigma_among_rejected"] = np.bincount(ea["_zS"].argmax(1)[rej["T_S"]], minlength=10).tolist()
        res["reject_by_sigma"] = (ea["_zS"] > cs_).mean(0).tolist()
        # ( )
        eab = evb(ALT); res["reject_swapped"] = {k: float((eab[k] > critb[k]).mean()) for k in critb}
    return res

def main():
    out = dict(part1={}, part2={}); 
    for n in (1000, 2000, 4000):
        N1, N2, SZ = load1("null1", n, "-"), load1("null2", n, "-"), load1("size", n, "-")
        for cell, (nn, sw) in SL.CELLS.items():
            if nn != n: continue
            ALT = load1("alt", n, cell)
            if min(N1["nbS"], N2["nbS"], SZ["nbS"], ALT["nbS"]) == 0: continue
            r = analyse(N1, N2, SZ, ALT); r.update(n=n, sw=sw, blocks=dict(null1=N1["nbS"], null2=N2["nbS"], size=SZ["nbS"], alt=ALT["nbS"]), blocks_K=dict(null1=N1["nbK"], null2=N2["nbK"], size=SZ["nbK"], alt=ALT["nbK"]))
            out["part1"][cell] = r
    N1, N2, SZ = load2("null1", "-"), load2("null2", "-"), load2("size", "-")
    for cell in ("t5", "skew", "bimodal"):
        ALT = load2("alt", cell)
        if min(N1["nbS"], N2["nbS"], SZ["nbS"], ALT["nbS"]) == 0: continue
        r = analyse(N1, N2, SZ, ALT); r.update(n=500, blocks=dict(null1=N1["nbS"], null2=N2["nbS"], size=SZ["nbS"], alt=ALT["nbS"])); out["part2"][cell] = r
    #
    chk = []
    for j in SL.CANON:
        for pre in ("S_", "K_"):
            d = rd(os.path.join(OUT, pre + SL.jid(j) + ".json"))
            if d: chk.append((pre, d["ok"], d.get("max_dKSD", d.get("max_dKSD_c1")), d["max_dAD"]))
    out["restore"] = dict(blocks_checked=len(chk), all_ok=all(c[1] for c in chk) if chk else None, max_dKSD=max([c[2] for c in chk], default=None), max_dAD=max([c[3] for c in chk], default=None),
                          S_blocks=sum(c[0] == "S_" for c in chk), K_blocks=sum(c[0] == "K_" for c in chk))
    json.dump(out, open("results/stein_confirm.json", "w"), ensure_ascii=False, indent=1)
    write_md(out)

fp = lambda p: f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"
def write_md(out):
    L = ["# ( Stein ) ", "", "( stein_aggregate.py ; 02_plan/ _Stein _ _2026-12-20.md. )", ""]
    rs = out["restore"]; L += [f" : {rs['blocks_checked']} (S_ {rs['S_blocks']}, K_ {rs['K_blocks']}), = {rs['all_ok']}, KSD {rs['max_dKSD']}, AD {rs['max_dAD']}。", ""]
    names = [("T_S", "T_S"), ("Spec", " "), ("KSD", "KSD(c=1)"), ("AD", "AD"), ("Agg", " KSD")]
    for part, title in (("part1", " : "), ("part2", " : n = 500 ")):
        if not out[part]: continue
        L += [f"## {title}", "", " ( ; R )", "", "| | n | R | " + " | ".join(n for _, n in names) + " |", "|---|---|---|" + "---|" * len(names)]
        for c, v in out[part].items():
            L.append(f"| {c} | {v['n']} | {v['R']} | " + " | ".join(f"{v['reject'][k]:.3f}" if k in v["reject"] else " duet " for k, _ in names) + " |")
        L += ["", "T_S ( T_S / ; p)", "", "| | " + " | ".join(f" {n}" for k, n in names[1:]) + " |", "|---|" + "---|" * 4]
        for c, v in out[part].items():
            L.append(f"| {c} | " + " | ".join((f"{v['paired'][k]['only_TS']} / {v['paired'][k]['only_other']}（p={fp(v['paired'][k]['p'])}）" if k in v["paired"] else " duet ") for k, _ in names[1:]) + " |")
        L += ["", " ( ; )", "", "| | " + " | ".join(n for _, n in names) + " |", "|---|" + "---|" * len(names)]
        for c, v in out[part].items():
            L.append(f"| {c} | " + " | ".join((f"{v['size'][k]:.3f}（{v['size_swapped'][k]:.3f}）" if k in v["size"] else " duet ") for k, _ in names) + " |")
        L += ["", "T_S sample (σ = " + ", ".join(map(str, SIGMA)) + ") ", ""]
        for c, v in out[part].items():
            L.append(f"- {c}: {v['argmax_sigma_among_rejected']}; " + ", ".join(f"{x:.2f}" for x in v["reject_by_sigma"]))
        L.append("")
    p1 = out["part1"]
    if p1:
        L += ["## ( )", ""]
        m = p1.get("main_n2000")
        if m:
            d = m["paired"]["KSD"]; L.append(f"- (n = 2000, 0.1, R = {m['R']}）：T_S {m['reject']['T_S']:.3f}，KSD(c=1) {m['reject']['KSD']:.3f}; T_S {d['only_TS']}, KSD {d['only_other']}, p = {fp(d['p'])}。")
        if len(p1) == 5:
            c1 = all(v["reject"]["T_S"] >= v["reject"]["Spec"] for v in p1.values())
            w = p1["w_double_n2000"]; c2 = w["reject"]["T_S"] > w["reject"]["KSD"]
            L += [f"- ( T_S ): {' ' if c1 else ' '}. T_S / : " + "；".join(f"{c} {v['reject']['T_S']:.3f} / {v['reject']['Spec']:.3f}" for c, v in p1.items()) + "。",
                  f"- ( w_double_n2000, 0.2, T_S KSD(c=1)): {' ' if c2 else ' '}（T_S {w['reject']['T_S']:.3f} KSD {w['reject']['KSD']:.3f}, p = {fp(w['paired']['KSD']['p'])}）。",
                  f"- : {' , ( T_S, Fisher )' if (c1 and c2) else ' , , KSD KSD'}。"]
        else:
            L.append("- , , . ")
        if all("Agg" in v["reject"] for v in p1.values()):
            L.append("- KSD: " + "；".join(f"{c} T_S {v['reject']['T_S']:.3f} Agg {v['reject']['Agg']:.3f}（{v['paired']['Agg']['only_TS']}/{v['paired']['Agg']['only_other']}，p={fp(v['paired']['Agg']['p'])}）" for c, v in p1.items()))
    if p1 and not all("Agg" in v["reject"] for v in p1.values()): L.append("- KSD: duet ( stein_blocks/ stein_aggregate.py ). ")
    open("results/stein_confirm_ .md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
if __name__ == "__main__": main()
