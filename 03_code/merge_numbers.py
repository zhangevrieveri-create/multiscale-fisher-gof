"""T_S : results/stein_confirm.json results/steinapp.json. 
 04_draft/tables/tab_stein.tex( ), results/merge_facts.json ; 
 (application.tex tab:factors, tab:leverage) p T_S p , p ≤ 0.05 . 
 : python merge_numbers.py [--write-app] , application.tex."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); DR = os.path.join(HERE, "..", "04_draft")
SIG = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
S = json.load(open(os.path.join(HERE, "results", "stein_confirm.json"))); A = json.load(open(os.path.join(HERE, "results", "steinapp.json")))
facts = {}
pc = lambda v: f"{100 * v:.1f}"
def fp(p):
    if p < 1e-3:
        e = int(f"{p:.0e}".split("e")[1]); m = f"{p:.0e}".split("e")[0]; return f"${m}\\times10^{{{e}}}$"
    return f"{p:.3f}"
# ---------- ----------
rows = [("Spike, s.d.\\ 0.10", "1{,}000", S["part1"]["n1000"]), ("", "2{,}000", S["part1"]["main_n2000"]), ("", "4{,}000", S["part1"]["n4000"]),
        ("Spike, s.d.\\ 0.05", "2{,}000", S["part1"]["w_half_n2000"]), ("Spike, s.d.\\ 0.20", "2{,}000", S["part1"]["w_double_n2000"]),
        ("Heavy tails ($t_5$)", "500", S["part2"]["t5"]), ("Skewed", "500", S["part2"]["skew"]), ("Bimodal", "500", S["part2"]["bimodal"])]
L = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
     r"Alternative & $n$ & $T_S$ & Aggr. & KSD & Spectrum & Anderson-- & Against & Against\\",
     r" & & & KSD & $c=1$ & statistic & Darling & KSD & aggr.\ KSD\\", r"\midrule"]
for lab, n, v in rows:
    r = v["reject"]; pk = v["paired"]["KSD"]; pa = v["paired"]["Agg"]
    L.append(f"{lab} & {n} & {pc(r['T_S'])} & {pc(r['Agg'])} & {pc(r['KSD'])} & {pc(r['Spec'])} & {pc(r['AD'])} & {pk['only_TS']} / {pk['only_other']} & {pa['only_TS']} / {pa['only_other']}\\\\")
L.append(r"\addlinespace")
for n, v in (("500", S["part2"]["t5"]), ("1{,}000", S["part1"]["n1000"]), ("2{,}000", S["part1"]["main_n2000"]), ("4{,}000", S["part1"]["n4000"])):
    z = v["size"]; L.append(f"{'Null' if n == '500' else ''} & {n} & {pc(z['T_S'])} & {pc(z['Agg'])} & {pc(z['KSD'])} & {pc(z['Spec'])} & {pc(z['AD'])} & & \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(DR, "tables", "tab_stein.tex"), "w").write("\n".join(L) + "\n") if os.path.isdir(os.path.join(DR, "tables")) else None
print("\n".join(L))
facts["sim"] = {k: dict(reject=v["reject"], paired=v["paired"], size=v["size"], size_swapped=v["size_swapped"], argmax=v["argmax_sigma_among_rejected"], reject_by_sigma=v["reject_by_sigma"])
                for k, v in list(S["part1"].items()) + list(S["part2"].items())}
print("\n== (T_S sample )==")
for k, v in facts["sim"].items():
    am = v["argmax"]; tot = sum(am); top = sorted(range(10), key=lambda i: -am[i])[:2]
    print(f"{k:16s} " + ", ".join(f"σ={SIG[i]} {100*am[i]/tot:.0f}%" for i in top) + f" | KSD p={v['paired']['KSD']['p']:.1e} Agg p={v['paired']['Agg']['p']:.1e} Spec {v['paired']['Spec']['only_TS']}/{v['paired']['Spec']['only_other']} p={v['paired']['Spec']['p']:.1e}")
# ---------- ----------
def rng(m):
    ps = A[m]["all"]["p_by_sigma"]; idx = [i for i, p in enumerate(ps) if p <= 0.05]
    if not idx: return "", idx
    contiguous = idx == list(range(idx[0], idx[-1] + 1))
    f = lambda s: f"{s:g}"
    txt = (f(SIG[idx[0]]) if len(idx) == 1 else f"{f(SIG[idx[0]])}--{f(SIG[idx[-1]])}") if contiguous else ", ".join(f(SIG[i]) for i in idx)
    return txt, idx
def pfmt(p): return f"{p:.3f}" if p < 0.0995 else f"{p:.2f}"
print("\n== ==")
facts["app"] = {}
for m, v in A.items():
    r, idx = rng(m); p = v["all"]["p"]; facts["app"][m] = dict(p=p, p_fmt=pfmt(p), sigma_star=v["all"]["sigma_star"], range=r, p_by_sigma=v["all"]["p_by_sigma"], fisher_p=v["fisher"]["p"], nll=v["nll"],
                                                                failed=v["n_failed"], unconverged=v["n_unconverged_kept"], retry=v["n_retry"], B=v["all"]["B_used"], p_conv=v["conv_only"]["p"])
    print(f"{m:14s} NLL {v['nll']:.1f} p={pfmt(p)} ( {pfmt(v['conv_only']['p'])}) σ*={v['all']['sigma_star']} ≤0.05: [{r}] | p: " + " ".join(f"{q:.3f}" for q in v["all"]["p_by_sigma"]) + f" | Fisher p={v['fisher']['p']:.3f}")
json.dump(facts, open(os.path.join(HERE, "results", "merge_facts.json"), "w"), indent=1)
ORDER = dict(factors=["Mkt-RF_normal", "Mkt-RF_t", "Mkt-RF_skt", "Mkt-RF_AT", "SMB_normal", "SMB_t", "SMB_skt", "SMB_AT", "HML_normal", "HML_t", "HML_skt", "HML_AT"],
             leverage=["ctrl_GARCH_t", "GJR_t", "GJR_skt", "GJR_AT", "EGARCH_t", "EGARCH_skt", "EGARCH_AT", "GJR_TGT", "EGARCH_TGT", "GJR_TGT_AR1"])
if "--write-app" in sys.argv:
    p = os.path.join(DR, "sections", "application.tex"); s = open(p, encoding="utf8").read()
    for lab, order in ORDER.items():
        a = s.index("\\label{tab:" + lab + "}"); b = s.index("\\bottomrule", a); block = s[a:b]; lines = block.split("\n"); k = 0
        for i, ln in enumerate(lines):
            cells = ln.split("&")
            if len(cells) != 8 or not ln.rstrip().endswith("\\\\") or "NLL" in ln: continue
            m = order[k]; k += 1; f = facts["app"][m]
            assert abs(float(cells[2]) - f["nll"]) < 0.06, (m, cells[2], f["nll"])
            cells[3] = f" {f['p_fmt']} "; cells[7] = f" {f['range'] if f['p'] <= 0.05 else ''}\\\\"
            lines[i] = "&".join(cells)
        assert k == len(order), (lab, k)
        s = s[:a] + "\n".join(lines) + s[b:]
    open(p, "w", encoding="utf8").write(s); print("application.tex new")
