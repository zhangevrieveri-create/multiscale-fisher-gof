import json, os, numpy as np
R = "results/"; names = ["ctrl_GARCH_t", "GJR_t", "GJR_skt", "GJR_AT", "EGARCH_t", "EGARCH_skt", "EGARCH_AT"]
lab = {"ctrl_GARCH_t": "GARCH(1,1) + t (control)", "GJR_t": "GJR + t", "GJR_skt": "GJR + skewed t", "GJR_AT": "GJR + two-piece t (main endpoint)", "EGARCH_t": "EGARCH + t", "EGARCH_skt": "EGARCH + skewed t", "EGARCH_AT": "EGARCH + two-piece t"}
SIG = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
A = {n: json.load(open(R + f"lev_agg_{n}.json")) for n in names if os.path.exists(R + f"lev_agg_{n}.json")}
def keypar(a):
    p = a["params"]; s = f"α={p['alpha']:.3f}, β={p['beta']:.3f}"
    if p.get("lev_gamma") is not None: s += f", γ={p['lev_gamma']:.3f}"
    if p.get("nuL") is not None: s += f", ν ={p['nuL']:.2f}, ν ={p['nuR']:.2f}, ={p['p_left']:.3f}"
    elif p.get("gamma") is not None: s += f", ν={p['nu']:.2f}, ={p['gamma']:.3f}"
    else: s += f", ν={p['nu']:.2f}"
    return s
L = ["# : ( )", "", " Mkt-RF 2006-11-01 2026-10-30, n = 5030; 5 mean; B = 200( ). KL 20 median(emp_i12_final.py ; centre , tails median). ", "",
     "| | | | p | KL | centre | tails | σ | / / |", "|---|---|---|---|---|---|---|---|---|"]
for n in names:
    if n not in A: L.append(f"| {lab[n]} | ( ) | | | | | | | |"); continue
    a = A[n]; k = a["KL20_med"]
    pc = "" if a["p_converged_only"] is None or abs(a["p_converged_only"] - a["p"]) < 1e-12 else f"( sample {a['p_converged_only']:.3f}，{a['B_converged']} )"
    L.append(f"| {lab[n]} | {a['nll']:.2f} | {keypar(a)} | {a['p']:.4f}{pc} | {k['total']:.4f} | {k['center']:.4f} | {k['tail']:.4f} | {a['sigma_star']} | {a['n_failed']} / {a['n_maxiter_kept']} / {a['n_retry']}( {a['B_used']} ) |")
L += ["", "## ", ""]
chk = []
for n in names[1:]:
    if n in A:
        a = A[n]; ok = a["nll"] <= a["garch_nll_same_innov"] + 1e-6
        L.append(f"- {lab[n]}: {a['nll']:.2f}, new GARCH(1,1) {a['garch_nll_same_innov']:.2f}，{' ' if ok else ' '}。")
if "ctrl_GARCH_t" in A:
    c = A["ctrl_GARCH_t"]; L.append(f"- : GARCH+t {c['nll']:.3f}( 6851.5±0.5), p = {c['p']:.4f}，{c['B_used']} sample, {c['n_failed']}. duet p = 0.005. ")
L += ["", "## p( ; σ = " + ", ".join(map(str, SIG)) + "）", ""]
for n in names:
    if n in A: L.append(f"- {lab[n]}：" + ", ".join(f"{p:.3f}" for p in A[n]["p_by_sigma"]))
if "GJR_AT" in A:
    m = A["GJR_AT"]; verdict = " " if m["p"] > 0.05 else " ( p ≤ 0.05)"
    L += ["", "## ( : GJR + t)", "", f"p = {m['p']:.4f}. : **{verdict}**。"]
    if m["p"] <= 0.05:
        k = m["KL20_med"]; L.append(f" : σ = {m['sigma_star']}; KL centre {k['center']:.4f}，tails {k['tail']:.4f}( {k['total']:.4f}）。")
    others = [(lab[n], A[n]["p"]) for n in names[1:] if n in A and n != "GJR_AT"]
    L.append(" p: " + "；".join(f"{a} {b:.4f}" for a, b in others) + ". ( , . )")
else: L += ["", "( GJR + t . )"]
open(R + "leverage_mkt_ .md", "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(dict(models={n: A[n] for n in A}, labels=lab), open(R + "leverage_mkt.json", "w"), ensure_ascii=False, indent=1)
print("\n".join(L))
