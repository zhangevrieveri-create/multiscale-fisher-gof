import json, os
R = "results/"; names = ["GJR_TGT", "EGARCH_TGT", "GJR_TGT_AR1"]
lab = {"GJR_TGT": "GJR + TGT( )", "EGARCH_TGT": "EGARCH + TGT", "GJR_TGT_AR1": "GJR + TGT + AR(1) "}
SIG = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
A = {n: json.load(open(R + f"lev_agg_{n}.json")) for n in names if os.path.exists(R + f"lev_agg_{n}.json")}
def par(a):
    p = a["params"]; s = f"α={p['alpha']:.3g}, β={p['beta']:.3f}, ={p['lev_gamma']:.3f}, μ={p['mu']:.4f}"
    if p.get("phi"): s += f", φ={p['phi']:.4f}"
    return s + f"；p={p['pshape']:.3f}, q_L={p['qL']:.3f}, q_R={p['qR']:.3f}（p·q_L={p['pshape']*p['qL']:.2f}, p·q_R={p['pshape']*p['qR']:.2f}）"
L = ["| | | | p | KL | centre | tails | σ | |", "|---|---|---|---|---|---|---|---|---|"]
for n in names:
    if n not in A: L.append(f"| {lab[n]} | | | | | | | | |"); continue
    a = A[n]; k = a["KL20_med"]
    L.append(f"| {lab[n]} | {a['nll']:.2f} | {par(a)} | {a['p']:.4f} | {k['total']:.4f} | {k['center']:.4f} | {k['tail']:.4f} | {a['sigma_star']} | {a['n_failed']}( {a['B_used']} ; {a['n_maxiter_kept']}; {a['n_retry']}） |")
L += ["", "## p ( p)", "", "| | " + " | ".join(f"σ={s}" for s in SIG) + " |", "|---|" + "---|" * len(SIG)]
for n in names:
    if n in A: L.append(f"| {lab[n]} | " + " | ".join(f"{p:.3f}" for p in A[n]["p_by_sigma"]) + " |")
L += ["", " : GJR + t 6712.90, p = 0.0149, KL 0.0019(centre 0.0019, tails 0.0001); EGARCH + two-piece t 6698.10, p = 0.0100. ", "",
      "## ( )", ""]
for n in names:
    if n in A: L.append(f"- {lab[n]}：{A[n]['start_nlls']}")
open(R + "_summary2_table.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
