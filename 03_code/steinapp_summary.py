""": duet out/(obs_*.json, < >_bNN.json), 22 T_S p ( sample sample ), , p , 
 n_reps; Fisher p ; 5% . 
 : python steinapp_summary.py [out , duet_stein_app/out] results/steinapp.json, results/steinapp_ .md. duet ."""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "duet_stein_app"))
import app_lib as A
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "duet_stein_app", "out")
R = os.path.join(HERE, "results"); SIG = A.SIG.tolist()
DUET = os.path.join(HERE, "..", "..", "first_round", "first_round", "duet_litmap", "empirical")
LABEL = {"normal": " ", "t": "t", "skt": " t", "AT": " t"}
LEVLAB = {"ctrl_GARCH_t": "GARCH(1,1) + t (control)", "GJR_t": "GJR + t", "GJR_skt": "GJR + skewed t", "GJR_AT": "GJR + t", "EGARCH_t": "EGARCH + t", "EGARCH_skt": "EGARCH + skewed t",
          "EGARCH_AT": "EGARCH + two-piece t", "GJR_TGT": "GJR + t", "EGARCH_TGT": "EGARCH + t", "GJR_TGT_AR1": "GJR + t + AR(1)"}
def label(m):
    if m["group"] == "fac": f, k = m["name"].split("_", 1); return f"{ {'Mkt-RF':' ','SMB':' ','HML':' '}[f] } GARCH(1,1) + {LABEL[k]}"
    return " " + LEVLAB[m["name"]]
def fisher(m):
    """Fisher : p, , p, source."""
    nm = m["name"]
    if m["group"] == "lev":
        f = os.path.join(R, f"lev_agg_{nm}.json")
        if not os.path.exists(f): return None
        d = json.load(open(f)); return dict(p=d["p"], p_conv=d["p_converged_only"], sigma=d["sigma_star"], p_by_sigma=d["p_by_sigma"], src=f"results/lev_agg_{nm}.json")
    fac, k = nm.split("_", 1); key = {"normal": "normal", "t": "t", "skt": "skewed_t", "AT": "two_piece_t"}[k]
    if k == "normal":
        f = os.path.join(DUET, f"emp_i12_final_{fac}.json")
        if not os.path.exists(f): return None
        d = json.load(open(f))["models"][key]; return dict(p=d["p_median"], p_conv=None, sigma=d["sigma_star_mode"], p_by_sigma=None, src=f"emp_i12_final_{fac}.json(20 p median)")
    f = os.path.join(DUET, f"emp_i12_avg5_{fac}.json")
    if not os.path.exists(f): return None
    d = json.load(open(f))["models"][key]; return dict(p=d["p_avg5"], p_conv=None, sigma=d["sigma_star_mode"], p_by_sigma=d["p_by_sigma"], src=f"emp_i12_avg5_{fac}.json")
def pval(S0, recs):
    if len(recs) < 20: return None
    N = np.array([r["S"] for r in recs]); mu, sd = N.mean(0), N.std(0, ddof=1); T0 = (S0 - mu) / sd; Tb = ((N - mu) / sd).max(1)
    return dict(p=float((1 + (Tb >= T0.max()).sum()) / (len(recs) + 1)), sigma_star=float(SIG[int(np.argmax(T0))]), T=float(T0.max()), z_by_sigma=T0.tolist(),
                p_by_sigma=[float((1 + (N[:, k] >= S0[k]).sum()) / (len(recs) + 1)) for k in range(10)], B_used=len(recs))
res = {}; nblk_all = 0
for m in A.MODELS:
    nm = m["name"]; fo = os.path.join(OUT, f"obs_{nm}.json"); recs = []; nb = 0
    for b in range(A.NB):
        f = os.path.join(OUT, f"{nm}_b{b:02d}.json")
        if os.path.exists(f): recs += json.load(open(f))["recs"]; nb += 1
    nblk_all += nb; e = dict(name=nm, label=label(m), blocks=nb, fisher=fisher(m))
    if os.path.exists(fo) and nb == A.NB:
        o = json.load(open(fo)); S0 = np.array(o["S"]); ok = [r for r in recs if not r["failed"]]; conv = [r for r in ok if r["converged"]]
        e.update(nll=o["nll"], S_obs=o["S"], n_failed=len(recs) - len(ok), n_unconverged_kept=len(ok) - len(conv), n_retry=int(sum(r["tries"] == 2 for r in recs)),
                 all=pval(S0, ok), conv_only=pval(S0, conv), B_converged=len(conv))
    res[nm] = e
json.dump(res, open(os.path.join(R, "steinapp.json"), "w"), ensure_ascii=False, indent=1)
fp = lambda p: "—" if p is None else (f"{p:.3f}")
L = ["# : Stein T_S -- ", "", "( steinapp_summary.py ; 02_plan/ _ Stein _ _2026-12-20.md; 2026122071, B = 200, sample . )", ""]
done = [e for e in res.values() if "all" in e]
if not done:
    L += [f"** duet **: {nblk_all} ( 440 ), 22 . duet out/ duet_stein_app/out/ . ", ""]
    if any(e["fisher"] for e in res.values()):
        L += [" Fisher p ( , source steinapp.json): ", "", "| | Fisher p | |", "|---|---|---|"]
        L += [f"| {e['label']} | {fp(e['fisher']['p'])} | {e['fisher']['sigma']} |" for e in res.values() if e["fisher"]]
else:
    L += [f" {len(done)} / 22 . p = (1 + #{{T_b ≥ T}})/(B_used + 1), T = max_σ (S(σ) − m(σ))/sd(σ), m, sd sample; sample , . ", "",
          "| | NLL | T_S p( sample) | T_S p( ) | σ | Fisher p | Fisher σ | / / |", "|---|---|---|---|---|---|---|---|"]
    for e in done:
        a, c, f = e["all"], e["conv_only"], e["fisher"]
        L.append(f"| {e['label']} | {e['nll']:.1f} | {fp(a['p'])}( {a['B_used']} ) | {fp(c['p']) if c else '—'}（{e['B_converged']} ) | {a['sigma_star']} | {fp(f['p']) if f else '—'} | {f['sigma'] if f else '—'} | {e['n_failed']} / {e['n_unconverged_kept']} / {e['n_retry']} |")
    L += ["", "## 5% ( sample T_S p Fisher p; )", ""]
    diff = [e for e in done if e["fisher"] and ((e["all"]["p"] <= 0.05) != (e["fisher"]["p"] <= 0.05))]
    diffc = [e for e in done if e["conv_only"] and ((e["conv_only"]["p"] <= 0.05) != (e["all"]["p"] <= 0.05))]
    if diff: L += [f"- {e['label']}：T_S p = {fp(e['all']['p'])}（{' ' if e['all']['p'] <= .05 else ' '}), Fisher p = {fp(e['fisher']['p'])}（{' ' if e['fisher']['p'] <= .05 else ' '}）" for e in diff]
    else: L.append("- ( 5% ). ")
    if diffc: L += ["", " sample ( sample , ): ", ""] + [f"- {e['label']}: sample p = {fp(e['all']['p'])}, p = {fp(e['conv_only']['p'])}" for e in diffc]
    L += ["", "## p ( p, sample ; σ = " + ", ".join(map(str, SIG)) + "）", ""]
    L += [f"- {e['label']}：" + ", ".join(f"{p:.3f}" for p in e["all"]["p_by_sigma"]) for e in done]
    if len(done) < 22: L += ["", f"( {22 - len(done)} duet . )"]
open(os.path.join(R, "steinapp_ .md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
