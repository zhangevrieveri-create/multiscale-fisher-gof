"""duet_stein_app/ref_fits.json: 22 (th0, par0, , ). 
 10 : lev_blocks/fit_<name>.json(th0, par0, converged). 
 × new : duet (emp_i12_avg5.py) , duet json(t, t, AT emp_i12_avg5_*.json, normal emp_i12_final_*.json) ."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "duet_stein_app"))
import numpy as np
import app_lib as A
HERE = os.path.dirname(os.path.abspath(__file__))
DUET = os.path.join(HERE, "..", "..", "first_round", "first_round", "duet_litmap", "empirical")
ref = {}
for m in A.MODELS:
    if m["group"] == "lev":
        d = json.load(open(os.path.join(HERE, "lev_blocks", f"fit_{m['name']}.json")))
        ref[m["name"]] = dict(th0=d["th0"], nll=d["par0"]["nll"], converged=bool(d["converged"]), par0=d["par0"], source=f"lev_blocks/fit_{m['name']}.json[par0][nll]", n=int(d["n"]))
cmp_rows = []
for f in A.FACTORS:
    fits = A.observed_fit_fac(f)
    ja = json.load(open(os.path.join(DUET, f"emp_i12_avg5_{f}.json"))); jf = json.load(open(os.path.join(DUET, f"emp_i12_final_{f}.json")))
    for (nm, kind), key, js in zip(A.FAC_KIND, ["normal", "t", "skewed_t", "two_piece_t"], [jf, ja, ja, ja]):
        th, par, z = fits[kind]; nll_json = js["models"][key]["params"]["nll"]
        cmp_rows.append((f"{f}_{nm}", par["nll"], nll_json))
        ref[f"{f}_{nm}"] = dict(th0=[float(v) for v in th], nll=float(par["nll"]), converged=True, par0={k: (None if v is None else float(v)) for k, v in par.items()}, n=len(z),
                                source=f"Refitted locally using emp_i12_avg5.py; archived value {nll_json!r}（{'emp_i12_final' if kind == 0 else 'emp_i12_avg5'}_{f}.json[models][{key}][params][nll]）", nll_duet=float(nll_json))
for r in cmp_rows: print(r[0], f" {r[1]:.6f} duet {r[2]:.6f} {abs(r[1]-r[2]):.2e}")
json.dump(ref, open(os.path.join(HERE, "duet_stein_app", "ref_fits.json"), "w"), ensure_ascii=False, indent=1)
print("n ", sorted({v["n"] for v in ref.values()}))
