""": HML t GARCH ( 4752.6, t 4744.6 , 
 t t , ). t ( 1) new , , B = 200."""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import sys, json, math, numpy as np
OUT, DATA = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], OUT, DATA, "200"]
src = open(_os.path.join(_HERE, "emp_i12_full.py")).read(); src = src[:src.index("res = dict(")]
ns = {}; exec(compile(src, "lib", "exec"), ns)
r = ns["read_col"](3)
th1, p1, _ = ns["fit"](r, 1)
th0, par0, z0 = ns["fit"](r, 2, start=list(th1) + [0.0])
print("t nll", p1["nll"], "skew-t nll", par0["nll"], "gamma", par0["gamma"], flush=True)
SIG, rng = ns["SIG"], ns["rng"]
F0, Fc0, Ft0 = ns["spectrum_hybrid"](z0, ns["q_score_fn"](2, par0), SIG, rng, return_bins=True)
nF, nC, nT = [], [], []
for bi in range(200):
    xs = ns["simulate"](par0, len(r), 2, rng); _, pb, zb = ns["fit"](xs, 2, start=th0)
    F, Fc, Ft = ns["spectrum_hybrid"](zb, ns["q_score_fn"](2, pb), SIG, rng, return_bins=True); nF.append(F); nC.append(Fc); nT.append(Ft)
nF, nC, nT = map(np.array, (nF, nC, nT)); kl = ns["kl_int"]
mu0, sd0 = nF.mean(0), nF.std(0, ddof=1); z = (F0 - mu0) / sd0; nmax = ((nF - mu0) / sd0).max(1)
out = dict(params={k: (None if v is None else float(v)) for k, v in par0.items()}, p_multiscale_max=float((1 + (nmax >= z.max()).sum()) / 201),
           most_signif_sigma=float(SIG[np.argmax(z)]), KL_est=kl(F0 - mu0, SIG), KL_center=kl(Fc0 - nC.mean(0), SIG), KL_tail=kl(Ft0 - nT.mean(0), SIG))
print("HML skewed_t( )", out, flush=True)
res = json.load(open(f"{OUT}/emp_i12_full.json")); res["factors"]["HML"]["models"]["skewed_t_first_nonconverged"] = res["factors"]["HML"]["models"].pop("skewed_t")
res["factors"]["HML"]["models"]["skewed_t"] = out; json.dump(res, open(f"{OUT}/emp_i12_full.json", "w"), ensure_ascii=False, indent=1, default=float)
print("ALL DONE")
