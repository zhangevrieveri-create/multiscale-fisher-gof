"""I1-2 empirical : new × , 「 」. 

 : , , . 
 , SMB t p 0.090, 0.025, . , . 
 ( ): 
- : , GARCH, B = 200, ( ). 
- : M = 20 , p ; 
 20 p , p p_agg = min(1, 2 × )(Meinshausen, Meier, Bühlmann 2009 gamma = 0.5 , 
 p ; ). KL centre, tails 20 . 
- new : normal, t, t(Fernández–Steel), t(AT); t AT t , . 
- 2006-11-01 2026-10-30; SIG . 
 : python3 emp_i12_final.py B (Mkt-RF, SMB HML)"""
import os as _os, sys as _sys; _HERE = _os.path.dirname(_os.path.abspath(globals().get('__file__') or _sys.argv[0]))
import json, sys, time, math
import numpy as np
src = open(_os.path.join(_HERE, "emp_i12_ast.py")).read()
src = src[:src.index("res = dict(")]
FNAME = sys.argv[4]
ns = {"__name__": "lib"}; exec(src, ns)
fit, simulate, q_score_fn, read_col, spectrum_hybrid, kl_int, SIG, rng, spliced_density = (ns[k] for k in
    ["fit", "simulate", "q_score_fn", "read_col", "spectrum_hybrid", "kl_int", "SIG", "rng", "spliced_density"])
from scipy import stats
OUT, B = ns["OUT"], ns["B"]; M = 20
rng = np.random.default_rng({"Mkt-RF": 11, "SMB": 22, "HML": 33}[FNAME] + 20261220); ns["rng"] = rng
col = {"Mkt-RF": 1, "SMB": 2, "HML": 3}[FNAME]
r = read_col(col); res = dict(factor=FNAME, n=len(r), B=B, M=M, sigmas=SIG.tolist(), models={}); t0 = time.time()
th_t = None
for mname, kind in [("normal", 0), ("t", 1), ("skewed_t", 2), ("two_piece_t", 3)]:
    if kind in (2, 3):
        st = list(th_t[:5]) + ([0.0] if kind == 2 else [th_t[4], 0.0])
        th0, par0, z0 = fit(r, kind, start=st); th1, par1, z1 = fit(r, kind, start=list(th0))
        if par1["nll"] < par0["nll"]: th0, par0, z0 = th1, par1, z1
    else:
        th0, par0, z0 = fit(r, kind)
        if kind == 1: th_t = th0
    q0 = q_score_fn(kind, par0)
    nullF, nullC, nullT = [], [], []
    for bi in range(B):
        xs = simulate(par0, len(r), kind, rng); _, pb, zb = fit(xs, kind, start=th0)
        F, Fc, Ft = spectrum_hybrid(zb, q_score_fn(kind, pb), SIG, rng, return_bins=True)
        nullF.append(F); nullC.append(Fc); nullT.append(Ft)
    nullF, nullC, nullT = map(np.array, (nullF, nullC, nullT)); mu0, sd0 = nullF.mean(0), nullF.std(0, ddof=1)
    nmax = ((nullF - mu0) / sd0).max(1)
    ps, kls, klc, klt, sig_star = [], [], [], [], []
    for m in range(M):
        F0, Fc0, Ft0 = spectrum_hybrid(z0, q0, SIG, rng, return_bins=True); z = (F0 - mu0) / sd0
        ps.append(float((1 + (nmax >= z.max()).sum()) / (B + 1))); sig_star.append(float(SIG[np.argmax(z)]))
        kls.append(kl_int(F0 - mu0, SIG)); klc.append(kl_int(Fc0 - nullC.mean(0), SIG)); klt.append(kl_int(Ft0 - nullT.mean(0), SIG))
    q = lambda v: [float(np.median(v)), float(np.quantile(v, .25)), float(np.quantile(v, .75))]
    v_, c_ = np.unique(sig_star, return_counts=True)
    _, _, gpd = spliced_density(z0)
    out = dict(params={k: (None if v is None else float(v)) for k, v in par0.items()}, n_params=len(th0),
               p_each=ps, p_median=float(np.median(ps)), p_agg=float(min(1.0, 2 * np.median(ps))), p_min=float(min(ps)), p_max=float(max(ps)),
               KL_med_q25_q75=q(kls), KL_center=q(klc), KL_tail=q(klt),
               KL_null_sd=float(np.std([kl_int(f - mu0, SIG) for f in nullF], ddof=1)),
               sigma_star_mode=float(v_[np.argmax(c_)]), resid_skew=float(stats.skew(z0)), gpd=gpd,
               null_F=nullF.tolist())
    res["models"][mname] = out
    pr = " ".join(f"{k}={par0[k]:.3f}" for k in ["nu", "gamma", "nuL", "nuR", "p_left"] if par0.get(k) is not None)
    print(f"{FNAME} {mname}: nll={par0['nll']:.1f} {pr} | p ={out['p_median']:.3f}( {out['p_min']:.3f}–{out['p_max']:.3f}）p_agg={out['p_agg']:.3f} "
          f"KL={out['KL_med_q25_q75'][0]:.4f}（centre {out['KL_center'][0]:.4f} tails {out['KL_tail'][0]:.4f}）sigma*={out['sigma_star_mode']} "
          f" ={gpd['scale_left']:.2f}/{gpd['scale_right']:.2f} t={time.time()-t0:.0f}s", flush=True)
    json.dump(res, open(f"{OUT}/emp_i12_final_{FNAME}.json", "w"), ensure_ascii=False, indent=1, default=float)
print("ALL DONE", flush=True)
