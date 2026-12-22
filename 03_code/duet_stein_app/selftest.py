"""( ). SELFTEST PASS. 
1) centre ; Stein ( new , n = 500); 
2) 22 : th0 ref_fits.json ( < 1e-4); th0 , ( - < 1e-4; ); 
 × new duet ; 
3) S(sigma) ( < 1e-6); 
4) 1 sample( 0 0 sample), 10 ; > 1e-4 ( ). 
 quick: ( EGARCH ), ."""
import sys, os, json, time
import numpy as np
import app_lib as A
import app_worker as W
quick = "quick" in sys.argv
ok = True; t0 = time.time(); REF = W.REF
def say(*a): print(*a, flush=True)
CASES = {"norm": "Mkt-RF_normal", "t": "Mkt-RF_t", "skt": "Mkt-RF_skt", "at": "Mkt-RF_AT", "tgt": "GJR_TGT"}
zz = np.linspace(-9, 9, 1801); zz = zz[np.abs(zz) > 1e-3]; hh = 1e-5; rr = np.random.default_rng(1)
for fam, nm in CASES.items():
    m = A.MODELS[A.IDX[nm]]; sh = A.sh_of(m, REF[nm]["par0"]); sf = A.score_innov(fam, sh); lp = A.logpdf_innov(fam, sh)
    fd = (lp(zz + hh) - lp(zz - hh)) / (2 * hh); e1 = float(np.max(np.abs(sf(zz) - fd) / np.maximum(1, np.abs(fd))))
    z = (A.E.draw_innov if m["group"] == "fac" else A.L.draw_innov)(REF[nm]["par0"], m["kind"] if m["group"] == "fac" else m["ik"], 500, rr)
    s = sf(z); d, g = A.stein_direct(z, s), A.stein_grid(z, s); e2 = float(np.max(np.abs(d - g) / np.abs(d)))
    good = e1 < 1e-6 and e2 < 1e-6; ok &= good
    say(f"[1] {fam:5s} centre {e1:.1e}; {e2:.1e} {' ' if good else ' '}")
for m in A.MODELS:
    nm = m["name"]; r = REF[nm]; x = A.data(m["col"]); th0 = np.array(r["th0"]); t1 = time.time()
    v0 = A.E.nll(th0, x, m["kind"]) if m["group"] == "fac" else A.L.nll(th0, x, m["vk"], m["ik"])
    d0 = abs(v0 - r["nll"])
    skip_refit = quick and m["group"] == "lev" and m["vk"] != "garch" and nm not in ("GJR_AT", "EGARCH_t")
    if skip_refit: d1 = float("nan")
    else:
        th, p, z, okf = A.fit_model(m, x, th0); d1 = (p["nll"] - r["nll"]) if p is not None else float("inf")   # :
    so = W.obs_stage(m); Sref = np.array(r["S_obs"]); d3 = float(np.max(np.abs(np.array(so["S"]) - Sref) / np.abs(Sref)))
    sq, sj = W.seeds(A.IDX[nm], 0); rr_, jr_ = np.random.default_rng(sq), np.random.default_rng(sj); rec = W.one_sample(m, rr_, jr_)
    fin = (not rec["failed"]) and len(rec["S"]) == 10 and bool(np.all(np.isfinite(rec["S"])))
    d4 = float(np.max(np.abs(np.array(rec["S"]) - np.array(r["S_boot0"])) / (np.abs(np.array(r["S_boot0"])) + 1e-3))) if fin else float("inf")
    good = d0 < 1e-4 and (skip_refit or d1 < 1e-4) and d3 < 1e-6 and fin; ok &= good
    say(f"[2-4] {nm:14s} th0 {d0:.1e}; {d1:+.1e}; S {d3:.1e}; sample{' ' if fin else ' '}"
        + ("" if d4 < 1e-4 else f"( : sample S {d4:.1e}）") + ("; note: , th0( Fisher )" if (not skip_refit and d1 < -1e-4) else "") + f" {' ' if good else ' '} {time.time()-t1:.0f}s")
for f, col in A.FACTORS.items():
    if quick and f != "Mkt-RF": continue
    fits = A.observed_fit_fac(f); worst = max(abs(fits[k][1]["nll"] - REF[f"{f}_{nm}"]["nll"]) for nm, k in A.FAC_KIND)
    good = worst < 1e-4; ok &= good; say(f"[2'] {f} new , {worst:.1e} {' ' if good else ' '}")
say(f" {time.time()-t0:.0f}s"); say("SELFTEST", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
