"""Stein ( ) : (0) centre ; (a) ; (b) new stein_lib; (c) 0. 
 results/steinapp_check.json. ."""
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "duet_stein_app"))
import app_lib as A
import stein_lib as SL0     # ( )
ref = json.load(open(os.path.join(HERE, "duet_stein_app", "ref_fits.json")))
CASES = [("norm", "Mkt-RF_normal"), ("t", "Mkt-RF_t"), ("skt", "Mkt-RF_skt"), ("at", "Mkt-RF_AT"), ("tgt", "GJR_TGT")]
def sh_ref(fam, name):
    m = A.MODELS[A.IDX[name]]; return A.sh_of(m, ref[name]["par0"]), m
def draw(fam, name, n, rr):
    m = A.MODELS[A.IDX[name]]; par = ref[name]["par0"]
    if m["group"] == "fac": return A.E.draw_innov(par, m["kind"], n, rr)
    return A.L.draw_innov(par, m["ik"], n, rr)
out = {}; t0 = time.time()
# (0) centre
zz = np.linspace(-9, 9, 3601); zz = zz[np.abs(zz) > 1e-3]; h = 1e-5; r0 = {}
for fam, name in CASES:
    sh, m = sh_ref(fam, name); s = A.score_innov(fam, sh)(zz); lp = A.logpdf_innov(fam, sh)
    fd = (lp(zz + h) - lp(zz - h)) / (2 * h); r0[fam] = float(np.max(np.abs(s - fd) / np.maximum(1.0, np.abs(fd))))
    print("(0) centre ", fam, f"{r0[fam]:.2e}", flush=True)
out["score_vs_fd"] = r0
# (a) vs
ra = {}; rr = np.random.default_rng(20261221)
for fam, name in CASES:
    sh, m = sh_ref(fam, name); sf = A.score_innov(fam, sh)
    for n in (500, 1000, 5000):
        z = draw(fam, name, n, rr); s = sf(z); d = A.stein_direct(z, s); g = A.stein_grid(z, s)
        rel = np.abs(g - d) / np.abs(d); out_k = f"{fam}_n{n}"
        ra[out_k] = dict(max_rel=float(rel.max()), rel=rel.tolist(), S_direct=d.tolist(), S_grid=g.tolist())
        print("(a)", out_k, f" {rel.max():.2e}(10 ) {time.time()-t0:.0f}s", flush=True)
out["direct_vs_grid"] = ra
# (a') (22 , n = 5030),
rr_real = {}
for m in A.MODELS:
    par = ref[m["name"]]["par0"]; x = A.data(m["col"]); th = np.array(ref[m["name"]]["th0"])
    if m["group"] == "fac":
        mu, w, a, b, nu, g = A.E.unpack(th, m["kind"]); z = (x - mu) / np.sqrt(A.E.hfilt(x - mu, w, a, b))
    else: z = A.L.filt(x, th, m["vk"], m["ik"])[1]
    s = A.score_innov(A.fam_of(m), A.sh_of(m, par))(z); d = A.stein_direct(z, s); g_ = A.stein_grid(z, s); rel = np.abs(g_ - d) / np.abs(d)
    rr_real[m["name"]] = float(rel.max()); print("(a')", m["name"], f" {rel.max():.2e}", flush=True)
out["real_resid_rel"] = rr_real
# (b) new :
rb = {}; rr = np.random.default_rng(20261222)
for n in (500, 1000, 5000):
    z = rr.standard_normal(n); s = -z
    new_g, new_d = A.stein_grid(z, s), A.stein_direct(z, s); old_g, old_d = SL0.stein_grid(z), SL0.stein_direct(z)
    rb[f"n{n}"] = dict(grid_rel=float(np.max(np.abs(new_g - old_g) / np.abs(old_g))), direct_rel=float(np.max(np.abs(new_d - old_d) / np.abs(old_d))),
                       grid_abs=float(np.max(np.abs(new_g - old_g))), direct_abs=float(np.max(np.abs(new_d - old_d))))
    print("(b)", n, rb[f"n{n}"], flush=True)
out["vs_previous_task"] = rb
# (c) ( new , ) 0
rc = {}; R = 200; n = 1000
for fam, name in CASES:
    sh, m = sh_ref(fam, name); sf = A.score_innov(fam, sh); rr = np.random.default_rng(np.random.SeedSequence([20261223, [c[0] for c in CASES].index(fam)]))
    S = np.array([A.stein_grid(z, sf(z)) for z in (draw(fam, name, n, rr) for _ in range(R))])
    ratio = S.mean(0) / S.std(0, ddof=1); rc[fam] = dict(n=n, R=R, mean=S.mean(0).tolist(), sd=S.std(0, ddof=1).tolist(), ratio=ratio.tolist(), max_abs_ratio=float(np.abs(ratio).max()))
    print("(c)", fam, "| |/ ", f"{np.abs(ratio).max():.3f}", " ", np.round(ratio, 3).tolist(), f" {time.time()-t0:.0f}s", flush=True)
out["null_mean"] = rc
json.dump(out, open(os.path.join(HERE, "results", "steinapp_check.json"), "w"), indent=1)
print("DONE", time.time() - t0)
