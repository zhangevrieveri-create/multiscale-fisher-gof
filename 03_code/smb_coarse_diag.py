"""( ): t new (sigma >= 1) T_S , . 
 B ( , 2026122181), : 
 Stein m1 = mean s(z), m2 = mean(z s(z)) + 1, m3 = mean(z^2 s(z)) + 2 mean(z); , ; 
 z, z^2, |z| ; z z^2 5 ( n). 
 , , p results/smb_coarse_diag.json. 
 : python smb_coarse_diag.py < , > [B] [ ]"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "duet_stein_app")); os.chdir(os.path.join(HERE, "duet_stein_app"))
import app_lib as A, app_worker as W
from scipy import stats
names = sys.argv[1].split(","); B = int(sys.argv[2]) if len(sys.argv) > 2 else 200
TAG = ("_" + sys.argv[3]) if len(sys.argv) > 3 else ""
def acf(v, k):
    v = v - v.mean(); return float((v[k:] * v[:-k]).sum() / (v * v).sum())
def feats(m, par, z):
    s = A.score_innov(A.fam_of(m), A.sh_of(m, par))(z); n = len(z)
    return dict(m1=float(s.mean()), m2=float((z * s).mean() + 1), m3=float((z * z * s).mean() + 2 * z.mean()), skew=float(stats.skew(z)), kurt=float(stats.kurtosis(z, fisher=False)),
                acf1_z=acf(z, 1), acf1_z2=acf(z * z, 1), acf1_abs=acf(np.abs(z), 1), Q5_z=float(n * sum(acf(z, k) ** 2 for k in range(1, 6))), Q5_z2=float(n * sum(acf(z * z, k) ** 2 for k in range(1, 6))),
                S=[float(v) for v in A.stein_of(m, par, z)])
out = {}
for nm in names:
    m = A.MODELS[A.IDX[nm]]; r = W.REF[nm]; th0 = np.array(r["th0"]); par0 = r["par0"]; z0 = W.residuals_obs(m); f0 = feats(m, par0, z0)
    rr = np.random.default_rng(np.random.SeedSequence([2026122181, A.IDX[nm]])); bs = []
    for b in range(B):
        xs = A.simulate_model(m, par0, r["n"], rr); th, p, z, ok = A.fit_model(m, xs, th0)
        if p is None: continue
        bs.append(feats(m, p, z))
    res = {}
    for k in f0:
        if k == "S": continue
        v = np.array([q[k] for q in bs]); res[k] = dict(obs=f0[k], boot_mean=float(v.mean()), boot_sd=float(v.std(ddof=1)), z=float((f0[k] - v.mean()) / v.std(ddof=1)),
                                                     p_two_sided=float(min(1.0, 2 * min((1 + (v >= f0[k]).sum()), (1 + (v <= f0[k]).sum())) / (len(v) + 1))))
    SB = np.array([q["S"] for q in bs]); zS = (np.array(f0["S"]) - SB.mean(0)) / SB.std(0, ddof=1)
    out[nm] = dict(B=len(bs), feats=res, z_S_by_sigma=zS.tolist())
    print(nm, "B =", len(bs), flush=True)
    for k, v in res.items(): print(f"   {k:9s} {v['obs']:+.4f} {v['boot_mean']:+.4f} {v['boot_sd']:.4f}  z = {v['z']:+.2f} p = {v['p_two_sided']:.3f}", flush=True)
    print(" S(sigma) : ", " ".join(f"{q:+.1f}" for q in zS), flush=True)
    json.dump(out, open(os.path.join(HERE, "results", "smb_coarse_diag" + TAG + ".json"), "w"), indent=1)
