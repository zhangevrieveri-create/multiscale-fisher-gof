"""ref_fits.json : S_obs( S(sigma)), S_boot0( 0 0 sample S, ); 3 sample , duet_stein_app/cost_hint.json results/steinapp_timing.json."""
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "duet_stein_app"))
import app_lib as A, app_worker as W
P = os.path.join(HERE, "duet_stein_app", "ref_fits.json"); ref = json.load(open(P)); cost = {}; tim = {}
for m in A.MODELS:
    nm = m["name"]; t0 = time.time(); so = W.obs_stage(m); t_obs = time.time() - t0
    sq, sj = W.seeds(A.IDX[nm], 0); rr, jr = np.random.default_rng(sq), np.random.default_rng(sj); ts = []; first = None
    for i in range(3):
        t1 = time.time(); rec = W.one_sample(m, rr, jr); ts.append(time.time() - t1)
        if i == 0: first = rec
    ref[nm]["S_obs"] = so["S"]; ref[nm]["S_boot0"] = first["S"] if not first["failed"] else None
    cost[nm] = float(np.mean(ts)); tim[nm] = dict(obs_s=t_obs, boot_s=ts, failed_first=bool(first["failed"]))
    print(nm, f" {t_obs:.1f}s sample {[round(t, 1) for t in ts]}", flush=True)
json.dump(ref, open(P, "w"), ensure_ascii=False, indent=1)
json.dump(cost, open(os.path.join(HERE, "duet_stein_app", "cost_hint.json"), "w"), indent=1)
json.dump(tim, open(os.path.join(HERE, "results", "steinapp_timing.json"), "w"), indent=1)
