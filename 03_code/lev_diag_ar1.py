"""( ): sample recomputed p, KL( lev_worker2.aggregate , sample )."""
import json, sys, numpy as np
from lev_lib2 import SIG, kl_int
name = sys.argv[1]; LB = "lev_blocks/"
fs = json.load(open(LB + f"fit_{name}.json")); recs = []
for b in range(20): recs += json.load(open(LB + f"{name}_b{b:02d}.json"))["recs"]
ok = [r for r in recs if not r["failed"] and r["converged"]]
nF = np.array([r["F"] for r in ok]); mu, sd = nF.mean(0), nF.std(0, ddof=1); nmax = ((nF - mu) / sd).max(1)
F0 = np.array(fs["obs5"][0]); z = (F0 - mu) / sd
p = (1 + (nmax >= z.max()).sum()) / (len(ok) + 1)
nC = np.array([r["Fc"] for r in ok]); nT = np.array([r["Ft"] for r in ok])
k20 = [(kl_int(np.array(F) - mu, SIG), kl_int(np.array(Fc) - nC.mean(0), SIG), kl_int(np.array(Ft) - nT.mean(0), SIG)) for F, Fc, Ft in zip(fs["obs20"]["F"], fs["obs20"]["Fc"], fs["obs20"]["Ft"])]
pb = [float((1 + (nF[:, k] >= F0[k]).sum()) / (len(ok) + 1)) for k in range(10)]
out = dict(name=name, B_used=len(ok), p=float(p), sigma_star=float(SIG[np.argmax(z)]), KL20_med=dict(total=float(np.median([k[0] for k in k20])), center=float(np.median([k[1] for k in k20])), tail=float(np.median([k[2] for k in k20]))), p_by_sigma=pb)
json.dump(out, open(f"results/lev_diag_{name}_converged_only.json", "w"), indent=1); print(json.dumps(out, ensure_ascii=False, indent=1))
