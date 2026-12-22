"""out/: 22 + 440 (22 × 20 , 10 sample) , , ."""
import os, sys, json
import numpy as np
import app_lib as A
OUT = os.path.join(A.HERE, "out"); REF = json.load(open(os.path.join(A.HERE, "ref_fits.json")))
missing, bad = [], []
for m in A.MODELS:
    nm = m["name"]; f = os.path.join(OUT, f"obs_{nm}.json")
    if not os.path.exists(f): missing.append(os.path.basename(f))
    else:
        try:
            d = json.load(open(f)); ok = len(d["S"]) == 10 and np.all(np.isfinite(d["S"])) and abs(d["nll"] - REF[nm]["nll"]) < 1e-4
            if not ok: bad.append(os.path.basename(f))
        except Exception: bad.append(os.path.basename(f))
    for b in range(A.NB):
        f = os.path.join(OUT, f"{nm}_b{b:02d}.json")
        if not os.path.exists(f): missing.append(os.path.basename(f)); continue
        try:
            d = json.load(open(f)); recs = d["recs"]; ok = d["name"] == nm and d["b"] == b and len(recs) == A.BB
            for r in recs:
                if r["failed"]: continue
                ok &= len(r["S"]) == 10 and bool(np.all(np.isfinite(r["S"]))) and np.isfinite(r["nll"])
            if not ok: bad.append(os.path.basename(f))
        except Exception: bad.append(os.path.basename(f))
total = len(A.MODELS) * (1 + A.NB)
if missing: print(f" {len(missing)} ( {total}）：", ", ".join(missing[:60]), "…" if len(missing) > 60 else "")
if bad: print(f"{len(bad)} : ", ", ".join(bad[:60]))
if not missing and not bad: print(f" ({total} : 22 + 440 ), ")
sys.exit(1 if (missing or bad) else 0)
