""": (n = 500 n = 1000 ), c = 1 KSD sample ( < 1e-9), ksd_imq ."""
import time, sys
import numpy as np
from agg_lib import *
import agg_worker
ok = True
x = np.random.default_rng(1).standard_normal(500)
d = max(abs(ksd_multi(x, [c])[0] - ksd_imq(x, c=c)) for c in CS); print("ksd_multi ksd_imq(500 , 10 c) ", d); ok &= d < 1e-12
for name in ("p2_null1_500_-_000", "null1_1000_-_000"):
    t = [t for t in all_jobs() if t[0] == name][0]; t0 = time.time(); r = agg_worker.run_block(*t)
    print(name, " " if r["ok"] else " ", "max_dKSD_c1", r["max_dKSD_c1"], "max_dAD", r["max_dAD"], f" {time.time()-t0:.1f}s"); ok &= r["ok"]
print("SELFTEST", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
