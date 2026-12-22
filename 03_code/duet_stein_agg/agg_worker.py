""": python agg_worker.py < > < > 0 . , , . 
 out/K_< >.json: KSDc(50 x 10, CS), , ."""
import sys, os, json, time
import numpy as np
from agg_lib import *
REF = json.load(open(os.path.join(HERE, "ref_checks.json")))
OUT = os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)

def run_block(name, part, j):
    ref = REF[name]; KC = []; dk = da = 0.0
    for i, x in enumerate(gen_block(part, j)):
        kc = ksd_multi(x); KC.append(kc.tolist())
        dk = max(dk, abs(kc[C1] - ref["KSD"][i])); da = max(da, abs(float(ad_stat(x)) - ref["AD"][i]))
    return dict(job=name, part=part, cs=CS, KSDc=KC, max_dKSD_c1=dk, max_dAD=da, ok=bool(dk < 1e-9 and da < 1e-9))

def main(shard, total):
    jobs = [t for i, t in enumerate(all_jobs()) if i % total == shard and t[0] in REF]
    t0 = time.time(); done = 0
    for name, part, j in jobs:
        f = os.path.join(OUT, f"K_{name}.json"); c = f + ".claim"
        if os.path.exists(f): continue
        try: fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError: continue
        t1 = time.time(); r = run_block(name, part, j)
        json.dump(r, open(f + ".tmp", "w")); os.replace(f + ".tmp", f); done += 1
        print(f"{name} {time.time()-t1:.0f}s ={r['ok']} {done} {time.time()-t0:.0f}s", flush=True)
    print("SHARD DONE", shard, total, flush=True)
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))
