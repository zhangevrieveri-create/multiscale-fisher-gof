""": python stein_worker.py <stage> stage = s1( Stein)| k1( KSD 10 )| p2( , Stein, KSD , , AD)
 : , claim . stein_blocks/."""
import sys, os, json, time
import numpy as np
from stein_lib import *
import spike_lib as SL
from i12_full_lib import ALTS
CS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
OUT = os.path.join(HERE, "stein_blocks"); os.makedirs(OUT, exist_ok=True)

# ---------- ----------
N2 = 500; BS = 50; NREP = 1000
ALT2 = {"t5": "A3_t5_heavy", "skew": "A5_skewed", "bimodal": "A2_bimodal"}
CANON2 = []
for role in ("null1", "null2", "size"):
    for b in range(NREP // BS): CANON2.append((role, N2, "-", b))
for cell in ALT2:
    for b in range(NREP // BS): CANON2.append(("alt", N2, cell, b))
SEEDS2 = np.random.SeedSequence(2026122052).spawn(len(CANON2))
def jid2(j): return f"p2_{j[0]}_{j[1]}_{j[2]}_{j[3]:03d}"

def gen1(j, rng):
    role, n, cell, b = j
    return rng.standard_normal(n) if role != "alt" else SL.spike(n, SL.CELLS[cell][1], rng)

def run_s1(j, kind):
    rng = np.random.default_rng(SL.seed_of(j)); stored = json.load(open(os.path.join(SL.BLK, SL.jid(j) + ".json")))
    S, KC, dk, da = [], [], 0.0, 0.0
    for i in range(SL.BS):
        x = gen1(j, rng); replay_spectrum(x, rng, SL.M)
        k1 = ksd_multi(x, [1.0])[0] if kind == "s1" else None
        ad = float(ad_stat(x))
        if kind == "s1":
            dk = max(dk, abs(k1 - stored["KSD"][i])); S.append(stein_grid(x).tolist())
        else:
            kc = ksd_multi(x, CS); dk = max(dk, abs(kc[6] - stored["KSD"][i])); KC.append(kc.tolist())
        da = max(da, abs(ad - stored["AD"][i]))
    r = dict(job=SL.jid(j), max_dKSD=dk, max_dAD=da, ok=bool(dk < 1e-9 and da < 1e-9))
    if kind == "s1": r["S"] = S
    else: r["KSDc"] = KC
    return r

def run_p2(j):
    role, n, cell, b = j; rng = np.random.default_rng(SEEDS2[CANON2.index(j)]); S, KC, F, K, A = [], [], [], [], []
    for _ in range(BS):
        x = rng.standard_normal(n) if role != "alt" else ALTS[ALT2[cell]](n, rng)
        f, k, a = SL.raw(x, rng); F.append(f.tolist()); K.append(k); A.append(a)
        S.append(stein_grid(x).tolist()); KC.append(ksd_multi(x, CS).tolist())
    return dict(job=jid2(j), F=F, KSD=K, AD=A, S=S, KSDc=KC)

def priority1():
    order = []
    main = [j for j in SL.CANON if j[1] == 2000 and (j[0] != "alt" or j[2] == "main_n2000")]
    order += main
    rest = [j for j in SL.CANON if j not in order]
    # : n=2000 , n=1000, n=4000
    key = lambda j: (j[1] != 2000, j[1])
    order += sorted(rest, key=key)
    return order

def main(stage):
    t0 = time.time(); done = 0
    if stage in ("s1", "k1"):
        pre = "S_" if stage == "s1" else "K_"
        jobs = [(j, pre + SL.jid(j)) for j in priority1()]
        fn = lambda j: run_s1(j, stage)
    else:
        jobs = [(j, jid2(j)) for j in CANON2]; fn = run_p2
    for j, name in jobs:
        f = os.path.join(OUT, name + ".json"); c = f + ".claim"
        if os.path.exists(f): continue
        try: fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
        except FileExistsError: continue
        t1 = time.time(); r = fn(j)
        json.dump(r, open(f + ".tmp", "w")); os.replace(f + ".tmp", f); done += 1
        print(f"{name} {time.time()-t1:.0f}s ok={r.get('ok','-')} {done} {time.time()-t0:.0f}s", flush=True)
    print("WORKER DONE", stage, flush=True)
if __name__ == "__main__": main(sys.argv[1])
