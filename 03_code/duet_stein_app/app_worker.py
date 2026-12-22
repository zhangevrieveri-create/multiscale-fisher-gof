"""worker. : python app_worker.py < > < > [ , ,...]
22 , : 1 (out/obs_< >.json)+ 20 (out/< >_b00..b19.json, 10 sample, B = 200). 
 ; , , , . 
 ."""
import sys, os, json, time, math
import numpy as np
import app_lib as A

OUT = os.path.join(A.HERE, "out"); os.makedirs(OUT, exist_ok=True)
REF = json.load(open(os.path.join(A.HERE, "ref_fits.json")))

def jl(path, obj):
    json.dump(obj, open(path + ".tmp", "w"), default=float); os.replace(path + ".tmp", path)

def seeds(midx, b):
    """Replication helper script."""
    return (np.random.SeedSequence(entropy=A.MAIN_SEED, spawn_key=(1, midx, b)), np.random.SeedSequence(entropy=A.MAIN_SEED, spawn_key=(2, midx, b)))

def residuals_obs(m):
    """: th0( ), new ."""
    x = A.data(m["col"]); th = np.array(REF[m["name"]]["th0"])
    if m["group"] == "fac":
        mu, w, a, b, nu, g = A.E.unpack(th, m["kind"]); z = (x - mu) / np.sqrt(A.E.hfilt(x - mu, w, a, b))
    else:
        z = A.L.filt(x, th, m["vk"], m["ik"])[1]
    return z

def obs_stage(m):
    r = REF[m["name"]]; z = residuals_obs(m); S = A.stein_of(m, r["par0"], z)
    return dict(name=m["name"], S=S.tolist(), nll=r["nll"], converged=r["converged"], par0=r["par0"], n=len(z))

def one_sample(m, rr, jr):
    """sample: -> -> -> S(sigma). (th0 ) , Fisher worker."""
    r = REF[m["name"]]; th0 = np.array(r["th0"]); par0 = r["par0"]; n = r["n"]
    xs = A.simulate_model(m, par0, n, rr)
    th, p, z, ok = A.fit_model(m, xs, th0); tries = 1
    if p is None or not ok:
        th2, p2, z2, ok2 = A.fit_model(m, xs, th0 + 0.1 * jr.standard_normal(len(th0))); tries = 2
        if p2 is not None and (p is None or ok2 or p2["nll"] < p["nll"]): th, p, z, ok = th2, p2, z2, ok2
    if p is None: return dict(failed=True, tries=tries)
    S = A.stein_of(m, p, z)
    if not np.all(np.isfinite(S)): return dict(failed=True, tries=tries, reason="nonfinite")
    return dict(failed=False, converged=bool(ok), tries=tries, nll=p["nll"], S=S.tolist())

def boot_block(m, b):
    sq, sj = seeds(A.IDX[m["name"]], b); rr = np.random.default_rng(sq); jr = np.random.default_rng(sj)
    return dict(name=m["name"], b=b, recs=[one_sample(m, rr, jr) for _ in range(A.BB)])

# sample ( , , ); README
COST = {}
try: COST = json.load(open(os.path.join(A.HERE, "cost_hint.json")))
except Exception: pass

def all_tasks():
    T = []
    for m in A.MODELS:
        T.append((m["name"], "obs", None))
        for b in range(A.NB): T.append((m["name"], "blk", b))
    return T

def path_of(t):
    return os.path.join(OUT, f"obs_{t[0]}.json" if t[1] == "obs" else f"{t[0]}_b{t[2]:02d}.json")

def cost_of(t):
    c = COST.get(t[0], 1.0); return c * (0.2 if t[1] == "obs" else A.BB)

def main():
    shard, total = int(sys.argv[1]), int(sys.argv[2]); want = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    T = sorted(all_tasks(), key=lambda t: (-cost_of(t), A.IDX[t[0]], t[1], t[2] if t[2] is not None else -1))
    mine = [t for i, t in enumerate(T) if i % total == shard and (want is None or t[0] in want)]
    t0 = time.time(); done = 0
    print(f" {shard}/{total}：{len(mine)} ", flush=True)
    for t in mine:
        f = path_of(t)
        if os.path.exists(f): continue
        m = A.MODELS[A.IDX[t[0]]]; t1 = time.time()
        r = obs_stage(m) if t[1] == "obs" else boot_block(m, t[2])
        jl(f, r); done += 1
        extra = "" if t[1] == "obs" else f" {sum(x['failed'] for x in r['recs'])}"
        print(f"{os.path.basename(f)} {extra} {time.time()-t1:.0f}s {done} {time.time()-t0:.0f}s", flush=True)
    print("WORKER DONE", flush=True)

if __name__ == "__main__":
    main()
