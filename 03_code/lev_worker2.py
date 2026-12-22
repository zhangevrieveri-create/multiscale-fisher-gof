"""(centre )worker: GJR_TGT, EGARCH_TGT, GJR_TGT_AR1. lev_worker.py ( , .claim , ), 
 : lev_lib2; 2026122031; ; core(). 
 : python lev_worker2.py [ ,...]( )"""
import sys, os, json, time, math
import numpy as np
from lev_lib2 import *
LB = os.path.join(HERE, "lev_blocks"); B = 200; BB = 10; NB = B // BB
MODELS = [("GJR_TGT", "gjr", 4), ("EGARCH_TGT", "egarch", 4), ("GJR_TGT_AR1", "gjr_ar1", 4)]
IDX = {m[0]: i for i, m in enumerate(MODELS)}
X = read_col(1); N = len(X)
MAIN = 2026122031
BSEEDS = np.random.SeedSequence([MAIN, 1]).spawn(len(MODELS) * NB); OSEEDS = np.random.SeedSequence([MAIN, 2]).spawn(len(MODELS))
JIT = np.random.SeedSequence([MAIN, 3]).spawn(len(MODELS) * NB)
def jl(path, obj): json.dump(obj, open(path + ".tmp", "w"), default=float); os.replace(path + ".tmp", path)
def lg(u): return math.log(u / (1 - u))
def pinv(p): return lg((p - P_LO) / (P_HI - P_LO))
def pqinv(pq): return lg((pq - PQ_LO) / (PQ_HI - PQ_LO))

def best_fit(vk, ik, starts):
    """: , , < 0.01( 6 ), ( lev_worker )."""
    best = None; log = []
    for st in starts:
        cur = fit(X, vk, ik, list(st)); n = 0
        while n < 6:
            nxt = fit(X, vk, ik, list(cur[0])); n += 1
            if nxt[1] is None: break
            if cur[1] is None or nxt[1]["nll"] < cur[1]["nll"] - 0.01: cur = nxt
            else:
                if nxt[1]["nll"] < cur[1]["nll"]: cur = nxt
                break
        log.append(None if cur[1] is None else cur[1]["nll"])
        if cur[1] is not None and (best is None or cur[1]["nll"] < best[1]["nll"]): best = cur
    return best, log

def core(name, vk, ik):
    f = os.path.join(LB, f"core_{name}.json")
    if os.path.exists(f): return json.load(open(f))
    base = base_vk(vk); at = json.load(open(os.path.join(LB, f"fit_{base.upper()}_AT.json")))["th0"]   # GJR_AT / EGARCH_AT
    nuL = 2.05 + math.exp(at[4]); nuR = 2.05 + math.exp(at[5])
    starts = []
    for p in (2.0, 1.5, 1.2):                       # p = 2(AT , p*q = ν), 1.5, 1.2; p*q AT ν
        s = list(at[:4]) + [pinv(p), pqinv(nuL), pqinv(nuR), at[7]]
        starts.append(s + ([0.0] if is_ar(vk) else []))
    if is_ar(vk):                                   # : GJR_TGT + φ = 0
        starts.append(list(core("GJR_TGT", "gjr", 4)["th"]) + [0.0])
    (th, p, z, ok), log = best_fit(vk, ik, starts)
    out = dict(th=list(map(float, th)), par=p, converged=ok, start_nlls=log); jl(f, out); return out

def fit_stage(name, vk, ik):
    f = os.path.join(LB, f"fit_{name}.json")
    c = core(name, vk, ik); th0 = np.array(c["th"]); par0 = c["par"]; _, z0 = filt(X, th0, vk, ik)
    rng = np.random.default_rng(OSEEDS[IDX[name]]); q0 = qfn(ik, par0)
    S = [spectrum_hybrid(z0, q0, SIG, rng, return_bins=True) for _ in range(25)]
    obs5 = [np.mean([u[j] for u in S[:5]], 0).tolist() for j in range(3)]
    kl20 = dict(F=[u[0].tolist() for u in S[5:]], Fc=[u[1].tolist() for u in S[5:]], Ft=[u[2].tolist() for u in S[5:]])
    _, _, gpd = spliced_density(z0)
    jl(f, dict(name=name, vk=vk, ik=ik, th0=list(map(float, th0)), par0=par0, converged=c["converged"], start_nlls=c["start_nlls"], obs5=obs5, obs20=kl20, gpd=gpd,
               garch_nll_same_innov=None, resid_skew=float(stats.skew(z0)), n=N))
    return json.load(open(f))

def boot_block(name, vk, ik, b, fs):
    th0 = np.array(fs["th0"]); par0 = fs["par0"]; sq = BSEEDS[IDX[name] * NB + b]; rr = np.random.default_rng(sq); jr = np.random.default_rng(JIT[IDX[name] * NB + b])
    recs = []
    for i in range(BB):
        xs = simulate(par0, N, ik, rr); tries = 0
        th, p, z, ok = fit(xs, vk, ik, list(th0)); tries = 1
        if p is None or not ok:
            th2, p2, z2, ok2 = fit(xs, vk, ik, list(th0 + 0.1 * jr.standard_normal(len(th0)))); tries = 2
            if p2 is not None and (p is None or ok2 or p2["nll"] < p["nll"]): th, p, z, ok = th2, p2, z2, ok2
        if p is None: recs.append(dict(failed=True, tries=tries)); continue
        S = [spectrum_hybrid(z, qfn(ik, p), SIG, rr, return_bins=True) for _ in range(5)]
        recs.append(dict(failed=False, converged=bool(ok), tries=tries, nll=p["nll"], F=np.mean([u[0] for u in S], 0).tolist(), Fc=np.mean([u[1] for u in S], 0).tolist(), Ft=np.mean([u[2] for u in S], 0).tolist()))
    return dict(name=name, b=b, recs=recs)

def aggregate(name):
    fs = json.load(open(os.path.join(LB, f"fit_{name}.json"))); recs = []
    for b in range(NB): recs += json.load(open(os.path.join(LB, f"{name}_b{b:02d}.json")))["recs"]
    ok = [r for r in recs if not r["failed"]]; conv = [r for r in ok if r["converged"]]
    def pv(rs):
        if len(rs) < 20: return None
        nF = np.array([r["F"] for r in rs]); mu, sd = nF.mean(0), nF.std(0, ddof=1); nmax = ((nF - mu) / sd).max(1)
        F0 = np.array(fs["obs5"][0]); z = (F0 - mu) / sd
        return float((1 + (nmax >= z.max()).sum()) / (len(rs) + 1)), z, mu, sd, nF
    p_main, z, mu0, sd0, nF = pv(ok); r2 = pv(conv)
    nC = np.array([r["Fc"] for r in ok]); nT = np.array([r["Ft"] for r in ok])
    k20 = [(kl_int(np.array(F) - mu0, SIG), kl_int(np.array(Fc) - nC.mean(0), SIG), kl_int(np.array(Ft) - nT.mean(0), SIG))
           for F, Fc, Ft in zip(fs["obs20"]["F"], fs["obs20"]["Fc"], fs["obs20"]["Ft"])]
    k5 = (kl_int(np.array(fs["obs5"][0]) - mu0, SIG), kl_int(np.array(fs["obs5"][1]) - nC.mean(0), SIG), kl_int(np.array(fs["obs5"][2]) - nT.mean(0), SIG))
    F0 = np.array(fs["obs5"][0])
    out = dict(name=name, vk=fs["vk"], ik=fs["ik"], params=fs["par0"], nll=fs["par0"]["nll"], garch_nll_same_innov=fs["garch_nll_same_innov"], converged_obs=fs["converged"], start_nlls=fs.get("start_nlls"),
               B=B, B_used=len(ok), n_failed=len(recs) - len(ok), n_maxiter_kept=len(ok) - len(conv), n_retry=int(sum(r["tries"] == 2 for r in recs)),
               p=p_main, p_converged_only=(r2[0] if r2 else None), B_converged=len(conv),
               sigma_star=float(SIG[np.argmax(z)]), z_by_sigma=z.tolist(), p_by_sigma=[float((1 + (nF[:, k] >= F0[k]).sum()) / (len(ok) + 1)) for k in range(len(SIG))],
               KL20_med=dict(total=float(np.median([k[0] for k in k20])), center=float(np.median([k[1] for k in k20])), tail=float(np.median([k[2] for k in k20])),
                             q25_total=float(np.quantile([k[0] for k in k20], .25)), q75_total=float(np.quantile([k[0] for k in k20], .75))),
               KL5=dict(total=k5[0], center=k5[1], tail=k5[2]), KL_null_sd=float(np.std([kl_int(f - mu0, SIG) for f in nF], ddof=1)),
               gpd=fs["gpd"], resid_skew=fs["resid_skew"])
    jl(os.path.join(HERE, "results", f"lev_agg_{name}.json"), out); return out

def claim(path):
    try: os.close(os.open(path + ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)); return True
    except FileExistsError: return False

def main():
    want = sys.argv[1].split(",")
    t0 = time.time()
    while True:
        busy = False; did = False
        for name, vk, ik in [m for w in want for m in MODELS if m[0] == w]:
            fp = os.path.join(LB, f"fit_{name}.json")
            if not os.path.exists(fp):
                if claim(fp):
                    t1 = time.time(); fs = fit_stage(name, vk, ik); did = True
                    print(f"[{name}] nll={fs['par0']['nll']:.3f} ={fs['converged']} nll={fs['start_nlls']} {time.time()-t1:.0f}s", flush=True)
                else: busy = True; continue
            fs = json.load(open(fp)); allbd = True
            for b in range(NB):
                bp = os.path.join(LB, f"{name}_b{b:02d}.json")
                if os.path.exists(bp): continue
                allbd = False
                if claim(bp):
                    t1 = time.time(); r = boot_block(name, vk, ik, b, fs); jl(bp, r); did = True
                    nf = sum(x["failed"] for x in r["recs"]); print(f"[{name}] {b} {nf} {time.time()-t1:.0f}s {time.time()-t0:.0f}s", flush=True)
                    break
            if allbd and not os.path.exists(os.path.join(HERE, "results", f"lev_agg_{name}.json")):
                if claim(os.path.join(HERE, "results", f"lev_agg_{name}.json")):
                    a = aggregate(name); print(f"[{name}] p={a['p']:.4f}", flush=True)
                else: busy = True
            elif not allbd: busy = True
            if did: break
        if not did:
            if not busy: break
            time.sleep(20)
    print("WORKER DONE", flush=True)
main()
