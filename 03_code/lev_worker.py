"""worker: + . worker (O_EXCL ), . 
 : python lev_worker.py [ ,...] MODELS. ."""
import sys, os, json, time, math
import numpy as np
from lev_lib import *
LB = os.path.join(HERE, "lev_blocks"); B = 200; BB = 10; NB = B // BB
MODELS = [("ctrl_GARCH_t", "garch", 1), ("GJR_AT", "gjr", 3), ("GJR_t", "gjr", 1), ("GJR_skt", "gjr", 2),
          ("EGARCH_AT", "egarch", 3), ("EGARCH_t", "egarch", 1), ("EGARCH_skt", "egarch", 2)]
IDX = {m[0]: i for i, m in enumerate(MODELS)}
X = read_col(1); N = len(X)
BSEEDS = np.random.SeedSequence(2026122021).spawn(len(MODELS) * NB); OSEEDS = np.random.SeedSequence(2026122022).spawn(len(MODELS))
JIT = np.random.SeedSequence(2026122023).spawn(len(MODELS) * NB)
def jl(path, obj): json.dump(obj, open(path + ".tmp", "w"), default=float); os.replace(path + ".tmp", path)

def best_fit(vk, ik, starts):
    """: , , < 0.01( 6 ), ."""
    best = None
    for st in starts:
        cur = fit(X, vk, ik, list(st)); n = 0
        while n < 6:
            nxt = fit(X, vk, ik, list(cur[0])); n += 1
            if nxt[1] is None: break
            if cur[1] is None or nxt[1]["nll"] < cur[1]["nll"] - 0.01: cur = nxt
            else:
                if nxt[1]["nll"] < cur[1]["nll"]: cur = nxt
                break
        if cur[1] is not None and (best is None or cur[1]["nll"] < best[1]["nll"]): best = cur
    return best

def core(vk, ik):
    """(vk, ik) ; ctrl duet ( , t )."""
    f = os.path.join(LB, f"core_{vk}_{ik}.json")
    if os.path.exists(f): return json.load(open(f))
    if vk == "garch":
        if ik == 1: th, p, z, ok = fit(X, "garch", 1)
        else:
            t1 = core("garch", 1)["th"]; st = list(t1[:5]) + ([0.0] if ik == 2 else [t1[4], 0.0])
            th, p, z, ok = fit_restart(X, "garch", ik, st)
            if ik == 3 or ik == 2:
                pass
    else:
        starts = []
        g = core("garch", ik)
        if vk == "gjr": starts.append(list(g["th"]) + [0.0])
        if ik > 1:
            t1 = core(vk, 1)["th"]; sh = {2: [t1[4], 0.0], 3: [t1[4], t1[4], 0.0]}[ik]
            starts.append(list(t1[:4]) + sh + [t1[-1]])
        if not starts or vk == "egarch": starts.append(default_start(X, vk, ik) if vk == "gjr" else
            [X.mean(), (1 - 0.97) * math.log(X.var()), 0.1, math.log(0.97 / 0.03)] + default_start(X, vk, ik)[4:])
        th, p, z, ok = best_fit(vk, ik, starts)
    out = dict(th=list(map(float, th)), par=p, converged=ok); jl(f, out); return out

def fit_stage(name, vk, ik):
    f = os.path.join(LB, f"fit_{name}.json")
    c = core(vk, ik); th0 = np.array(c["th"]); par0 = c["par"]; _, z0 = filt(X, th0, vk, ik)
    rng = np.random.default_rng(OSEEDS[IDX[name]]); q0 = qfn(ik, par0)
    S = [spectrum_hybrid(z0, q0, SIG, rng, return_bins=True) for _ in range(25)]
    obs5 = [np.mean([u[j] for u in S[:5]], 0).tolist() for j in range(3)]          # p : 5 mean
    kl20 = dict(F=[u[0].tolist() for u in S[5:]], Fc=[u[1].tolist() for u in S[5:]], Ft=[u[2].tolist() for u in S[5:]])  # KL : 20
    _, _, gpd = spliced_density(z0)
    base = core("garch", ik)["par"]["nll"] if vk != "garch" else None
    jl(f, dict(name=name, vk=vk, ik=ik, th0=list(map(float, th0)), par0=par0, converged=c["converged"], obs5=obs5, obs20=kl20, gpd=gpd,
               garch_nll_same_innov=base, resid_skew=float(stats.skew(z0)), n=N))
    return json.load(open(f))

def boot_block(name, vk, ik, b, fs):
    th0 = np.array(fs["th0"]); par0 = fs["par0"]; sq = BSEEDS[IDX[name] * NB + b]; rr = np.random.default_rng(sq); jr = np.random.default_rng(JIT[IDX[name] * NB + b])
    recs = []
    for i in range(BB):
        xs = simulate(par0, N, ik, rr); tries = 0
        th, p, z, ok = fit(xs, vk, ik, list(th0)); tries = 1
        if p is None or not ok:
            th2, p2, z2, ok2 = fit(xs, vk, ik, list(th0 + 0.1 * jr.standard_normal(len(th0)))); tries = 2   # (th0 )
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
    out = dict(name=name, vk=fs["vk"], ik=fs["ik"], params=fs["par0"], nll=fs["par0"]["nll"], garch_nll_same_innov=fs["garch_nll_same_innov"], converged_obs=fs["converged"],
               B=B, B_used=len(ok), n_failed=len(recs) - len(ok), n_maxiter_kept=len(ok) - len(conv), n_retry=int(sum(r["tries"] == 2 for r in recs)),
               p=p_main, p_converged_only=(r2[0] if r2 else None), B_converged=len(conv),
               sigma_star=float(SIG[np.argmax(z)]), z_by_sigma=z.tolist(), p_by_sigma=[float((1 + (nF[:, k] >= F0[k]).sum()) / (len(ok) + 1)) for k in range(len(SIG))],
               KL20_med=dict(total=float(np.median([k[0] for k in k20])), center=float(np.median([k[1] for k in k20])), tail=float(np.median([k[2] for k in k20])),
                             q25_total=float(np.quantile([k[0] for k in k20], .25)), q75_total=float(np.quantile([k[0] for k in k20], .75))),
               KL5=dict(total=k5[0], center=k5[1], tail=k5[2]), KL_null_sd=float(np.std([kl_int(f - mu0, SIG) for f in nF], ddof=1)),
               gpd=fs["gpd"], resid_skew=fs["resid_skew"])
    jl(os.path.join(HERE, "results", f"lev_agg_{name}.json"), out); return out

def gate_state():
    g = os.path.join(LB, "ctrl_gate.txt")
    return open(g).read().strip() if os.path.exists(g) else None

def claim(path):
    try: os.close(os.open(path + ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)); return True
    except FileExistsError: return False

def main():
    want = sys.argv[1].split(",") if len(sys.argv) > 1 else [m[0] for m in MODELS]
    t0 = time.time()
    while True:
        busy = False; did = False
        for name, vk, ik in MODELS:
            if name not in want: continue
            if name != "ctrl_GARCH_t":
                st = gate_state()
                if st is None: busy = True; continue          #
                if st.startswith("FAIL"): continue
            fp = os.path.join(LB, f"fit_{name}.json")
            if not os.path.exists(fp):
                if claim(fp):
                    t1 = time.time(); fs = fit_stage(name, vk, ik); did = True
                    print(f"[{name}] nll={fs['par0']['nll']:.3f} ={fs['converged']} {time.time()-t1:.0f}s", flush=True)
                    if name == "ctrl_GARCH_t" and abs(fs["par0"]["nll"] - 6851.5) > 0.5:
                        open(os.path.join(LB, "ctrl_gate.txt"), "w").write(f"FAIL nll={fs['par0']['nll']}"); print(" nll , ", flush=True); return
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
            else:
                pass
            if allbd and not os.path.exists(os.path.join(HERE, "results", f"lev_agg_{name}.json")):
                a = aggregate(name); print(f"[{name}] p={a['p']:.4f}", flush=True)
                if name == "ctrl_GARCH_t":
                    ok = abs(a["nll"] - 6851.5) <= 0.5 and a["p"] <= 0.02
                    open(os.path.join(LB, "ctrl_gate.txt"), "w").write(("PASS" if ok else "FAIL") + f" nll={a['nll']} p={a['p']}"); print(" ", ok, flush=True)
            elif not allbd: busy = True
            if did: break
        if not did:
            if not busy: break
            time.sleep(20)
    print("WORKER DONE", flush=True)
main()
