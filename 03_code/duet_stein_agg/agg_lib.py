""", , sample KSD. numpy, scipy."""
import sys, os, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "duet_lib"))
from i12_full_lib import SIG, ksd_imq, ad_stat, mix_rvs, ALTS

CS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]; C1 = 6        # c = 1 CS
BS = 50; NREP = 1000; M = 5; EPS = 0.05; SW0 = 0.1

# ---------- : ( SeedSequence(2026122019)) ----------
CELLS = {"main_n2000": (2000, SW0), "n1000": (1000, SW0), "n4000": (4000, SW0),
         "w_half_n2000": (2000, SW0 / 2), "w_double_n2000": (2000, SW0 * 2)}
def spike(n, sw, r):
    s_main = math.sqrt((1 - EPS * sw**2) / (1 - EPS)); return mix_rvs(n, [1 - EPS, EPS], [0, 0], [s_main, sw], r)
CANON1 = []
for n in (1000, 2000, 4000):
    for role in ("null1", "null2", "size"):
        for b in range(NREP // BS): CANON1.append((role, n, "-", b))
for cell in CELLS:
    for b in range(NREP // BS): CANON1.append(("alt", CELLS[cell][0], cell, b))
SEEDS1 = np.random.SeedSequence(2026122019).spawn(len(CANON1))
def jid1(j): return f"{j[0]}_{j[1]}_{j[2]}_{j[3]:03d}"

# ---------- : n = 500 t5, , ( SeedSequence(2026122052)) ----------
ALT2 = {"t5": "A3_t5_heavy", "skew": "A5_skewed", "bimodal": "A2_bimodal"}
CANON2 = []
for role in ("null1", "null2", "size"):
    for b in range(NREP // BS): CANON2.append((role, 500, "-", b))
for cell in ALT2:
    for b in range(NREP // BS): CANON2.append(("alt", 500, cell, b))
SEEDS2 = np.random.SeedSequence(2026122052).spawn(len(CANON2))
def jid2(j): return f"p2_{j[0]}_{j[1]}_{j[2]}_{j[3]:03d}"

def all_jobs():
    """[( , , )], sample , ."""
    L = [(jid1(j), 1, j) for j in CANON1] + [(jid2(j), 2, j) for j in CANON2]
    return sorted(L, key=lambda t: (-t[2][1], t[0]))

def replay_spectrum(x, rng, M=M):
    """M spectrum_hybrid rng ( ): permutation(n); sigma: standard_normal(len(E)), 
 centre >= 10 permutation(centre )."""
    n = len(x)
    for _ in range(M):
        perm = rng.permutation(n); a, b, e = np.array_split(perm, 3)
        A, Bh, E = x[a], x[b], x[e]
        lo, hi = np.quantile(np.concatenate([A, Bh]), [0.05, 0.95])
        for s in SIG:
            y = E + s * rng.standard_normal(len(E))
            m = int(((y >= lo) & (y <= hi)).sum())
            if m >= 10: rng.permutation(m)

def ksd_multi(x, cs=CS, blk=800):
    """IMQ (beta = -1/2, -x)KSD U , c . 
 u = x y b^-1/2 + (1 - d^2) b^-3/2 - 3 d^2 b^-5/2, b = c^2 + d^2; n(n-1). 
 GPU torch(float64), c = 1 ."""
    x = np.asarray(x, float); n = len(x); res = np.zeros(len(cs))
    for i in range(0, n, blk):
        xi = x[i:i + blk, None]; d2 = (xi - x[None, :]) ** 2; xy = xi * x[None, :]
        jj = np.arange(i, min(i + blk, n))
        for q, c in enumerate(cs):
            ib = 1.0 / (c * c + d2); k = np.sqrt(ib); k3 = k * ib
            u = xy * k + (1 - d2) * k3 - 3 * d2 * k3 * ib
            u[jj - i, jj] = 0; res[q] += u.sum()
    return res / (n * (n - 1))

def gen_block(part, j):
    """sample , sample x."""
    role, n, cell, b = j
    rng = np.random.default_rng((SEEDS1[CANON1.index(j)] if part == 1 else SEEDS2[CANON2.index(j)]))
    for _ in range(BS):
        if role != "alt": x = rng.standard_normal(n)
        else: x = spike(n, CELLS[cell][1], rng) if part == 1 else ALTS[ALT2[cell]](n, rng)
        yield x
        replay_spectrum(x, rng)   # sample 5 ,
