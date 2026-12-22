""": . duet (spectrum_hybrid mean, ksd_imq, ad_stat), ."""
import sys, os, json, math, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "duet_lib"))
from i12_full_lib import spectrum_hybrid, qs, SIG, ksd_imq, ad_stat, mix_rvs
BLK = os.path.join(HERE, "blocks"); os.makedirs(BLK, exist_ok=True)
M = 5; EPS = 0.05; SW0 = 0.1; BS = 50          # 50 sample
NREP = 1000
CELLS = {  # : -> (n, sw)
    "main_n2000": (2000, SW0), "n1000": (1000, SW0), "n4000": (4000, SW0),
    "w_half_n2000": (2000, SW0 / 2), "w_double_n2000": (2000, SW0 * 2)}

def spike(n, sw, r):
    s_main = math.sqrt((1 - EPS * sw**2) / (1 - EPS))      # = 1
    return mix_rvs(n, [1 - EPS, EPS], [0, 0], [s_main, sw], r)

def jobs_canonical():
    """: ( , n, , ). spawn, ."""
    L = []
    for n in (1000, 2000, 4000):
        for role in ("null1", "null2", "size"):
            for b in range(NREP // BS): L.append((role, n, "-", b))
    for cell in CELLS:
        for b in range(NREP // BS): L.append(("alt", CELLS[cell][0], cell, b))
    return L
CANON = jobs_canonical()
SEEDS = np.random.SeedSequence(2026122019).spawn(len(CANON))
def jid(j): return f"{j[0]}_{j[1]}_{j[2]}_{j[3]:03d}"
def seed_of(j): return SEEDS[CANON.index(j)]

def raw(x, rng):
    S = np.array([spectrum_hybrid(x, qs, SIG, rng) for _ in range(M)])
    return S.mean(0), float(ksd_imq(x)), float(ad_stat(x))

def run_block(j):
    role, n, cell, b = j; rng = np.random.default_rng(seed_of(j)); F, K, A = [], [], []
    for _ in range(BS):
        x = rng.standard_normal(n) if role != "alt" else spike(n, CELLS[cell][1], rng)
        f, k, a = raw(x, rng); F.append(f.tolist()); K.append(k); A.append(a)
    return dict(job=jid(j), F=F, KSD=K, AD=A)

def priority():
    order = []
    def add(n, cells):
        for role in ("null1", "null2", "size"):
            order.extend([j for j in CANON if j[0] == role and j[1] == n])
        for c in cells: order.extend([j for j in CANON if j[0] == "alt" and j[2] == c])
    # n=2000 , , , n=1000, n=4000
    for role in ("null1", "null2", "size"): order.extend([j for j in CANON if j[0] == role and j[1] == 2000])
    for c in ["main_n2000", "w_half_n2000", "w_double_n2000"]: order.extend([j for j in CANON if j[0] == "alt" and j[2] == c])
    add(1000, ["n1000"]); add(4000, ["n4000"])
    return order
