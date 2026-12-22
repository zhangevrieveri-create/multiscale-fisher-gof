"""I1-2 simulation: (centre ＋ , tails GPD) , , . 

 q = N(0,1). : 
 A0 ( )
 A1 N(0.3, 1) ( )
 A2 ( 1) ( )
 A3 t5( 1) (tails)
 A4 5% ( 1) ( )
 A5 : normal( 1.25, 0.75, 0, 1)( , tails )
n ∈ {500, 2000}, R = 200; q (B = 300). 
 : 
 MS ( )
 KL KL ( , sigma )
 KSD IMQ Stein 
 AD Anderson-Darling( N(0,1))
 CvM Cramér-von Mises( )
 : MS sigma, KL tails ."""
import json, sys, time, math
import numpy as np
from scipy import stats
from i12_gpd import spectrum_hybrid, kl_int
SIG = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0])
rng = np.random.default_rng(1231)
qs = lambda y, s: -y / (1 + s**2)

def mix_rvs(n, w, m, s, r):
    k = r.choice(len(w), size=n, p=w); return r.normal(np.array(m)[k], np.array(s)[k])
b = 0.8; sb = math.sqrt(1 - b**2); eps, sw = 0.05, 0.1; s_main = math.sqrt((1 - eps * sw**2) / (1 - eps)); nu = 5; tsc = math.sqrt((nu - 2) / nu)
sl, sr = 1.25, 0.75
tp_mean = 0.5 * math.sqrt(2 / math.pi) * (sr - sl)
tp_var = (sl**2 + sr**2) / 2 - tp_mean**2   # normal( )
def two_piece(n, r):
    z = np.abs(r.standard_normal(n)); sgn = r.random(n) < 0.5
    x = np.where(sgn, -sl * z, sr * z)
    return (x - tp_mean) / math.sqrt(tp_var)
ALTS = {
    "A0_null": lambda n, r: r.standard_normal(n),
    "A1_location_shift": lambda n, r: r.normal(0.3, 1, n),
    "A2_bimodal": lambda n, r: mix_rvs(n, [.5, .5], [-b, b], [sb, sb], r),
    "A3_t5_heavy": lambda n, r: tsc * r.standard_t(nu, n),
    "A4_narrow_spike": lambda n, r: mix_rvs(n, [1 - eps, eps], [0, 0], [s_main, sw], r),
    "A5_skewed": two_piece,
}

def ksd_imq(x, c=1.0, beta=-0.5):
    out = 0.0; n = len(x); sq = -x
    for i in range(0, n, 1000):
        d = x[i:i + 1000, None] - x[None, :]; base = c**2 + d**2; k = base**beta
        dkx = 2 * beta * d * base**(beta - 1); dky = -dkx
        dkxy = -2 * beta * base**(beta - 1) - 4 * beta * (beta - 1) * d**2 * base**(beta - 2)
        u = sq[i:i + 1000, None] * sq[None, :] * k + sq[i:i + 1000, None] * dky + sq[None, :] * dkx + dkxy
        jj = np.arange(i, min(i + 1000, n)); u[jj - i, jj] = 0
        out += u.sum()
    return out / (n * (n - 1))

def ad_stat(x):
    u = np.sort(stats.norm.cdf(x)); u = np.clip(u, 1e-12, 1 - 1e-12); n = len(u); i = np.arange(1, n + 1)
    return -n - np.mean((2 * i - 1) * (np.log(u) + np.log(1 - u[::-1])))

def cvm_stat(x):
    u = np.sort(stats.norm.cdf(x)); n = len(u); i = np.arange(1, n + 1)
    return 1 / (12 * n) + np.sum((u - (2 * i - 1) / (2 * n)) ** 2)

def all_stats(x):
    F, Fc, Ft = spectrum_hybrid(x, qs, SIG, rng, return_bins=True)
    return F, Fc, Ft, ksd_imq(x), ad_stat(x), cvm_stat(x)

