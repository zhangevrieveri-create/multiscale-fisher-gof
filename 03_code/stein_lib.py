""": Stein ( ), KSD , ."""
import sys, os, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "duet_lib"))
from i12_full_lib import SIG, ksd_imq, ad_stat

def stein_direct(x, sigmas=SIG):
    """(O(n^2)), explore_stein_grid.py: h^2 = 2 sigma^2, n(n-1)."""
    n = len(x); d = x[:, None] - x[None, :]; d2 = d * d; xy = x[:, None] * x[None, :]; out = []
    for s in sigmas:
        h2 = 2 * s * s; k = np.exp(-d2 / (2 * h2)); u = k * (xy - d2 / h2 + 1 / h2 - d2 / h2**2)
        out.append((u.sum() - np.trace(u)) / (n * (n - 1)))
    return np.array(out)

def stein_grid(x, sigmas=SIG, ratio=8.0, ext=8.0, chunk=400):
    """. 
 k(d) = exp(-d^2/(4 s^2)) = 2 s sqrt(pi) * int phi_s(x-t) phi_s(y-t) dt, Stein u(x,y) = int A_t(x) A_t(y) dt * 2 s sqrt(pi), 
 A_t(x) = phi_s(t-x) * ( -x + (t-x)/s^2 )(Stein phi_s(.-t), -x). 
 sum_{i,j} u_ij = 2 s sqrt(pi) * int (sum_i A_t(x_i))^2 dt; u_ii = x_i^2 + 1/(2 s^2) . 
 , <= s/ratio, [min-ext*s, max+ext*s]."""
    x = np.asarray(x, float); n = len(x); out = []; sx2 = float((x * x).sum())
    for s in sigmas:
        m = int(math.ceil((x.max() - x.min() + 2 * ext * s) / (s / ratio))) + 1
        t = np.linspace(x.min() - ext * s, x.max() + ext * s, m); dt = t[1] - t[0]
        tot = 0.0
        for i in range(0, m, chunk):
            tt = t[i:i + chunk]; dd = tt[:, None] - x[None, :]
            ph = np.exp(-dd * dd / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
            a = (ph * (-x[None, :] + dd / (s * s))).sum(1)
            tot += float((a * a).sum())
        tot *= dt
        full = 2 * s * math.sqrt(math.pi) * tot
        out.append((full - sx2 - n / (2 * s * s)) / (n * (n - 1)))
    return np.array(out)

def ksd_multi(x, cs, beta=-0.5, blk=800):
    """IMQ (beta = -1/2) KSD U , c ; ksd_imq . 
 u = x y b^-1/2 + (1 - d^2) b^-3/2 - 3 d^2 b^-5/2, b = c^2 + d^2, -x. ."""
    x = np.asarray(x, float); n = len(x); res = np.zeros(len(cs))
    for i in range(0, n, blk):
        xi = x[i:i + blk, None]; d2 = (xi - x[None, :]) ** 2; xy = xi * x[None, :]
        jj = np.arange(i, min(i + blk, n))
        for q, c in enumerate(cs):
            b = c * c + d2; ib = 1.0 / b; k = np.sqrt(ib); k3 = k * ib
            u = xy * k + (1 - d2) * k3 - 3 * d2 * k3 * ib
            u[jj - i, jj] = 0; res[q] += u.sum()
    return res / (n * (n - 1))

def replay_spectrum(x, rng, M=5):
    """spike_lib.raw M spectrum_hybrid rng ( ). 
 spectrum_hybrid : permutation(n); sigma: standard_normal(len(E)), mom (centre >= 10 )permutation(centre )."""
    n = len(x)
    for _ in range(M):
        perm = rng.permutation(n); a, b, e = np.array_split(perm, 3)
        A, Bh, E = x[a], x[b], x[e]
        lo, hi = np.quantile(np.concatenate([A, Bh]), [0.05, 0.95])
        for s in SIG:
            y = E + s * rng.standard_normal(len(E))
            m = int(((y >= lo) & (y <= hi)).sum())
            if m >= 10: rng.permutation(m)
