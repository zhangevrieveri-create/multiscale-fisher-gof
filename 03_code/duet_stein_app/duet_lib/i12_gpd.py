"""I1-2 tails ( , GPD). 

 ( ): 
- : A, B , E , ( ). 
- y 5% 95% (centre ): ( = sigma), 
 ( ). 
- 5% (tails ): 「centre ＋ GPD」 ( ; 
 5% tails , , , ), 
 N(0, sigma^2) ; GPD ( 0), . 
 tails , mean. 
- F_hat(sigma) = (centre )× centre ＋ (1/n)× tails ."""
import math
import numpy as np
from scipy import stats
from scipy.signal import fftconvolve

_trapz = getattr(np, 'trapezoid', None) or np.trapz   # numpy 2 ( numpy 1.26 np.trapz, )
L, H = 60.0, 0.002
GRID = np.arange(-L, L + H / 2, H)

def kde_score(y, x, s):
    out = np.empty(len(y))
    for i in range(0, len(y), 1000):
        dd = y[i:i + 1000, None] - x[None, :]; lw = -0.5 * (dd / s) ** 2
        w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        out[i:i + 1000] = -(w * dd).sum(1) / s**2
    return out

def spliced_density(x, pt=0.05):
    lo, hi = np.quantile(x, [pt, 1 - pt])
    h0 = 0.9 * min(x.std(), (np.quantile(x, .75) - np.quantile(x, .25)) / 1.34) * len(x) ** -0.2
    xs = np.sort(x)
    dens = np.zeros_like(GRID)
    mid = (GRID >= lo) & (GRID <= hi)
    # centre: ( lo..hi ),
    gm = GRID[mid]; acc = np.zeros(len(gm))
    for i in range(0, len(xs), 2000):
        acc += stats.norm.pdf((gm[:, None] - xs[None, i:i + 2000]) / h0).sum(1)
    dens[mid] = acc / (len(xs) * h0)
    # : GPD
    er = x[x > hi] - hi; el = lo - x[x < lo]
    cr, _, sr = stats.genpareto.fit(er, floc=0); cl, _, sl = stats.genpareto.fit(el, floc=0)
    # , GPD , 0, ; >= 0( )
    if cr < 0: cr, sr = 0.0, float(er.mean())
    if cl < 0: cl, sl = 0.0, float(el.mean())
    # centre ( GPD , )
    kde_at = lambda v: stats.norm.pdf((v - xs) / h0).sum() / (len(xs) * h0)
    dens[GRID > hi] = kde_at(hi) * stats.genpareto.pdf(GRID[GRID > hi] - hi, cr, 0, sr) / stats.genpareto.pdf(0, cr, 0, sr)
    dens[GRID < lo] = kde_at(lo) * stats.genpareto.pdf(lo - GRID[GRID < lo], cl, 0, sl) / stats.genpareto.pdf(0, cl, 0, sl)
    dens /= dens.sum() * H
    return dens, (lo, hi), dict(xi_right=float(cr), scale_right=float(sr), xi_left=float(cl), scale_left=float(sl))

def smoothed_score_table(dens, s):
    kx = np.arange(-10 * s, 10 * s + H / 2, H)
    pv = np.maximum(fftconvolve(dens, stats.norm.pdf(kx, 0, s) * H, mode="same"), 1e-300)
    return np.gradient(np.log(pv), H)

def mom(v, rng, K=10):
    if len(v) < K: return float(np.mean(v)) if len(v) else 0.0
    return float(np.median([b.mean() for b in np.array_split(rng.permutation(v), K)]))

def spectrum_hybrid(z, q_score, SIG, rng, return_bins=False):
    """z: ; q_score(y, s): . sigma F_hat, centre, tails ."""
    n = len(z); perm = rng.permutation(n); a, b, e = np.array_split(perm, 3)
    A, Bh, E = z[a], z[b], z[e]
    dA, (loA, hiA), _ = spliced_density(A); dB, (loB, hiB), _ = spliced_density(Bh)
    lo, hi = np.quantile(np.concatenate([A, Bh]), [0.05, 0.95])
    F, Fc, Ft = [], [], []
    for s in SIG:
        y = E + s * rng.standard_normal(len(E)); sq = q_score(y, s)
        tail = (y < lo) | (y > hi)
        dc = (sq[~tail] - kde_score(y[~tail], A, s)) * (sq[~tail] - kde_score(y[~tail], Bh, s))
        tA = np.interp(y[tail], GRID, smoothed_score_table(dA, s)); tB = np.interp(y[tail], GRID, smoothed_score_table(dB, s))
        dt = (sq[tail] - tA) * (sq[tail] - tB)
        fc = (~tail).mean() * mom(dc, rng); ft = dt.sum() / len(y)
        F.append(fc + ft); Fc.append(fc); Ft.append(ft)
    return (np.array(F), np.array(Fc), np.array(Ft)) if return_bins else np.array(F)

def spectrum_kde_mom(z, q_score, SIG, rng):
    """Replication helper script."""
    n = len(z); perm = rng.permutation(n); a, b, e = np.array_split(perm, 3)
    A, Bh, E = z[a], z[b], z[e]
    F = []
    for s in SIG:
        y = E + s * rng.standard_normal(len(E)); sq = q_score(y, s)
        F.append(mom((sq - kde_score(y, A, s)) * (sq - kde_score(y, Bh, s)), rng))
    return np.array(F)

def kl_int(F, SIG):
    t = SIG**2; return float(0.5 * (_trapz(F * t, np.log(t)) + F[-1] * t[-1]))
