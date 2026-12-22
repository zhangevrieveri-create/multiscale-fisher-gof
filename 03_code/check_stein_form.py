"""Stein ( 3.3 ): 
 , h = sqrt(2) sigma KSD^2 = 2 sqrt(pi) sigma * int g(y)^2 dy, g(y) = int phi_sigma(y - x) {s_q(x) - s_p(x)} p(x) dx; 
 N(mu, tau^2) g = (1 + sigma^2/tau^2) p_sigma (s_{q,sigma} - s_{p,sigma}). 
 Stein ( s_p), . results/check_stein_form.json."""
import json, numpy as np
x = np.linspace(-12, 12, 4801); dx = x[1] - x[0]
phi = lambda z, s: np.exp(-z ** 2 / (2 * s ** 2)) / np.sqrt(2 * np.pi * s ** 2)
def mix(w, m, s):
    p = sum(wi * phi(x - mi, si) for wi, mi, si in zip(w, m, s)); dp = sum(wi * phi(x - mi, si) * (-(x - mi) / si ** 2) for wi, mi, si in zip(w, m, s)); return p, dp / p
def lhs(p, sq, sig):
    h2 = 2 * sig ** 2; D = x[:, None] - x[None, :]; k = np.exp(-D ** 2 / (2 * h2))
    u = sq[:, None] * sq[None, :] * k + sq[:, None] * (D / h2) * k + sq[None, :] * (-D / h2) * k + (1 / h2 - D ** 2 / h2 ** 2) * k
    return float(p @ u @ p * dx * dx)
def rhs(p, sp, sq, sig):
    K = phi(x[:, None] - x[None, :], sig); g = K @ ((sq - sp) * p) * dx; return float(2 * np.sqrt(np.pi) * sig * np.sum(g ** 2) * dx), g
out = []
p, sp = mix([0.6, 0.4], [-0.5, 0.9], [0.8, 0.6])
# (i) : t (nu = 6, c = 0.9), -(nu + 1) x / (nu c^2 + x^2)
nu, c = 6.0, 0.9; sq_t = -(nu + 1) * x / (nu * c ** 2 + x ** 2)
# (ii) N(mu, tau^2)
mu, tau = 0.2, 1.3; sq_g = -(x - mu) / tau ** 2
for sig in (0.1, 0.3, 0.7, 1.5):
    L = lhs(p, sq_t, sig); R, _ = rhs(p, sp, sq_t, sig); out.append(dict(model="scaled t", sigma=sig, lhs=L, rhs=R, rel=abs(L - R) / R))
    L = lhs(p, sq_g, sig); R, g = rhs(p, sp, sq_g, sig)
    K = phi(x[:, None] - x[None, :], sig); ps = K @ p * dx; dps = K @ (sp * p) * dx; sps = dps / np.maximum(ps, 1e-300); sqs = -(x - mu) / (tau ** 2 + sig ** 2)
    R2 = float(2 * np.sqrt(np.pi) * sig * (1 + sig ** 2 / tau ** 2) ** 2 * np.sum(ps ** 2 * (sqs - sps) ** 2) * dx)
    out.append(dict(model="Gaussian", sigma=sig, lhs=L, rhs=R, rhs_gaussian_form=R2, rel=abs(L - R) / R, rel_gaussian_form=abs(L - R2) / R2))
for o in out: print(o)
json.dump(out, open("results/check_stein_form.json", "w"), indent=1)
print("max rel err", max(max(o["rel"], o.get("rel_gaussian_form", 0)) for o in out))
