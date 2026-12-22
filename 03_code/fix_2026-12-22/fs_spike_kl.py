"""Average KL estimate for the spike alternative at n = 2,000, from the 1,000 stored samples in blocks/. Writes results/fix_2026-12-22/fs_spike_kl.json."""
import glob, json, os, numpy as np
if not hasattr(np, 'trapezoid'): np.trapezoid = np.trapz   # numpy < 2
C = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIG = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]); t = SIG ** 2; kl = lambda F: 0.5 * (np.trapezoid(F * t, np.log(t), axis=-1) + F[..., -1] * t[-1])
F = np.array(sum((json.load(open(p))['F'] for p in sorted(glob.glob(C + '/blocks/alt_2000_main_n2000_*.json'))), [])); sp = kl(F); assert len(sp) == 1000
out = dict(reps=len(sp), mean=float(sp.mean()), se=float(sp.std(ddof=1) / len(sp) ** .5)); print(out); json.dump(out, open(C + '/results/fix_2026-12-22/fs_spike_kl.json', 'w'))
