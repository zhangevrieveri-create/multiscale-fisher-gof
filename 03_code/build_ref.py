"""( , duet ) KSD AD sample duet_stein_agg/ref_checks.json."""
import json, os, sys
import spike_lib as SL
from stein_worker import CANON2, jid2, OUT
R = {}
for j in SL.CANON:
    d = json.load(open(os.path.join(SL.BLK, SL.jid(j) + ".json"))); R[SL.jid(j)] = dict(KSD=d["KSD"], AD=d["AD"])
for j in CANON2:
    f = os.path.join(OUT, jid2(j) + ".json")
    if os.path.exists(f): d = json.load(open(f)); R[jid2(j)] = dict(KSD=d["KSD"], AD=d["AD"])
json.dump(R, open("duet_stein_agg/ref_checks.json", "w")); print(len(R), " ")
