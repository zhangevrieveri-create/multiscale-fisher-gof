import json, os
from agg_lib import *
bad = []; miss = []
for name, part, j in all_jobs():
    f = os.path.join(HERE, "out", f"K_{name}.json")
    if not os.path.exists(f): miss.append(name); continue
    d = json.load(open(f))
    if not d["ok"] or len(d["KSDc"]) != BS: bad.append(name)
tot = len(all_jobs())
print(f"{tot - len(miss)} / {tot} ; {len(bad)} " + (f"：{bad[:10]}" if bad else ""))
if miss: print(" : ", miss[:10], "..." if len(miss) > 10 else "")
if not miss and not bad: print(f"{tot} , ")
