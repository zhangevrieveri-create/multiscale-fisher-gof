import sys, os, json, time
from spike_lib import *
t0 = time.time(); done = 0
for j in priority():
    f = os.path.join(BLK, jid(j) + ".json"); c = f + ".claim"
    if os.path.exists(f): continue
    try: fd = os.open(c, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.close(fd)
    except FileExistsError: continue
    t1 = time.time(); r = run_block(j)
    json.dump(r, open(f + ".tmp", "w")); os.replace(f + ".tmp", f); done += 1
    print(f"{jid(j)} {time.time()-t1:.0f}s {done} {time.time()-t0:.0f}s", flush=True)
print("WORKER DONE", flush=True)
