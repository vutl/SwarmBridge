"""Label scenes for the lossy-regime counterfactual labels (channel-regimes-design.md s8.4): from the 686-scene train
subset, rows 2-5 of each town (row-1 scenes, which hold the chan design/oof evaluation scenes, are excluded), 2 scenes
per row, numpy default_rng(2312). Writes the scene list and a timebase file restricted to it.
usage: chl_select.py subsets_full.json timebase_trainval_full.json out_dir"""
import json, sys
from pathlib import Path
import numpy as np
subs, tbf, out = sys.argv[1:]
out = Path(out)
pool = sorted(int(i) for i in json.load(open(subs))["subsets"]["686"])
tb = json.load(open(tbf))
g = np.random.default_rng(2312)
sel = []
for town in range(4):
    for row in range(1, 5):                                  # rows 2..5 (row 1 = scenes town*250 + 0..49)
        lo = town * 250 + row * 50
        cand = [i for i in pool if lo <= i < lo + 50]
        sel += sorted(int(x) for x in g.choice(cand, 2, replace=False))
names = ["scene_%04d" % i for i in sel]
assert len(names) == 32 and all(n in tb for n in names)
json.dump(dict(scenes=names, rule="686 subset, rows 2-5, 2/row, rng 2312"), open(out / "chl_scenes.json", "w"), indent=1)
json.dump({n: tb[n] for n in names}, open(out / "tb_chl.json", "w"))
json.dump({names[0]: tb[names[0]]}, open(out / "tb_chl_smoke.json", "w"))
print(" ".join(names))
