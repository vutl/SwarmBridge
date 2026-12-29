"""Extra thresholds of the count-label rules trained on the 93 scenes, for nominal rates below 0.03 kbit/s (validation-lock.md s3, rate coverage).
Same rule as prm_align.fit_rule: quantile of the best score of the training decisions. No model is fitted, no evaluation scene is read. Check: the
stored thresholds at 0.03-0.15 come out again (exit 3 otherwise).   usage: python -I lock_lowthr.py <out.json>"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prm_align as A  # noqa: E402
import prm_policy as PP  # noqa: E402
import prm_scale as PS  # noqa: E402

LOW = (0.0075, 0.015)


def main(out):
    A.load(geo=False)
    D, res = A.D, {}
    for rule, mdl, thr in (("ABPRMg", A.FROZEN / "ABPRMg.pkl", A.FROZEN_THR), ("S", A.W / "rxb/models/S.pkl", PS.ROOT / "runs/swarmwm/rxb/thresholds.json")):
        s = pickle.load(open(mdl, "rb"))["model"].predict(A.design(rule))
        top = np.full(D["gid"].max() + 1, -np.inf)
        np.maximum.at(top, D["gid"], s)
        t = {r: float(np.quantile(top, 1 - min(r * 500 / D["mb"], 1.0))) for r in LOW + tuple(PP.RATES)}
        old = json.load(open(thr))["thresholds"][rule]
        dif = max(abs(t[r] - o) for r, o in zip(PP.RATES, old))
        print(rule, {r: round(v, 4) for r, v in t.items()}, f"stored thresholds differ by at most {dif:.2g}", flush=True)
        if dif > 1e-9:
            sys.exit(3)
        res[rule] = [t[r] for r in LOW]
    json.dump(dict(design="validation-lock.md s3", rates_kbit_s=LOW, thresholds=res), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
