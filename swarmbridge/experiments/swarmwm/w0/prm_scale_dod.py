"""Paired scene bootstrap of the change of arm contrasts between label-scaling levels (read only on predictions).
Same Wb (seed 0, 1000 resamples over the 186 test scenes) for every level, identical to prm_scale.run_offline."""
import json
import sys
from pathlib import Path

import numpy as np

W0 = "/mnt/c/Users/USER/Documents/SwarmBridge/swarmbridge/experiments/swarmwm/w0"
sys.path.insert(0, W0)
import prm_scale as PS  # noqa: E402

ROOT = Path("/mnt/c/Users/USER/Documents/SwarmBridge")
OUT = ROOT / "runs/swarmwm/prm/v2/scale/dod.json"
REFJ = ROOT / "runs/swarmwm/prm/v2/scale/offline_scale.json"
ARMS = ["S+AB", "S+AB+PRMg", "S+AB+PRM", "S+AB+PRMg+PRM"]
METRICS = ["U_per_dec", "U_at_send0.1", "U_at_send0.2", "U_at_send0.3"]
CONTR = {"HYB-ABPRMg": ("S+AB+PRMg+PRM", "S+AB+PRMg"), "PRM-ABPRMg": ("S+AB+PRM", "S+AB+PRMg"),
         "ABPRMg-AB": ("S+AB+PRMg", "S+AB")}
PAIRS = [("686cv", "n93"), ("686cv", "s300"), ("s500", "n93")]
NBOOT = 1000


def main():
    sp, alias, info = PS.make_splits()
    PS.SPLITS.update(sp)
    D = PS.data()
    levels = {k: v for k, v in PS.SCALE_LEVELS.items() if all(n in sp for n in v)}
    res, (est, bs, ref) = PS.eval_group(D, {k: {a: v for a in ARMS} for k, v in levels.items()}, NBOOT)
    # reproduction check against the stored point estimates and CIs
    old = json.load(open(REFJ))["scaling_E"]
    maxd = 0.0
    for lab in levels:
        for a in ARMS:
            for m in ("U_per_dec", "U_at_send0.1", "U_at_send0.2", "U_at_send0.3"):
                o = old["levels"][lab][a][m]
                n = res["levels"][lab][a][m]
                maxd = max(maxd, max(abs(x - y) for x, y in zip(o, n)))
    for lab in levels:
        for k, o in old["arm_contrasts"][lab].items():
            a, b = k.split(" - ")
            if a in ARMS and b in ARMS:
                for m in METRICS:
                    maxd = max(maxd, max(abs(x - y) for x, y in zip(o[m], res["arm_contrasts"][lab][k][m])))
    print("max abs difference to offline_scale.json (levels + arm contrasts, point and CI):", maxd, flush=True)
    assert res["n_scenes"] == old["n_scenes"] == 186

    def c(lab, name, m):
        a, b = CONTR[name]
        return est[(lab, a)][m] - est[(lab, b)][m], bs[(lab, a)][m] - bs[(lab, b)][m]

    out = dict(nboot=NBOOT, n_test_scenes=res["n_scenes"], n_rows=res["n_rows"], reproduction_max_abs_diff=maxd,
               train_scenes={k: [len(sp[n][0]) for n in v] for k, v in levels.items()}, metrics=METRICS,
               contrast_definitions={k: list(v) for k, v in CONTR.items()},
               levels={l: {a: {m: res["levels"][l][a][m] for m in METRICS} for a in ARMS} for l in levels},
               contrast_per_level={}, dod={}, growth={})
    for name in CONTR:
        for lab in levels:
            out["contrast_per_level"].setdefault(name, {})[lab] = {m: PS.ci(*c(lab, name, m)) for m in METRICS}
        for big, small in PAIRS:
            out["dod"].setdefault(name, {})[f"{big} - {small}"] = {
                m: PS.ci(c(big, name, m)[0] - c(small, name, m)[0], c(big, name, m)[1] - c(small, name, m)[1])
                for m in METRICS}
    for a in ARMS:
        for big, small in PAIRS:
            out["growth"].setdefault(a, {})[f"{big} - {small}"] = {
                m: PS.ci(est[(big, a)][m] - est[(small, a)][m], bs[(big, a)][m] - bs[(small, a)][m]) for m in METRICS}
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
