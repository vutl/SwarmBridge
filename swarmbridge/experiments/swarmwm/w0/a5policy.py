"""A5 closed-loop scoring rules (pre-registration a5-prereg.md sections 4 and 6).

Final models are trained on all 93 A5 scenes (labels cache of a5_analyse) and stored outside git (A5_MODELS). A rule
scores every sendable candidate at (r, f) with the PAIR5 features (feature sets S or S+C; the G column is never used
here) and sends the best one if its score exceeds the threshold; planning3 arm syntax a5-<rule>-T<thr>-R<rx>.
Rules: mlp_S, mlp_SC, gbdt_SC (learned), and the classical scores r_only, age_only, cov_only, analytic_lifetime.
Thresholds: a pre-declared grid of 5 per rule, chosen on the A5 decisions so that the offline send rate times mean bits
matches 0.03, 0.06, 0.09, 0.12, 0.15 kbit/s per receiver (frame interval 0.5 s); frozen before any design-scene run.
"""
import json
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
MODELS = Path(os.environ.get("A5_MODELS", "/home/uservutl/work/swarmwm/a5/models"))
RATES = (0.03, 0.06, 0.09, 0.12, 0.15)
LEARNED = {"mlp_S": ("mlp", "S"), "mlp_SC": ("mlp", "S+C"), "gbdt_SC": ("gbdt", "S+C")}
CLASSICAL = ("r_only", "age_only", "cov_only", "analytic_lifetime")
_CACHE = {}


def cols_of(feats, fs):
    nS = feats.index("frames_rem") + 1
    return list(range(nS)) if fs == "S" else list(range(len(feats) - 1))


class Rule:
    def __init__(self, name):
        self.name = name
        if name in LEARNED:
            self.m = pickle.load(open(MODELS / f"{name}.pkl", "rb"))

    def score(self, X, feats):
        X = np.nan_to_num(np.asarray(X, np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
        if self.name in CLASSICAL:
            import a5_analyse as A
            return A.classical_scores(X, feats)[self.name]
        m = self.m
        Z = X[:, m["cols"]]
        if m["kind"] == "gbdt":
            return m["model"].predict(Z)
        h = (Z - m["mu"]) / m["sd"]
        for i, (W, b) in enumerate(m["layers"]):
            h = h @ W + b
            if i < len(m["layers"]) - 1:
                h = h / (1.0 + np.exp(-h))
        return h[:, m["head"]] * m["ysd"][m["head"]]


def rule(name):
    if name not in _CACHE:
        _CACHE[name] = Rule(name)
    return _CACHE[name]


def action(scene, fc, table, inflight, sent_log, r, f, name, thr, rx):
    """planning3 hook: best candidate by the rule's score if above thr, else None."""
    import a5data as AD
    cands = fc.cands[0]
    if not cands:
        return None
    sim = SimpleNamespace(s=scene, r=r, own={f: fc.own[0]})
    X = AD.features(sim, f, table, inflight, cands, sent_log, {})
    s = rule(name).score(X, AD.FEATS)
    k = int(np.argmax(s))
    return cands[k] if s[k] > thr else None


# ----------------------------------------------------------------------------- training and thresholds
def train_final():
    import a5_analyse as A
    from sklearn.ensemble import HistGradientBoostingRegressor
    D = dict(np.load(A.CACHE, allow_pickle=False))
    feats = [str(x) for x in D["feats"]]
    labs = [str(x) for x in D["labs"]]
    X = np.nan_to_num(D["X"].astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    L = D["L"].astype(np.float64)
    heads = ["dTP", "dFP", "dFP_far", "dG4", "dE_loc", "L_valid", "dU"]
    Y = L[:, [labs.index(h) for h in heads]]
    U = L[:, labs.index("dU")]
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, (kind, fs) in LEARNED.items():
        cols = cols_of(feats, fs)
        if kind == "gbdt":
            mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X[:, cols], U)
            obj = dict(kind="gbdt", cols=cols, model=mdl)
        else:
            Xs = X[:, cols]
            net = mlp_train(Xs, Y, D["scene"])
            obj = dict(kind="mlp", cols=cols, **net, head=heads.index("dU"))
        pickle.dump(obj, open(MODELS / f"{name}.pkl", "wb"))
    return feats


def mlp_train(Xs, Y, groups, seed=0):
    import torch
    import a5_analyse as A
    mu, sd = Xs.mean(0), Xs.std(0) + 1e-6
    ysd = Y.std(0) + 1e-6
    state = {}                                       # the CV trainer, then its layers as numpy

    def hook(net):
        state["layers"] = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy())
                           for m in net if isinstance(m, torch.nn.Linear)]
    A.mlp_fit_predict(Xs, Y, Xs[:1], seed=seed, groups=groups, on_done=hook)
    return dict(mu=mu, sd=sd, ysd=ysd, layers=state["layers"])


def thresholds():
    """per rule: thresholds whose offline send rate x mean bits / 0.5 s matches RATES (A5 decisions, all arms)."""
    import a5_analyse as A
    D = dict(np.load(A.CACHE, allow_pickle=False))
    feats = [str(x) for x in D["feats"]]
    gid = A.groups_of(D)
    bits = D["M"][:, 4].astype(float)
    out = {}
    for name in list(LEARNED) + list(CLASSICAL):
        s = rule(name).score(D["X"], feats)
        ng = gid.max() + 1
        smax = np.full(ng, -np.inf)
        np.maximum.at(smax, gid, s)
        mb = float(bits.mean())
        out[name] = []
        for rate in RATES:
            q = min(rate * 1000 * 0.5 / mb, 1.0)                     # send fraction
            out[name].append(float(np.quantile(smax, 1 - q)) if q < 1 else float(smax.min() - 1))
    out["_mean_bits"] = float(bits.mean())
    return out


if __name__ == "__main__":
    feats = train_final()
    th = thresholds()
    json.dump(dict(design="a5-prereg.md s6", rates_kbit_s=RATES, thresholds=th),
              open(Path(__file__).resolve().parents[4] / "runs/swarmwm/a5/thresholds.json", "w"), indent=1)
    print(json.dumps(th, indent=1))
