"""Closed-loop receiver-belief scoring rules (receiver-belief.md section 5).

planning3 arm syntax a5-rxb_<set>-T<thr>-R<rx>, set in RULES. Each rule is the A5 GBDT on U trained on all 93 A5
scenes (round-2 labels) with the feature set of its arm; S+LB uses C-hat from an MLP (S, AB) -> FEAT_C trained on all 93
scenes, and its GBDT is trained on 2-fold cross-fitted C-hat (as offline). FB rules read the delayed digest of the
receiver's fused set that planning3 hands to observe() each frame; observe() returns the digest bits of that frame, which
planning3 adds to the arm's bits (charged).
Models and thresholds are stored outside git (RXB_MODELS); thresholds.json (rates as a5policy) goes to runs/swarmwm/rxb.
"""
import json
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rxbelief as RB  # noqa: E402

MODELS = Path(os.environ.get("RXB_MODELS", "/home/uservutl/work/swarmwm/rxb/models"))
ROOT = Path(__file__).resolve().parents[4]
RATES = (0.03, 0.06, 0.09, 0.12, 0.15)
FB_RULES = {f"SFB{t}{b[0]}": (t, b) for t, b in RB.FB_GRID}
RULES = ["S", "SL", "SAB", "SLB", "SC"] + list(FB_RULES)
FEAT_C = ["held", "held_age", "held_std", "held_u", "log_d2min", "eumin", "near_u", "near_score", "near_own", "n2",
          "n4", "infl_key", "infl_near", "u0", "s_rx"]
_M, _POSES, _HIST, _MSG = {}, {}, {}, {}


def belief_cols(rule):
    if rule == "SL":
        return RB.F_L
    if rule in ("SG", "SCG"):                        # geometry only (21/12 review; trained by `train SG`); SCG = SC + geo
        return RB.F_GEO
    if rule in ("SAB", "SLB"):
        return RB.F_BELIEF
    if rule in FB_RULES:
        t, b = FB_RULES[rule]
        return [f"fb{t}{b[0]}_{n}" for n in RB.F_FB1]
    return []


def design(S, Cb, F, rule, chat=None):
    fi = {n: i for i, n in enumerate(RB.FEATS)}
    B = F[:, [fi[n] for n in belief_cols(rule)]] if belief_cols(rule) else np.zeros((len(S), 0))
    if rule == "SC":
        return np.c_[S, Cb]
    if rule == "SCG":                                # privileged diagnostic SC + geometry (23/12 controls)
        return np.c_[S, Cb, B]
    if rule == "SLB":
        return np.c_[S, chat]
    if rule == "SAB":
        return np.c_[S, B]
    return np.c_[S, B]


# ----------------------------------------------------------------------------- training (offline, all 93 scenes)
def train(only=None):
    """only: rules to (re)train; their models are written and their thresholds merged into the existing
    thresholds.json; the other rules' models and thresholds are left untouched (used for SG, 21/12)."""
    import a5_analyse as AA
    import rxb_analyse as RA
    from sklearn.ensemble import HistGradientBoostingRegressor
    D, fbb = RA.load()
    m = D["has"]
    feats = [str(x) for x in D["feats"]]
    labs = [str(x) for x in D["labs"]]
    nS = feats.index("frames_rem") + 1
    X = np.nan_to_num(D["X"][m].astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6)
    F = np.nan_to_num(D["F"][m].astype(np.float64), nan=-1.0, posinf=1e6, neginf=-1e6)
    U = D["L"][m][:, labs.index("dU")].astype(np.float64)
    scene, arm, M = D["scene"][m], D["arm"][m], D["M"][m]
    S, Cb = X[:, :nS], X[:, [feats.index(c) for c in FEAT_C]]
    fi = {n: i for i, n in enumerate(RB.FEATS)}
    XA = np.c_[S, F[:, [fi[n] for n in RB.F_BELIEF]]]
    MODELS.mkdir(parents=True, exist_ok=True)
    rules = list(only) if only else RULES
    # C-hat MLP on all scenes (closed loop) and 2-fold cross-fitted C-hat (training rows of the SLB GBDT)
    state = {}

    def hook(net):
        import torch
        state["layers"] = [(mm.weight.detach().numpy().T.copy(), mm.bias.detach().numpy().copy())
                           for mm in net if isinstance(mm, torch.nn.Linear)]
    chat = None
    if "SLB" in rules:
        AA.mlp_fit_predict(XA, Cb, XA[:1], groups=scene, on_done=hook)
        chat_model = dict(mu=XA.mean(0), sd=XA.std(0) + 1e-6, ysd=Cb.std(0) + 1e-6, layers=state["layers"])
        pickle.dump(chat_model, open(MODELS / "chat_mlp.pkl", "wb"))
        us = np.unique(scene)
        half = set(np.random.default_rng(0).permutation(us)[:len(us) // 2].tolist())
        h = np.array([x in half for x in scene])
        chat = np.zeros_like(Cb)
        for a_, b_ in ((h, ~h), (~h, h)):
            chat[b_] = AA.mlp_fit_predict(XA[a_], Cb[a_], XA[b_], groups=scene[a_])
    gid = AA.groups_of(dict(scene=scene, arm=arm, M=M))
    bits = M[:, 4].astype(float)
    mb = float(bits.mean())
    dur = {}
    for p in sorted(RA.FEATDIR.glob("rxb_scene_*.npz")):
        z = np.load(p)
        dur[int(z["scene"])] = float(z["dur"])
    thr = {"_mean_bits": mb}
    for rule in rules:
        Xs = design(S, Cb, F, rule, chat)
        g = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Xs, U)
        pickle.dump(dict(rule=rule, model=g), open(MODELS / f"{rule}.pkl", "wb"))
        s = g.predict(Xs)
        smax = np.full(gid.max() + 1, -np.inf)
        np.maximum.at(smax, gid, s)
        fb_kbit = 0.0
        if rule in FB_RULES:                         # digest kbit/s per receiver, mean over the training trajectories
            t, b = FB_RULES[rule]
            vals = [tot / dur[s_] / 1000 for (s_, a_, r, tt, bb), tot in fbb.items() if tt == t and bb == RB.FB_Q[b][1]]
            fb_kbit = float(np.mean(vals))
        row = []
        for rate in RATES:
            q = (rate - fb_kbit) * 1000 * 0.5 / mb
            if q <= 0:
                row.append(None)                     # the digest alone exceeds the budget: infeasible at this rate
            else:
                q = min(q, 1.0)
                row.append(float(np.quantile(smax, 1 - q)) if q < 1 else float(smax.min() - 1))
        thr[rule] = row
        thr[f"_fb_kbit_{rule}"] = fb_kbit
        print(rule, row, f"fb {fb_kbit:.3f} kbit/s", flush=True)
    out = Path(os.environ.get("RXB_THR", str(ROOT / "runs/swarmwm/rxb/thresholds.json")))
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(design="receiver-belief.md s5", rates_kbit_s=RATES, thresholds=thr), open(out, "w"), indent=1)


# ----------------------------------------------------------------------------- closed loop
def _model(rule):
    if rule not in _M:
        _M[rule] = pickle.load(open(MODELS / f"{rule}.pkl", "rb"))["model"]
        if rule == "SLB" and "chat" not in _M:
            _M["chat"] = pickle.load(open(MODELS / "chat_mlp.pkl", "rb"))
    return _M[rule]


def _chat(XA):
    m = _M["chat"]
    h = (XA - m["mu"]) / m["sd"]
    for i, (W, b) in enumerate(m["layers"]):
        h = h @ W + b
        if i < len(m["layers"]) - 1:
            h = h / (1.0 + np.exp(-h))
    return h * m["ysd"]


def _poses(name):
    if name not in _POSES:
        _POSES.clear()
        _POSES[name] = json.load(open(RB.POSES))[name]
    return _POSES[name]


def _content(scene, snd, tid, sf):
    import planning as P1
    k = (scene.name, snd, tid, sf)
    if k not in _MSG:
        if len(_MSG) > 200000:
            _MSG.clear()
        p_, v_, var_ = scene.objt_msg(snd, tid, sf)
        pk, _ = P1.decoded_packet(snd, tid, p_, v_, var_, scene.T[sf])
        _MSG[k] = (np.asarray(pk[2], float), np.asarray(pk[3], float), np.asarray(pk[4], float), pk[5])
    return _MSG[k]


def observe(scene, rule, r, f, fused, n_own):
    """called by planning3 after the receiver fuses at frame f; stores the digest (FB rules) and returns its bits."""
    if rule not in FB_RULES:
        return 0
    t, b = FB_RULES[rule]
    key = (scene.name, rule, r)
    if f == 0:
        _HIST[key] = {}
    if f % t:
        return 0
    _HIST[key][f] = RB.digest(fused, n_own, RB.FB_Q[b][0])
    return RB.digest_bits(len(fused), RB.FB_Q[b][1])


def action(scene, fc, table, inflight, sent_log, r, f, rule, thr, rx, seed):
    import a5data as AD
    import coverage2 as C2
    import planning3 as P3
    cands = fc.cands[0]
    if not cands:
        return None
    sim = SimpleNamespace(s=scene, r=r, own={f: fc.own[0]})
    X = np.nan_to_num(AD.features(sim, f, table, inflight, cands, sent_log, {}).astype(np.float64), nan=0.0,
                      posinf=1e6, neginf=-1e6)
    nS = len(AD.FEAT_S)
    S, Cb = X[:, :nS], X[:, [AD.FEATS.index(c) for c in FEAT_C]]
    F = np.full((len(cands), len(RB.FEATS)), -1.0)
    if rule in ("SL", "SAB", "SLB", "SG"):
        poses = _poses(scene.name)
        for i, m in enumerate(cands):
            pkt = m[0]
            s, tid = int(pkt[0]), int(pkt[1])
            kn = RB.known_packets(sent_log, s, f, seed)
            cont = {(x[1], x[2], x[0]): _content(scene, x[1], x[2], x[0]) for x in kn}
            pose = (poses[f][r], poses[f][s])
            F[i, :len(RB.F_BELIEF)] = RB.belief_feats((s, tid), np.asarray(pkt[2], float), np.asarray(pkt[3], float),
                                                      np.asarray(pkt[4], float), f, scene.T, kn, cont, pose,
                                                      P3.validity, C2.MEM_S)
    elif rule in FB_RULES:
        t, b = FB_RULES[rule]
        fd = RB.digest_frame(f, t)
        dg = _HIST.get((scene.name, rule, r), {}).get(fd, []) if fd is not None else []
        tag = f"fb{t}{b[0]}"
        j0 = RB.FEATS.index(f"{tag}_ld2")
        for i, m in enumerate(cands):
            pkt = m[0]
            F[i, j0:j0 + len(RB.F_FB1)] = RB.fb_feats(np.asarray(pkt[2], float), np.asarray(pkt[4], float), dg, f, fd,
                                                      lambda e: P3.score((e[0], e[1], e[2]), rx))
    F = np.nan_to_num(F, nan=-1.0, posinf=1e6, neginf=-1e6)
    g = _model(rule)
    chat = None
    if rule == "SLB":
        fi = {n: i for i, n in enumerate(RB.FEATS)}
        chat = _chat(np.c_[S, F[:, [fi[n] for n in RB.F_BELIEF]]])
    sc = g.predict(design(S, Cb, F, rule, chat))
    k = int(np.argmax(sc))
    return cands[k] if sc[k] > thr else None


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "train":
    train(sys.argv[2].split(",") if len(sys.argv) > 2 else None)
