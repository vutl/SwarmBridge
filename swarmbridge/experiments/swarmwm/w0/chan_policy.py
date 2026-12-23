"""Receiver-belief rules under channel regimes (channel-regimes-design.md s3); called by chan_sim for a5-rxb_<rule>
arms with -CH<id>. The scorers are the reliable-regime rxb GBDTs (RXB_MODELS, utility conditional on delivery):
  S     sender-local features only (ledger from the sender view: ACKs, not the true arrivals)
  SG    S + geometry (rxb model SG.pkl)
  SAB   S + analytical belief, online (delay bounds known, no-ACK rate estimated per link, no ACK-loss model)
  SABp  S + analytical belief with the true regime parameters (SAB scorer)
  SLB   S + C-hat from the reliable-regime C-hat MLP (rxb chat_mlp.pkl; reference)
  SLBr  S + C-hat from the per-regime C-hat MLP (CHAN_MODELS/chat_mlp_<id>.pkl, chan_chat.py; SLB scorer)
  SC    S + true C (true table and in-flight list; privileged diagnostic)
  SCG   S + true C + geometry (privileged diagnostic, rxb model SCG.pkl; 23/12 controls)
  Sx / SABx  S / SAB features with a channel-adapted GBDT trained on lossy-regime PAIR labels of that regime
        (CHAN_MODELS/x_<rule>_<regime>.pkl, chan_train.py; channel-regimes-design.md s8)
Optional pose view (chan_ctl.py, token -PO<m><k>) for the geometry features; default exact pose (unchanged).
Under a legacy regime (R0) the belief rows come from rxbelief.known_packets, so S/SAB/SLB/SC reproduce rxb_policy.
log_rows(): training rows of the per-regime C-hat (sender observables -> true C), see chan_chat.py.
"""
import os
import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chan as CH  # noqa: E402
import rxb_policy as RP  # noqa: E402
import rxbelief as RB  # noqa: E402

CHAN_MODELS = Path(os.environ.get("CHAN_MODELS", "/home/uservutl/work/swarmwm/chan/models"))
BASE = {"SABp": "SAB", "SLBr": "SLB"}
BELIEF_RULES = ("SL", "SAB", "SLB", "SG", "SABp", "SLBr")
LOG_K = int(os.environ.get("CHAN_LOG_K", "6"))
_CHAT = {}
_FI = {n: i for i, n in enumerate(RB.FEATS)}
B_COLS = [_FI[n] for n in RB.F_BELIEF]


def design(S, Cb, F, rule, chat=None):
    """= rxb_policy.design for the base rules (kept here so SG does not depend on rxb_policy's rule list)."""
    if rule == "SC":
        return np.c_[S, Cb]
    if rule == "SLB":
        return np.c_[S, chat]
    if rule == "SG":
        return np.c_[S, F[:, [_FI[n] for n in RB.F_GEO]]]
    if rule == "SL":
        return np.c_[S, F[:, [_FI[n] for n in RB.F_L]]]
    if rule == "SAB":
        return np.c_[S, F[:, B_COLS]]
    return S


def _chat_model(name):
    if name not in _CHAT:
        _CHAT[name] = pickle.load(open(CHAN_MODELS / f"chat_mlp_{name}.pkl", "rb"))
    return _CHAT[name]


def _mlp(m, XA):
    h = (XA - m["mu"]) / m["sd"]
    for i, (W, b) in enumerate(m["layers"]):
        h = h @ W + b
        if i < len(m["layers"]) - 1:
            h = h / (1.0 + np.exp(-h))
    return h * m["ysd"]


def _features(scene, fc, table, inflight, sent_log, r, f):
    import a5data as AD
    sim = SimpleNamespace(s=scene, r=r, own={f: fc.own[0]})
    X = np.nan_to_num(AD.features(sim, f, table, inflight, fc.cands[0], sent_log, {}).astype(np.float64), nan=0.0,
                      posinf=1e6, neginf=-1e6)
    nS = len(AD.FEAT_S)
    return X[:, :nS], X[:, [AD.FEATS.index(c) for c in RP.FEAT_C]]


def _belief(scene, fc, vlog, r, f, seed, reg, mode, pose_mode=None):
    import coverage2 as C2
    import planning3 as P3
    cands = fc.cands[0]
    F = np.full((len(cands), len(RB.FEATS)), -1.0)
    poses = RP._poses(scene.name)
    if pose_mode:
        import chan_ctl as CC
    for i, m in enumerate(cands):
        pkt = m[0]
        s, tid = int(pkt[0]), int(pkt[1])
        kn = RB.known_packets(vlog, s, f, seed) if reg.legacy else CH.known_packets(vlog, s, f, seed, reg, mode)
        cont = {(x[1], x[2], x[0]): RP._content(scene, x[1], x[2], x[0]) for x in kn}
        pose = (poses[f][r], poses[f][s]) if not pose_mode else \
            (CC.pose_view(poses, scene.T, f, r, pose_mode), CC.pose_view(poses, scene.T, f, s, pose_mode))
        F[i, :len(RB.F_BELIEF)] = RB.belief_feats((s, tid), np.asarray(pkt[2], float), np.asarray(pkt[3], float),
                                                  np.asarray(pkt[4], float), f, scene.T, kn, cont, pose,
                                                  P3.validity, C2.MEM_S)
    return np.nan_to_num(F, nan=-1.0, posinf=1e6, neginf=-1e6)


X_RULES = {"Sx": "S", "SABx": "SAB", "S0x": "S"}
_XM = {}


def _xmodel(rule, reg_name):
    k = (rule, reg_name)
    if k not in _XM:
        _XM[k] = pickle.load(open(CHAN_MODELS / f"x_{rule}_{reg_name}.pkl", "rb"))["model"]
    return _XM[k]


def _action_ctl(scene, fc, vtab, vinfl, vlog, true_tab, true_infl, r, f, rule, thr, rx, seed, reg, pose):
    """23/12 control rules (SCG, Sx, SABx) and any rule with a pose view; existing rules without a pose view never
    come here."""
    cands = fc.cands[0]
    if not cands:
        return None
    if rule in ("SC", "SCG"):
        S, Cb = _features(scene, fc, true_tab, true_infl, vlog, r, f)
    else:
        S, Cb = _features(scene, fc, vtab, vinfl, vlog, r, f)
    need_f = rule in BELIEF_RULES or rule in ("SCG", "SABx")
    F = _belief(scene, fc, vlog, r, f, seed, reg, "true" if rule == "SABp" else "online", pose_mode=pose) \
        if need_f else np.full((len(cands), len(RB.FEATS)), -1.0)
    if rule in X_RULES:
        Xd = design(S, Cb, F, X_RULES[rule])
        g = _xmodel(rule, reg.name)
    elif rule == "SCG":
        Xd = np.c_[S, Cb, F[:, [_FI[n] for n in RB.F_GEO]]]
        g = RP._model("SCG")
    else:
        base = BASE.get(rule, rule)
        g = RP._model(base)
        chat = None
        if base == "SLB":
            XA = np.c_[S, F[:, B_COLS]]
            chat = _mlp(_chat_model(reg.name), XA) if rule == "SLBr" else RP._chat(XA)
        Xd = design(S, Cb, F, base, chat)
    sc = g.predict(Xd)
    k = int(np.argmax(sc))
    return cands[k] if sc[k] > thr else None


def action(scene, fc, vtab, vinfl, vlog, true_tab, true_infl, r, f, rule, thr, rx, seed, reg, pose=None):
    if pose or rule in ("SCG",) or rule in X_RULES:
        return _action_ctl(scene, fc, vtab, vinfl, vlog, true_tab, true_infl, r, f, rule, thr, rx, seed, reg, pose)
    cands = fc.cands[0]
    if not cands:
        return None
    if rule == "SC":
        S, Cb = _features(scene, fc, true_tab, true_infl, vlog, r, f)
    else:
        S, Cb = _features(scene, fc, vtab, vinfl, vlog, r, f)
    F = _belief(scene, fc, vlog, r, f, seed, reg, "true" if rule == "SABp" else "online") \
        if rule in BELIEF_RULES else np.full((len(cands), len(RB.FEATS)), -1.0)
    base = BASE.get(rule, rule)
    g = RP._model(base)
    chat = None
    if base == "SLB":
        XA = np.c_[S, F[:, B_COLS]]
        chat = _mlp(_chat_model(reg.name), XA) if rule == "SLBr" else RP._chat(XA)
    sc = g.predict(design(S, Cb, F, base, chat))
    k = int(np.argmax(sc))
    return cands[k] if sc[k] > thr else None


def log_rows(scene, fc, vtab, vinfl, vlog, true_tab, true_infl, r, f, seed, reg):
    """up to LOG_K sampled candidates (stream (seed, f, r, 4343)): [S | online belief (F_BELIEF) | true C]."""
    cands = fc.cands[0]
    if not cands:
        return []
    idx = np.random.default_rng((int(seed), int(f), int(r), 4343)).permutation(len(cands))[:LOG_K]
    sub = SimpleNamespace(cands=[[cands[i] for i in idx]], own=fc.own)
    S, _ = _features(scene, sub, vtab, vinfl, vlog, r, f)
    _, Cb = _features(scene, sub, true_tab, true_infl, vlog, r, f)
    F = _belief(scene, sub, vlog, r, f, seed, reg, "online")
    sid = int("".join(ch for ch in scene.name if ch.isdigit()))
    meta = np.tile([sid, r, f], (len(idx), 1))
    return list(np.c_[meta, S, F[:, B_COLS], Cb])
