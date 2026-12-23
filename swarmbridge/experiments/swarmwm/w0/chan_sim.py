"""planning3 simulator under a channel regime (channel-regimes-design.md s2-s3). planning3.run dispatches here for arms
with the token -CH<id> (optional -V<ack|opt>, default opt); arms without -CH never reach this module.

Per receiver r and frame f (same order as planning3.run):
  1. sender view from the send history: sent_log (view due = ACK frame - 1, chan.BIG if no ACK), in-flight (sent,
     unACKed, not timed out) and table (ACK-only, or optimistic: + timed-out unACKed packets assumed delivered);
  2. the policy decides from the view (q3u / q3uc project in-flight packets at sent + dmax; the greedy planner samples
     delays from U{lo..dmax}); a5-rxb rules go to chan_policy (SC reads the true table and in-flight list);
  3. a sent packet gets its channel realisation (chan.packet); lost packets never enter `pending`;
  4. arrivals, receiver fusion and evaluation exactly as planning3.run.
diag adds: ch, view, n_sent, n_delivered, n_acked (ACKs that reach the sender), ack_bits (16 per ACK transmitted by r,
i.e. per delivered packet, whether or not it reaches the sender). The rate (bits) counts every sent packet.
With env CHAN_LOG=<dir> every arm also logs, at each decision, up to CHAN_LOG_K sampled candidates with sender
observables (S, online belief) and the true C features (training rows of the per-regime C-hat, chan_chat.py).
"""
import os
import time

import numpy as np

import chan as CH
import planning as P1
import planning2 as P2
import planning3 as P3

NF = P3.NF


class ChPlanner(P3.Planner):
    """planner whose delivery scenarios sample delays from U{lo..dmax} (dmax = 2: identical to planning3.Planner)."""

    def __init__(self, *a, dmax=2, **k):
        self.dmax = dmax
        super().__init__(*a, **k)

    def delay(self, frame, sender, s, at_least=0):
        if self.dmax == 2:
            return super().delay(frame, sender, s, at_least)
        lo = min(max(at_least, 0), self.dmax)
        return int(np.random.default_rng((self.seed, frame, sender, self.fc.rx, 5000 + s)).integers(lo, self.dmax + 1))


def q3u(fc, table, inflight, thr, use_c, rx, dmax):
    """planning3.q3u with in-flight packets projected at sent + dmax (dmax = 2: identical)."""
    q = [(sent + dmax, pkt) for sent, pkt in inflight]
    projected, _ = P3.arrive(table, q, fc.frame + P3.TAIL)
    base = P3.fuse(fc.own[0], P3.received(projected, fc.times[0], rx))
    best, bd = None, thr
    for m in fc.cands[0]:
        if use_c and m[2] < 0.5:
            continue
        p, var = m[0][2], m[0][4]
        d2 = min((float(((p - x[0]) ** 2 / (var + x[1] + 1e-6)).sum()) for x in base), default=1e6)
        if d2 > bd:
            best, bd = m, d2
    return best


def run(scene, arm, seed, cfg):
    reg = CH.regime(cfg["ch"])
    view = cfg.get("view", "opt")
    rx = cfg["rx"]
    if cfg["mode"] == "a5" and cfg["rule"].startswith("rxb_SFB"):
        raise ValueError(f"feedback rules are not defined under channel regimes: {arm}")
    log_dir = os.environ.get("CHAN_LOG")
    logrows = []
    frames = []
    diag = dict(bits=0, actions=[], planner_s=[], evals=0, rhat=[], ch=reg.name, view=view, n_sent=0, n_delivered=0,
                n_acked=0, ack_bits=0)
    ownv, posev = cfg.get("ownv"), cfg.get("pose")          # 23/12 controls (chan_ctl.py); None for existing arms
    if ownv or posev:
        import chan_ctl as CC
        import rxb_policy as RP
        poses = RP._poses(scene.name)
        diag.update(ownv=ownv, pose=posev, pose_bits=0.0, coord=dict(decisions=0, n_cands=0, n_own=0))
    for r_ in range(5):
        table, pending, sent = {}, [], []
        for f in range(NF):
            t0 = time.perf_counter()
            vlog, vinfl, vtab = CH.sender_view(sent, f, reg, view)
            a = None
            if cfg["mode"] != "O" or log_dir:
                fc = P3.Forecast(scene, f, cfg["h"] if cfg["mode"] in ("roll", "ex", "greedy") else 1,
                                 cfg["kind"] if cfg["mode"] not in ("q3u", "q3uc") else "objt", r_, rx)
            if (ownv or posev) and cfg["mode"] != "O":
                diag["coord"]["decisions"] += 1
                diag["coord"]["n_cands"] += len(fc.cands[0])
                diag["coord"]["n_own"] += len(fc.own[0])
                if posev:
                    diag["pose_bits"] += CC.pose_bits_per_frame(posev)
                if ownv:
                    CC.apply_own_view(fc, scene, r_, ownv, CC.pose_view(poses, scene.T, f, r_, posev))
            if log_dir:
                import chan_policy
                true_infl = [(s_, pkt) for due, s_, pkt in pending]
                logrows += chan_policy.log_rows(scene, fc, vtab, vinfl, vlog, table, true_infl, r_, f, seed, reg)
            if cfg["mode"] != "O":
                if cfg["mode"] in ("q3u", "q3uc"):
                    a = q3u(fc, vtab, vinfl, cfg["thr"], cfg["mode"] == "q3uc", rx, reg.dmax)
                elif cfg["mode"] == "rand":
                    a = P3.rand_action(fc, seed, f, r_, cfg["p"])
                elif cfg["mode"] == "a5" and cfg["rule"].startswith("rxb_"):
                    import chan_policy
                    true_infl = [(s_, pkt) for due, s_, pkt in pending]
                    a = chan_policy.action(scene, fc, vtab, vinfl, vlog, table, true_infl, r_, f, cfg["rule"][4:],
                                           cfg["thr"], rx, seed, reg, **({"pose": posev} if posev else {}))
                elif cfg["mode"] == "a5" and cfg["rule"].startswith("prm_"):   # PRM rules (23/12, prm_policy.py)
                    import prm_policy
                    a = prm_policy.action(scene, fc, vtab, vinfl, vlog, r_, f, cfg["rule"][4:], cfg["thr"], seed, reg)
                elif cfg["mode"] == "a5":
                    import a5policy
                    a = a5policy.action(scene, fc, vtab, vinfl, vlog, r_, f, cfg["rule"], cfg["thr"], rx,
                                        ptie=cfg.get("ptie"))
                else:
                    pl = ChPlanner(fc, vtab, vinfl, seed, cfg["lam"], rx, cfg["obj"], cfg["base"], dmax=reg.dmax)
                    a = pl.choose(cfg["mode"], cfg["w"])
                    diag["evals"] += pl.evals
            if a is not None:
                sender, tid = a[0][0], a[0][1]
                p, v, var = scene.objt_msg(sender, tid, f)
                pkt, bits = P1.decoded_packet(sender, tid, p, v, var, scene.T[f])
                if rx["meta"]:
                    pkt = pkt + (P3.quant_r(a[2]),)
                    bits += P3.META_BITS
                lo, due, ack = CH.packet(reg, seed, f, sender, r_)
                if not lo:
                    pending.append((due, f, pkt))
                    diag["n_delivered"] += 1
                    diag["ack_bits"] += CH.ACK_BITS
                    diag["n_acked"] += int(ack is not None)
                sent.append((f, int(sender), int(tid), due, ack, pkt))
                diag["n_sent"] += 1
                diag["bits"] += bits
                diag["actions"].append([r_, f, int(sender), int(tid)])
            q = [(due, pkt) for due, sent_f, pkt in pending]
            table, q = P3.arrive(table, q, f)
            pending = [(due, sent_f, pkt) for due, sent_f, pkt in pending if due > f]
            own_ = P3.own_set(scene, r_, f, rx)
            fused = P3.fuse(own_, P3.received(table, scene.T[f], rx))
            frames.append((r_, f, fused))
            diag["planner_s"].append(time.perf_counter() - t0)
    if log_dir and logrows:
        os.makedirs(log_dir, exist_ok=True)
        tmp = os.path.join(log_dir, f"{scene.name}_{arm}.tmp.npz")
        np.savez_compressed(tmp, X=np.asarray(logrows, np.float32))
        os.replace(tmp, os.path.join(log_dir, f"{scene.name}_{arm}.npz"))
    return frames, diag


_ = P2  # planning2 is imported for its side effects on planning3 (same import order as planning3)
