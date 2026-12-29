"""ETSI-style baseline for one object message per frame (ETSI TS 103 324 V2.1.1, clauses 6.1.2 and 6.1.3.2, values of Annex F).

Read from the standard on 30/12/2026. Every object is treated as 'Type-B' (vehicles):
  selected  perception quality above 3 of 15, and one of: never included yet; position changed by more than 4 m; speed by more
            than 0.5 m/s; direction of the velocity by at least 4 deg; at least 1 s since it was last included;
  order     descending sum of five terms in [0, 1]: quality / 15, position change 0-8 m, speed change 0-1 m/s, direction change
            0-8 deg, time since last inclusion 100-1000 ms (linear between the limits).
Adaptation to this link (declared before evaluation, predictive-receiver-model.md s10.10):
  - 'included' = this sender sent this track to this receiver (own packet log; no acknowledgement, as in the standard);
  - one packet per receiver and frame: the first object of the order over all senders is sent;
  - quality = existence probability of the track (0-1) in place of the integer 0-15;
  - the standard gives no change terms for an object that was never included: its four terms are set to 1, so new objects come
    first, ordered by quality;
  - rate control: the standard omits the objects of lowest value when the channel is limited, so the message is sent only if its
    sum exceeds a threshold (arm token T, the knob of all other rules); token Q thins at random instead (sensitivity).
Arms: a5-etsi-T<thr>-R<rx> and (random thinning) a5-etsiq-T0-Q<q>-R<rx>. Inputs: tracks and packet log of the sender only.
"""
import numpy as np

QUAL = 3 / 15
D_POS, D_SPEED, D_DIR, D_TIME = (0.0, 8.0), (0.0, 1.0), (0.0, 8.0), (0.1, 1.0)
E_POS, E_SPEED, E_DIR, E_TIME = 4.0, 0.5, 4.0, 1.0


def ramp(x, lim):
    return float(min(max((x - lim[0]) / (lim[1] - lim[0]), 0.0), 1.0))


def changes(p0, v0, p1, v1):
    """distance (m), speed change (m/s), change of direction (deg; 0 when either velocity is zero)."""
    s0, s1 = float(np.hypot(*v0[:2])), float(np.hypot(*v1[:2]))
    ang = 0.0
    if s0 > 0 and s1 > 0:
        ang = float(np.degrees(np.arccos(np.clip(np.dot(v0[:2], v1[:2]) / (s0 * s1), -1.0, 1.0))))
    return float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])), abs(s1 - s0), ang


def score(quality, last, now, dt):
    """(selected, sum of the five terms). last = (p, v) of the last message about the object or None; now = (p, v); dt in s."""
    if last is None:
        return quality > QUAL, quality + 4.0
    d, s, a = changes(*last, *now)
    ok = d > E_POS or s > E_SPEED or a >= E_DIR or dt >= E_TIME - 1e-9
    return quality > QUAL and ok, quality + ramp(d, D_POS) + ramp(s, D_SPEED) + ramp(a, D_DIR) + ramp(dt, D_TIME)


def action(scene, fc, sent_log, r, f, thr=0.0, q=None):
    last = {}
    for x in sent_log:                                              # send order: the newest entry wins
        last[(int(x[1]), int(x[2]))] = int(x[0])
    best, bs = None, -np.inf
    for m in fc.cands[0]:
        s, tid = int(m[0][0]), int(m[0][1])
        g = last.get((s, tid))
        old = None if g is None else scene.objt_msg(s, tid, g)
        ok, z = score(float(m[2]), None if old is None else old[:2], scene.objt_msg(s, tid, f)[:2],
                      0.0 if g is None else float(scene.T[f] - scene.T[g]))
        if ok and z > bs:                                           # ties keep the candidate order
            best, bs = m, z
    if best is None or bs <= thr:
        return None
    if q is None:
        return best
    sid = int("".join(ch for ch in str(getattr(scene, "name", "0")) if ch.isdigit()) or 0)
    return best if np.random.default_rng((sid, int(f), int(r), 9090)).random() < q else None


# ----------------------------------------------------------------------------- threshold grid (training scenes only)
CAL_T = (0, 3, 4.0, 4.3, 4.5, 4.6, 4.7, 4.75, 4.8, 4.85, 4.9, 4.92, 4.94, 4.95, 4.96, 4.97, 4.98, 4.985, 4.99, 4.995, 4.998)
if __import__("os").environ.get("ETSI_GRID"):                      # finer grid near 5 for the low rates (existence probability saturates at 1)
    CAL_T = tuple(float(x) for x in __import__("os").environ["ETSI_GRID"].split(","))


def calib_job(args):
    """send rate of every threshold on one scene. The rule reads the sender's own log only, so no receiver is simulated and all
    thresholds share the forecasts."""
    import torch

    import coverage as C
    import planning2 as P2
    import planning3 as P3
    name, T, dets, gt, bad, arms, model, norm, si = args
    torch.set_num_threads(1)
    net = C.W.make("objt", len(norm[0]))
    net.load_state_dict(torch.load(model, map_location="cpu"))
    net.eval()
    scene, rx = C.Scene(name, T, dets, gt, net, norm, 1.5, 0.8), P3.parse_rx("c0.1")
    n = np.zeros(len(CAL_T))
    for r in range(5):
        logs = [[] for _ in CAL_T]
        for f in range(P2.C.NF):
            fc = P3.Forecast(scene, f, 1, "objt", r, rx)
            for k, th in enumerate(CAL_T):
                a = action(scene, fc, logs[k], r, f, th)
                if a is not None:
                    logs[k].append((f, a[0][0], a[0][1]))
        n += [len(x) for x in logs]
    return si, (name, n, 5 * (T[-1] - T[0]), 5 * P2.C.NF)


def calib(out, rates=(0.015, 0.03, 0.06, 0.09, 0.12, 0.15)):
    import json
    import os
    from multiprocessing import Pool
    import coverage2 as C2
    got = []

    class Capture:                                                  # take the jobs of the common driver, not its report
        def __init__(self, procs): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def imap_unordered(self, fn, jobs):
            got.extend(jobs)
            raise StopCapture

    class StopCapture(Exception):
        pass
    C2.Pool = Capture
    try:
        C2.main()
    except StopCapture:
        pass
    with Pool(int(os.environ.get("ETSI_PROCS", "4"))) as pool:
        res = sorted(pool.imap_unordered(calib_job, got))
    n, t, d = sum(x[1][1] for x in res), sum(x[1][2] for x in res), sum(x[1][3] for x in res)
    rate = n * 96 / t / 1000
    o = np.argsort(rate, kind="stable")                             # threshold at each nominal rate, linear between grid points
    thr = [float(np.interp(v, rate[o], np.asarray(CAL_T, float)[o])) if v <= rate.max() else 0.0 for v in rates]
    json.dump(dict(scenes=[x[1][0] for x in res], grid=list(CAL_T), kbit_s=rate.tolist(), send_share=(n / d).tolist(), rates=list(rates),
                   thresholds=dict(etsi=thr)), open(out, "w"), indent=1)
    for a, b, c in zip(CAL_T, rate, n / d):
        print(f"T {a:<6} kbit/s {b:.4f} sent {c:.3f}")
    print("thresholds", dict(zip(rates, np.round(thr, 4))))


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    calib(sys.argv.pop(1))
