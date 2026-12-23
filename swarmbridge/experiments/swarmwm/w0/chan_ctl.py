"""Information-access controls for the channel harness (workplan-2026-12-21.md amendment of 23/12, items 1-2;
channel-regimes-design.md s8). Used by chan_sim only for arms that carry the new tokens; every existing arm string is
unaffected (test_chan_ctl.py).

Own-set views (q3u / q3uc / greedy planner), token after -CH<id>:
  SL0     r's own estimate set is not used: own = [] at every planner step, and the planner targets are clustered
          from the senders' tracks only (planning2.Forecast targets = r's own set + senders' tracks).
  SLG     r's own set is replaced by an analytical spatial-observation prediction from sender information only:
          the clustered senders' tracks whose position lies within FOOT_R[mode] metres (horizontal) of r's broadcast
          pose at the decision frame (pose view of the arm, exact by default). Footprint model (declared): a disc;
          SLG uses 75 m = median horizontal distance of r's own detections to r's UAV, SLG110 uses 110 m = their
          90th percentile (runs/swarmwm/rxb/uav_id_check.json, 140 row-1 scenes). Validity u = cluster existence.
          Targets as SL0.
Pose views (geometry features of SG / SAB / SLB / SABp / SLBr / SCG), token PO<m><k>:
  POs<k>  stale: pose of frame f - k (latency k frames, held)
  POh<k>  sparse: updated every k frames, held (pose of frame k * floor(f / k))
  POv<k>  predicted: latency k frames, constant-velocity extrapolation over time from the last two received poses
  POw<k>  sparse + predicted: updated every k frames, constant-velocity extrapolation from the last two updates
A missing pose (None in uav_xyz.json) falls back to the exact pose of frame f.
Telemetry cost (declared; corrected 23/12 before any pose-grid run): 64 bit per pose. Broadcast model (default): each
UAV broadcasts its pose once per update and every scheduler hears it, so the 5 broadcasts per frame are shared by the
5 receivers -> 64 bit per receiver-frame at full rate (0.128 kbit/s per UAV at ~2 Hz), 64 / k for POh<k> / POw<k>.
Unicast upper bound (unicast=True; stat_sens.py --pose_unicast): the scheduler of r receives the poses of r and its 4
senders separately -> 5 x 64 = 320 bit per receiver-frame. Recorded per arm as pose_bits (dump key, broadcast model)
and only added to the rate axis in the charged reading (stat_sens.py --charge_pose).
Coordination overhead (declared message models, reported separately, never added silently): per decision the arm
records the number of fleet-wide candidates and the size of r's own set (dump key coord); stat_sens.py turns them into
kbit/s: M1 one bid per sender (id 16 + score 16 bit) = 4 x 32 bit; M2 every candidate summary (32 bit each);
M3 upload of r's own set to the scheduler (36 bit per estimate, the 'fine' digest quantisation of rxbelief).
"""
import numpy as np

FOOT_R = {"SLG": 75.0, "SLG110": 110.0}
POSE_BITS = 64
N_POSES = 5
BID_BITS, CAND_BITS, OWN_BITS = 32, 32, 36


def pose_index(f, mode):
    """frames whose poses the view uses: (newest, previous or None) for prediction; mode None = exact."""
    if not mode:
        return f, None
    m, k = mode[0], int(mode[1:])
    if m in ("s", "v"):
        a = max(f - k, 0)
        return a, (a - 1 if a - 1 >= 0 else None)
    a = (f // k) * k
    return a, (a - k if a - k >= 0 else None)


def pose_view(poses, T, f, i, mode):
    """position of UAV i known to the scheduler at frame f under the pose view."""
    exact = poses[f][i]
    if not mode:
        return exact
    a, b = pose_index(f, mode)
    pa = poses[a][i]
    if pa is None:
        return exact
    pa = np.asarray(pa, float)
    if mode[0] in ("v", "w") and b is not None and poses[b][i] is not None and T[a] > T[b]:
        pb = np.asarray(poses[b][i], float)
        return list(pa + (pa - pb) * (float(T[f]) - float(T[a])) / (float(T[a]) - float(T[b])))
    return list(pa)


def pose_bits_per_frame(mode, unicast=False):
    k = int(mode[1:]) if mode and mode[0] in ("h", "w") else 1
    return (N_POSES if unicast else 1) * POSE_BITS / k


def sender_targets(fc, scene, receiver):
    """per planner step k: clustered senders' tracks (pos, var, r), as planning2.Forecast targets without r's own set."""
    import planning2 as P2
    out = []
    fut = fc.kind.startswith("future")
    for k in range(len(fc.own)):
        src = fc.frame + k if fut else fc.frame
        t = fc.times[k]
        items = []
        for j in range(5):
            if j == receiver:
                continue
            for tid, sn in scene.live(j, src).items():
                if sn["hits"] < 2:
                    continue
                c = fc.content(j, tid, src, t, k, for_target=True)
                if c is not None:
                    items.append((c[0], c[2], fc.r(j, tid, src)))
        out.append(P2.cluster(items))
    return out


def apply_own_view(fc, scene, receiver, mode, pose_r):
    """replace fc.own (and fc.targets) in place by the sender-local view; returns (n_cands, n_own_true) first."""
    tg = sender_targets(fc, scene, receiver)
    fc.targets = tg
    if mode == "SL0":
        fc.own = [[] for _ in fc.own]
        return
    R = FOOT_R[mode]
    own = []
    for items in tg:
        if pose_r is None:
            own.append([])
            continue
        own.append([(np.asarray(p, float), np.asarray(v, float), float(r)) for p, v, r in items
                    if float(np.hypot(p[0] - pose_r[0], p[1] - pose_r[1])) <= R])
    fc.own = own
