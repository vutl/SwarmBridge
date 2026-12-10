"""Centralized horizon diagnostic on the Coverage2 receiver, receiver UAV0 only.

Uses the existing scene builder, codec, CI fusion and PR evaluator. The planner
has all current local tracks for free: this is an information-access diagnostic.
GT is read only by scene_job for evaluation. Causal forecasts never read future
snapshots or the realized future delivery draw.
"""
import collections
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coverage2 as C2

C = C2.C
WIDTH = 2
BRANCHES = 4
RECEIVER = 0


def delay(scene_seed, frame, sender, scenario=None):
    # The actual stream and planning streams have disjoint salts.
    salt = 913 if scenario is None else 2000 + scenario
    return int(np.random.default_rng((scene_seed, frame, sender, salt)).integers(0, 3))


def decoded_packet(sender, tid, p, v, var, t):
    raw, nb = C2.encode(sender, int(round(t * 1000)), [("upd", tid, p, v, np.sqrt(var))])
    snd, ts, items = C2.decode(raw, nb, int(round(t * 1000)))
    _, track, pos, vel, std = items[0]
    return (snd, track, pos, vel, std ** 2, ts), len(raw) * 8


def arrive(table, pending, frame):
    table = dict(table)
    remaining = []
    for due, packet in pending:
        if due <= frame:
            sender, tid, p, v, var, ts = packet
            key = sender, tid
            if key not in table or table[key][3] <= ts:
                table[key] = (p, v, var, ts)
        else:
            remaining.append((due, packet))
    return table, remaining


def fuse(own, table, t):
    received = []
    for (sender, tid), (p, v, var, ts) in table.items():
        dt = t - ts
        if 0 <= dt <= C2.MEM_S:
            growth = 1.5 ** 2 * dt ** 4 / 4 + (0.5 * dt) ** 2
            received.append((p + v * dt, var + growth, sender))
    return C2.fuse_sets(own, received, "assoc")


def risk(estimates, targets):
    """Clipped nearest-estimate distance plus uncertainty, evaluated on causal track proxies."""
    if not targets:
        return 0.0
    if not estimates:
        return 1.0
    points = np.asarray([p for p, var in estimates])
    uncertainty = np.sqrt(np.asarray([var for p, var in estimates]).sum(1))
    target_points = np.asarray([p for p, var in targets])
    costs = np.linalg.norm(target_points[:, None] - points[None], axis=-1) + 0.25 * uncertainty
    return float(np.minimum(costs.min(1) / 4.0, 1.0).mean())


class Forecast:
    def __init__(self, scene, frame, horizon, kind):
        self.scene, self.frame, self.kind = scene, frame, kind
        self.decisions = min(horizon, C.NF - frame)
        # Every horizon includes a two-frame delivery tail with no new sends,
        # so H1 can value packets that arrive one or two frames after sending.
        self.steps = min(horizon + 2, C.NF - frame)
        # OBJ-T interpolation is supported only through GRID[-1].
        interval = float(np.median(np.diff(scene.T[:frame + 1]))) if frame else 0.5
        self.times = scene.T[frame] + interval * np.arange(self.steps)
        if kind.startswith("future"):
            self.times = np.asarray(scene.T[frame:frame + self.steps]).copy()
        self.cache = {}
        self.candidates = []
        for step in range(self.steps):
            source = frame + step if kind.startswith("future") else frame
            own = self.predict(RECEIVER, source, self.times[step], kind)
            messages = []
            for sender in range(1, 5):
                for tid, sn in scene.live(sender, source).items():
                    if sn["hits"] < 2:
                        continue
                    msg = self.predict_track(sender, tid, source, self.times[step], kind)
                    if msg is not None:
                        p, v, var = msg
                        packet, bits = decoded_packet(sender, tid, p, v, var, self.times[step])
                        messages.append((packet, bits))
            # Deduplicate track proxies, so duplicate views do not multiply reward.
            targets = C2.fuse_sets(own, [(p[2], p[4], p[0]) for p, bits in messages], "assoc")
            self.cache[step] = own, targets
            self.candidates.append(messages)

    def predict_track(self, sender, tid, source, t, kind):
        s = self.scene
        key = s.lastdet[sender][source].get(tid)
        if key is None:
            return None
        m, cov, hits = s.kfstate[key]
        dt = float(t - s.T[key[2]])
        if dt > C2.MEM_S:
            return None
        if kind == "cv":
            var = np.array([cov[0, 0], cov[1, 1]]) + dt ** 2 * np.array([cov[2, 2], cov[3, 3]])
            return m[:2] + m[2:4] * dt, m[2:4], np.maximum(var, 1e-6)
        if dt + 0.1 > C.GRID[-1]:
            return None
        k = s.key_idx[key]
        p = m[:2] + C.interp(s.off[k], dt)
        v = (C.interp(s.off[k], dt + 0.1) - C.interp(s.off[k], dt)) / 0.1
        return p, v, np.maximum(2 * C.interp(s.sc[k], dt) ** 2, 1e-6)

    def predict(self, sender, source, t, kind):
        s = self.scene
        if kind.startswith("future"):
            return C2.own_set(s, sender, source, "OBJT")
        out = []
        for tid, key in s.lastdet[sender][source].items():
            if s.kfstate[key][2] < 2:
                continue
            msg = self.predict_track(sender, tid, source, t, kind)
            if msg is not None:
                out.append((msg[0], msg[2]))
        return out


def choose(forecast, table, pending, seed):
    # Each node has one independent receiver state per delivery scenario.
    scenarios = (None,) if forecast.kind == "future_both" else (0, 1, 2)
    states = [(dict(table), list(pending)) for _ in scenarios]
    beam = [(0.0, states, None)]
    expansions = 0
    for step in range(forecast.steps):
        own, targets = forecast.cache[step]
        t = forecast.times[step]
        nodes = []
        for accumulated, states, first in beam:
            # Shortlist by discrepancy from the receiver set, including messages
            # already planned earlier in this beam. This is shared across horizons.
            projected, _ = arrive(states[0][0], states[0][1], forecast.frame + step)
            base = fuse(own, projected, t)

            def priority(message):
                p = message[0][2]
                if not base:
                    return 1.0
                d2 = [float(((p - x) ** 2 / (var + message[0][4] + 1e-6)).sum()) for x, var in base]
                return min(d2)

            proposals = sorted(forecast.candidates[step], key=lambda msg: (
                -priority(msg), msg[0][0], msg[0][1]))[:BRANCHES] if step < forecast.decisions else []
            for action in [None] + proposals:
                next_states, costs = [], []
                for scenario, (tab, queue) in zip(scenarios, states):
                    queue = list(queue)
                    if action is not None:
                        packet, bits = action
                        due = forecast.frame + step + delay(seed, forecast.frame + step, packet[0], scenario)
                        queue.append((due, packet))
                    tab, queue = arrive(tab, queue, forecast.frame + step)
                    next_states.append((tab, queue))
                    costs.append(risk(fuse(own, tab, t), targets))
                # Integral over projected time. All candidates have identical byte size.
                dt = (forecast.times[step + 1] - t) if step + 1 < forecast.steps else (
                    forecast.times[1] - forecast.times[0] if forecast.steps > 1 else 0.5)
                nodes.append((accumulated + float(np.mean(costs)) * dt,
                              next_states, action if step == 0 else first))
                expansions += 1
        beam = sorted(nodes, key=lambda node: node[0])[:WIDTH]
    return beam[0][2], expansions


def run(scene, arm, seed):
    kind, h = arm.rsplit("-H", 1)
    horizon = int(h)
    table, pending = {}, []
    output, actions, horizon_seconds, runtimes = [], [], [], []
    bits_tx = expansions = 0
    for frame in range(C.NF):
        start = time.perf_counter()
        forecast = Forecast(scene, frame, horizon, kind)
        action, n = choose(forecast, table, pending, seed)
        expansions += n
        horizon_seconds.append(float(forecast.times[-1] - forecast.times[0]))
        # Execute only the first chosen action. Real wire content is always the
        # same OBJ-T message for every planner, independent of its forecast model.
        if action is not None:
            candidate = action[0]
            sender, tid = candidate[:2]
            msg = scene.objt_msg(sender, tid, frame)
            if msg is None:
                raise ValueError("Planner selected a track unavailable at execution")
            p, v, var = msg
            packet, bits = decoded_packet(sender, tid, p, v, var, scene.T[frame])
            pending.append((frame + delay(seed, frame, sender), packet))
            bits_tx += bits
            actions.append([sender, tid])
        else:
            actions.append(None)
        table, pending = arrive(table, pending, frame)
        own = C2.own_set(scene, RECEIVER, frame, "OBJT")
        output.append((frame, fuse(own, table, scene.T[frame])))
        runtimes.append(time.perf_counter() - start)
    return output, dict(bits=bits_tx, actions=actions, expansions=expansions,
                       horizon_seconds=horizon_seconds, planner_seconds=runtimes)


def scene_job(args):
    name, timestamps, detections, gt, bad, arms, model, norm, scene_index = args
    import torch
    torch.set_num_threads(1)
    net = C.W.make("objt", len(norm[0]))
    net.load_state_dict(torch.load(model, map_location="cpu"))
    net.eval()
    scene = C.Scene(name, timestamps, detections, gt, net, norm, 1.5, 0.8)
    groups, first = C.scene_groups(scene, gt, bad)
    results = {}
    for arm in arms:
        if arm == "O-OBJT":
            frames = [(f, C2.own_set(scene, RECEIVER, f, "OBJT")) for f in range(C.NF)]
            diag = dict(bits=0, actions=[None] * C.NF)
        else:
            frames, diag = run(scene, arm, scene_index)
        records, counts = [], collections.Counter()
        for f, estimates in frames:
            ids, xy = gt[f]
            keep = np.array([int(g) not in bad for g in ids], bool)
            # scene_groups already excludes the dataset-glitch IDs.
            group = groups[(RECEIVER, f)]
            assert len(group) == int(keep.sum())
            counts.update(map(int, group))
            for score, k, error in C2.greedy_eval(estimates, xy[keep]):
                records.append((score, int(k >= 0), int(group[k]) if k >= 0 else 0, error))
        results[arm] = dict(recs=np.asarray(records).reshape(-1, 4), n_gt=dict(counts),
                            bits=diag["bits"], rx_time=timestamps[-1] - timestamps[0],
                            frames=C.NF, n_pkts=sum(a is not None for a in diag["actions"]),
                            id_collisions=0, disc=np.empty((0, 2)), reacq=np.empty((0, 2)))
        print(f"FINISHED {name} {arm} bits={diag['bits']}", flush=True)
        out = Path(os.environ["PLAN_OUT"])
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{name}_{arm}.json"
        path.write_text(json.dumps(dict(scene=name, arm=arm, **diag), indent=1))
    return scene_index, results


if __name__ == "__main__":
    C2.scene_job = scene_job
    C2.main()
