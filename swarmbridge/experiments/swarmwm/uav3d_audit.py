"""UAV3D coverage and representativeness audit (16/12 external review, reports/phases/2026-12-15_cisdm/uav3d-coverage-audit.md).

Part 1, inventory: scenes per row and official split (runs/swarmwm/uav3d_v1_manifest.json), frames, image files per row and
camera, detector-cache chunks and the scenes they cover (tokens.txt of every chunk), GT-track files.
Part 2, per-scene descriptors of the 140 TRAIN scenes from the cached detections (agentft{j}, score >= 0.3, the harness
setting) and GT tracks, no image is read:
  density      GT objects per frame, distinct objects
  motion       object speed (median, p90), share of moving object-frames (> 0.5 m/s), ids with jumps > 30 m/s (dropped
               by the harness as 'bad')
  visibility   per-UAV detection recall, number of UAVs detecting an object-frame (0 / 1 / >= 2), union recall,
               false detections per UAV-frame
  complementary  causal groups without the tracker (receiver i, frame f): G1 detected by i now, G3' seen by i before f
               only, G4 seen by another UAV up to f but never by i, G5 never seen; the G4 share is the object mass a
               message can add
  town         row of the scene
Scene roles follow coverage2.py: sorted train names, stride 12; offset 0 = 12 design scenes, offsets 3/6/9 = 35
validity / receiver-fit scenes (out of fold for the A5 scorer), the other 8 offsets = 93 A5 training scenes.
Val and test scenes are inventoried only (counts), never described.
Usage (WSL): python -I uav3d_audit.py <out.json>
"""
import collections
import json
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu

R = "/mnt/c/Users/USER/Documents/SwarmBridge"
V1 = "/home/uservutl/data/uav3d/v1.0"
W = "/home/uservutl/work/swarmwm"
# 21/12 full-pool mode (defaults = the original 140-scene audit): manifest, timebase, GT dir, det roots (first = train).
# Scene roles stay defined on the ORIGINAL 140 train scenes (stride 12); scenes outside them get role "newrow".
MAN = os.environ.get("AUDIT_MANIFEST", f"{R}/runs/swarmwm/uav3d_v1_manifest.json")
OLD_MAN = f"{R}/runs/swarmwm/uav3d_v1_manifest.json"
TB = os.environ.get("AUDIT_TIMEBASE", f"{R}/runs/swarmwm/data_audit/timebase_trainval.json")
GTD = os.environ.get("AUDIT_GT", f"{W}/gt")
DETR = os.environ.get("AUDIT_DET_ROOTS", "det_train,det_val,det_test").split(",")
NF = 20
sys.path.insert(0, os.path.join(R, "swarmbridge/experiments/swarmwm/w0"))
from tracks import load_dets  # noqa: E402


def inventory():
    man = json.load(open(MAN))
    sc = man["scenes"]
    by = collections.Counter((v["row"], v["split"]) for v in sc.values())
    frames = collections.Counter()
    for v in sc.values():
        frames[v["split"]] += v["nbr_samples"]
    img = {}
    for row in man["rows"]:
        d = f"{V1}/sweeps/{row}"
        cams = sorted(os.listdir(d)) if os.path.isdir(d) else []
        img[row] = {c: len(os.listdir(f"{d}/{c}")) for c in cams}
    samples = {s["token"]: s for s in json.load(open(f"{V1}/v1.0-trainval/sample.json"))}
    scenes = json.load(open(f"{V1}/v1.0-trainval/scene.json"))
    tok2scene = {}
    for s in scenes:
        t = s["first_sample_token"]
        while t:
            tok2scene[t] = s["name"]
            t = samples[t]["next"]
    det = {}
    for root in DETR:
        p = f"{W}/{root}"
        if not os.path.isdir(p):
            det[root] = None
            continue
        ch = {}
        for c in sorted(os.listdir(p)):
            tf = f"{p}/{c}/tokens.txt"
            if not os.path.isfile(tf):
                continue
            toks = [x.strip() for x in open(tf) if x.strip()]
            agents = sorted(x for x in os.listdir(f"{p}/{c}") if os.path.isfile(f"{p}/{c}/{x}/results_nusc.json"))
            ch[c] = dict(tokens=len(toks), done=os.path.isfile(f"{p}/{c}/RUN_DONE"), agents=agents,
                         scenes=sorted({tok2scene.get(t, "?") for t in toks}))
        allsc = sorted(set().union(*[set(v["scenes"]) for v in ch.values()])) if ch else []
        split_of = collections.Counter(sc.get(n, {}).get("split", "outside-manifest") for n in allsc)
        det[root] = dict(chunks={k: {kk: vv for kk, vv in v.items() if kk != "scenes"} for k, v in ch.items()},
                         n_scenes=len(allsc), split_of_scenes=dict(split_of),
                         frames=sum(v["tokens"] for v in ch.values()))
    gt = {}
    for f in sorted(os.listdir(GTD)):
        g = np.load(f"{GTD}/{f}")["a"]
        gt[f] = dict(rows=int(len(g)), scenes=int(len(np.unique(g[:, 0]))), cols=int(g.shape[1]))
    return dict(rows=man["rows"], excluded=man.get("excluded"),
                scenes_by_row_split={f"{r}/{s}": n for (r, s), n in sorted(by.items())},
                scenes_by_split=dict(collections.Counter(v["split"] for v in sc.values())),
                frames_by_split=dict(frames), images_per_row_camera=img,
                image_files_total=int(sum(sum(v.values()) for v in img.values())),
                det_caches=det, gt_tracks=gt), tok2scene, samples, scenes, sc


def scene_stats(name, T, dets, gt_rows, bad):
    """descriptors of one scene; dets[j][f] = (n, 3) x, y, score; gt_rows = (inst, f, x, y)."""
    ids_f, xy_f = [], []
    for f in range(NF):
        m = (gt_rows[:, 1] == f) & ~np.isin(gt_rows[:, 0], list(bad))
        ids_f.append(gt_rows[m, 0].astype(int))
        xy_f.append(gt_rows[m, 2:4])
    det_now = [[set() for _ in range(NF)] for _ in range(5)]
    fp = np.zeros(5)
    for j in range(5):
        for f in range(NF):
            z, ids, xy = dets[j][f], ids_f[f], xy_f[f]
            hit = 0
            if len(z) and len(ids):
                C = np.linalg.norm(z[:, None, :2] - xy[None], axis=2)
                ri, ci = linear_sum_assignment(C)
                for rr, cc in zip(ri, ci):
                    if C[rr, cc] <= 2.0:
                        det_now[j][f].add(int(ids[cc]))
                        hit += 1
            fp[j] += len(z) - hit
    nobj = np.array([len(x) for x in ids_f])
    of = int(nobj.sum())
    k = np.concatenate([[sum(int(g) in det_now[j][f] for j in range(5)) for g in ids_f[f]] for f in range(NF)]) \
        if of else np.zeros(0)
    rec_j = [sum(len(det_now[j][f]) for f in range(NF)) / max(of, 1) for j in range(5)]
    # speeds from GT positions (all ids, bad ones reported separately)
    pos = collections.defaultdict(dict)
    for row in gt_rows:
        pos[int(row[0])][int(row[1])] = row[2:4]
    sp = []
    for inst, fr in pos.items():
        if inst in bad:
            continue
        for f in fr:
            if f + 1 in fr and T[f + 1] > T[f]:
                sp.append(np.linalg.norm(fr[f + 1] - fr[f]) / (T[f + 1] - T[f]))
    sp = np.array(sp) if sp else np.zeros(1)
    # causal groups without tracker
    seen = [set() for _ in range(5)]
    G = np.zeros(4)
    never_own = []
    for f in range(NF):
        for j in range(5):
            seen[j] |= det_now[j][f]
        for i in range(5):
            others = set().union(*[seen[j] for j in range(5) if j != i])
            for g in ids_f[f]:
                g = int(g)
                G[0 if g in det_now[i][f] else 1 if g in seen[i] else 2 if g in others else 3] += 1
    all_ids = set(int(x) for x in np.concatenate(ids_f)) if of else set()
    for i in range(5):
        oth = set().union(*[seen[j] for j in range(5) if j != i])
        never_own.append(len((oth - seen[i]) & all_ids) / max(len(all_ids), 1))
    G = G / max(G.sum(), 1)
    return dict(scene=name, duration_s=float(T[-1] - T[0]), obj_per_frame=float(nobj.mean()),
                distinct_obj=len(all_ids), bad_ids=len(bad),
                speed_med=float(np.median(sp)), speed_p90=float(np.percentile(sp, 90)),
                moving_share=float((sp > 0.5).mean()),
                recall_uav_mean=float(np.mean(rec_j)), recall_uav_min=float(np.min(rec_j)),
                recall_uav_max=float(np.max(rec_j)),
                vis0=float((k == 0).mean()) if of else 0.0, vis1=float((k == 1).mean()) if of else 0.0,
                vis2p=float((k >= 2).mean()) if of else 0.0, union_recall=float((k >= 1).mean()) if of else 0.0,
                fp_per_uav_frame=float(fp.sum() / (5 * NF)),
                g1=float(G[0]), g3p=float(G[1]), g4=float(G[2]), g5=float(G[3]),
                never_own_but_other=float(np.mean(never_own)))


KEYS = ["duration_s", "obj_per_frame", "distinct_obj", "bad_ids", "speed_med", "speed_p90", "moving_share",
        "recall_uav_mean", "recall_uav_min", "recall_uav_max", "vis0", "vis1", "vis2p", "union_recall",
        "fp_per_uav_frame", "g1", "g3p", "g4", "g5", "never_own_but_other"]


def compare(per, roles, man):
    out = {}
    groups = {"design": [s for s in per if roles[s] == "design"],
              "oof_3_6_9": [s for s in per if roles[s] == "oof"],
              "a5_train": [s for s in per if roles[s] == "a5train"],
              "rest_128": [s for s in per if roles[s] != "design"], "all_140": list(per)}
    for key in KEYS:
        row = {}
        for gname, ss in groups.items():
            v = np.array([per[s][key] for s in ss])
            row[gname] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), q10=float(np.percentile(v, 10)),
                              med=float(np.median(v)), q90=float(np.percentile(v, 90)), n=len(v))
        a = np.array([per[s][key] for s in groups["design"]])
        b = np.array([per[s][key] for s in groups["rest_128"]])
        row["design_vs_rest"] = dict(std_diff=float((a.mean() - b.mean()) / (b.std(ddof=1) + 1e-12)),
                                     mw_p=float(mannwhitneyu(a, b).pvalue),
                                     design_percentiles=[float((b < x).mean()) for x in sorted(a)])
        out[key] = row
    towns = {g: dict(collections.Counter(man[s]["row"] for s in ss)) for g, ss in groups.items()}
    return out, towns, {g: sorted(ss) for g, ss in groups.items() if g in ("design", "oof_3_6_9")}


def main():
    out = sys.argv[1]
    inv, tok2scene, samples, scenes, man = inventory()
    print(json.dumps({k: v for k, v in inv.items() if k != "images_per_row_camera"}, indent=1)[:4000], flush=True)
    tb = json.load(open(TB))
    g = np.load(f"{GTD}/gt_tracks_train.npz")["a"]
    names = [n for n in sorted({f"scene_{int(s):04d}" for s in np.unique(g[:, 0])}) if n in tb]
    old_train = set(json.load(open(OLD_MAN))["train"])
    roles = {n: "newrow" for n in names}
    for i, n in enumerate([n for n in names if n in old_train]):
        o = i % 12
        roles[n] = "design" if o == 0 else "oof" if o in (3, 6, 9) else "a5train"
    tok2sf = {}
    for s in scenes:
        if s["name"] not in tb:
            continue
        t, k = s["first_sample_token"], 0
        while t:
            tok2sf[t] = (s["name"], k)
            t, k = samples[t]["next"], k + 1
    D = [load_dets(f"{W}/{DETR[0]}", j, 0.3, tok2sf) for j in range(5)]
    per = {}
    for n in names:
        sid = int(n.split("_")[1])
        gs = g[g[:, 0] == sid][:, 1:5]
        T = np.asarray(tb[n], float)
        bad = set()
        pos = collections.defaultdict(dict)
        for row in gs:
            pos[int(row[0])][int(row[1])] = row[2:4]
        for inst, fr in pos.items():
            for f in fr:
                if f + 1 in fr and np.linalg.norm(fr[f + 1] - fr[f]) / (T[f + 1] - T[f]) > 30.0:
                    bad.add(inst)
                    break
        per[n] = scene_stats(n, T, [D[j][n] for j in range(5)], gs, bad)
        per[n]["role"], per[n]["row"] = roles[n], man[n]["row"]
    cmp_, towns, lists = compare(per, roles, man)
    json.dump(dict(inventory=inv, roles_rule="sorted train names, i % 12: 0 design, 3/6/9 oof, else a5train",
                   per_scene=per, compare=cmp_, towns=towns, scene_lists=lists), open(out, "w"), indent=1)
    print(f"{'key':22s} {'design':>16s} {'rest128':>16s} {'std_diff':>8s} {'mw_p':>6s}")
    for key in KEYS:
        r = cmp_[key]
        print(f"{key:22s} {r['design']['mean']:8.3f}±{r['design']['sd']:<7.3f} {r['rest_128']['mean']:8.3f}"
              f"±{r['rest_128']['sd']:<7.3f} {r['design_vs_rest']['std_diff']:8.2f} {r['design_vs_rest']['mw_p']:6.3f}")
    print("towns", towns)


if __name__ == "__main__":
    main()
