"""R6 data audit: object track lengths, births / deaths and valid temporal windows per (context, horizon) on the
UAV3D v1.0 manifest scenes. Streams sample_annotation.json line by line (3.3 GB; the file is pretty-printed with one
field per line), so memory stays small.

Usage: python -I uav3d_windows.py <v1.0 root> <manifest.json> <out.json>
"""
import collections
import json
import re
import sys

CH = [(1, 1), (2, 1), (2, 5), (2, 10), (5, 1), (5, 2), (5, 5), (5, 10), (5, 15), (4, 16)]
RX = re.compile(r'^\s*"(sample_token|instance_token|visibility_token)":\s*"([^"]*)"')


def main(root, man_path, out_path):
    man = json.load(open(man_path))
    split_of = {s: sp for sp in ("train", "val", "test") for s in man[sp]}
    scenes = {s["token"]: s for s in json.load(open(f"{root}/v1.0-trainval/scene.json"))}
    samples = {s["token"]: s for s in json.load(open(f"{root}/v1.0-trainval/sample.json"))}
    frame = {}                                            # sample token -> (scene name, frame index)
    for sc in scenes.values():
        if sc["name"] not in split_of:
            continue
        t, i = sc["first_sample_token"], 0
        while t:
            frame[t] = (sc["name"], i)
            t, i = samples[t]["next"], i + 1
    pres = collections.defaultdict(set)                   # (scene, instance) -> frame indices
    vis = collections.Counter()
    cur = {}
    with open(f"{root}/v1.0-trainval/sample_annotation.json") as f:
        for line in f:
            m = RX.match(line)
            if not m:
                continue
            cur[m.group(1)] = m.group(2)
            if m.group(1) == "visibility_token":          # last of the three keys in each record
                fr = frame.get(cur.get("sample_token"))
                if fr is not None:
                    pres[(fr[0], cur["instance_token"])].add(fr[1])
                    vis[cur["visibility_token"] or "<empty>"] += 1
                cur = {}
    nfr = collections.Counter(s for s, _ in frame.values())
    out = {"frames_per_scene": dict(collections.Counter(nfr.values())), "visibility_tokens": dict(vis), "splits": {}}
    for sp in ("train", "val", "test"):
        objs = [(s, fs) for (s, _), fs in pres.items() if split_of[s] == sp]
        lens = collections.Counter(len(fs) for _, fs in objs)
        gaps = sum(1 for _, fs in objs if max(fs) - min(fs) + 1 != len(fs))
        births = sum(1 for _, fs in objs if min(fs) > 0)
        deaths = sum(1 for s, fs in objs if max(fs) < nfr[s] - 1)
        win = {}
        for c, h in CH:
            n_obj = 0
            for s, fs in objs:
                for t in range(c - 1, nfr[s] - h):
                    if all((t - j) in fs for j in range(c)) and (t + h) in fs:
                        n_obj += 1
            n_scene = sum(max(nfr[s] - c - h + 1, 0) for s in man[sp] if s in nfr)
            win[f"C{c}_H{h}"] = {"scene_windows": n_scene, "object_windows": n_obj}
        out["splits"][sp] = {"scenes": sum(1 for s in man[sp] if s in nfr), "instances": len(objs),
                             "instances_per_scene": round(len(objs) / max(1, len(man[sp])), 1),
                             "track_len_hist": dict(sorted(lens.items())), "tracks_with_gaps": gaps,
                             "born_after_first_frame": births, "dead_before_last_frame": deaths, "windows": win}
    json.dump(out, open(out_path, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
