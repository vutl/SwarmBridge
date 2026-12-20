"""Full UAV3D v1.0 scene manifest (all 20 rows, 1,000 scenes) in the format of runs/swarmwm/uav3d_v1_manifest.json.

- scene -> row: from the camera file names in sample_data.json (./data/uav3d/v1.0/sweeps/<row>/<camera>/<ts>.png),
  streamed line by line (pretty-printed JSON, one field per line); the row of a scene must be unique.
- split: the official splits.py rule (val = scene index mod 20 in {1, 3, 5}, test = {11, 13, 15}, train = rest);
  v1.0-test/ metadata is a byte copy of v1.0-trainval/ and cannot be used. Checked against the 200-scene manifest
  (all 200 must agree) and against the official 700/150/150 counts.
- excluded: scene_0850..scene_0869 (v1.0-mini: development and decoder fine-tuning), as in the 200-scene manifest.
- image check (train+val only; test is not touched): every sample of the scene must have its 25 camera files on disk.
Writes runs/swarmwm/uav3d_v1_manifest_full.json (+ a per-row summary on stdout). The 200-scene manifest is unchanged.

usage: python -I uav3d_manifest_full.py <v1.0 root> <old manifest> <out manifest>
"""
import collections
import hashlib
import json
import os
import re
import sys

EXCLUDED = {f"scene_{i:04d}" for i in range(850, 870)}
RX_ST = re.compile(r'^\s*"sample_token":\s*"([^"]+)"')
RX_FN = re.compile(r'^\s*"filename":\s*"[^"]*/sweeps/([^/]+)/([^/]+)/([^/"]+)"')


def rows_of_samples(path):
    """sample_token -> {row: n_files}, and sample_token -> list of (row, camera, file)."""
    files = collections.defaultdict(list)
    st = None
    with open(path) as f:
        for line in f:
            m = RX_ST.match(line)
            if m:
                st = m.group(1)
                continue
            m = RX_FN.match(line)
            if m and st is not None:
                files[st].append(m.groups())
                st = None
    return files


def main(root, old_path, out_path):
    scenes, split_part, first = {}, {}, {}
    sample_scene = {}
    files = {}
    # v1.0-test/*.json are byte-identical copies of v1.0-trainval/*.json (checked 21/12: all 1,000 scenes in both), so
    # the folder does not give the split; the split comes from the official splits.py rule alone.
    for part in ("v1.0-trainval",):
        meta = f"{root}/{part}"
        for s in json.load(open(f"{meta}/scene.json")):
            scenes[s["token"]] = s["name"]
            split_part[s["name"]] = part
        for s in json.load(open(f"{meta}/sample.json")):
            sample_scene[s["token"]] = scenes[s["scene_token"]]
        files.update(rows_of_samples(f"{meta}/sample_data.json"))
    by_scene = collections.defaultdict(list)
    for st, name in sample_scene.items():
        by_scene[name].append(st)
    man_scenes = {}
    problems = []
    for name in sorted(by_scene):
        rows = collections.Counter(r for st in by_scene[name] for (r, _, _) in files.get(st, []))
        if len(rows) != 1:
            problems.append(f"{name}: rows {dict(rows)}")
            continue
        row = next(iter(rows))
        i = int(name.split("_")[1])
        split = "val" if i % 20 in (1, 3, 5) else "test" if i % 20 in (11, 13, 15) else "train"
        man_scenes[name] = dict(row=row, split=split, nbr_samples=len(by_scene[name]))
    cnt = collections.Counter(v["split"] for v in man_scenes.values())
    if (cnt["train"], cnt["val"], cnt["test"]) != (700, 150, 150):
        problems.append(f"split counts before mini exclusion {dict(cnt)} != official 700/150/150")
    # agreement with the 200-scene manifest
    old = json.load(open(old_path))
    dis = [n for n, v in old["scenes"].items() if man_scenes.get(n, {}).get("split") != v["split"]
           or man_scenes.get(n, {}).get("row") != v["row"]]
    if dis:
        problems.append(f"disagree with 200-scene manifest: {dis[:10]} ({len(dis)})")
    # image check for train+val
    missing = collections.Counter()
    for name, v in man_scenes.items():
        if v["split"] == "test" or name in EXCLUDED:
            continue
        for st in by_scene[name]:
            fl = files.get(st, [])
            if len(fl) != 25:
                missing[name] += 25 - len(fl)
            for (r, cam, fn) in fl:
                if not os.path.exists(f"{root}/sweeps/{r}/{cam}/{fn}"):
                    missing[name] += 1
    keep = {n: v for n, v in man_scenes.items() if n not in EXCLUDED}
    out = dict(
        rows=sorted({v["row"] for v in keep.values()}),
        excluded="scene_0850..scene_0869 (v1.0-mini: development and decoder fine-tuning)",
        scenes=keep,
        train=sorted(n for n, v in keep.items() if v["split"] == "train"),
        val=sorted(n for n, v in keep.items() if v["split"] == "val"),
        test=sorted(n for n, v in keep.items() if v["split"] == "test"),
    )
    out["sha256_of_content"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    json.dump(out, open(out_path, "w"), indent=1)
    summ = collections.defaultdict(collections.Counter)
    for n, v in keep.items():
        summ[v["row"]][v["split"]] += 1
    print(json.dumps(dict(n_scenes=len(keep), n_train=len(out["train"]), n_val=len(out["val"]), n_test=len(out["test"]),
                          excluded_present=sorted(EXCLUDED & set(man_scenes)), per_row={r: dict(c) for r, c in sorted(summ.items())},
                          missing_images_trainval=dict(missing), problems=problems), indent=1))
    if problems or missing:
        sys.exit(2)


if __name__ == "__main__":
    main(*sys.argv[1:4])
