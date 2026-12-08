"""Write a trimmed copy of the UAV3D v1.0-trainval tables that holds only the given scenes (for the official evaluator:
the full DB needs ~7.5 GB RAM because sample_annotation.json is 3.3 GB). Streaming JSON parse, no table is fully
loaded except the small ones. Kept: the given scenes, their samples, sample_data, sample_annotations, the
calibrated_sensor records they reference; all other small tables unchanged. The evaluator only reads these scenes,
so its results are unchanged (checked in the G-W2 report by comparing the exported GT with the full-DB export).

Usage: python -I trim_db.py <v1.0 root> <scenes.txt> <out root>   (writes <out root>/v1.0-trainval/*.json, maps link)
"""
import json
import os
import shutil
import sys

CH = 1 << 24


def iter_array(path):
    dec = json.JSONDecoder()
    with open(path, "r") as fh:
        buf = fh.read(CH)
        i = buf.index("[") + 1
        eof = False
        while True:
            while True:
                while i < len(buf) and buf[i] in " \r\n\t,":
                    i += 1
                if i < len(buf) and buf[i] == "]":
                    return
                try:
                    obj, j = dec.raw_decode(buf, i)
                    break
                except json.JSONDecodeError:
                    if eof:
                        raise
                    more = fh.read(CH)
                    if not more:
                        eof = True
                    buf = buf[i:] + more
                    i = 0
            yield obj
            i = j
            if len(buf) - i < (1 << 20) and not eof:
                more = fh.read(CH)
                if not more:
                    eof = True
                buf = buf[i:] + more
                i = 0


def write_array(path, it):
    n = 0
    with open(path, "w") as fh:
        fh.write("[\n")
        for o in it:
            if n:
                fh.write(",\n")
            fh.write(json.dumps(o))
            n += 1
        fh.write("\n]\n")
    return n


def main():
    root, scenes_file, out = sys.argv[1:4]
    src = os.path.join(root, "v1.0-trainval")
    dst = os.path.join(out, "v1.0-trainval")
    os.makedirs(dst, exist_ok=True)
    names = {s.strip() for s in open(scenes_file) if s.strip()}
    scenes = [s for s in json.load(open(os.path.join(src, "scene.json"))) if s["name"] in names]
    assert len(scenes) == len(names), (len(scenes), len(names))
    stok = {s["token"] for s in scenes}
    json.dump(scenes, open(os.path.join(dst, "scene.json"), "w"))
    samples = [s for s in json.load(open(os.path.join(src, "sample.json"))) if s["scene_token"] in stok]
    smp = {s["token"] for s in samples}
    json.dump(samples, open(os.path.join(dst, "sample.json"), "w"))
    cs_keep = set()

    def sd_iter():
        for o in iter_array(os.path.join(src, "sample_data.json")):
            if o["sample_token"] in smp:
                cs_keep.add(o["calibrated_sensor_token"])
                yield o
    n_sd = write_array(os.path.join(dst, "sample_data.json"), sd_iter())
    n_cs = write_array(os.path.join(dst, "calibrated_sensor.json"),
                       (o for o in iter_array(os.path.join(src, "calibrated_sensor.json")) if o["token"] in cs_keep))
    n_an = write_array(os.path.join(dst, "sample_annotation.json"),
                       (o for o in iter_array(os.path.join(src, "sample_annotation.json")) if o["sample_token"] in smp))
    for t in ("attribute", "category", "ego_pose", "instance", "log", "map", "sensor", "visibility"):
        shutil.copy(os.path.join(src, f"{t}.json"), os.path.join(dst, f"{t}.json"))
    if not os.path.exists(os.path.join(out, "maps")):
        os.symlink(os.path.join(root, "maps"), os.path.join(out, "maps"))
    print(json.dumps({"scenes": len(scenes), "samples": len(samples), "sample_data": n_sd, "calibrated_sensor": n_cs,
                      "sample_annotation": n_an}))


if __name__ == "__main__":
    main()
