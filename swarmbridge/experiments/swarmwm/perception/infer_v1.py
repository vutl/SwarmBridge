"""SwarmWM: per-UAV detections on UAV3D v1.0 scenes (adapted from uav3d_comm/infer_agents.py, which stays unchanged).

One GPU pass per sample produces, as nuScenes-format result JSONs (global frame):
  official      the collaborative checkpoint's own output
  agent{j}      UAV j's own BEV feature decoded with the checkpoint's decoder (no fine-tuning)
  agentft{j}    UAV j's own BEV feature decoded with the fine-tuned single-UAV decoder used by the earlier
                UAV3D protocol (runs/uav3d_comm/fusion/ego_s2/decoder.pt: lowerbound init, fine-tuned on v1.0-mini
                train scenes = v1.0 scenes 0850-0869), post_max_size 500 (as runs/uav3d_comm/agents_ft_cap500)
Scenes 0850-0869 (v1.0-mini) are refused: they were used for development / decoder fine-tuning.

Run in the legacy env from the UAV3D collaborative code dir (python 3.8, torch 1.10), under the GPU lock:
  cd ~/work/uav3d_collab && ~/envs/uav3d/bin/python infer_v1.py CONFIG CKPT DECODER_PT OUT --scenes s1,s2,...
Needs ./data/uav3d/v1.0 (symlink to the extracted dataset) with uav3d_infos_{train,val,test}.pkl.
"""
import argparse
import copy
import json
import os
import pickle
import sys
import time

import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint, wrap_fp16_model
from torchpack.utils.config import configs

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model
from mmdet3d.utils import recursive_eval

ROOT = "./data/uav3d/v1.0/"
EXCLUDED = {f"scene_{i:04d}" for i in range(850, 870)}


def merged_infos(path):
    infos = []
    for split in ("train", "val", "test"):
        with open(ROOT + f"uav3d_infos_{split}.pkl", "rb") as f:
            infos += pickle.load(f)["infos"]
    infos.sort(key=lambda i: i["timestamp"])
    with open(path, "wb") as f:
        pickle.dump({"infos": infos, "metadata": {"version": "v1.0-trainval"}}, f)
    return len(infos)


def scene_of_token():
    names = {}
    scene_of = {}
    for part in ("v1.0-trainval", "v1.0-test"):
        meta = ROOT + part + "/"
        names.update({s["token"]: s["name"] for s in json.load(open(meta + "scene.json"))})
        for s in json.load(open(meta + "sample.json")):
            scene_of.setdefault(s["token"], names[s["scene_token"]])
    return scene_of


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("ckpt"); ap.add_argument("decoder"); ap.add_argument("out")
    ap.add_argument("--scenes", required=True, help="comma list of v1.0 scene names")
    ap.add_argument("--cap", type=int, default=500, help="post_max_size of the fine-tuned decoder head")
    args = ap.parse_args()
    want = set(args.scenes.split(","))
    bad = want & EXCLUDED
    if bad:
        sys.exit(f"refused: scenes {sorted(bad)} are v1.0-mini (development / fine-tuning)")
    os.makedirs(args.out, exist_ok=True)

    configs.load(args.config, recursive=True)
    cfg = Config(recursive_eval(configs), filename=args.config)
    ann = os.path.abspath(os.path.join(args.out, "infos_all.pkl"))
    print("infos:", merged_infos(ann), flush=True)
    cfg.data.test.dataset_root = ROOT
    cfg.data.test.ann_file = ann
    cfg.data.test.test_mode = True
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.model.encoders.camera.backbone.init_cfg = None

    dataset = build_dataset(cfg.data.test)
    sc = scene_of_token()
    dataset.data_infos = [i for i in dataset.data_infos if sc.get(i["token"]) in want]
    print("samples:", len(dataset.data_infos), "scenes:", len({sc[i["token"]] for i in dataset.data_infos}), flush=True)
    # INFER_WORKERS (21/12): fewer loader workers under memory pressure; detections do not depend on it (no shuffle)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=int(os.environ.get("INFER_WORKERS", "2")),
                              dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, args.ckpt, map_location="cpu")
    model.CLASSES = dataset.CLASSES
    core = model
    # fine-tuned single-UAV decoder (same structure; weights from the earlier protocol's ego arm)
    ft = {"ds": copy.deepcopy(core.encoders["camera"]["vtransform"].downsample),
          "decoder": copy.deepcopy(core.decoder), "head": copy.deepcopy(core.heads["object"])}
    sd = torch.load(args.decoder, map_location="cpu")
    ft["ds"].load_state_dict(sd["ds"]); ft["decoder"].load_state_dict(sd["decoder"]); ft["head"].load_state_dict(sd["head"])
    ft["head"].test_cfg["post_max_size"] = args.cap
    for m in ft.values():
        m.cuda().eval()
    model = MMDataParallel(model, device_ids=[0]).eval()

    cap = {}
    core.encoders["camera"]["vtransform"].register_forward_hook(lambda m, i, o: cap.__setitem__("bev", o))
    core.heads["object"].register_forward_pre_hook(lambda m, i: cap.__setitem__("metas", i[1]))

    def decode(bev, ds, dec, head):
        x = dec["neck"](dec["backbone"](ds(bev)))
        boxes, scores, labels = head.get_bboxes(head(x, cap["metas"]), cap["metas"])[0]
        return {"boxes_3d": boxes.to("cpu"), "scores_3d": scores.cpu(), "labels_3d": labels.cpu()}

    base = (core.encoders["camera"]["vtransform"].downsample, core.decoder, core.heads["object"])
    names = ["official"] + [f"agent{j}" for j in range(5)] + [f"agentft{j}" for j in range(5)]
    results = {n: [] for n in names}
    t0 = time.time()
    for k, data in enumerate(loader):
        with torch.no_grad():
            results["official"] += model(return_loss=False, rescale=True, **data)
            bev = cap["bev"]                                                  # [B, 25, C, H, W]
            per_agent = torch.stack([s.mean(dim=1) for s in torch.split(bev, 5, dim=1)], dim=1)  # [B, 5, C, H, W]
            for j in range(5):
                results[f"agent{j}"].append(decode(per_agent[:, j], *base))
                results[f"agentft{j}"].append(decode(per_agent[:, j].float(), ft["ds"], ft["decoder"], ft["head"]))
        if k % 20 == 0:
            print(f"STEP {k}/{len(dataset)} {time.time() - t0:.0f}s mem {torch.cuda.max_memory_allocated() / 2**30:.1f}GB",
                  flush=True)

    tokens = [i["token"] for i in dataset.data_infos]
    with open(os.path.join(args.out, "tokens.txt"), "w") as f:
        f.write("\n".join(tokens))
    for n in names:
        files, _ = dataset.format_results(results[n], jsonfile_prefix=os.path.join(args.out, n))
        path = files["object"] if isinstance(files, dict) else files
        print("STEP wrote", n, path, flush=True)
    print("RUN_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
