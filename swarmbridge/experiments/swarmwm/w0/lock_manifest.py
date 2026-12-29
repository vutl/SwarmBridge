"""Frozen configuration of the validation run (reports/phases/2026-12-15_cisdm/validation-lock.md): scenes, rules with their exact arms, models,
thresholds, receiver, codec, seeds, inputs, code and the statistics call, each file with its SHA-256.

  build  <out.json> --train 93|639     arms are those of the out-of-fold development runs, unchanged (no threshold is computed here)
  verify <manifest>                    every hash again (exit 4 on any difference); --no_inputs skips the detections (2.9 GB)
  arms   <manifest> <rule> <regime>    the arm strings; `env <manifest> <rule>` the model directories (used by lock_val.sh)
  repro  <manifest> <dump> <rule> <scene index> <reference dump>[,...]   records of the driver equal the development records bit by bit
No rule is run here and no result on validation scenes is read.
"""
import argparse
import datetime
import glob
import gzip
import hashlib
import json
import pickle
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
R = ROOT / "runs/swarmwm"
W = Path("/home/uservutl/work/swarmwm")
V = "-Rc0.1-CHR0-Vack"
B = "models of the 93 December training scenes"
# rule -> (role, reads private receiver data, {training set: (arm family, development result with the arms, model environment, dumps)})
_P = "prm/objective/closed_{reg}_oof_"
_N = "prm/v2n/closed_{reg}_oof_"
LEARNED = {
    "ABPRMgAp": ("primary: S + B + G, label U_ap", False, {"93": ("a5-prm_ABPRMgAp", _P + "ap_ABPRMg", "prm/objective/models_ap"), "639": ("a5-prm_ABPRMgV2Ap", _N + "v2ap_ABPRMg", "prm/v2n/models_v2ap")}),
    "ABPRMg": ("count label (conservative variant)", False, {"93": ("a5-prm_ABPRMg", "prm/v2/closed_{reg}_oof_ABPRMg", "prm/v2/models"), "639": ("a5-prm_ABPRMgV2", _N + "v2_ABPRMg", "prm/v2n/models_v2")}),
    "ABPRMgBt": ("scalar label (mandatory baseline)", False, {"93": ("a5-prm_ABPRMgBt", _P + "bt_ABPRMg", "prm/objective/models_bt"), "639": ("a5-prm_ABPRMgV2Bt", _N + "v2bt_ABPRMg", "prm/v2n/models_v2bt")}),
    "AB2Ap": ("no geometry block, label U_ap", False, {"93": ("a5-prm_AB2Ap", _P + "ap_AB2", "prm/objective/models_ap"), "639": ("a5-prm_AB2V2Ap", _N + "v2ap_AB2", "prm/v2n/models_v2ap")}),
    "S": ("sender track only, count label", False, {"93": ("a5-rxb_S", "rxb/matched_oof", "rxb/models"), "639": ("a5-prm_SV2", _N + "v2s_S", "prm/v2n/models_v2s")}),
    "SCAp": ("privileged reference (true receiver state), label U_ap", True, {"93": ("a5-prm_SCAp", _N + "apx_SC", "prm/objective/models_apx"), "639": ("a5-prm_SCV2Ap", _N + "v2apx_SC", "prm/v2n/models_v2apx")}),
}
FIXED = {
    "q3uSLG110": ("discrepancy, receiver set replaced by sender tracks near its pose", False, "q3u", "chan/ctl/runs/ctl_R0_oof_q3uSLG110"),
    "q3ucSLG110": ("discrepancy among tracks with existence probability of at least 0.5, same access", False, "q3uc", "chan/ctl/runs/ctl_R0_oof_q3ucSLG110"),
    "greedySLG": ("greedy planner, same access", False, "greedy-objt", "chan/ctl/runs/ctl_R0_oof_greedySLG"),
    "exist": ("existence probability", False, "a5-r_only_ts", "a5/gen_oof"),
    "age": ("time since last transmission", False, "a5-age_only_ts", "a5/gen_oof"),
    "cov": ("position uncertainty", False, "a5-cov_only_ts", "a5/gen_oof"),
    "life": ("analytic lifetime", False, "a5-analytic_lifetime_ts", "a5/gen_oof"),
    "etsi": ("ETSI TS 103 324 inclusion rule", False, "a5-etsi", "etsi/closed_R0_oof"),
    "q3u": ("discrepancy (centralised)", True, "q3u", "a5/gen_oof"),
    "greedy": ("greedy planner (centralised)", True, "greedy-objt", "a5/gen_oof"),
    "nocomm": ("no communication", False, "O-OBJT", "a5/gen_oof"),
}
LOW = "prm/lock/low1_R0_oof"                      # extra thresholds for the rate coverage of the tests (lock_rates.sh)
LOW_RULES = {"93": ("ABPRMg", "S", "q3ucSLG110"), "639": ("q3ucSLG110",)}
LOSSY = {"q3u": "chan/closed_{reg}_oof_q3u", "q3uSLG110": "chan/ctl/runs/ctl_{reg}_oof_q3uSLG110", "q3ucSLG110": "chan/ctl/runs/ctl_{reg}_oof_q3ucSLG110"}   # secondary regimes
INPUTS = {
    "timebase": R / "data_audit/timebase_trainval_full.json", "ground truth tracks": W / "gt_full/gt_tracks_val.npz", "forecaster": W / "w0/run1/objt_s0.pt",
    "forecaster input statistics": W / "w0/run1/objt_s0_norm.npz", "validity model": R / "planning3/validity.json", "existence model": R / "planning/exist_lr.json",
    "UAV positions": W / "rxb/uav_xyz.json", "scene table": Path("/home/uservutl/data/uav3d/v1.0/v1.0-trainval/scene.json"),
    "sample table": Path("/home/uservutl/data/uav3d/v1.0/v1.0-trainval/sample.json"),
}
ENV = dict(PLAN_VALID=str(R / "planning3/validity.json"), CHAN_MODELS=str(W / "chan/models"), PRM_CH="R0", COV2_SCENE_STRIDE="1", OMP_NUM_THREADS="1",
           MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", A5_THREADS="1", OBJT_NORM="unset (statistics stored with the model)")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def code_files(starts=("planning3", "lock_stats", "lock_manifest", "etsi_rule", "prm_policy", "rxb_policy", "a5policy", "chan_sim", "chan_ctl")):
    """local modules reachable from the simulator and the statistics (static scan, imports inside functions included)."""
    todo, seen = list(starts), set()
    while todo:
        m = todo.pop()
        p = HERE / f"{m}.py"
        if m in seen or not p.exists():
            continue
        seen.add(m)
        for x in re.findall(r"^\s*(?:import|from)\s+([\w, ]+)", p.read_text(encoding="utf-8"), re.M):
            todo += [t.strip().split(" ")[0] for t in x.split(" import")[0].split(",")]
    return sorted(HERE / f"{m}.py" for m in seen)


def det_files():
    return sorted(p for p in glob.glob(str(W / "det_val_full/chunk_*/agent*/results_nusc.json")) if re.search(r"/agent\d/", p))


def scenes():
    man = json.load(open(R / "uav3d_v1_manifest_full.json"))
    tb = json.load(open(INPUTS["timebase"]))
    sid = np.unique(np.load(INPUTS["ground truth tracks"])["a"][:, 0])
    names = [n for n in sorted(f"scene_{int(s):04d}" for s in sid) if n in tb]                # order of coverage2.main: index = seed
    assert set(names) == set(man["val"]) and len(names) == 147
    row = {n: man["scenes"][n]["row"] for n in names}
    ex = [i for i, n in enumerate(names) if row[n].endswith("_row1")]
    fr = [i for i, n in enumerate(names) if not row[n].endswith("_row1")]
    assert (len(fr), len(ex)) == (117, 30)
    return dict(names=names, row=row, fresh=fr, exposed=ex, all=list(range(147)), excluded="3 of the 150 official validation scenes are v1.0-mini scenes (detector fine-tuning)",
                note="numbers are positions in `names`; the position is the seed of the scene and the key of the dumps")


def dev_arms(path, fam):
    from plan2_analyse import family
    d = json.load(open(path))["arms"]
    return [a for a in d if family(a).startswith(fam) and family(a)[len(fam):][:1] in ("", "-")]


def rules(train, partial=False):
    out, miss = {}, []

    def low(n, fam):
        if n not in LOW_RULES[train]:
            return []
        if (R / (LOW + ".json")).exists():
            return dev_arms(R / (LOW + ".json"), fam)
        miss.append(f"{n}: {LOW}")
        return []
    for n, (role, private, src) in LEARNED.items():
        fam, res, mod = src[train]
        arms = {}
        for reg in ("R0", "Li30", "Lb30"):
            p = R / (res.format(reg=reg) + ".json")
            if p.exists() and (reg == "R0" or "{reg}" in res):
                arms[reg] = dev_arms(p, fam) + (low(n, fam) if reg == "R0" else [])
        if not arms.get("R0"):
            miss.append(f"{n}: {res.format(reg='R0')}")
            continue
        files = sorted(x for x in glob.glob(str(W / mod / "*.pkl")) if Path(x).name in ("stage_a.pkl", f"{arms['R0'][0].split('_')[1].split('-')[0].replace('V2', '').replace('Ap', '').replace('Bt', '')}.pkl"))
        out[n] = dict(role=role, private=private, family=fam, arms=arms, models=str(W / mod), model_files={x: sha(x) for x in files}, arms_from=res)
    for n, (role, private, fam, res) in FIXED.items():
        p = R / (res + ".json")
        if not p.exists():
            miss.append(f"{n}: {res}")
            continue
        arms = dict(R0=dev_arms(p, fam) + low(n, fam), **{g: dev_arms(R / (LOSSY[n].format(reg=g) + ".json"), fam) for g in ("Li30", "Lb30") if n in LOSSY})
        out[n] = dict(role=role, private=private, family=fam, arms=arms, models=None, model_files={}, arms_from=res)
    if miss and not partial:
        sys.exit("development runs missing: " + "; ".join(miss))
    return out, miss


def build(out, train, partial, inputs=True):
    import sklearn
    import torch
    ru, miss = rules(train, partial)
    dev = R / "prm/lock/lock_dev_oof.json"
    ch = json.load(open(dev))["chosen"]["access"] if dev.exists() else None
    assert ch is None or ch["rule"] in FIXED, f"comparator {ch} is not in the set of rules to run: add it to FIXED"
    code = code_files()
    m = dict(
        status="DRAFT, not locked", created=datetime.datetime.now().isoformat(timespec="seconds"), training_scenes=train, missing=miss,
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        versions=dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__),
        scenes=scenes(), rules=ru, comparator=ch,
        receiver="Rc0.1: memory 5 s, constant velocity, newest stamp per track, covariance intersection, reports with score weight of planning3.parse_rx('c0.1')",
        codec="planning.decoded_packet: 27 bit header + 66 bit update, padded to 96 bit; the receiver uses decoded values",
        channel="delay U{0,1,2} frames, no loss (R0); Li30, Lb30 secondary; random numbers keyed by (scene index, frame, sender, receiver)", env=ENV,
        statistics=dict(tool="lock_stats.py", nboot=10000, seed=0, rates=[0.12, 0.10, 0.15], unit="kbit/s per receiver", interval="two-sided 95%, percentile, paired scenes, rate interpolated in every replicate",
                        sequence=["ABPRMgAp - ABPRMg", f"ABPRMgAp - {ch['rule'] if ch else 'comparator'}", "ABPRMgAp - greedy"], tost=dict(pair="ABPRMgAp - ABPRMgBt", margins=[0.00025, 0.0005], use="sensitivity only")),
        inputs={k: dict(path=str(p), sha256=sha(p)) for k, p in INPUTS.items()},
        detections={p: sha(p) for p in det_files()} if inputs else {}, code={str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in code})
    json.dump(m, open(out, "w"), indent=1)
    print(f"{out}: train {train}, {len(ru)} rules, {sum(len(r['arms']['R0']) for r in ru.values())} R0 arms, {len(code)} code files, {len(m['detections'])} detection files, missing {miss}")
    return m


def verify(m, inputs=True):
    bad = []
    chk = [(p, h) for r in m["rules"].values() for p, h in r["model_files"].items()] + [(v["path"], v["sha256"]) for v in m["inputs"].values()]
    chk += [(str(ROOT / p), h) for p, h in m["code"].items()] + (list(m["detections"].items()) if inputs else [])
    for p, h in chk:
        if not Path(p).exists() or sha(p) != h:
            bad.append(p)
    print(f"{len(chk)} files checked, {len(bad)} different", *bad, sep="\n  ")
    return not bad


def repro(m, dump, rule, scene, refs):
    new = pickle.load(gzip.open(dump, "rb"))[scene]
    old = {}
    for p in refs:
        old.update(pickle.load(gzip.open(p, "rb"))[scene])
    ok = True
    for a in new:
        same = a in old and np.array_equal(new[a]["recs"], old[a]["recs"], equal_nan=True) and new[a]["bits"] == old[a]["bits"] and new[a]["n_gt"] == old[a]["n_gt"]
        ok &= bool(same)
        print("REPRO", rule, a, "identical" if same else "DIFFERENT", new[a]["bits"])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "verify", "arms", "env", "repro", "list"])
    ap.add_argument("manifest"); ap.add_argument("rest", nargs="*")
    ap.add_argument("--train", choices=["93", "639"]); ap.add_argument("--partial", action="store_true", help="draft: list missing development runs instead of stopping")
    ap.add_argument("--no_inputs", action="store_true")
    a = ap.parse_args()
    if a.stage == "build":
        build(a.manifest, a.train, a.partial, not a.no_inputs)
        return
    m = json.load(open(a.manifest))
    if a.stage == "verify":
        sys.exit(0 if verify(m, not a.no_inputs) else 4)
    if a.stage == "list":
        print(" ".join(m["rules"]))
        return
    r = m["rules"][a.rest[0]]
    if a.stage == "arms":
        print(" ".join(r["arms"].get(a.rest[1], [])))
    elif a.stage == "env":
        d = r["models"] or ""
        print(f"PRM_MODELS={d} RXB_MODELS={d if '/rxb/' in d else W / 'rxb/models'}")
    else:
        sys.exit(0 if repro(m, a.rest[1], a.rest[0], int(a.rest[2]), a.rest[3].split(",")) else 5)


if __name__ == "__main__":
    main()
