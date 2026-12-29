"""lock_manifest.py: scene lists, arm families, hashes and the record comparison."""
import gzip
import json
import pickle

import numpy as np
import pytest

import lock_manifest as LM

W_THERE = LM.INPUTS["ground truth tracks"].exists()


@pytest.mark.skipif(not W_THERE, reason="data not on this machine")
def test_scene_lists():
    s = LM.scenes()
    assert len(s["fresh"]) == 117 and len(s["exposed"]) == 30 and sorted(s["fresh"] + s["exposed"]) == list(range(147))
    assert all(s["row"][s["names"][i]].endswith("_row1") for i in s["exposed"]) and s["names"] == sorted(s["names"])
    man = json.load(open(LM.R / "uav3d_v1_manifest_full.json"))
    assert not set(s["names"]) & (set(man["train"]) | set(man["test"]))


def test_arm_family_does_not_mix_labels(tmp_path):
    p = tmp_path / "r.json"
    arms = ["a5-prm_ABPRMg-T1-Rc0.1-CHR0-Vack", "a5-prm_ABPRMgAp-T2-Rc0.1-CHR0-Vack", "a5-prm_ABPRMgBt-T2-Rc0.1-CHR0-Vack", "q3u-T0-Rc0.1", "q3uc-T9-Rc0.1",
            "a5-etsi-T3-Rc0.1", "a5-etsiq-T0-Q0.5-Rc0.1"]
    p.write_text(json.dumps(dict(arms={a: {} for a in arms})))
    assert LM.dev_arms(p, "a5-prm_ABPRMg") == arms[:1] and LM.dev_arms(p, "a5-prm_ABPRMgAp") == arms[1:2]
    assert LM.dev_arms(p, "q3u") == ["q3u-T0-Rc0.1"] and LM.dev_arms(p, "a5-etsi") == ["a5-etsi-T3-Rc0.1"]


def test_code_closure():
    names = {p.name for p in LM.code_files()}
    assert {"planning3.py", "planning2.py", "coverage2.py", "coverage.py", "chan_sim.py", "prm_policy.py", "prm_geom.py", "rxb_policy.py", "a5policy.py", "etsi_rule.py", "lock_stats.py"} <= names


def test_verify_detects_change(tmp_path):
    f = tmp_path / "m.pkl"
    f.write_bytes(b"a")
    m = dict(rules=dict(x=dict(model_files={str(f): LM.sha(f)})), inputs={}, code={}, detections={})
    assert LM.verify(m)
    f.write_bytes(b"b")
    assert not LM.verify(m)


def test_repro_compares_nan_and_values(tmp_path):
    r = np.array([[1.0, 1, 2, 0.3], [0.5, 0, 0, np.nan]])
    rec = dict(recs=r, bits=96, n_gt={1: 3})
    bad = dict(rec, recs=r + np.array([[0, 0, 0, 0], [1e-9, 0, 0, 0]]))
    for n, d in (("a", rec), ("b", rec), ("c", bad)):
        pickle.dump({0: {"arm": d}}, gzip.open(tmp_path / n, "wb"))
    assert LM.repro({}, tmp_path / "a", "x", 0, [tmp_path / "b"]) and not LM.repro({}, tmp_path / "a", "x", 0, [tmp_path / "c"])
