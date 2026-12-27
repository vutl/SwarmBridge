"""Dry run of runs/swarmwm/scripts/prm2_scale_closed.sh (DRY=1: prints the commands, runs nothing, needs only thresholds
json files): bash syntax, the arm names it builds (parsed by planning3.parse, family keys distinct for full / n93c /
frozen), the chunk order, and the chan_report arguments (families, pairs, recover list)."""
import json
import re
import subprocess
from pathlib import Path

import pytest

import plan2_analyse as P2
import planning3 as P3
import prm_policy as PP

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "runs/swarmwm/scripts/prm2_scale_closed.sh"
FROZEN_THR = ROOT / "runs/swarmwm/prm/v2/thresholds.json"
THR = {"AB2": [1.5, 0.8, 0.44, 0.17, -0.05], "ABPRMg": [1.50343, 0.828712, 0.443617, 0.176011, -0.0533505],
       "HYB2": [1.65250, 0.821948, 0.344573, 0.100813, -0.0723845]}


def _dry(tmp_path, env_extra=None):
    o, wd = tmp_path / "o", tmp_path / "wd"
    o.mkdir()
    for s in ("full", "n93c"):
        json.dump({"thresholds": dict(THR, _mean_bits=96.0)}, open(o / f"thresholds_{s}.json", "w"))
    env = {"DRY": "1", "O": str(o), "WD": str(wd), "PATH": "/usr/bin:/bin"}
    env.update(env_extra or {})
    r = subprocess.run(["bash", str(SCRIPT), "3", "1"], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout, o, wd


def test_bash_syntax():
    assert subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True).returncode == 0


def _fmt(v):
    return ("%.5g" % v).replace("-", "n")


def test_dry_run_arms_and_reports(tmp_path):
    out, o, wd = _dry(tmp_path)
    lines = out.splitlines()
    closed = [ln for ln in lines if ln.startswith("[closed_")]
    # 3 regimes x 2 tags x (3 full rules + AB2 + the 2 n93c rules that DRY assumes differ)
    assert len(closed) == 3 * 2 * 6
    order = [re.match(r"\[(closed_\w+?)\]", ln).group(1) for ln in closed]
    assert order[0] == "closed_R0_design_full_AB2" and order[5] == "closed_R0_design_n93c_HYB2" and order[6] == "closed_R0_oof_full_AB2"
    assert order.index("closed_R0_oof_n93c_HYB2") < order.index("closed_Li30_design_full_AB2") < order.index("closed_Lb30_design_full_AB2")
    seen = set()
    for ln in closed:
        key = re.match(r"\[(closed_\w+?)\]", ln).group(1)
        _, reg, tag, st, rule = key.split("_")
        sfx = {"full": "Full", "n93c": "N93"}[st]
        arms = ln.split("--arms ")[1].split()
        assert len(arms) == 5 and f"PRM_MODELS={wd}/models_{st} " in ln
        assert f"COV2_SCENE_OFFSETS={'0' if tag == 'design' else '3,6,9'}" in ln and f"--dump {wd}/dumps/{key}.pkl.gz" in ln
        for a, t in zip(arms, THR[rule]):
            cfg = P3.parse(a)
            assert cfg["mode"] == "a5" and cfg["rule"] == f"prm_{rule}{sfx}" and cfg["ch"] == reg and cfg["view"] == "ack"
            assert cfg["thr"] == pytest.approx(float(_fmt(t).replace("n", "-")))
            assert PP.base_rule(cfg["rule"][4:]) == rule                       # served by prm_policy as the base rule
            assert (reg, tag, a) not in seen                                  # no arm name twice within a regime / tag
            seen.add((reg, tag, a))
    # reports: R0 (with greedy), Li30, Lb30 for design and oof, messages only and ACK
    reps = [ln for ln in lines if ln.startswith("[report")]
    assert len(reps) == 3 * 2 * 2 and sum("--charge_ack" in ln.split("]")[0] for ln in reps) == 6
    for ln in reps:
        reg = ln.split()[1]
        fam = dict(x.split("=", 1) for x in re.search(r'--fam "([^"]*)"', ln).group(1).split(","))
        pairs = [x.split(":") for x in re.search(r'--pairs "([^"]*)"', ln).group(1).split(",")]
        rec = re.search(r'--recover "([^"]*)"', ln).group(1).split(",")
        assert len(set(fam.values())) == len(fam)                           # no two names share an arm family
        for k in ("AB2_full", "ABPRMg_full", "HYB2_full", "AB2_n93c", "ABPRMg_frozen", "HYB2_frozen", "S", "SAB", "SC", "q3u"):
            assert k in fam
        assert ("greedy" in fam) == (reg == "R0")
        # the families of the arms of each name, as chan_report computes them
        for k in ("AB2", "ABPRMg", "HYB2"):
            a_full = f"a5-prm_{k}Full-T1-Rc0.1-CH{reg}-Vack"
            assert P2.family(a_full) == fam[f"{k}_full"]
        assert P2.family(f"a5-prm_ABPRMg-T1-Rc0.1-CH{reg}-Vack") == fam["ABPRMg_frozen"] != fam["ABPRMg_full"]
        for x, b in pairs:
            assert x in fam and b in fam, (x, b)
        want = [("ABPRMg_full", "ABPRMg_frozen"), ("HYB2_full", "ABPRMg_full"), ("ABPRMg_full", "AB2_full"), ("AB2_full", "SAB"),
                ("SC", "HYB2_full"), ("AB2_full", "q3u"), ("ABPRMg_full", "q3u"), ("HYB2_full", "q3u")]
        assert [tuple(p) for p in pairs[:len(want)]] == want
        assert set(rec) <= set(fam) and "ABPRMg_frozen" in rec
        j = ln.split("--p_target")[0]
        assert f"report_{reg}_" in j
        assert f"{wd}/dumps/closed_{reg}_" in j and f"closed_{reg}_" in j
        assert "prm/v2/closed_%s_" % reg in j                                 # frozen json of prm2_closed.sh
        assert " --nboot 1000 " in ln
    assert "DONE" in lines[-1]


def test_arm_family_of_frozen_and_full_never_collide():
    a = "a5-prm_ABPRMg-T1.5034-Rc0.1-CHR0-Vack"
    b = "a5-prm_ABPRMgFull-T1.5034-Rc0.1-CHR0-Vack"
    c = "a5-prm_ABPRMgN93-T1.5034-Rc0.1-CHR0-Vack"
    assert len({P2.family(x) for x in (a, b, c)}) == 3
