"""tests of prm_geom / prm_align / prm_policy rule names: python -I test_prm_align.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prm_align as AL  # noqa: E402
import prm_data as PD  # noqa: E402
import prm_geom as PG  # noqa: E402
import prm_policy as PP  # noqa: E402


def main():
    # object seen last at frame 1 (t = 0.5) at (10, 0) with velocity (2, 0); decision at frame 3 (t = 1.5)
    T = np.arange(20) * 0.5
    sc = SimpleNamespace(T=T, lastdet=[None, None, {3: {7: (2, 7, 1)}}], kfstate={(2, 7, 1): (np.array([10., 0, 2, 0]), np.eye(4), 5)})
    poses = [[[f * 1.0, 0, 50.], [0, f * 2.0, 60.], [5., 5., 40.], [100., 0, 30.], None] for f in range(20)]
    c = PG.cv_row(sc, poses, 2, 7, 0, 3, 0.5)
    assert np.allclose(c["static"], [7, 50, np.hypot(5, 5), min(np.hypot(10, 6), 90)])
    for j, k in enumerate(PD.K):                                  # object at 12 + k, receiver at 3 + k (pred) or 3 (now)
        assert np.allclose(c["cv"][j, [0, 1, 4]], [9, 50, k]) and np.allclose(c["cvnow"][j, [0, 4]], [9 + k, k])
        assert np.isclose(c["cv"][j, 3], min(np.hypot(12 + k, 6 + 2 * k), 88 - k))
    assert np.isnan(PG.cv_row(SimpleNamespace(T=T, lastdet=[None, None, {3: {}}], kfstate={}), poses, 2, 7, 0, 3, 0.5)["cv"]).all()
    # block layouts: objt = first five columns of every horizon of G; missing values -1
    G = np.arange(2 * 42, dtype=np.float32).reshape(2, 42)
    o = PG.block("ABGo", G=G)
    names = [f"{v}_k{k}" for k in PD.K for v in PD.IN_K]
    keep = [i for i, n in enumerate(names) if n.split("_k")[0] in PG.CV5]
    assert np.array_equal(o, G[:, keep]) and PG.block("ABGcv", cv=np.full((1, 6, 5), np.nan)).tolist() == [[-1.0] * 30]
    u = PG.block("ABGu", G=G)                                     # forecast std only; with the positions it is G without p_arr
    assert np.array_equal(u, G[:, [i for i, n in enumerate(names) if n.startswith("fstd_k")]]) and u.shape == (2, 6)
    # rule names of the policy
    for a, b in dict(ABPRMgAp="ABPRMg", AB2Ap="AB2", HYB2Ap="HYB2", ABPRMgBt="ABPRMg", ABGo="ABGo", ABGoAp="ABGo", ABGuAp="ABGu", ABPRMgFull="ABPRMg", ABPRMg="ABPRMg", SAB="SAB").items():
        assert PP.base_rule(a) == b, a
    assert PP.design(np.zeros((2, 3)), np.ones((2, 4)), o, None, "ABGo").shape == (2, 37)
    # matched send fraction: per-scene sums of the outcomes of the sent messages
    AL.D.clear()
    AL.D.update(gid=np.array([0, 0, 1, 1, 2, 3]), Y={k: np.array([1., 5, 2, 0, 7, -3]) for k in AL.OUTC}, scene=np.array([4, 4, 4, 4, 9, 9]))
    s, nd = AL.outcome_sums(np.array([.9, .1, .8, .2, .3, .7]), np.array([4, 9]), np.array([0, 0, 0, 0, 1, 1]))
    assert nd.tolist() == [2, 2] and s[0.5][:, 0].tolist() == [3, 0]
    f = AL.folds(93)
    assert sorted(np.bincount(f)) == [18, 18, 19, 19, 19]
    import prm_v2off as V
    assert V.arms_of("btl") == V.arms_of("dul") == V.arms_of("bts") == ("ABPRMg",) and V.arms_of("ap", True) == () and V.arms_of("apl", True) == V.GEO and V.arms_of("ap") == V.ARMS
    print("tests passed")


if __name__ == "__main__":
    main()
