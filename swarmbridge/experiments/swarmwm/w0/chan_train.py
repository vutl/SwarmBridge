"""Channel-adapted A5 scorers (channel-regimes-design.md s8.4) from the lossy-regime counterfactual labels of
chan_labels.py. Per regime (Li30, Lb30): GBDT (same estimator and settings as rxb_policy.train) on dU with
  Sx    S features (sender view)                    -> chan_policy rule Sx
  SABx  S + F_BELIEF (online belief, exact pose)    -> chan_policy rule SABx
and the size-matched control
  S0x   S features, R0 labels (pair5_full, q3u-T9.21 and rand-P0.3 sources) of the same 32 scenes; the same model is
        written under each regime name (it does not depend on the regime).
Thresholds: as rxb_policy.train (per-decision max score; q = rate * 1000 * 0.5 / mean bits of the label rows).
Writes CHAN_MODELS/x_<rule>_<regime>.pkl ({"rule", "model", "n", "scenes"}) and the thresholds json.
usage: chan_train.py labels_dir scenes_json pair5_full_dir thresholds_out [regimes=Li30,Lb30]"""
import glob
import gzip
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a5_analyse as AA  # noqa: E402
import a5data as AD  # noqa: E402
import chan_policy as CPOL  # noqa: E402
import rxb_policy as RP  # noqa: E402

CHAN_MODELS = Path(os.environ.get("CHAN_MODELS", "/home/uservutl/work/swarmwm/chan/models"))
R0_ARMS = ("q3u-T9.21-Rc0.1", "rand-P0.3-Rc0.1")


def gbdt(X, U):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(X, U)


def thresholds(s, gid, mb):
    smax = np.full(gid.max() + 1, -np.inf)
    np.maximum.at(smax, gid, s)
    row = []
    for rate in RP.RATES:
        q = min(rate * 1000 * 0.5 / mb, 1.0)
        row.append(float(np.quantile(smax, 1 - q)) if q < 1 else float(smax.min() - 1))
    return row


def clean(X, fill):
    return np.nan_to_num(np.asarray(X, np.float64), nan=fill, posinf=1e6, neginf=-1e6)


def load_lossy(lab_dir, reg, scenes):
    """rows of every chl_<reg>_<src>_<scene> file; one group per (file, r, f)."""
    S, F, U, B, G = [], [], [], [], []
    nS = None
    off = 0
    files = []
    for n in scenes:
        files += sorted(glob.glob(str(Path(lab_dir) / f"chl_{reg}_*_{n}.pkl.gz")))
    for p in files:
        d = pickle.load(gzip.open(p, "rb"))
        if not len(d["L"]):
            continue
        feats = list(d["feats"])
        nS = feats.index("frames_rem") + 1
        assert feats == list(AD.FEATS), p
        S.append(clean(d["X"][:, :nS], 0.0))
        F.append(clean(d["F"], -1.0))
        U.append(d["L"][:, 2].astype(np.float64))
        B.append(d["meta"][:, 3].astype(np.float64))
        rf = d["meta"][:, 0].astype(np.int64) * 10000 + d["meta"][:, 1]
        _, g = np.unique(rf, return_inverse=True)
        G.append(g.ravel() + off)
        off += int(g.max()) + 1
    if not S:
        raise SystemExit(f"no label rows for {reg}")
    return np.concatenate(S), np.concatenate(F), np.concatenate(U), np.concatenate(B), np.concatenate(G), len(files)


def load_r0(pair_dir, scenes):
    s_op = float(np.load(os.environ.get("A5_CACHE", "/home/uservutl/work/swarmwm/a5/labels.npz"))["s_op"])
    S, U, B, G = [], [], [], []
    off = 0
    for n in scenes:
        for a in R0_ARMS:
            p = Path(pair_dir) / f"pair5_{a}_{n}.pkl.gz"
            if not p.exists():
                raise SystemExit(f"missing R0 label file {p}")
            _, _, _, L, X, M, feats = AA.labels_file((str(p), s_op))
            if not len(L):
                continue
            feats = [str(x) for x in feats]
            nS = feats.index("frames_rem") + 1
            S.append(clean(X[:, :nS], 0.0))
            U.append(L[:, AA.LAB.index("dU")].astype(np.float64))
            B.append(M[:, 4].astype(np.float64))
            G.append(M[:, 0].astype(np.int64) + off)
            off += int(M[:, 0].max()) + 1
    return np.concatenate(S), np.concatenate(U), np.concatenate(B), np.concatenate(G)


def main():
    lab_dir, scenes_json, pair_dir, thr_out = sys.argv[1:5]
    regs = (sys.argv[5] if len(sys.argv) > 5 else "Li30,Lb30").split(",")
    scenes = json.load(open(scenes_json))["scenes"]
    CHAN_MODELS.mkdir(parents=True, exist_ok=True)
    out = dict(design="channel-regimes-design.md s8.4", rates_kbit_s=RP.RATES, scenes=scenes, thresholds={}, info={})
    S0, U0, B0, G0 = load_r0(pair_dir, scenes)
    g0 = gbdt(S0, U0)
    t0 = thresholds(g0.predict(S0), G0, float(B0.mean()))
    print(f"S0x (R0 labels): rows {len(U0)} decisions {G0.max() + 1} mean dU {U0.mean():.4f} thr {t0}", flush=True)
    for reg in regs:
        S, F, U, B, G, nf = load_lossy(lab_dir, reg, scenes)
        mb = float(B.mean())
        out["thresholds"][reg] = {}
        out["info"][reg] = dict(rows=int(len(U)), decisions=int(G.max() + 1), files=nf, mean_bits=mb,
                                mean_dU=float(U.mean()), frac_pos=float((U > 0).mean()),
                                r0_rows=int(len(U0)), r0_mean_dU=float(U0.mean()))
        for rule, Xd in (("Sx", CPOL.design(S, None, None, "S")), ("SABx", np.c_[S, F])):
            g = gbdt(Xd, U)
            pickle.dump(dict(rule=rule, model=g, n=int(len(U)), scenes=scenes), open(CHAN_MODELS / f"x_{rule}_{reg}.pkl", "wb"))
            out["thresholds"][reg][rule] = thresholds(g.predict(Xd), G, mb)
            print(reg, rule, f"rows {len(U)} files {nf} mean dU {U.mean():.4f}", out["thresholds"][reg][rule], flush=True)
        pickle.dump(dict(rule="S0x", model=g0, n=int(len(U0)), scenes=scenes), open(CHAN_MODELS / f"x_S0x_{reg}.pkl", "wb"))
        out["thresholds"][reg]["S0x"] = t0
    json.dump(out, open(thr_out, "w"), indent=1)


if __name__ == "__main__":
    main()
