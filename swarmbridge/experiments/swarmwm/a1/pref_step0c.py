"""A1-2 PRef step 0c driver, parts 1-3 (pre-declared in a1-2-pref-design.md section 6).

Part 1 (score audit) + part 2 (posterior link diagnostics): whole 0b grid (48 points); arms RF, RF-J, RFB, RFB-J;
pilot 2 x 2000 (seeds 5,000,000 + 10,000 b + e), confirmatory 5 x 2000 (6,000,000 + 10,000 b + e).
Part 3 (forward-link observation settings L0-L4, zero-cost and charged kappa = 1/16): R5b4, eps 0,
h {0.03, 0.06, 0.10} x K {2, 4, 6}; pilot 2 x 2000 (7,000,000 + ...), confirmatory 5 x 2000 (8,000,000 + ...).
Writes runs/swarmwm/a1/pref/step0c_p12.json and step0c_p3.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pref3 as P  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "a1", "pref")
EB, NB = 2000, 5
HS, KS, REGS, EPSS = [0.03, 0.06, 0.10], [2, 4, 6, 10], ["R5b4", "R3"], [0.0, 0.2]
P12_PILOT = [5_000_000 + 10_000 * b + np.arange(EB) for b in range(2)]
P12_CONF = [6_000_000 + 10_000 * b + np.arange(EB) for b in range(NB)]
P3_PILOT = [7_000_000 + 10_000 * b + np.arange(EB) for b in range(2)]
P3_CONF = [8_000_000 + 10_000 * b + np.arange(EB) for b in range(NB)]
P3_HS, P3_KS = [0.03, 0.06, 0.10], [2, 4, 6]
FARMS = {"RF": ("RF", False), "RFJ": ("RF", True), "RFB": ("RFB", False), "RFBJ": ("RFB", True)}
TSR_BINS = [(0, 1), (2, 3), (4, 7), (8, 15), (16, 39), (40, 10 ** 7)]       # last = no receipt yet
NH = 1000
EOCR_GRID = [1, 2, 3, 4, 6, 8, 10, 15]
SMOKE = bool(os.environ.get("PREF0C_SMOKE"))
if SMOKE:                                                  # tiny end-to-end check of the driver only
    EB = 60
    HS, KS, EPSS, P3_HS = [0.06], [2, 4], [0.0], [0.06, 0.10]
    P12_PILOT = [5_000_000 + 10_000 * b + np.arange(EB) for b in range(2)]
    P12_CONF = [6_000_000 + 10_000 * b + np.arange(EB) for b in range(NB)]
    P3_PILOT = [7_000_000 + 10_000 * b + np.arange(EB) for b in range(2)]
    P3_CONF = [8_000_000 + 10_000 * b + np.arange(EB) for b in range(NB)]
    OUT = os.path.join(OUT, "smoke")


def chunk_for(obs, arm):
    S = 2 ** (max(P.obs_delay(obs) - 1, 0) + 1)
    return 500 if (S >= 8 and arm == "RFB") else 2000


def run(data, arm, prm, K, **kw):
    return P.run_chunked(data, arm, prm, K, chunk=chunk_for(kw.get("obs"), arm), **kw)


def tune(data, name, K, obs=None, kappa=0.0):
    arm, joint = FARMS[name]
    Js = [float(run(data, arm, th, K, joint=joint, obs=obs, kappa=kappa)["J"].mean()) for th in P.THETAS]
    k = int(np.argmax(Js))
    return dict(param=P.THETAS[k], J=Js[k])


def block_ci(diff):
    bm = diff.reshape(NB, EB).mean(1)
    m, se = bm.mean(), bm.std(ddof=1) / np.sqrt(NB)
    q = stats.t.ppf(0.975, NB - 1)
    return float(m), [float(m - q * se), float(m + q * se)]


# ------------------------------------------------------------------ part 2 accumulators
def diag_acc(p, y, prior, tsr=None):
    """Sufficient statistics for Brier, AUC (1000-bin histograms), 10-bin calibration; per tsr bin optionally."""
    p, y = p.ravel(), y.ravel().astype(bool)
    bi = np.minimum((p * NH).astype(int), NH - 1)
    acc = dict(n=int(p.size), brier=float(((p - y) ** 2).sum()), brier_prior=float(((prior - y) ** 2).sum()),
               sum_y=float(y.sum()), sum_p=float(p.sum()),
               hpos=np.bincount(bi[y], minlength=NH).tolist(), hneg=np.bincount(bi[~y], minlength=NH).tolist())
    cb = np.minimum((p * 10).astype(int), 9)
    acc["cal_n"] = np.bincount(cb, minlength=10).tolist()
    acc["cal_p"] = np.bincount(cb, p, minlength=10).tolist()
    acc["cal_y"] = np.bincount(cb, y.astype(float), minlength=10).tolist()
    if tsr is not None:
        tsr = tsr.ravel()
        acc["tsr"] = []
        for lo, hi in TSR_BINS:
            sel = (tsr >= lo) & (tsr <= hi)
            acc["tsr"].append(diag_acc(p[sel], y[sel], prior) if sel.any() else None)
    return acc


def p12_pilot(args):
    h, reg, eps = args
    data = P.make_data(np.concatenate(P12_PILOT), h, reg, eps)
    return {(h, K, reg, eps): {n: tune(data, n, K) for n in FARMS} for K in KS}


def p12_conf(args):
    h, reg, eps, tuned = args
    blocks = [P.make_data(s, h, reg, eps) for s in P12_CONF]
    out = {}
    pib = 0.29292929292929293 if reg == "R5b4" else 0.0
    for K in KS:
        tp = tuned[(h, K, reg, eps)]
        per, diag = {}, {}
        for n, (arm, joint) in FARMS.items():
            rec = n in ("RF", "RFB")
            rs = [run(d, arm, tp[n]["param"], K, joint=joint, record=rec) for d in blocks]
            per[n] = dict(J_ep=np.concatenate([r["J"] for r in rs]),
                          sends=float(np.mean([r["sends"].mean() for r in rs])),
                          receipts=float(np.mean([r["receipts"].mean() for r in rs])))
            if rec:
                g = lambda k: np.concatenate([r["rec"][k] for r in rs], axis=1)  # noqa: E731
                tsr = g("tsr")
                diag[n] = dict(pdel_ok=diag_acc(g("p_del"), g("ok"), 0.7, tsr))
                if reg == "R5b4":
                    diag[n]["pbad_F"] = diag_acc(g("p_bad"), g("true_bad"), pib, tsr)
        out[(h, K, reg, eps)] = dict(per=per, diag=diag)
    return out


# ------------------------------------------------------------------ part 3
def p3_settings_for(K):
    jobs = []
    for s in P.SETTINGS:
        jobs.append((s, False))
        if s[0] in ("L1", "L2", "L3") and K - P.KAPPA * P.n_reports(s) >= 1:
            jobs.append((s, True))
    return jobs


def p3_cost(s):
    return {"L3": {1: 1, 2: 2, 4: 6}}.get(s[0], {}).get(s[1] if len(s) > 1 else None, 1)


def p3_pilot(args):
    kind, h, s = args
    data = P.make_data(np.concatenate(P3_PILOT), h, "R5b4", 0.0)
    out = {}
    for K in P3_KS:
        if kind == "base":
            Js = [float(P.simulate(data, "EoCR", p, K)["J"].mean()) for p in EOCR_GRID]
            r = {"EoCR": dict(param=EOCR_GRID[int(np.argmax(Js))], J=max(Js))}
            for a in ("REFK", "REFKL"):
                Jt = [float(run(data, a, th, K)["J"].mean()) for th in P.THETAS]
                r[a] = dict(param=P.THETAS[int(np.argmax(Jt))], J=max(Jt))
            for a in ("REFC", "nocomm"):
                r[a] = dict(param=None, J=float(P.simulate(data, a, None, K)["J"].mean()))
            out[(h, K, "base")] = r
        else:
            r = {n: tune(data, n, K, obs=s) for n in FARMS}
            if (s, True) in p3_settings_for(K):
                for n in ("RFJ", "RFBJ"):
                    r[n + "_c"] = tune(data, n, K, obs=s, kappa=P.KAPPA)
            out[(h, K, P.setting_name(s))] = r
    return out


def p3_conf(args):
    kind, h, s, tuned = args
    blocks = [P.make_data(x, h, "R5b4", 0.0) for x in P3_CONF]
    out = {}
    for K in P3_KS:
        key = (h, K, "base" if kind == "base" else P.setting_name(s))
        res = {}
        for n, tp in tuned[key].items():
            if kind == "base":
                fn = lambda d: (P.simulate(d, n, tp["param"], K) if n in ("EoCR", "REFC", "nocomm")  # noqa: E731
                                else run(d, n, tp["param"], K))
            else:
                base, charged = n.replace("_c", ""), n.endswith("_c")
                arm, joint = FARMS[base]
                fn = lambda d: run(d, arm, tp["param"], K, joint=joint, obs=s,  # noqa: E731
                                   kappa=P.KAPPA if charged else 0.0)
            rs = [fn(d) for d in blocks]
            res[n] = dict(J_ep=np.concatenate([r["J"] for r in rs]),
                          sends=float(np.mean([r["sends"].mean() for r in rs])))
        out[key] = res
    return out


def jsonable(x):
    if isinstance(x, dict):
        return {str(k) if not isinstance(k, str) else k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def part12(pool, t0):
    combos = list(itertools.product(HS, REGS, EPSS))
    combos.sort(key=lambda c: -c[0])
    tuned = {}
    for r in pool.imap_unordered(p12_pilot, combos):
        tuned.update(r)
        print(f"p12 pilot {len(tuned)}/{len(combos) * len(KS)} {time.time() - t0:.0f}s", flush=True)
    conf = {}
    for r in pool.imap_unordered(p12_conf, [c + (tuned,) for c in combos]):
        conf.update(r)
        print(f"p12 conf {len(conf)}/{len(combos) * len(KS)} {time.time() - t0:.0f}s", flush=True)
    rows = []
    for key in sorted(conf):
        per = conf[key]["per"]
        J = {n: float(per[n]["J_ep"].mean()) for n in FARMS}
        rj, rj_ci = block_ci(per["RFJ"]["J_ep"] - per["RF"]["J_ep"])
        bj, bj_ci = block_ci(per["RFBJ"]["J_ep"] - per["RFB"]["J_ep"])
        rows.append(dict(h=key[0], K=key[1], regime=key[2], eps=key[3], J=J,
                         params={n: tuned[key][n]["param"] for n in FARMS},
                         pilotJ={n: tuned[key][n]["J"] for n in FARMS},
                         sends={n: per[n]["sends"] for n in FARMS}, receipts={n: per[n]["receipts"] for n in FARMS},
                         RFJ_minus_RF=rj, RFJ_minus_RF_ci=rj_ci, RFBJ_minus_RFB=bj, RFBJ_minus_RFB_ci=bj_ci,
                         diag=conf[key]["diag"]))
        print(f"h={key[0]:.2f} K={key[1]:2d} {key[2]:5s} eps={key[3]:.1f} RF={J['RF']:.4f} RFJ={J['RFJ']:.4f} "
              f"RFB={J['RFB']:.4f} RFBJ={J['RFBJ']:.4f} RFJ-RF={rj:+.4f} [{rj_ci[0]:+.4f},{rj_ci[1]:+.4f}] "
              f"RFBJ-RFB={bj:+.4f} [{bj_ci[0]:+.4f},{bj_ci[1]:+.4f}]", flush=True)
    res = dict(design="a1-2-pref-design.md section 6a-6b", grid=rows, wall_s=time.time() - t0)
    json.dump(jsonable(res), open(os.path.join(OUT, "step0c_p12.json"), "w"))


def part3(pool, t0):
    jobs = [("base", h, None) for h in P3_HS] + [("obs", h, s) for h in P3_HS for s in P.SETTINGS]
    jobs.sort(key=lambda j: -(p3_cost(j[2]) if j[2] else 1) * (1 + j[1]))
    tuned = {}
    for r in pool.imap_unordered(p3_pilot, jobs):
        tuned.update(r)
        print(f"p3 pilot {len(tuned)}/{len(jobs) * len(P3_KS)} {time.time() - t0:.0f}s", flush=True)
    conf = {}
    for r in pool.imap_unordered(p3_conf, [j + (tuned,) for j in jobs]):
        conf.update(r)
        print(f"p3 conf {len(conf)}/{len(jobs) * len(P3_KS)} {time.time() - t0:.0f}s", flush=True)
    t1 = time.time() - t0
    json_rows = []
    best0 = {}
    for h in P3_HS:
        for K in P3_KS:
            base, l0 = tuned[(h, K, "base")], tuned[(h, K, "L0")]
            cand = {"EoCR": base["EoCR"]["J"], **{n: l0[n]["J"] for n in FARMS}}
            best0[(h, K)] = max(cand, key=cand.get)
    def ep(h, K, sname, n):  # noqa: E301
        return conf[(h, K, sname)][n]["J_ep"]
    def bestL0_ep(h, K):  # noqa: E301
        b = best0[(h, K)]
        return ep(h, K, "base", b) if b == "EoCR" else ep(h, K, "L0", b)
    for h in P3_HS:
        for K in P3_KS:
            cb = conf[(h, K, "base")]
            b0 = bestL0_ep(h, K)
            dv, dv_ci = block_ci(cb["REFC"]["J_ep"] - cb["nocomm"]["J_ep"])
            kp, kp_ci = block_ci(cb["REFK"]["J_ep"] - b0)
            lp, lp_ci = block_ci(cb["REFKL"]["J_ep"] - cb["REFK"]["J_ep"])
            row = dict(h=h, K=K, best_L0=best0[(h, K)], J_bestL0=float(b0.mean()),
                       J_base={n: float(v["J_ep"].mean()) for n, v in cb.items()},
                       params_base={n: tuned[(h, K, "base")][n]["param"] for n in cb},
                       dV=dv, dV_ci=dv_ci, knowledge_part=kp, knowledge_part_ci=kp_ci, link_part=lp, link_part_ci=lp_ci,
                       settings={})
            for s in P.SETTINGS:
                sn = P.setting_name(s)
                tp = tuned[(h, K, sn)]
                zc = max(FARMS, key=lambda n: tp[n]["J"])
                g, g_ci = block_ci(ep(h, K, sn, zc) - b0)
                st = dict(J={n: float(v["J_ep"].mean()) for n, v in conf[(h, K, sn)].items()},
                          sends={n: v["sends"] for n, v in conf[(h, K, sn)].items()},
                          params={n: tp[n]["param"] for n in tp}, best_zero_cost=zc,
                          gain_zero=g, gain_zero_ci=g_ci, recovery_zero=g / lp if lp > 0 else None,
                          useful_zero=bool(g >= 0.025 and g_ci[0] > 0), n_reports=P.n_reports(s))
                for n in ("RFJ", "RFBJ"):
                    d, d_ci = block_ci(ep(h, K, sn, n) - ep(h, K, "L0", n))
                    st[f"{n}_vs_L0"] = d
                    st[f"{n}_vs_L0_ci"] = d_ci
                if "RFJ_c" in tp:
                    cc = max(("RFJ_c", "RFBJ_c"), key=lambda n: tp[n]["J"])
                    gc, gc_ci = block_ci(ep(h, K, sn, cc) - b0)
                    st.update(best_charged=cc, gain_charged=gc, gain_charged_ci=gc_ci,
                              useful_charged=bool(gc >= 0.025 and gc_ci[0] > 0))
                elif s[0] in ("L1", "L2", "L3"):
                    st.update(best_charged=None, gain_charged=float(cb["nocomm"]["J_ep"].mean() - b0.mean()),
                              useful_charged=False, charged_note="effective budget < 1: J = nocomm")
                if s[0] == "L4":
                    r4, r4_ci = block_ci(cb["REFKL"]["J_ep"] - ep(h, K, sn, zc))
                    st.update(REFKL_minus_bestL4=r4, REFKL_minus_bestL4_ci=r4_ci)
                row["settings"][sn] = st
            json_rows.append(row)
    # break-even report cost kappa* = gain / (n_reports * m), m = marginal J of one send of best L0 causal
    for row in json_rows:
        h, K = row["h"], row["K"]
        Jb = {k2: r["J_bestL0"] for r in json_rows if r["h"] == h for k2 in [r["K"]]}
        m = (Jb[K + 2] - Jb[K]) / 2 if K + 2 in Jb else (Jb[K] - Jb[K - 2]) / 2
        row["marginal_send_value"] = m
        for sn, st in row["settings"].items():
            if st["n_reports"] > 0 and m > 0:
                st["kappa_star"] = max(st["gain_zero"], 0.0) / (st["n_reports"] * m)
    res = dict(design="a1-2-pref-design.md section 6c", grid=json_rows, wall_s=time.time() - t0, conf_end_s=t1)
    json.dump(jsonable(res), open(os.path.join(OUT, "step0c_p3.json"), "w"))
    for row in json_rows:
        print(f"h={row['h']:.2f} K={row['K']} dV={row['dV']:.3f} bestL0={row['best_L0']}({row['J_bestL0']:.4f}) "
              f"know={row['knowledge_part']:+.4f} link={row['link_part']:+.4f}", flush=True)
        for sn, st in row["settings"].items():
            gc = st.get("gain_charged")
            print(f"    {sn:7s} best={st['best_zero_cost']:5s} gain0={st['gain_zero']:+.4f} "
                  f"[{st['gain_zero_ci'][0]:+.4f},{st['gain_zero_ci'][1]:+.4f}] rec={st['recovery_zero']} "
                  f"useful0={st['useful_zero']} " + (f"gainC={gc:+.4f} usefulC={st['useful_charged']} " if gc is not None
                                                     else "") + f"k*={st.get('kappa_star')}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--parts", default="12,3")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with Pool(args.procs, maxtasksperchild=1) as pool:
        if "12" in args.parts.split(","):
            part12(pool, t0)
        if "3" in args.parts.split(","):
            part3(pool, time.time())
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
