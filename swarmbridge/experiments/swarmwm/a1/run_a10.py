"""One A1-0 training run: method x regime x training seed, PPO on Predator-Prey (CPU, resumable).

Usage (Windows venv):
  .venv\\Scripts\\python.exe swarmbridge\\experiments\\swarmwm\\a1\\run_a10.py --method obsshare --regime R1 --seed 0
Outputs (under runs/swarmwm/a1/): logs/<run>.log, results/<run>.json, results/<run>_curve.csv,
ckpt/<run>.pt (resume state + final weights; small, but kept out of the results folder).

Seeds: training episode seeds = 10^8 (seed + 1) + k; learning-curve episodes 10000-10127;
held-out evaluation episodes 20000-20499 (positions and link traces are CRN across methods).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agents import Agent, PPO, rollout, episode_metrics  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
OUT = os.path.join(ROOT, "runs", "swarmwm", "a1")
CURVE_SEEDS = np.arange(10000, 10128)
EVAL_SEEDS = np.arange(20000, 20500)
ALL_REGIMES = ["R0", "R1", "R3", "R5b4", "R5b1"]


def code_hash():
    h = hashlib.sha1()
    for f in ["predprey.py", "channel.py", "agents.py", "run_a10.py", "discovery.py"]:
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:10]


def evaluate(agent, regime, seeds, seed_torch=12345, p_move=0.0, **envk):
    torch.manual_seed(seed_torch)
    ro = rollout(agent, regime, seeds, p_move=p_move, **envk)
    m = episode_metrics(ro, agent)
    res = {}
    for k, v in m.items():
        if isinstance(v, np.ndarray):
            res[k] = float(v.mean())
            res[k + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
        else:
            res[k] = v
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["nocomm", "obsshare", "learned", "refc", "reflstate"])
    ap.add_argument("--regime", default="R0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3_000_000, help="env-step budget")
    ap.add_argument("--n-envs", type=int, default=128)
    ap.add_argument("--eval-every", type=int, default=100_000)
    ap.add_argument("--B", type=int, default=7)
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--tag", default="screen")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--p-move", type=float, default=0.0, help="moving-prey probability (A1-1a); 0 = IC3Net static")
    ap.add_argument("--env", default="pp", choices=["pp", "disc"], help="pp = Predator-Prey, disc = Discovery-lite")
    ap.add_argument("--shared", type=int, default=1, help="Discovery-lite shared_reward (BenchMARL config: 1)")
    ap.add_argument("--n-curve", type=int, default=128)
    ap.add_argument("--n-mb", type=int, default=4, help="PPO minibatches per epoch")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--n-eval", type=int, default=500)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    run = f"{args.tag}_{args.method}_{args.regime}_s{args.seed}"
    for d in ["logs", "results", "ckpt"]:
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    logf = open(os.path.join(OUT, "logs", run + ".log"), "a", buffering=1)
    res_path = os.path.join(OUT, "results", run + ".json")
    ck_path = os.path.join(OUT, "ckpt", run + ".pt")

    def log(msg):
        logf.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")

    if os.path.exists(res_path):
        log("result exists, skipping")
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    core = "obsshare" if args.method == "reflstate" else args.method
    if args.env == "pp":
        agent = Agent(core, 3, 27, B=args.B, hid=args.hid, linkstate=args.method == "reflstate")
        envk = {}
    else:
        agent = Agent(core, 5, 19, B=args.B, hid=args.hid, linkstate=args.method == "reflstate", env="disc")
        envk = dict(env_name="disc", env_kw=dict(shared_reward=bool(args.shared)))
    curve_seeds, eval_seeds = CURVE_SEEDS[:args.n_curve], np.arange(20000, 20000 + args.n_eval)
    ppo = PPO(agent, lr=args.lr, ent=args.ent, n_mb=args.n_mb, epochs=args.epochs)
    it, env_steps, wall_prev, curve = 0, 0, 0.0, []
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, weights_only=False)
        agent.load_state_dict(ck["model"])
        ppo.opt.load_state_dict(ck["opt"])
        it, env_steps, wall_prev, curve = ck["it"], ck["env_steps"], ck["wall"], ck["curve"]
        torch.set_rng_state(ck["torch_rng"])
        np.random.set_state(ck["np_rng"])
        log(f"resumed at it={it} env_steps={env_steps}")
    else:
        log(f"start {run} args={vars(args)} code={code_hash()}")

    t0 = time.time()
    last_ck = time.time()
    next_eval = (env_steps // args.eval_every + 1) * args.eval_every if curve else 0
    base = 10 ** 8 * (args.seed + 1)

    def save_ck(final=False):
        torch.save(dict(model=agent.state_dict(), opt=ppo.opt.state_dict(), it=it, env_steps=env_steps,
                        wall=wall_prev + time.time() - t0, curve=curve, torch_rng=torch.get_rng_state(),
                        np_rng=np.random.get_state(), final=final, args=vars(args)), ck_path + ".tmp")
        os.replace(ck_path + ".tmp", ck_path)

    while True:
        if env_steps >= next_eval:
            ev = evaluate(agent, args.regime, curve_seeds, seed_torch=777, p_move=args.p_move, **envk)
            row = dict(env_steps=env_steps, wall=wall_prev + time.time() - t0, ret=ev["ret"],
                       success=ev["success"], ep_len=ev["ep_len"], covered=ev["covered"])
            curve.append(row)
            log(f"eval env_steps={env_steps} wall={row['wall']:.0f}s ret={ev['ret']:.4f} "
                f"succ={ev['success']:.3f} len={ev['ep_len']:.2f} cov={ev['covered']:.2f}")
            next_eval += args.eval_every
        if env_steps >= args.steps:
            break
        seeds = base + it * args.n_envs + np.arange(args.n_envs)
        ro = rollout(agent, args.regime, seeds, p_move=args.p_move, **envk)
        stats = ppo.update(ro)
        env_steps += int(ro["ep_len"].sum())
        it += 1
        if it % 50 == 0:
            el = wall_prev + time.time() - t0
            log(f"it={it} env_steps={env_steps} sps={env_steps / max(el, 1e-9):.0f} "
                f"train_ret={ro['rew'].sum(1).mean():.4f} pl={stats[0]:.4f} vl={stats[1]:.4f} ent={stats[2]:.3f}")
        if time.time() - last_ck > 60:
            save_ck()
            last_ck = time.time()

    wall = wall_prev + time.time() - t0
    save_ck(final=True)
    regs = ALL_REGIMES if agent.uses_link else [args.regime]
    final = {r: evaluate(agent, r, eval_seeds, p_move=args.p_move, **envk) for r in regs}
    out = dict(run=run, method=args.method, regime=args.regime, seed=args.seed, args=vars(args),
               code=code_hash(), env_steps=env_steps, iters=it, wall_s=wall, sps=env_steps / wall,
               curve=curve, final=final, train_regime_final=final[args.regime])
    with open(res_path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(res_path + ".tmp", res_path)
    with open(os.path.join(OUT, "results", run + "_curve.csv"), "w") as f:
        f.write("env_steps,wall,ret,success,ep_len\n")
        for r in curve:
            f.write(f"{r['env_steps']},{r['wall']:.1f},{r['ret']:.5f},{r['success']:.4f},{r['ep_len']:.3f}\n")
    log(f"DONE wall={wall:.0f}s sps={env_steps / wall:.0f} final={json.dumps(final[args.regime])}")


if __name__ == "__main__":
    main()
