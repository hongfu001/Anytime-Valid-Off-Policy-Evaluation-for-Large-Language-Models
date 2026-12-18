"""
Synthetic studies.
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from algorithm.baselines import MOPE, BettingDR, BettingIW
from algorithm.mel_ope import EProcessCS, el_theta_hat
from data.environment import Environment
from model.scores import episode_scores, score_support, sup_norm_G
from model.working_q import make_q

METHODS = ("MEL-OPE", "Betting-IW", "Betting-DR", "MOPE")
CFG = {}
ENV = None          # Environment, built in every worker process
QF = None           # working q


# ---------------------------------------------------------------------------
# One replication
# ---------------------------------------------------------------------------
def run_rep(rep):
    c, env, qf = CFG, ENV, QF
    H, THETA0, GMAX = env.H, env.theta0, env.gmax
    rng = np.random.default_rng(c["seed"] + rep)
    alpha, nmax, kappa = c["alpha"], c["nmax"], c["kappa"]
    report = set(c["report"])

    mel = EProcessCS(c["grid"], c["KG"], c["r"], alpha, Ka=c["Ka"], truth=THETA0)
    biw = BettingIW(alpha, THETA0, GMAX)
    bdr = BettingDR(alpha, env.wmax, THETA0, GMAX, env.first_step_probs)
    mope = MOPE(alpha, env.wmax, GMAX)

    first = {m: None for m in METHODS}
    max_log = {"Betting-IW": -np.inf, "Betting-DR": -np.inf}
    psi_all, B_all = np.empty(nmax), np.empty((nmax, 3))
    rows, total = [], 0
    for i in range(nmax):
        n = i + 1
        U = 0.0 if i == 0 else 2 * total / (i * H) - 1          # adaptive logging statistic
        s0, steps, tr = env.simulate_episode(rng, U, kappa)
        total += tr
        psi, C = episode_scores(env, s0, steps, U, kappa, qf)
        psi_all[i], B_all[i] = psi, C
        w, y = env.trajectory_iw(s0, steps, U, kappa)

        mel.update(psi, C)
        biw.update(w, y)
        bdr.update_episode(w, y, s0, steps[0][0], U, kappa)
        mope.update(w, y)

        now_log = {"Betting-IW": biw.truth_log(), "Betting-DR": bdr.truth_log()}
        for m in max_log:
            max_log[m] = max(max_log[m], now_log[m])
        ml, mu = mope.interval()
        # anytime: theta0 has stayed in the CS up to n
        ok = {"MEL-OPE": mel.contains(THETA0),
              "Betting-IW": bool(max_log["Betting-IW"] < biw.thr),
              "Betting-DR": bool(max_log["Betting-DR"] < bdr.thr),
              "MOPE": bool(ml <= THETA0 <= mu)}
        for m, good in ok.items():
            if not good and first[m] is None:
                first[m] = n

        if n in report:
            est_mel = el_theta_hat(psi_all[:n], B_all[:n])
            for m, est, (lo, hi), cover in (
                    ("MEL-OPE", est_mel, mel.interval(), ok["MEL-OPE"]),
                    ("Betting-IW", biw.estimate(), biw.interval(), bool(now_log["Betting-IW"] < biw.thr)),
                    ("Betting-DR", bdr.estimate(), bdr.interval(), bool(now_log["Betting-DR"] < bdr.thr)),
                    ("MOPE", mope.estimate(), (ml, mu), ok["MOPE"])):
                rows.append({"rep": rep, "method": m, "n": n, "est": est, "lo": lo, "hi": hi,
                             "covers": cover})

    diag = []
    for m in METHODS:
        row = {"rep": rep, "method": m, "uniform_cover": first[m] is None, "first_crossing": first[m]}
        if m == "MEL-OPE":
            row.update(max_log_e_theta0=mel.truth_max_log_e(), log_threshold=mel.thr)
        elif m in max_log:
            row.update(max_log_e_theta0=max_log[m], log_threshold=biw.thr)
        diag.append(row)
    return rows, diag, mel.violations + bdr.violations + mope.violations


def init_worker(config):
    global ENV, QF
    CFG.update(config)
    ENV = Environment(config["H"])
    QF = make_q(ENV)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--H", type=int, default=1, help="horizon")
    ap.add_argument("--r", type=int, default=None, choices=[1, 2, 3],
                    help="calibration features (1, a, sa)[:r]; default 2 for H = 1, else 3")
    ap.add_argument("--reps", type=int, default=500)
    ap.add_argument("--nmax", type=int, default=10000)
    ap.add_argument("--report_every", type=int, default=100,
                    help="record the intervals every X episodes (and at nmax)")
    ap.add_argument("--kappa", type=float, default=2.0, help="adaptivity of the logging policy")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--grid_step", type=float, default=0.01, help="spacing of the theta grid")
    ap.add_argument("--Ka", type=float, default=1.0, help="clipping norm K_a of the MEL direction")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=str, default=None, help="default: results/H<H>")
    args = ap.parse_args()
    if args.r is None:
        args.r = 2 if args.H == 1 else 3
    if args.out is None:
        args.out = f"results/H{args.H}"
    if args.nmax < 2:
        ap.error("--nmax must be at least 2")
    if args.report_every < 1:
        ap.error("--report_every must be positive")
    if not np.isfinite(args.grid_step) or args.grid_step <= 0:
        ap.error("--grid_step must be positive and finite")
    return args


def main():
    args = parse_args()
    t0 = time.time()
    env = Environment(args.H)
    THETA0 = env.theta0
    report = sorted(set(range(args.report_every, args.nmax + 1, args.report_every)) | {args.nmax})

    # theta grid on the score support and the score bound K_G(theta)
    psi_pts, c2r = score_support(env, args.kappa, make_q(env))
    psi_lo, psi_hi = float(psi_pts.min()), float(psi_pts.max())
    grid = np.arange(psi_lo, psi_hi + args.grid_step, args.grid_step)
    grid = np.unique(np.append(grid, THETA0))
    KG = sup_norm_G(grid, psi_pts, c2r[:, args.r])
    print(f"H = {args.H}; theta0 = {THETA0:.5f}; r = {args.r}; psi support [{psi_lo:.3f}, {psi_hi:.3f}]; "
          f"grid size {len(grid)}; setup {time.time() - t0:.1f}s", flush=True)

    cfg = dict(H=args.H, seed=args.seed, alpha=args.alpha, nmax=args.nmax, kappa=args.kappa,
               report=report, grid=grid, KG=KG, r=args.r, Ka=args.Ka)
    with Pool(args.workers, initializer=init_worker, initargs=(cfg,)) as pool:
        res = list(tqdm(pool.imap(run_rep, range(args.reps), chunksize=1),
                        total=args.reps, desc="Replications", unit="rep", dynamic_ncols=True))
    rows = pd.DataFrame([r for x in res for r in x[0]])
    diag = pd.DataFrame([r for x in res for r in x[1]])
    viol = sum(x[2] for x in res)

    R = args.reps
    rows["width"] = rows["hi"] - rows["lo"]
    tab = (rows.groupby(["method", "n"], sort=False)
           .agg(coverage=("covers", "mean"),
                width=("width", "median"),
                width_mean=("width", "mean"),
                rmse=("est", lambda e: float(np.sqrt(np.mean((e - THETA0) ** 2)))))
           .reset_index())
    tab["coverage_mcse"] = np.sqrt(tab["coverage"] * (1 - tab["coverage"]) / R)
    u = diag.groupby("method", sort=False)["uniform_cover"].mean().rename("cov_uniform").reset_index()
    u["cov_uniform_mcse"] = np.sqrt(u["cov_uniform"] * (1 - u["cov_uniform"]) / R)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "raw.csv", index=False)
    tab.to_csv(out / "anytime_pointwise.csv", index=False)
    u.to_csv(out / "anytime_uniform.csv", index=False)
    diag.to_csv(out / "anytime_diagnostics.csv", index=False)
    config = vars(args).copy()
    config.update(theta0=THETA0, report_times=report, grid_size=len(grid))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    pd.set_option("display.width", 160)
    print(f"\nH={args.H}, reps={R}, nmax={args.nmax}, kappa={args.kappa}, alpha={args.alpha}, "
          f"betting-safety violations={viol}, total time {time.time() - t0:.0f}s")
    print("\nTime-uniform coverage:")
    print(u.to_string(index=False, float_format="%.3f"))
    last = tab[tab.n == args.nmax].set_index("method")
    print(f"\nAt n = {args.nmax}: mean width")
    for m in METHODS:
        print(f"  {m:11s} {last.loc[m, 'width_mean']:.4f}")


if __name__ == "__main__":
    main()
