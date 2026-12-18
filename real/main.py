"""Real-data applications (Section 6 of the main text, Supplementary Section 3.2).

Each dataset is a pool of queries answered under BOTH configurations, so the true
contrast Delta = V^{pi_1} - V^{pi_0} is known.  In every replication, episodes are
drawn with replacement from the pool, the adaptive logging policy picks a
configuration, and only the chosen outcome is revealed.  On the same logged episodes:

  MEL-OPE      predictable profile-EL e-process on
               the DR contrast and its calibration moments (ours)
  Betting-DR   Waudby-Smith et al. (2024) Theorem 1 betting rule on the DR contrast
  Betting-IW   the same betting rule on the importance-weighted contrast
  MOPE         Karampatziakis et al. (2021) Algorithm 2, one CS per policy at alpha/2

Subcommands
  mmlu      thinking vs non-thinking mode, H = 1, outcomes accuracy and output tokens
  musique   path policies of thinking/non-thinking mode, H = 2, contrasts TT-NN, ...
  hotpotqa  IRCoT vs standard RAG, H = 1, exact match

Usage (paper settings: see run.sh)
  python main.py mmlu     --data data/mmlu.jsonl     --out results/MMLU
  python main.py musique  --data data/musique.jsonl  --out results/MuSiQue
  python main.py hotpotqa --data data/hotpotqa.jsonl --out results/HotpotQA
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

from algorithm.baselines import BettingCS, MOPEDifference
from algorithm.mel_ope import EProcessCS
from data import hotpotqa as hotpotqa_data
from data import mmlu as mmlu_data
from data import musique as musique_data
from data.logging_policy import K_RHO
from model.scores import hotpotqa_scores, mmlu_scores, musique_scores
from model.targets import MUSIQUE_WMAX, hotpotqa_target, mmlu_target, musique_target

METHOD_MEL, METHOD_WSDR, METHOD_WSIW, METHOD_MOPE = "MEL-OPE", "Betting-DR", "Betting-IW", "MOPE"
METHODS = (METHOD_MEL, METHOD_WSDR, METHOD_WSIW, METHOD_MOPE)

CFG = {}


def init_worker(config):
    CFG.update(config)


def report_times(nmax, every):
    return sorted(set(range(every, nmax + 1, every)) | {nmax})


def run_pool(func, jobs, workers, config):
    with Pool(workers, initializer=init_worker, initargs=(config,)) as pool:
        return list(tqdm(pool.imap(func, jobs, chunksize=1), total=len(jobs),
                         desc="Replications", unit="rep", dynamic_ncols=True))


# ---------------------------------------------------------------------------
# MMLU and MuSiQue: the four methods on a precomputed contrast stream
# ---------------------------------------------------------------------------
def run_contrast(rep, D, B, iw, mope_in, truth, grid, KG, n_mom, dr_range, iw_range, wmax):
    """D: DR contrast, B: scaled calibration moments, iw: IW contrast,
    mope_in: (w0, y0, w1, y1) per episode for the two policies."""
    c = CFG
    alpha, report = c["alpha"], set(c["report"])
    mel = EProcessCS(grid, KG, n_mom, alpha, Ka=c["Ka"], directional=True, truth=truth)
    wsdr = BettingCS(alpha, *dr_range, truth)
    wsiw = BettingCS(alpha, *iw_range, truth)
    mope = MOPEDifference(wmax, alpha)
    first = {m: None for m in METHODS}
    wsdr_max = wsiw_max = -np.inf
    rows = []
    for i in range(c["nmax"]):
        n = i + 1
        mel.update(float(D[i]), B[i])
        wsdr.update(float(D[i]))
        wsiw.update(float(iw[i]))
        mope.update(*(float(v) for v in mope_in[i]))
        wsdr_max = max(wsdr_max, wsdr.truth_log())
        wsiw_max = max(wsiw_max, wsiw.truth_log())
        mope_lo, mope_hi = mope.interval()
        ok = {METHOD_MEL: mel.contains(truth), METHOD_WSDR: wsdr_max < wsdr.thr,
              METHOD_WSIW: wsiw_max < wsiw.thr, METHOD_MOPE: mope_lo <= truth <= mope_hi}
        for m, good in ok.items():
            if not good and first[m] is None:
                first[m] = n
        if n in report:
            for m, (lo, hi) in {METHOD_MEL: mel.interval(), METHOD_WSDR: wsdr.interval(),
                                METHOD_WSIW: wsiw.interval(),
                                METHOD_MOPE: (mope_lo, mope_hi)}.items():
                rows.append({"rep": rep, "setting": "anytime", "method": m, "n": n,
                             "lo": lo, "hi": hi, "covers": ok[m] and first[m] is None})
    diag = [{"rep": rep, "method": m, "first_crossing": f} for m, f in first.items()]
    return rows, diag, mel.violations


def write_contrast(res, key, scale, out_dir, config, nmax, title):
    """Aggregate the replications of one target and write its csv files."""
    rows = pd.DataFrame([r for x in res if x[0] == key for r in x[1]])
    diag = pd.DataFrame([r for x in res if x[0] == key for r in x[2]])
    rows[["lo", "hi"]] *= scale
    rows["width"] = rows["hi"] - rows["lo"]
    tab = (rows.groupby(["setting", "method", "n"], sort=False)
           .agg(coverage=("covers", "mean"), width=("width", "median"),
                width_mean=("width", "mean"), lo=("lo", "median"), hi=("hi", "median"))
           .reset_index())
    out_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out_dir / "raw.csv", index=False)
    tab.to_csv(out_dir / "anytime_pointwise.csv", index=False)
    diag.to_csv(out_dir / "anytime_diagnostics.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    last = tab[tab.n == nmax].set_index("method")
    print(f"\n=== {title} at n = {nmax} ===")
    for m in METHODS:
        fc = diag.loc[diag.method == m, "first_crossing"]
        cov = (fc.isna() | (fc > nmax)).mean()
        print(f"  {m:11s} anytime coverage {cov:.3f}   median width {last.loc[m, 'width']:.4f}")


# ---------------------------------------------------------------------------
# MMLU
# ---------------------------------------------------------------------------
def mmlu_rep(job):
    rep, outcome = job
    c = CFG
    tgt, r = c["targets"][outcome], c["r"]
    S, Z, R, acc = c["S"], c["Z"], c["rewards"][outcome], c["rewards"]["accuracy"]
    rng = np.random.default_rng(c["seed"] + rep)       # same episodes for both outcomes
    j, a, b = mmlu_data.replay(S, acc, rng, c["nmax"], c["kappa"])
    D, C, rho, y, iw = mmlu_scores(S, Z, R, j, a, b)
    keep = np.r_[np.arange(r), 3 + np.arange(r)]        # first r features of each arm
    B = (C * tgt["mscale"])[:, keep]
    y0, y1 = np.where(a == 0, y, 0.0), np.where(a == 1, y, 0.0)
    mope_in = np.column_stack([rho[:, 0], y0, rho[:, 1], y1])
    return (outcome, *run_contrast(rep, D, B, iw, mope_in, tgt["truth"], tgt["grid"], tgt["KG"],
                                   2 * r, (-K_RHO, K_RHO), (-1.0, K_RHO - 1.0), K_RHO))


def main_mmlu(args):
    t0 = time.time()
    S, Z, rewards, tmax = mmlu_data.load_pool(args.data, args.tmax, not args.keep_nothink_truncated)
    outcomes = [o.strip() for o in args.outcomes.split(",")]
    truth = {o: float(rewards[o][:, 1].mean() - rewards[o][:, 0].mean()) for o in rewards}
    report = report_times(args.nmax, args.report_every)
    targets = {o: mmlu_target(S, Z, rewards[o], rewards["accuracy"], args.kappa, args.nmax, args.r)
               for o in outcomes}
    gains = "; ".join(f"true {o} gain = {truth[o] * (tmax if o == 'tokens' else 1):.4f}" for o in outcomes)
    print(f"pool = {len(S)} questions; STEM share = {np.mean(Z > 0):.3f}; {gains}", flush=True)

    config = dict(S=S, Z=Z, rewards=rewards, targets=targets, alpha=args.alpha, nmax=args.nmax,
                  kappa=args.kappa, Ka=args.Ka, seed=args.seed, report=report, r=args.r)
    jobs = [(rep, o) for o in outcomes for rep in range(args.reps)]
    res = run_pool(mmlu_rep, jobs, args.workers, config)

    for o in outcomes:
        scale = tmax if o == "tokens" else 1.0
        cfg = {**vars(args), "outcome": o, "truth": truth[o] * scale, "tmax": tmax,
               "pool_size": int(len(S))}
        write_contrast(res, o, scale, Path(args.out) / o, cfg, args.nmax,
                       f"{o} (truth = {truth[o] * scale:.4f})")
    print(f"\nbetting-safety violations = {sum(x[3] for x in res)}; total time {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------
# MuSiQue
# ---------------------------------------------------------------------------
def musique_rep(job):
    rep, key = job
    c = CFG
    tgt, r = c["targets"][key], c["r"]
    r1, r2, _ = musique_data.channel_rewards(c["pool"], tgt["channel"])
    rng = np.random.default_rng(c["seed"] + rep)       # same episodes for every target
    log = musique_data.replay(c["pool"], rng, c["nmax"], c["kappa"])
    D, CP, CQ, WP, WQ, G = musique_scores(log, r1, r2, tgt["P"], tgt["Q"], r)
    B = np.hstack([CP, CQ]) * tgt["mscale"]
    iw = WP * G - (1 - WQ * (1 - G))
    mope_in = np.column_stack([WQ, G, WP, G])           # policy 0 = Q, policy 1 = P
    return (key, *run_contrast(rep, D, B, iw, mope_in, tgt["truth"], tgt["grid"], tgt["KG"],
                               2 * r, tgt["psi_range"], (-1.0, MUSIQUE_WMAX - 1.0), MUSIQUE_WMAX))


def main_musique(args):
    t0 = time.time()
    pool = musique_data.load_pool(args.data, args.metric, args.drop_truncated)
    contrasts = [x.strip() for x in args.contrasts.split(",") if x.strip()]
    channels = [x.strip() for x in args.channels.split(",") if x.strip()]
    report = report_times(args.nmax, args.report_every)
    targets = {(ct, ch): musique_target(pool, ct, ch, args.kappa, args.nmax, args.r)
               for ct in contrasts for ch in channels}
    print(f"pool = {pool['n']} questions; long-context share = {np.mean(pool['S'] > 0):.3f}; "
          f"token scale = {pool['tscale']:.0f}")
    for (ct, ch), t in targets.items():
        print(f"  {ct} {ch}: truth = {t['truth'] * t['unit']:.4f}, "
              f"DR contrast range = [{t['psi_range'][0]:.2f}, {t['psi_range'][1]:.2f}]")

    config = dict(pool=pool, targets=targets, alpha=args.alpha, nmax=args.nmax,
                  kappa=args.kappa, Ka=args.Ka, seed=args.seed, report=report, r=args.r)
    jobs = [(rep, key) for key in targets for rep in range(args.reps)]
    res = run_pool(musique_rep, jobs, args.workers, config)

    for key, tgt in targets.items():
        unit = tgt["unit"]
        cfg = {**vars(args), "contrast": key[0], "outcome": key[1], "truth": tgt["truth"] * unit,
               "unit": unit, "pool_size": int(pool["n"])}
        write_contrast(res, key, unit, Path(args.out) / key[0] / key[1], cfg, args.nmax,
                       f"{key[0]} {key[1]} (truth = {tgt['truth'] * unit:.4f})")
    print(f"\nbetting-safety violations = {sum(x[3] for x in res)}; total time {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------
# HotpotQA
# ---------------------------------------------------------------------------
OURS, BDR, BIW, MOPE = METHOD_MEL, METHOD_WSDR, METHOD_WSIW, METHOD_MOPE


def hotpotqa_rep(rep):
    c = CFG
    rng = np.random.default_rng(c["seed"] + rep)
    S, Z, R, truth = c["S"], c["Z"], c["R"], c["truth"]
    alpha, r, tgt = c["alpha"], c["r"], c["target"]
    j, a, b = hotpotqa_data.replay(S, R, rng, c["nmax"], c["kappa"])
    D, C, y = hotpotqa_scores(S, Z, R, j, a, b, r)

    # r = 0: e-process on the DR contrast alone; otherwise the learned direction
    cs_ours = EProcessCS(tgt["grid"], tgt["KG"], r if r else False, alpha, Ka=c["Ka"],
                         directional=bool(r), truth=truth)
    cs_bdr = BettingCS(alpha, -tgt["psi_abs"], tgt["psi_abs"], truth,
                       local_half=0.05, n_local=4001, strict=False)
    cs_biw = BettingCS(alpha, -1.0, K_RHO - 1.0, truth, local_half=0.05, n_local=4001, strict=False)
    cs_mope = MOPEDifference(K_RHO, alpha)

    uniform = {OURS: True, BDR: True, BIW: True, MOPE: True}
    first = {k: None for k in uniform}
    bdr_max = biw_max = -np.inf
    report = set(c["report"])
    rows = []
    for i in range(c["nmax"]):
        n = i + 1
        ai, bi, rw, psi = int(a[i]), b[i], y[i], D[i]
        # ours
        cs_ours.update(psi, C[i])
        ok = cs_ours.contains(truth)
        uniform[OURS] &= ok
        if not ok and first[OURS] is None:
            first[OURS] = n
        # betting on the same DR contrast score
        cs_bdr.update(psi)
        bdr_max = max(bdr_max, cs_bdr.truth_log())
        ok = bool(bdr_max < cs_bdr.thr)
        uniform[BDR] = ok
        if not ok and first[BDR] is None:
            first[BDR] = n
        # betting on the IW contrast rho1 R - 1 + rho0 (1 - R): conditional mean
        # V1 - V0 and support [-1, K_rho - 1] (one of rho1, rho0 is zero)
        rho1 = (1.0 / bi) if ai == 1 else 0.0
        rho0 = (1.0 / (1.0 - bi)) if ai == 0 else 0.0
        cs_biw.update(rho1 * rw - 1.0 + rho0 * (1.0 - rw))
        biw_max = max(biw_max, cs_biw.truth_log())
        ok = bool(biw_max < cs_biw.thr)
        uniform[BIW] = ok
        if not ok and first[BIW] is None:
            first[BIW] = n
        # MOPE: arm k has weight 1{A = k}/P(A = k)
        cs_mope.update(rho0, rw, rho1, rw)
        ml, mu = cs_mope.interval()
        ok = bool(ml <= truth <= mu)
        uniform[MOPE] &= ok
        if not ok and first[MOPE] is None:
            first[MOPE] = n
        if n in report:
            for name, (est, lo, hi, cover) in {
                OURS: (psi, *cs_ours.interval(), cs_ours.contains(truth)),
                BDR: (cs_bdr.estimate(), *cs_bdr.interval(), bool(bdr_max < cs_bdr.thr)),
                BIW: (cs_biw.estimate(), *cs_biw.interval(), bool(biw_max < cs_biw.thr)),
                MOPE: (cs_mope.estimate(), ml, mu, bool(ml <= truth <= mu)),
            }.items():
                rows.append(dict(rep=rep, method=name, n=n, est=est, lo=lo, hi=hi,
                                 covers=cover, excludes_zero=bool(np.isfinite(lo) and lo > 0)))
    uni = [dict(rep=rep, method=k, uniform_cover=v, first_crossing=first[k])
           for k, v in uniform.items()]
    return rows, uni, cs_ours.violations + cs_mope.violations


def main_hotpotqa(args):
    if args.nmax < 2:
        raise SystemExit("--nmax must be at least 2")
    t0 = time.time()
    S, Z, R, truth = hotpotqa_data.load_pool(args.data)
    tgt = hotpotqa_target(truth, args.r, args.grid_step)
    report = report_times(args.nmax, args.report_every)
    print(f"pool: {len(S)} questions   standard EM {R[:, 0].mean():.4f}   "
          f"IRCoT EM {R[:, 1].mean():.4f}")
    print(f"truth (IRCoT - standard) = {truth:.4f}")
    print(f"S = +1 for {int((S > 0).sum())} questions; Z = +1 (comparison) for {int((Z > 0).sum())}")
    print(f"grid {len(tgt['grid'])} points on [-1, 1]; |psi| <= {tgt['psi_abs']:.2f}; "
          f"||C|| <= {tgt['c_norm']:.2f}; report at {report[:3]}...{report[-1]}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(S=S, Z=Z, R=R, truth=truth, nmax=args.nmax, kappa=args.kappa, alpha=args.alpha,
                  r=args.r, Ka=args.Ka, target=tgt, report=report, seed=args.seed)
    res = run_pool(hotpotqa_rep, list(range(args.reps)), args.workers, config)
    rows = pd.DataFrame([r for x in res for r in x[0]])
    uni = pd.DataFrame([r for x in res for r in x[1]])
    viol = sum(x[2] for x in res)

    rows["width"] = rows["hi"] - rows["lo"]
    tab = (rows.groupby(["method", "n"], sort=False)
           .agg(coverage=("covers", "mean"),
                width=("width", "median"),
                lo=("lo", "median"), hi=("hi", "median"),
                excl_zero=("excludes_zero", "mean"),
                rmse=("est", lambda e: float(np.sqrt(np.mean((e - truth) ** 2)))))
           .reset_index())
    tab["coverage_mcse"] = np.sqrt(tab.coverage * (1 - tab.coverage) / args.reps)
    u = (uni.groupby("method", sort=False)["uniform_cover"].mean()
         .rename("cov_uniform").reset_index())
    u["mcse"] = np.sqrt(u.cov_uniform * (1 - u.cov_uniform) / args.reps)

    rows.to_csv(out / "raw.csv", index=False)
    tab.to_csv(out / "pointwise.csv", index=False)
    u.to_csv(out / "uniform.csv", index=False)
    uni.to_csv(out / "diagnostics.csv", index=False)
    cfg = dict(vars(args))
    cfg.update(truth=truth, pool_size=len(S), report_times=report,
               standard_em=float(R[:, 0].mean()), ircot_em=float(R[:, 1].mean()))
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    print(f"\nreps={args.reps}  nmax={args.nmax}  alpha={args.alpha}  r={args.r}  "
          f"betting-safety violations={viol}  time {time.time() - t0:.0f}s")
    print("\nTime-uniform coverage:")
    print(u.to_string(index=False, float_format="%.3f"))
    print("\nPointwise coverage / median width / P(CS excludes 0):")
    print(tab.pivot(index="method", columns="n", values=["coverage", "width", "excl_zero"])
          .to_string(float_format="%.4f"))
    fin = tab[tab.n == args.nmax].set_index("method")
    if OURS in fin.index:
        w0 = fin.loc[OURS, "width"]
        print(f"\nAt n = {args.nmax}:  {OURS} width {w0:.4f}")
        for m in (BDR, BIW, MOPE):
            if m in fin.index:
                w = fin.loc[m, "width"]
                print(f"  {m}: {w:.4f}   ours is {100 * (1 - w0 / w):.1f}% narrower")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="dataset", required=True)

    def common(p, data, nmax, report_every, r, r_choices, workers, out, r_help):
        p.add_argument("--data", default=data, help="pool file (jsonl)")
        p.add_argument("--reps", type=int, default=500)
        p.add_argument("--nmax", type=int, default=nmax)
        p.add_argument("--report_every", type=int, default=report_every)
        p.add_argument("--kappa", type=float, default=2.0, help="adaptivity of the logging policy")
        p.add_argument("--alpha", type=float, default=0.05)
        p.add_argument("--r", type=int, default=r, choices=r_choices, help=r_help)
        p.add_argument("--Ka", type=float, default=1.0, help="clipping norm of the MEL direction")
        p.add_argument("--seed", type=int, default=20261102)
        p.add_argument("--workers", type=int, default=workers)
        p.add_argument("--out", default=out)

    p = sub.add_parser("mmlu", help="MMLU, thinking vs non-thinking (H = 1)")
    common(p, "data/mmlu.jsonl", 10000, 250, 3, (1, 2, 3), 8, "results/MMLU",
           "calibration features (1, S, Z)[:r] per arm, 2r moments")
    p.add_argument("--tmax", type=float, default=None,
                   help="generation cap for output tokens (default: largest count in the pool)")
    p.add_argument("--keep_nothink_truncated", action="store_true")
    p.add_argument("--outcomes", default="accuracy,tokens")
    p.set_defaults(func=main_mmlu)

    p = sub.add_parser("musique", help="MuSiQue, path policies (H = 2)")
    common(p, "data/musique.jsonl", 10000, 250, 1, (1, 2, 3), 8, "results/MuSiQue",
           "calibration features (1, S, t)[:r] per policy, 2r moments")
    p.add_argument("--metric", choices=("em", "contains", "f1"), default="em")
    p.add_argument("--drop_truncated", action="store_true",
                   help="drop questions with any truncated node")
    p.add_argument("--contrasts", default="TT-NN,TN-NN,NT-NN")
    p.add_argument("--channels", default="accuracy,tokens")
    p.set_defaults(func=main_musique)

    p = sub.add_parser("hotpotqa", help="HotpotQA, IRCoT vs standard RAG (H = 1)")
    common(p, "data/hotpotqa.jsonl", 7405, 250, 3, (0, 1, 2, 3), 24, "results/HotpotQA",
           "number of calibration moments from f = (1, S, Z)")
    p.add_argument("--grid_step", type=float, default=5e-4)
    p.set_defaults(func=main_hotpotqa)
    return ap.parse_args(argv)


def main():
    args = parse_args()
    func = args.func
    del args.func
    func(args)


if __name__ == "__main__":
    main()
