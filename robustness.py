#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robustness experiments for the reviewer comments (IEEE DG 2027).

  A  seeds    : N independent training runs (different seeds) for the 11 fixed weights and the adaptive weight;
                mean, SD, 95% CI, Pareto-front frequency, paired differences, mixture-dominance check.
  B  adaptive : alternative adaptive weight tables (0.9/0.5/0.1, 0.7/0.5/0.3, reversed 0.3/0.5/0.8).
  C  reward   : alternative learning rewards (grades only, outcome only).
  D  mapping  : alternative mappings of VLE activity types to gamification actions.

Usage (from the repository folder, same data as oulad_morl.py):
  python robustness.py --part all --seeds 20 --jobs 4          # everything
  python robustness.py --part seeds --seeds 20 --jobs 4         # only part A
  python robustness.py --demo --part all --seeds 3 --episodes 2000   # quick test on synthetic data
Results: ./robustness/*.csv and ./robustness/summary_en.txt
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import oulad_morl as M

WEIGHTS = [round(0.1 * i, 1) for i in range(11)]
ADAPTIVE_TABLES = {
    "adaptive 0.8/0.5/0.3 (paper)": (0.8, 0.5, 0.3),
    "adaptive 0.9/0.5/0.1": (0.9, 0.5, 0.1),
    "adaptive 0.7/0.5/0.3": (0.7, 0.5, 0.3),
    "adaptive reversed 0.3/0.5/0.8": (0.3, 0.5, 0.8),
}
# D: alternative activity-type -> action mappings
MAPPINGS = {
    "paper": dict(groups=M.GROUP_OF_TYPE, thr=0.5),
    "forum only forumng": dict(groups={"quiz": 1, "externalquiz": 1, "questionnaire": 1, "forumng": 2}, thr=0.5),
    "quiz incl. questionnaire->content": dict(groups={"quiz": 1, "externalquiz": 1, "forumng": 2, "ouwiki": 2,
                                                      "oucollaborate": 2, "ouelluminate": 2}, thr=0.5),
    "dominance threshold 0.6": dict(groups=M.GROUP_OF_TYPE, thr=0.6),
}

_MDP = {}  # cache in the main process
_CUR = {}  # MDP shared with worker processes


# ----------------------------------------------------------------------------- data
def load_weekly_variant(data_dir, groups, thr):
    """Copy of oulad_morl.load_weekly with a configurable mapping and dominance threshold."""
    M.ensure_data(data_dir)
    cp = lambda n: M.csv_path(data_dir, n)
    info = pd.read_csv(cp("studentInfo.csv"), usecols=["code_module", "code_presentation", "id_student", "final_result"])
    vle = pd.read_csv(cp("vle.csv"), usecols=["id_site", "activity_type"])
    site_group = dict(zip(vle.id_site, vle.activity_type.map(lambda t: groups.get(t, 0))))
    sv = pd.read_csv(cp("studentVle.csv"),
                     usecols=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"],
                     dtype={"code_module": "category", "code_presentation": "category", "id_student": "int32",
                            "id_site": "int32", "date": "int16", "sum_click": "int32"})
    sv = sv[sv.date >= 0]
    sv["week"] = (sv.date // 7).astype("int16")
    sv["g"] = sv.id_site.map(site_group).fillna(0).astype("int8")
    keys = ["code_module", "code_presentation", "id_student", "week"]
    wk = (sv.groupby(keys + ["g"], observed=True).sum_click.sum()
          .unstack("g", fill_value=0).reindex(columns=[0, 1, 2], fill_value=0))
    del sv
    wk.columns = ["c0", "c1", "c2"]
    wk = wk.reset_index()
    wk["clicks"] = wk[["c0", "c1", "c2"]].sum(axis=1)
    shares = wk[["c0", "c1", "c2"]].values / np.maximum(wk.clicks.values[:, None], 1)
    wk["action"] = np.where(shares.max(1) >= thr, shares.argmax(1), 3)
    ass = pd.read_csv(cp("assessments.csv"), usecols=["code_module", "code_presentation", "id_assessment"])
    sa = pd.read_csv(cp("studentAssessment.csv"), usecols=["id_assessment", "id_student", "date_submitted", "score"])
    sa = sa.dropna(subset=["score"]).merge(ass, on="id_assessment")
    sa["week"] = (sa.date_submitted.clip(lower=0) // 7).astype("int16")
    sc = sa.groupby(keys, observed=True).score.mean().reset_index()
    for c in ["code_module", "code_presentation"]:
        sc[c] = sc[c].astype(str); wk[c] = wk[c].astype(str)
    wk = wk.merge(sc, on=keys, how="outer")
    wk["clicks"] = wk.clicks.fillna(0)
    wk["action"] = wk.action.fillna(M.PASSIVE).astype(int)
    info["code_module"] = info.code_module.astype(str)
    info["code_presentation"] = info.code_presentation.astype(str)
    return wk, info


def reward_variant(mdp, variant):
    """C: rebuild the learning reward. Column 1 = grade part + outcome bonus (at the last step)."""
    if variant == "paper":
        return mdp, M.OUTCOME_LEARN.copy()
    T = {}
    for k, v in mdp["T"].items():
        v = v.copy()
        bonus = np.where(v[:, 3] == 1, M.OUTCOME_LEARN[v[:, 4].astype(int)], 0.0)
        grade = v[:, 1] - bonus
        v[:, 1] = grade if variant == "grades only" else bonus
        T[k] = v
    allr = np.vstack(list(T.values()))
    m = dict(mdp, T=T, scale=np.array([allr[:, 0].std(), allr[:, 1].std()]) + 1e-8)
    bonus_vec = np.zeros(4) if variant == "grades only" else M.OUTCOME_LEARN.copy()
    return m, bonus_vec


def get_mdp(data_dir, mapping):
    if mapping not in _MDP:
        if mapping == "paper":
            wk, info = M.load_weekly(data_dir)
        else:
            wk, info = load_weekly_variant(data_dir, **MAPPINGS[mapping])
        _MDP[mapping] = M.build_mdp(wk, info)
    return _MDP[mapping]


# ----------------------------------------------------------------------------- one run
def adaptive_fn(table):
    lo, mid, hi = table
    t = {0: lo, 1: lo, 2: mid, 3: hi}
    return lambda s: t[s // (M.N_PERF * M.N_PHASE)]


def _init_worker(mdp):
    _CUR["mdp"] = mdp


def run_one(job):
    data_dir, mapping, reward, policy, seed, episodes, gamma = job
    mdp, bonus = reward_variant(_CUR["mdp"], reward)
    M.OUTCOME_LEARN = bonus           # used by q_learning / evaluate at the horizon
    rng = np.random.default_rng(seed)
    wf = adaptive_fn(ADAPTIVE_TABLES[policy]) if policy.startswith("adaptive") else (lambda s, w=float(policy): w)
    Q = M.q_learning(mdp, wf, episodes, gamma, rng)
    res = M.evaluate(mdp, M.greedy(Q, mdp["allowed"]), rng)
    return dict(mapping=mapping, reward=reward, policy=policy, seed=seed,
                engagement=res["engagement"], learning=res["learning"],
                success=res["success"], withdraw=res["withdraw"])


def run_jobs(jobs, n_jobs):
    """All jobs must use the same mapping: the MDP is built once here and copied to the workers."""
    t0 = time.time(); out = []
    mdp = get_mdp(jobs[0][0], jobs[0][1])
    with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init_worker, initargs=(mdp,)) as ex:
        for i, r in enumerate(ex.map(run_one, jobs, chunksize=1), 1):
            out.append(r)
            if i % max(1, len(jobs) // 20) == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"    {i}/{len(jobs)} runs, {el / 60:.1f} min, ~{el / i * (len(jobs) - i) / 60:.1f} min left", flush=True)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- analysis
def spearman(x, y):
    rx, ry = pd.Series(x).rank().values, pd.Series(y).rank().values
    return float(np.corrcoef(rx, ry)[0, 1])


def dominated(p, others):
    """p and others: arrays (engagement, learning, success). True if some row of others dominates p."""
    ge = (others >= p).all(1); gt = (others > p).any(1)
    return bool((ge & gt).any())


def summarize(df):
    g = df.groupby("policy")
    s = g[["engagement", "learning", "success", "withdraw"]].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    n = g.size()
    for m in ["engagement", "learning", "success"]:
        s[f"{m}_ci95"] = 1.96 * s[f"{m}_std"] / np.sqrt(n)
    s["n_runs"] = n
    return s


def pareto_frequency(df):
    """Share of seeds in which each policy is on the 3-D Pareto front of the tested policies."""
    cnt = {}
    for _, d in df.groupby("seed"):
        X = d[["engagement", "learning", "success"]].values
        for i, p in enumerate(d.policy.values):
            cnt[p] = cnt.get(p, 0) + (not dominated(X[i], np.delete(X, i, 0)))
    n = df.seed.nunique()
    return {p: c / n for p, c in cnt.items()}


def paired_diff(df, a, b, metric):
    x = df[df.policy == a].set_index("seed")[metric]; y = df[df.policy == b].set_index("seed")[metric]
    d = (x - y).dropna()
    return d.mean(), d.std(), 1.96 * d.std() / np.sqrt(len(d)), (d > 0).mean()


def mixture_check(mean_df, target, pool):
    """Best two-policy randomized mixture (per-episode choice) that dominates the target on all 3 metrics."""
    t = mean_df.loc[target, ["engagement", "learning", "success"]].values
    best = None
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            va = mean_df.loc[a, ["engagement", "learning", "success"]].values
            vb = mean_df.loc[b, ["engagement", "learning", "success"]].values
            for p in np.linspace(0, 1, 101):
                v = p * va + (1 - p) * vb
                if (v >= t).all() and (v > t).any():
                    gain = ((v - t) / np.abs(t)).min()
                    if best is None or gain > best[0]:
                        best = (gain, a, b, p, v)
    return best


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="./data")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--part", default="all", choices=["all", "seeds", "adaptive", "reward", "mapping"])
    ap.add_argument("--seeds", type=int, default=20, help="independent runs for part A")
    ap.add_argument("--seeds-other", type=int, default=5, help="runs per configuration for parts B-D")
    ap.add_argument("--episodes", type=int, default=15000)
    ap.add_argument("--gamma", type=float, default=0.95)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="./robustness")
    a = ap.parse_args()
    if a.demo:
        a.data = "./demo_OULAD"
        if not os.path.exists(M.csv_path(a.data, "studentVle.csv")):
            M.make_demo(a.data)
    os.makedirs(a.out, exist_ok=True)
    fixed = [str(w) for w in WEIGHTS]
    base = "adaptive 0.8/0.5/0.3 (paper)"
    seeds = [1000 + i for i in range(a.seeds)]
    seeds_o = [1000 + i for i in range(a.seeds_other)]
    J = lambda mp, rw, pols, ss: [(a.data, mp, rw, p, s, a.episodes, a.gamma) for s in ss for p in pols]
    lines = []

    if a.part in ("all", "seeds"):
        print(f"[A] {a.seeds} seeds x {len(fixed) + 1} policies")
        df = run_jobs(J("paper", "paper", fixed + [base], seeds), a.jobs)
        df.to_csv(os.path.join(a.out, "A_seeds_runs.csv"), index=False)
        s = summarize(df); pf = pareto_frequency(df); s["pareto_freq"] = pd.Series(pf)
        s.to_csv(os.path.join(a.out, "A_seeds_summary.csv"))
        lines += [f"A. {a.seeds} independent training runs (seeds {seeds[0]}-{seeds[-1]}), {a.episodes} episodes each", ""]
        lines.append(f"{'policy':32s} {'engagement':>18s} {'learning':>16s} {'success %':>16s} {'Pareto freq':>11s}")
        for p in fixed + [base]:
            r = s.loc[p]
            lines.append(f"{('w = ' + p) if p in fixed else 'adaptive':32s} "
                         f"{r.engagement_mean:.3f} ± {r.engagement_std:.3f}    {r.learning_mean:5.2f} ± {r.learning_std:.2f}"
                         f"    {100 * r.success_mean:5.1f} ± {100 * r.success_std:.1f}    {r.pareto_freq:9.0%}")
        means = df[df.policy.isin(fixed)].groupby("policy")[["engagement", "learning", "success"]].mean()
        wv = np.array([float(i) for i in means.index])
        lines.append("")
        for m in ["engagement", "learning", "success"]:
            lines.append(f"Spearman rho(w, {m}) over seed means: {spearman(wv, means[m].values):+.2f}")
        lines.append("")
        lines.append("Paired differences adaptive minus fixed weight (mean, SD, 95% CI half-width, share of seeds > 0):")
        for w in ["0.5", "0.6", "0.7"]:
            for m in ["engagement", "learning", "success"]:
                d, sd, ci, pos = paired_diff(df, base, w, m)
                k = 100 if m == "success" else 1
                lines.append(f"  adaptive - w={w}, {m:10s}: {k * d:+.3f} ± {k * ci:.3f} (SD {k * sd:.3f}; >0 in {pos:.0%} of seeds)")
        md = df.groupby("policy")[["engagement", "learning", "success"]].mean()
        best = mixture_check(md, base, fixed)
        lines.append("")
        lines.append("Mixture check (point estimates, seed means): " + (
            "no two-policy mixture of fixed weights dominates the adaptive weight" if best is None else
            f"{best[3]:.0%} w={best[1]} + {1 - best[3]:.0%} w={best[2]} dominates the adaptive weight "
            f"(eng {best[4][0]:.3f}, learn {best[4][1]:.2f}, success {100 * best[4][2]:.1f}%)"))
        lines.append("")

    if a.part in ("all", "adaptive"):
        print(f"[B] adaptive tables x {a.seeds_other} seeds")
        df = run_jobs(J("paper", "paper", list(ADAPTIVE_TABLES), seeds_o), a.jobs)
        df.to_csv(os.path.join(a.out, "B_adaptive_runs.csv"), index=False)
        s = summarize(df); s.to_csv(os.path.join(a.out, "B_adaptive_summary.csv"))
        lines += [f"B. Sensitivity of the adaptive weight ({a.seeds_other} seeds each)", ""]
        for p in ADAPTIVE_TABLES:
            r = s.loc[p]
            lines.append(f"  {p:32s} eng {r.engagement_mean:.3f} ± {r.engagement_std:.3f}  learn {r.learning_mean:5.2f} ± "
                         f"{r.learning_std:.2f}  success {100 * r.success_mean:5.1f} ± {100 * r.success_std:.1f}%")
        lines.append("")

    if a.part in ("all", "reward"):
        lines += [f"C. Alternative learning rewards (11 fixed weights, {a.seeds_other} seeds each)", ""]
        for rw in ["paper", "grades only", "outcome only"]:
            print(f"[C] reward = {rw}")
            df = run_jobs(J("paper", rw, fixed, seeds_o), a.jobs)
            df.to_csv(os.path.join(a.out, f"C_reward_{rw.replace(' ', '_')}.csv"), index=False)
            md = df.groupby("policy")[["engagement", "success"]].mean()
            wv = np.array([float(i) for i in md.index])
            e0, e1 = md.loc["0.0"], md.loc["1.0"]
            lines.append(f"  {rw:14s} rho(w,eng) {spearman(wv, md.engagement):+.2f}  rho(w,success) {spearman(wv, md.success):+.2f}"
                         f"  | w=0: eng {e0.engagement:.3f}, success {100 * e0.success:.1f}%"
                         f"  | w=1: eng {e1.engagement:.3f}, success {100 * e1.success:.1f}%")
        lines.append("")

    if a.part in ("all", "mapping"):
        lines += [f"D. Alternative activity-to-action mappings (11 fixed weights, {a.seeds_other} seeds each)", ""]
        for mp in [m for m in MAPPINGS if m != "paper"]:
            print(f"[D] mapping = {mp}")
            _MDP.clear()                      # free memory of the previous mapping
            df = run_jobs(J(mp, "paper", fixed, seeds_o), a.jobs)
            df.to_csv(os.path.join(a.out, f"D_mapping_{mp.replace(' ', '_').replace('>', '').replace('.', '')}.csv"), index=False)
            md = df.groupby("policy")[["engagement", "learning", "success"]].mean()
            wv = np.array([float(i) for i in md.index])
            e0, e1 = md.loc["0.0"], md.loc["1.0"]
            lines.append(f"  {mp:34s} rho(w,eng) {spearman(wv, md.engagement):+.2f}  rho(w,learn) {spearman(wv, md.learning):+.2f}"
                         f"  rho(w,success) {spearman(wv, md.success):+.2f}  | success w=0 {100 * e0.success:.1f}% -> w=1 {100 * e1.success:.1f}%")
        lines.append("")

    txt = "\n".join(lines)
    with open(os.path.join(a.out, "summary_en.txt"), "a", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("\n" + txt)
    print(f"Saved to {a.out}/")


if __name__ == "__main__":
    main()
