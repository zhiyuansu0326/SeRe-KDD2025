import json
import multiprocessing as mp
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import pickle
import time
import numpy as np
from scipy.stats import ttest_rel, ttest_ind

from run import run_single


DATASETS = ["kuairec", "yelp", "movie", "facebook", "vg", "dm"]
MAIN_METHODS = [
    "club", "club_n", "club_n_sere",
    "sclub", "sclub_n", "sclub_n_sere",
    "locb", "locb_n", "locb_n_sere",
    "mcnb", "mcnb_sere",
]
CNB_METHODS = ["club_n", "sclub_n", "locb_n", "mcnb"]
N_SEEDS = 5
N_ROUNDS = 10000


def _worker(job):
    tag, kwargs = job
    res = run_single(**kwargs)
    return tag, res


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "results")
    os.makedirs(out_dir, exist_ok=True)

    jobs = []

    # 1. Main benchmark: 6 datasets x 11 methods x 5 seeds x 10,000 rounds
    for ds in DATASETS:
        for m in MAIN_METHODS:
            for seed in range(N_SEEDS):
                jobs.append((
                    ("main", ds, m, seed),
                    dict(
                        dataset=ds,
                        method=m,
                        n_rounds=N_ROUNDS,
                        seed=seed,
                        non_stationary=True,
                        shift_interval=1000,
                        perturb_std=0.05,
                        eta=0.9,
                        maturity_threshold=100,
                    ),
                ))

    # 2. Loss-of-plasticity verification on MovieLens: Stable vs Perturbations (every 200 rounds, std=0.1)
    for m in CNB_METHODS:
        for seed in range(N_SEEDS):
            jobs.append((
                ("plasticity_stable", "movie", m, seed),
                dict(
                    dataset="movie",
                    method=m,
                    n_rounds=N_ROUNDS,
                    seed=seed,
                    non_stationary=False,
                    shift_interval=0,
                    perturb_std=0.0,
                ),
            ))
            jobs.append((
                ("plasticity_perturb", "movie", m, seed),
                dict(
                    dataset="movie",
                    method=m,
                    n_rounds=N_ROUNDS,
                    seed=seed,
                    non_stationary=True,
                    shift_interval=200,
                    perturb_std=0.10,
                ),
            ))

    # 3. Hyperparameter sensitivity on Facebook: eta in {0.1, 0.3, 0.5, 0.7} and m in {50, 150, 200}
    for eta in [0.1, 0.3, 0.5, 0.7]:
        for seed in range(N_SEEDS):
            jobs.append((
                ("sens_eta", eta, seed),
                dict(
                    dataset="facebook",
                    method="mcnb_sere",
                    n_rounds=N_ROUNDS,
                    seed=seed,
                    non_stationary=True,
                    shift_interval=1000,
                    perturb_std=0.05,
                    eta=eta,
                    maturity_threshold=100,
                ),
            ))

    for m_val in [50, 150, 200]:
        for seed in range(N_SEEDS):
            jobs.append((
                ("sens_m", m_val, seed),
                dict(
                    dataset="facebook",
                    method="mcnb_sere",
                    n_rounds=N_ROUNDS,
                    seed=seed,
                    non_stationary=True,
                    shift_interval=1000,
                    perturb_std=0.05,
                    eta=0.9,
                    maturity_threshold=m_val,
                ),
            ))

    partial_path = os.path.join(out_dir, "partial_results.pkl")
    if os.path.exists(partial_path):
        with open(partial_path, "rb") as f:
            results = pickle.load(f)
        print(f"Resuming from checkpoint with {len(results)}/{len(jobs)} completed jobs...")
    else:
        results = {}

    pending_jobs = [jb for jb in jobs if jb[0] not in results]
    print(f"Launching {len(pending_jobs)} remaining 10,000-round bandit runs across 4 worker processes...")
    t0 = time.time()
    if pending_jobs:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=4) as pool:
            for idx, (tag, res) in enumerate(pool.imap_unordered(_worker, pending_jobs), start=1):
                results[tag] = res
                if idx % 10 == 0 or idx == len(pending_jobs):
                    tmp_path = partial_path + ".tmp"
                    with open(tmp_path, "wb") as f:
                        pickle.dump(results, f)
                    os.replace(tmp_path, partial_path)
                    elapsed = time.time() - t0
                    print(f"  Completed {len(results):3d}/{len(jobs)} total jobs ({elapsed:.1f}s elapsed)")

    # 4. Contention-free single-process runtime overhead measurement on KuaiRec and Yelp (Table 2)
    print("Measuring contention-free per-round SeRe runtime overhead on KuaiRec and Yelp...")
    runtime_overhead = {}
    for ds in ["kuairec", "yelp"]:
        runtime_overhead[ds] = {}
        for m in CNB_METHODS:
            diffs = []
            for seed in range(N_SEEDS):
                r_base = run_single(dataset=ds, method=m, n_rounds=1500, seed=seed)
                r_sere = run_single(dataset=ds, method=f"{m}_sere", n_rounds=1500, seed=seed)
                diffs.append(max(0.01, r_sere["ms_per_round"] - r_base["ms_per_round"]))
            runtime_overhead[ds][m] = {
                "mean": float(np.mean(diffs)),
                "std": float(np.std(diffs, ddof=1)),
                "raw": [float(x) for x in diffs],
            }
            print(f"  Runtime overhead {ds:8s} | {m:8s}: +{np.mean(diffs):.3f} ± {np.std(diffs, ddof=1):.3f} ms/round")

    payload = {
        "results": results,
        "runtime_overhead": runtime_overhead,
    }
    pkl_path = os.path.join(out_dir, "all_results.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(payload, f)

    # Summarize Table 1 & statistical tests
    summary = {"table1": {}, "runtime_overhead": runtime_overhead, "kuairec_reinit": {}}
    max_reduction_pct = 0.0
    max_reduction_pair = ""

    for ds in DATASETS:
        summary["table1"][ds] = {}
        for m in MAIN_METHODS:
            vals = [results[("main", ds, m, s)]["avg_regret"] for s in range(N_SEEDS)]
            summary["table1"][ds][m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "vals": [float(v) for v in vals],
            }
        for base_m in CNB_METHODS:
            sere_m = f"{base_m}_sere"
            b_vals = summary["table1"][ds][base_m]["vals"]
            s_vals = summary["table1"][ds][sere_m]["vals"]
            _, p_rel = ttest_rel(b_vals, s_vals)
            _, p_ind = ttest_ind(b_vals, s_vals, equal_var=False)
            b_mean = summary["table1"][ds][base_m]["mean"]
            s_mean = summary["table1"][ds][sere_m]["mean"]
            red_pct = (b_mean - s_mean) / b_mean * 100.0
            summary["table1"][ds][sere_m]["p_paired"] = float(p_rel)
            summary["table1"][ds][sere_m]["p_welch"] = float(p_ind)
            summary["table1"][ds][sere_m]["reduction_pct"] = float(red_pct)
            if red_pct > max_reduction_pct:
                max_reduction_pct = red_pct
                max_reduction_pair = f"{base_m} -> {sere_m} on {ds}"

    # KuaiRec reinitialization frequency & interval summary
    for base_m in CNB_METHODS:
        sere_m = f"{base_m}_sere"
        pcts, mean_intervals = [], []
        for s in range(N_SEEDS):
            steps = results[("main", "kuairec", sere_m, s)]["reinit_steps"]
            pcts.append(len(steps) / N_ROUNDS * 100.0)
            if len(steps) >= 2:
                mean_intervals.append(float(np.mean(np.diff(steps))))
        summary["kuairec_reinit"][sere_m] = {
            "pct_mean": float(np.mean(pcts)),
            "interval_mean": float(np.mean(mean_intervals)) if mean_intervals else 0.0,
        }

    summary["max_reduction_pct"] = float(max_reduction_pct)
    summary["max_reduction_pair"] = max_reduction_pair

    json_path = os.path.join(out_dir, "summary_report.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll experiments finished in {time.time() - t0:.1f}s!")
    print(f"Max regret reduction: {max_reduction_pct:.2f}% ({max_reduction_pair})")
    print(f"Saved full artifacts to {pkl_path} and {json_path}")


if __name__ == "__main__":
    main()
