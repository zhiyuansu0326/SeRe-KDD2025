import argparse
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import random
import sys
import time
import numpy as np
import torch

from club import CLUB
from club_n import CLUB_N
from club_n_sere import CLUB_N_SERE
from locb import LOCB
from locb_n import LOCB_N
from locb_n_sere import LOCB_N_SERE
from mcnb import MCNB
from mcnb_sere import MCNB_SERE
from sclub import SCLUB
from sclub_n import SCLUB_N
from sclub_n_sere import SCLUB_N_SERE
from load_data import (
    load_dm_dif_user,
    load_facebook_dif_user,
    load_kuai_dif_user,
    load_movielens_dif_user,
    load_vg_dif_user,
    load_yelp_dif_user,
)


DATASET_BUILDERS = {
    "movie": load_movielens_dif_user,
    "movielens": load_movielens_dif_user,
    "kuairec": load_kuai_dif_user,
    "yelp": load_yelp_dif_user,
    "dm": load_dm_dif_user,
    "vg": load_vg_dif_user,
    "facebook": load_facebook_dif_user,
}


def build_model(method, b, eta=0.9, maturity_threshold=100):
    method = method.lower()
    if method == "club":
        return CLUB(nu=b.num_user, d=b.dim)
    if method == "club_n":
        return CLUB_N(nu=b.num_user, d=b.dim)
    if method == "club_n_sere":
        return CLUB_N_SERE(nu=b.num_user, d=b.dim, eta=eta, maturity_threshold=maturity_threshold)
    if method == "sclub":
        return SCLUB(nu=b.num_user, d=b.dim)
    if method == "sclub_n":
        return SCLUB_N(nu=b.num_user, d=b.dim)
    if method == "sclub_n_sere":
        return SCLUB_N_SERE(nu=b.num_user, d=b.dim, eta=eta, maturity_threshold=maturity_threshold)
    if method == "locb":
        return LOCB(nu=b.num_user, d=b.dim)
    if method == "locb_n":
        return LOCB_N(nu=b.num_user, d=b.dim)
    if method == "locb_n_sere":
        return LOCB_N_SERE(nu=b.num_user, d=b.dim, eta=eta, maturity_threshold=maturity_threshold)
    if method == "mcnb":
        return MCNB(dim=b.dim, n=b.num_user, n_arm=b.n_arm)
    if method == "mcnb_sere":
        return MCNB_SERE(
            dim=b.dim,
            n=b.num_user,
            n_arm=b.n_arm,
            eta=eta,
            maturity_threshold=maturity_threshold,
        )
    raise ValueError(f"Unknown method: {method}")


def run_single(
    dataset,
    method,
    n_rounds=10000,
    seed=0,
    n_users=50,
    non_stationary=True,
    shift_interval=1000,
    perturb_std=0.05,
    eta=0.9,
    maturity_threshold=100,
    verbose=False,
):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    ds_key = dataset.lower()
    if ds_key not in DATASET_BUILDERS:
        raise ValueError(f"Unsupported dataset: {dataset}")

    b = DATASET_BUILDERS[ds_key](
        n_users=n_users,
        seed=seed,
        total_rounds=n_rounds,
        non_stationary=non_stationary,
        shift_interval=shift_interval,
        perturb_std=perturb_std,
    )
    model = build_model(method, b, eta=eta, maturity_threshold=maturity_threshold)

    has_last_params = hasattr(model, "last_layer_params")
    prev_last_params = model.last_layer_params() if has_last_params else None
    norm_diffs_25 = []

    regrets = np.zeros(n_rounds, dtype=np.float32)
    total_regret = 0.0
    method_l = method.lower()

    t0 = time.perf_counter()
    for t in range(n_rounds):
        u, context, rwd = b.step()
        if method_l in ("mcnb", "mcnb_sere"):
            arm_select, g, _ = model.select(u, context, t)
        else:
            arm_select = model.recommend(u, context, t)

        r = float(rwd[arm_select])
        reg = float(np.max(rwd)) - r
        total_regret += reg
        regrets[t] = total_regret

        if method_l in ("club", "locb", "club_n", "locb_n", "club_n_sere", "locb_n_sere"):
            model.store_info(i=u, x=context[arm_select], y=r, t=t)
            model.update(i=u, t=t)
        elif method_l in ("sclub", "sclub_n", "sclub_n_sere"):
            model.store_info(i=u, x=context[arm_select], y=r, t=t, r=r, br=1.0)
            model.split(u, t)
            model.merge(t)
        elif method_l in ("mcnb", "mcnb_sere"):
            model.update(u, context[arm_select], r, g)

        if has_last_params and (t + 1) % 25 == 0:
            cur_params = model.last_layer_params()
            norm_diffs_25.append(float(torch.norm(cur_params - prev_last_params).item()))
            prev_last_params = cur_params

        if verbose and (t + 1) % 1000 == 0:
            print(f"Round {t+1:5d}/{n_rounds} | CumRegret={total_regret:.1f} | AvgRegret={total_regret/(t+1):.4f}")

    elapsed = time.perf_counter() - t0
    reinit_steps = getattr(getattr(model, "sere", None), "reinit_steps", [])
    return {
        "regrets": regrets,
        "avg_regret": total_regret / n_rounds,
        "ms_per_round": (elapsed * 1000.0) / n_rounds,
        "norm_diffs_25": np.asarray(norm_diffs_25, dtype=np.float32),
        "reinit_steps": list(reinit_steps),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="movie", type=str)
    parser.add_argument("--method", default="mcnb_sere", type=str)
    parser.add_argument("--n_runs", default=5, type=int)
    parser.add_argument("--n_rounds", default=10000, type=int)
    parser.add_argument("--n_users", default=50, type=int)
    parser.add_argument("--eta", default=0.9, type=float)
    parser.add_argument("--m", default=100, type=int)
    parser.add_argument("--shift_interval", default=1000, type=int)
    parser.add_argument("--stationary", action="store_true")
    args = parser.parse_args()

    avg_regs = []
    runtimes = []
    for run_i in range(args.n_runs):
        print(f"\n=== Dataset: {args.dataset} | Method: {args.method} | Run {run_i+1}/{args.n_runs} ===")
        res = run_single(
            dataset=args.dataset,
            method=args.method,
            n_rounds=args.n_rounds,
            seed=run_i,
            n_users=args.n_users,
            non_stationary=not args.stationary,
            shift_interval=args.shift_interval,
            eta=args.eta,
            maturity_threshold=args.m,
            verbose=True,
        )
        avg_regs.append(res["avg_regret"])
        runtimes.append(res["ms_per_round"])
        print(
            f"Run {run_i+1} Done: AvgRegret={res['avg_regret']:.4f}, "
            f"Runtime={res['ms_per_round']:.3f} ms/round, "
            f"ReinitRounds={len(res['reinit_steps'])}/{args.n_rounds}"
        )

    print(
        f"\nSummary ({args.dataset}, {args.method}, {args.n_runs} runs): "
        f"AvgRegret = {np.mean(avg_regs):.4f} ± {np.std(avg_regs):.4f} | "
        f"Runtime = {np.mean(runtimes):.3f} ± {np.std(runtimes):.3f} ms/round"
    )
