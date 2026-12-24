import json
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 9.5,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DATASET_TITLES = {
    "kuairec": "KuaiRec",
    "yelp": "Yelp",
    "movie": "MovieLens",
    "facebook": "Facebook",
    "vg": "Amazon - Video Games",
    "dm": "Amazon - Digital Music",
}

METHOD_STYLES = [
    ("club_n", "CLUB-N", "#1f77b4", "-."),
    ("club_n_sere", "CLUB-N + SeRe", "#1f77b4", "-"),
    ("sclub_n", "SCLUB-N", "#2ca02c", "-."),
    ("sclub_n_sere", "SCLUB-N + SeRe", "#2ca02c", "-"),
    ("locb_n", "LOCB-N", "#d62728", "-."),
    ("locb_n_sere", "LOCB-N + SeRe", "#d62728", "-"),
    ("mcnb", "M-CNB", "#9467bd", "-."),
    ("mcnb_sere", "M-CNB + SeRe", "#9467bd", "-"),
]


def _get_curves(results, prefix_tuple, n_seeds=5):
    arrs = np.stack([results[prefix_tuple + (s,)]["regrets"] for s in range(n_seeds)], axis=0)
    mean = arrs.mean(axis=0)
    std = arrs.std(axis=0, ddof=1)
    ci95 = 1.96 * std / np.sqrt(n_seeds)
    return mean, ci95


def _plot_regret_panel(ax, results, ds_key, n_seeds=5):
    rounds = np.arange(1, 10001)
    # Subsample every 10 steps for compact vector PDF while keeping genuine stochastic fluctuations
    idx = np.arange(0, 10000, 10)
    if idx[-1] != 9999:
        idx = np.append(idx, 9999)
    x = rounds[idx]

    for m_key, label, color, ls in METHOD_STYLES:
        mean, ci = _get_curves(results, ("main", ds_key, m_key), n_seeds=n_seeds)
        ax.plot(x, mean[idx], label=label, color=color, linestyle=ls, linewidth=1.7)
        ax.fill_between(x, (mean - ci)[idx], (mean + ci)[idx], color=color, alpha=0.16, linewidth=0)

    ax.set_title(DATASET_TITLES[ds_key], fontweight="medium")
    ax.set_xlabel("Number of Rounds")
    ax.set_ylabel("Cumulative Dynamic Regret")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", framealpha=0.9)


def generate_all(base_dir=None, paper_pic_dir=None):
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    pkl_path = os.path.join(base_dir, "results", "all_results.pkl")
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)
    results = payload["results"]

    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    target_dirs = [fig_dir]
    if paper_pic_dir and os.path.isdir(paper_pic_dir):
        target_dirs.append(paper_pic_dir)

    def _save_multi(fig, filename, dpi=300):
        for d in target_dirs:
            fig.savefig(os.path.join(d, filename), bbox_inches="tight", dpi=dpi)

    # 1. Figure 6: all_regrets.pdf (3x2 grid across all 6 datasets)
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 13.5))
    order_all = ["kuairec", "yelp", "movie", "facebook", "vg", "dm"]
    for ax, ds_key in zip(axes.flatten(), order_all):
        _plot_regret_panel(ax, results, ds_key)
    fig.tight_layout()
    _save_multi(fig, "all_regrets.pdf")
    plt.close(fig)

    # 2. Figure 4: some_regrets.pdf (1x3 grid: MovieLens, Facebook, Amazon - Digital Music)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
    for ax, ds_key in zip(axes, ["movie", "facebook", "dm"]):
        _plot_regret_panel(ax, results, ds_key)
    fig.tight_layout()
    _save_multi(fig, "some_regrets.pdf")
    plt.close(fig)

    # 3. Figure 2: norm.pdf (Left: MovieLens Stable vs w/P regret; Right: Box Plots of last-layer diff norm)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))
    rounds = np.arange(1, 10001)
    idx = np.arange(0, 10000, 10)
    if idx[-1] != 9999:
        idx = np.append(idx, 9999)
    x = rounds[idx]

    cnb_specs = [
        ("club_n", "CLUB-N", "#1f77b4", "#8ecae6", "#1d4ed8"),
        ("sclub_n", "SCLUB-N", "#2ca02c", "#99e2b4", "#15803d"),
        ("locb_n", "LOCB-N", "#d62728", "#f4a29e", "#b91c1c"),
        ("mcnb", "M-CNB", "#9467bd", "#d8b4e2", "#7e22ce"),
    ]
    box_data_mv = []
    box_labels_mv = []
    box_colors_mv = []

    for m_key, m_label, line_col, light_col, dark_col in cnb_specs:
        m_st, ci_st = _get_curves(results, ("plasticity_stable", "movie", m_key))
        m_pt, ci_pt = _get_curves(results, ("plasticity_perturb", "movie", m_key))
        ax1.plot(x, m_st[idx], label=m_label, color=line_col, linestyle="-.", linewidth=1.8)
        ax1.fill_between(x, (m_st - ci_st)[idx], (m_st + ci_st)[idx], color=line_col, alpha=0.15, linewidth=0)
        ax1.plot(x, m_pt[idx], label=f"{m_label} w/P", color=line_col, linestyle="-", linewidth=1.8)
        ax1.fill_between(x, (m_pt - ci_pt)[idx], (m_pt + ci_pt)[idx], color=line_col, alpha=0.18, linewidth=0)

        nd_st = np.concatenate([results[("plasticity_stable", "movie", m_key, s)]["norm_diffs_25"] for s in range(5)])
        nd_pt = np.concatenate([results[("plasticity_perturb", "movie", m_key, s)]["norm_diffs_25"] for s in range(5)])
        box_data_mv.extend([nd_st, nd_pt])
        box_labels_mv.extend([m_label, f"{m_label}\nw/P"])
        box_colors_mv.extend([light_col, dark_col])

    ax1.set_title("Regret Curves on MovieLens")
    ax1.set_xlabel("Number of Rounds")
    ax1.set_ylabel("Cumulative Dynamic Regret")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", framealpha=0.9)

    bp1 = ax2.boxplot(
        box_data_mv,
        patch_artist=True,
        widths=0.55,
        flierprops=dict(marker="o", markersize=3, alpha=0.5),
        medianprops=dict(color="black", linewidth=1.3),
    )
    for patch, col in zip(bp1["boxes"], box_colors_mv):
        patch.set_facecolor(col)
    for sep_x in [2.5, 4.5, 6.5]:
        ax2.axvline(sep_x, color="gray", linestyle="--", alpha=0.5, linewidth=1.0)
    ax2.set_xticks(range(1, 9))
    ax2.set_xticklabels(box_labels_mv, fontsize=9)
    ax2.set_title("Box Plots on MovieLens")
    ax2.set_xlabel("Note: 'w/P' denotes 'with Perturbations'")
    ax2.set_ylabel("Norm of Difference")
    ax2.grid(True, linestyle="--", alpha=0.45)

    fig.tight_layout()
    _save_multi(fig, "norm.pdf")
    plt.close(fig)

    # 4. Figure 5: sens.pdf (Left: eta sensitivity on Facebook; Right: Box Plots on KuaiRec CNB vs +SeRe)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6))
    m_base, ci_base = _get_curves(results, ("main", "facebook", "mcnb"))
    ax1.plot(x, m_base[idx], label="M-CNB", color="#1f77b4", linestyle="-.", linewidth=1.9)
    ax1.fill_between(x, (m_base - ci_base)[idx], (m_base + ci_base)[idx], color="#1f77b4", alpha=0.14, linewidth=0)

    eta_colors = {
        0.1: "#ff7f0e",
        0.3: "#2ca02c",
        0.5: "#d62728",
        0.7: "#9467bd",
        0.9: "#8c564b",
    }
    for eta_val in [0.1, 0.3, 0.5, 0.7, 0.9]:
        if eta_val == 0.9:
            m_e, ci_e = _get_curves(results, ("main", "facebook", "mcnb_sere"))
        else:
            m_e, ci_e = _get_curves(results, ("sens_eta", eta_val))
        col = eta_colors[eta_val]
        ax1.plot(x, m_e[idx], label=f"M-CNB + SeRe (η = {eta_val})", color=col, linestyle="-", linewidth=1.7)
        ax1.fill_between(x, (m_e - ci_e)[idx], (m_e + ci_e)[idx], color=col, alpha=0.12, linewidth=0)

    ax1.set_title("Sensitivity Analysis on η (Facebook Dataset)")
    ax1.set_xlabel("Number of Rounds")
    ax1.set_ylabel("Cumulative Dynamic Regret")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", framealpha=0.9)

    box_data_kr = []
    box_labels_kr = []
    box_colors_kr = []
    for m_key, m_label, _, light_col, dark_col in cnb_specs:
        nd_b = np.concatenate([results[("main", "kuairec", m_key, s)]["norm_diffs_25"] for s in range(5)])
        nd_s = np.concatenate([results[("main", "kuairec", f"{m_key}_sere", s)]["norm_diffs_25"] for s in range(5)])
        box_data_kr.extend([nd_b, nd_s])
        box_labels_kr.extend([m_label, f"{m_label}\np/S"])
        box_colors_kr.extend([light_col, dark_col])

    bp2 = ax2.boxplot(
        box_data_kr,
        patch_artist=True,
        widths=0.55,
        flierprops=dict(marker="o", markersize=3, alpha=0.5),
        medianprops=dict(color="black", linewidth=1.3),
    )
    for patch, col in zip(bp2["boxes"], box_colors_kr):
        patch.set_facecolor(col)
    for sep_x in [2.5, 4.5, 6.5]:
        ax2.axvline(sep_x, color="gray", linestyle="--", alpha=0.5, linewidth=1.0)
    ax2.set_xticks(range(1, 9))
    ax2.set_xticklabels(box_labels_kr, fontsize=9)
    ax2.set_title("Box Plots on KuaiRec")
    ax2.set_xlabel("Note: 'p/S' denotes ' + SeRe'")
    ax2.set_ylabel("Norm of Difference")
    ax2.grid(True, linestyle="--", alpha=0.45)

    fig.tight_layout()
    _save_multi(fig, "sens.pdf")
    plt.close(fig)

    # 5. Figure 7: sensitivity_analysis_m.png (and .pdf)
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.6))
    ax.plot(x, m_base[idx], label="M-CNB", color="#1f77b4", linestyle="-.", linewidth=1.9)
    ax.fill_between(x, (m_base - ci_base)[idx], (m_base + ci_base)[idx], color="#1f77b4", alpha=0.14, linewidth=0)
    m_colors = {50: "#ff7f0e", 100: "#2ca02c", 150: "#d62728", 200: "#9467bd"}
    for mv in [50, 100, 150, 200]:
        if mv == 100:
            mm, cci = _get_curves(results, ("main", "facebook", "mcnb_sere"))
        else:
            mm, cci = _get_curves(results, ("sens_m", mv))
        col = m_colors[mv]
        ax.plot(x, mm[idx], label=f"M-CNB + SeRe (m = {mv})", color=col, linestyle="-", linewidth=1.7)
        ax.fill_between(x, (mm - cci)[idx], (mm + cci)[idx], color=col, alpha=0.12, linewidth=0)
    ax.set_title("Sensitivity Analysis on m (Facebook Dataset)")
    ax.set_xlabel("Number of Rounds")
    ax.set_ylabel("Cumulative Dynamic Regret")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout()
    _save_multi(fig, "sensitivity_analysis_m.png", dpi=300)
    _save_multi(fig, "sensitivity_analysis_m.pdf")
    plt.close(fig)

    # Print detailed diagnostics for updating LaTeX paper prose accurately
    print("=== MovieLens Plasticity BoxPlot Diagnostics (Stable vs w/P) ===")
    for i in range(0, 8, 2):
        st_arr, pt_arr = box_data_mv[i], box_data_mv[i + 1]
        print(
            f"  Group {box_labels_mv[i]:8s}: stable(med={np.median(st_arr):.4f}, max={st_arr.max():.4f}) | "
            f"w/P(med={np.median(pt_arr):.4f}, max={pt_arr.max():.4f}) | "
            f"diff_med={abs(np.median(pt_arr)-np.median(st_arr)):.4f}"
        )

    print("=== KuaiRec Plasticity BoxPlot Diagnostics (Base vs +SeRe) ===")
    for i in range(0, 8, 2):
        b_arr, s_arr = box_data_kr[i], box_data_kr[i + 1]
        print(
            f"  Group {box_labels_kr[i]:8s}: base(med={np.median(b_arr):.4f}, max={b_arr.max():.4f}) | "
            f"+SeRe(med={np.median(s_arr):.4f}, max={s_arr.max():.4f})"
        )

    print("=== Facebook Sensitivity Final Regrets (10,000 rounds) ===")
    print(f"  M-CNB baseline: {m_base[-1]/10000:.4f}")
    for eta_val in [0.1, 0.3, 0.5, 0.7, 0.9]:
        mm = _get_curves(results, ("main", "facebook", "mcnb_sere"))[0] if eta_val == 0.9 else _get_curves(results, ("sens_eta", eta_val))[0]
        print(f"  eta={eta_val}: {mm[-1]/10000:.4f}")
    for mv in [50, 100, 150, 200]:
        mm = _get_curves(results, ("main", "facebook", "mcnb_sere"))[0] if mv == 100 else _get_curves(results, ("sens_m", mv))[0]
        print(f"  m={mv:3d}: {mm[-1]/10000:.4f}")


if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    paper_pic = os.path.abspath(os.path.join(base, "..", "paper", "pic"))
    generate_all(base, paper_pic)
