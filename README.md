# Selective Reinitialization (SeRe) for Clustering of Neural Bandits

[![Paper (Latest Version)](https://img.shields.io/badge/arXiv-Latest%20Version%20(PDF)-b31b1b.svg)](https://arxiv.org/pdf/2506.12389)
[![Conference](https://img.shields.io/badge/KDD-2025-blue.svg)](https://arxiv.org/abs/2506.12389)

> [!IMPORTANT]
> **Paper (Latest Version):** Please refer to the **latest version** of our paper on arXiv for the complete algorithm specifications, theoretical proofs, and experimental benchmarks matching this repository:
> **[Revisiting Clustering of Neural Bandits: Selective Reinitialization for Mitigating Loss of Plasticity (Latest PDF)](https://arxiv.org/pdf/2506.12389)**

Official implementation for **"Revisiting Clustering of Neural Bandits: Selective Reinitialization for Mitigating Loss of Plasticity"** (KDD 2025).

## Available Algorithms (11 Models)

- **Clustering of Linear Bandits (CLB):**
  - `club` (`club.py`) — Online Clustering of Bandits (Gentile et al., ICML 2014)
  - `sclub` (`sclub.py`) — Split-and-Merge Clustering of Bandits (Li et al., 2019)
  - `locb` (`locb.py`) — Local Clustering in Contextual Multi-Armed Bandits (Ban & He, WWW 2021)
- **Clustering of Neural Bandits (CNB):**
  - `club_n` (`club_n.py`) — Neural extension of CLUB
  - `sclub_n` (`sclub_n.py`) — Neural extension of SCLUB
  - `locb_n` (`locb_n.py`) — Neural extension of LOCB
  - `mcnb` (`mcnb.py`) — Meta Clustering of Neural Bandits (Ban et al., KDD 2024)
- **SeRe-Enhanced CNB (Proposed):**
  - `club_n_sere` (`club_n_sere.py`) — `CLUB-N + SeRe`
  - `sclub_n_sere` (`sclub_n_sere.py`) — `SCLUB-N + SeRe`
  - `locb_n_sere` (`locb_n_sere.py`) — `LOCB-N + SeRe`
  - `mcnb_sere` (`mcnb_sere.py`) — `M-CNB + SeRe`

Core modules (`RepresentationNetwork`, `PHADetector`, `SeReUnitManager`, and shallow coordinate synchronization) are implemented in `sere.py`.

## Requirements

- Python >= 3.10
- PyTorch >= 2.0
- NumPy >= 1.24
- SciPy >= 1.11
- scikit-learn >= 1.3
- NetworkX >= 3.0
- pandas >= 2.0
- Matplotlib >= 3.7

## Datasets

Six pre-packaged multi-period online recommendation benchmarks are included under `datasets/*.npz` (and reproducible from raw processed tables via `prepare_datasets.py`), loaded through `load_data.py`:

- `kuairec` — KuaiRec
- `yelp` — Yelp
- `movie` — MovieLens
- `facebook` — Facebook
- `vg` — Amazon - Video Games
- `dm` — Amazon - Digital Music

## Running Experiments

### 1. Single Algorithm Evaluation (`run.py`)

Run any method on any dataset across `--n_runs` independent seeds and `--n_rounds` streaming rounds (default: 5 runs, 10,000 rounds):

```bash
python3 run.py --dataset movie --method mcnb_sere --n_runs 5 --n_rounds 10000
```

Additional flags:
- `--eta 0.9` — Contribution utility decay rate $\eta \in [0, 1)$
- `--m 100` — Unit maturity threshold $m$
- `--shift_interval 1000` — Piecewise preference shift interval (use `--stationary` to disable shifts)

### 2. Full Paper Benchmark & Figures (`run_all_experiments.py` & `generate_figures.py`)

Reproduce all tables, statistical significance tests, runtime overhead measurements, sensitivity analyses, and vector figures in the paper end-to-end:

```bash
python3 run_all_experiments.py
python3 generate_figures.py
```

Outputs:
- `results/summary_report.json` — Precomputed & reproducible mean ± std regrets, paired/Welch $p$-values, runtime overhead (ms/round), and reinitialization frequency statistics
- `results/all_results.pkl` — Generated locally by `run_all_experiments.py` with full per-round regret trajectories across all seeds
- `figures/` — Vector PDFs (`all_regrets.pdf`, `some_regrets.pdf`, `norm.pdf`, `sens.pdf`, `sensitivity_analysis_m.pdf`, `SeRe.pdf`)
