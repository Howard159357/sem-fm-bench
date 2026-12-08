[Home](../README.md) · [← 9 · Benchmark design](09_benchmark_design.md) · [11 · Data and licences →](11_data_and_licences.md)

# 10 · Installing and reproducing the results

## Quick start

There are three ways to use this repository, from no setup to a full re-run.

| what you want | what you need | time |
|---|---|---|
| **1. Read the results** | nothing: the figures and tables on the question pages, [results/leaderboard.md](../results/leaderboard.md), [results/tables.md](../results/tables.md) and the CSVs in [`results/raw_csv/`](../results/raw_csv/) are in the repository | – |
| **2. Rebuild the tables and charts from the CSVs** | the Python environment from [Installation](#installation); no GPU, no dataset, no model weights | about 10 seconds |
| **3. Re-run the experiments** | the datasets, the model weights and a 24 GB GPU ([Reproducing the results](#reproducing-the-results)) | the 206 segmentation training runs recorded in `segmentation.csv` took about 48 GPU-hours in total on one RTX 4090; pre-training, anomaly detection and the noise test come on top |

For the second way, rebuilding the tables and charts:

```bash
python results/make_tables.py            # results/tables.md
python results/make_leaderboard.py       # results/leaderboard.md and the tables on the docs/ pages
python scripts/make_readme_figs.py charts  # the charts in docs/readme/ and the summary on the home page
```

All commands on this page are bash. On Windows, run them in Git Bash or WSL.

## Installation

I used Python 3.11 and PyTorch 2.11 (CUDA 12.8), with timm, open_clip, peft, sam2, hydra and pandas. Versions are pinned in
[requirements.txt](../requirements.txt), git sources by commit in [requirements-git.txt](../requirements-git.txt), and the
full transitive set in `requirements.lock.txt`.

First choose where data, weights and outputs go. If these variables are not set, the code falls back to
`../../datasets`, `../../weights` and `../../runs/sem-fm-bench` relative to the repository. That is rarely what you
want after a plain `git clone`.

```bash
export SEMI_AI_DATASETS=$HOME/sem-data/datasets   # Carinthia, Carinthia-S, MIIC, NIST
export SEMI_AI_WEIGHTS=$HOME/sem-data/weights     # third-party and MAE-Carinthia weights
export SEMI_AI_RUNS=$HOME/sem-data/runs           # checkpoints, logs, per-image CSVs
```

Then install. RoughBench, a companion repository, holds the shared noise and SNR code. RoughBench is not public yet:
until it is, skip the two RoughBench lines below. Everything else installs and runs; only the noise-robustness runs and
the scripts that redraw the noise figures need RoughBench.

```bash
conda create -n sem-fm-bench python=3.11 vc14_runtime
conda env config vars set -n sem-fm-bench PYTHONNOUSERSITE=1
conda run -n sem-fm-bench python -m pip install -r requirements.txt
SAM2_BUILD_CUDA=0 conda run -n sem-fm-bench python -m pip install --no-build-isolation --no-deps -r requirements-git.txt
git clone --branch v1.0.0 https://github.com/Howard159357/roughbench ../roughbench
conda run -n sem-fm-bench python -m pip install -e ../roughbench --no-deps
bash data/download.sh                      # data -> $SEMI_AI_DATASETS; Git Bash or WSL on Windows
conda run -n sem-fm-bench python -m pytest -q
```

Tests that need a dataset, a weight file or an optional package are reported as **skipped**, not passed. Run
`pytest -rs` to see why each one was skipped. If RoughBench is missing, the noise-robustness and SNR tests are
skipped.

`python scripts/setup_env.py --check` prints the torch / CUDA / sam2 status. The `scripts/run_*.sh` drivers use the
`python` on `PATH`, so activate the environment first or pass `PY=<env python>`.

I ran everything on one RTX 4090 with 24 GB. It runs SAM2 at 1024² with batch 2 × gradient accumulation 4.

The noise test shares its SNR definition with RoughBench. The primary axis is SNR9 = (μF − μB) / σB, a
contrast-to-noise ratio. Here μF and μB are the mean brightness of the defect (foreground) and of the background, and
σB is the standard deviation of the background, its noise. SNR4 = μF / σB is shown only in a separate figure
(`results/figures/dice_vs_snr4.png`), because it does not always go down when the contrast is reduced. Both come from
`roughbench.snr` (`SNR_VERSION = roughbench.snr-1.1`, RoughBench 1.0.0). `tests/test_snr_nist.py` checks the
implementation value by value against the NIST mds2-3838 metrics CSV.

## Reproducing the results

| stage | command | output |
|---|---|---|
| splits | `python data/make_splits.py --index data/index_carinthia_s.csv --out data/splits --dataset carinthia-s` | `data/splits/*.json` (committed) |
| linear head / LoRA / full fine-tuning (ViT setups) | `bash scripts/run_vit_adapters.sh` | `results/raw_csv/segmentation.csv` |
| SAM2 setups + ablations | `bash scripts/run_sam2.sh` | same CSV |
| MAE pre-training + fine-tuning | `bash scripts/run_mae.sh` | MAE weights, same CSV |
| grouping without labels, MIIC | `bash scripts/run_openworld_miic.sh` | `openworld.csv`, `anomaly_miic.csv` |
| MIIC with SAM2 (~34 GPU-min per run) | `python anomaly_miic.py run --device cuda --backbones sam2_hiera_l` | `anomaly_miic.csv` |
| MIIC with the same 64×64 grid for the ViT-B models (~50 GPU-min per run) | `python anomaly_miic.py run --device cuda --protocols clean --tokens 64` | `anomaly_miic.csv` |
| noise robustness | `bash scripts/run_noise.sh` | `noise_grid.csv`, `min_snr*.csv`, figures |
| tables, leaderboard | `python results/make_tables.py && python results/make_leaderboard.py` | `results/tables.md`, `results/leaderboard.md`, the tables on the docs/ pages |
| figures, animations and the summary on the home page | `python scripts/make_readme_figs.py charts` (CSV, seconds) and `... qual` (CPU inference, ~15 min; the MIIC example figure also needs the MIIC dataset and takes a few GPU minutes the first time) | `docs/readme/*`, `README.md` |

Every driver stops cleanly between runs when `$SEMI_AI_RUNS/STOP` exists and skips finished runs on restart.
To redraw the figures in `results/figures/`, run:
`python results/plot_shot_curve.py` (Dice and BF1 against the number of labelled images), `python scripts/make_qual_figs.py` (qualitative comparisons, CPU).

## Adding a model

A new backbone needs a spec entry in `backbones/` and a config file in `configs/backbone/`. It is then evaluated on
the same splits as every other model, and its rows go into the same CSVs.

## Layout

```
data/        download.sh  inspect_dataset.py  make_splits.py  preprocess.py  DATASET.md  splits/*.json
degrade/     nist_grid.py (Poisson × contrast degradation, measured SNR)  nist_reference.py
backbones/   imagenet.py dinov2.py dinov3.py clip.py sam2.py frozen.py vit.py mae/
adapt/       linear_head.py lora.py encoder_ft.py full_ft.py
baselines/   sauvola.py
configs/     hydra yaml (backbone × adapt × shot × seed)
train.py  eval.py  noise_eval.py  openworld.py  anomaly_miic.py
results/     raw_csv/ (one row per run, with its split seed)  make_tables.py -> tables.md  make_leaderboard.py  figures/
scripts/     run drivers, weight fetch / verification, diagnostics (Grad-CAM, border occlusion), figures,
             make_readme_figs.py + readme_style.py (README figures: colours and sizes)
docs/readme/ README figures and animations, light + dark
tests/       unit tests (metrics against hand-computed cases, splits, SNR against NIST, degradation, leaderboard,
             README figures)
```

---

[Home](../README.md) · [← 9 · Benchmark design](09_benchmark_design.md) · [11 · Data and licences →](11_data_and_licences.md)
