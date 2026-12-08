# Changelog

All notable changes to SEM-FM-Bench. Versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

Documentation fixes after the 1.0.0 release. No result, table or figure content changed.
- `results/figures/shot_curve_v0.png` and `.svg` renamed to `shot_curve.png` and `.svg` (same figure).
- Data and licences page: the split files and image lists in `data/` are listed as MIT; it now says which figures
  carry the Carinthia-S credit in the image.
- README licence section: names the dataset licences and the MIIC paper (Huang et al., ICIP 2021).
- Installation page: RoughBench is not public yet, and what works without it; the shot-curve figure is described
  correctly (Dice and BF1). The comment in `requirements.txt` now points to this page.
- Split C files (`data/splits/C_seed*.json`): one sentence reworded in each of the explanatory texts
  `snr_definition.geometry_caveat` and `note`; `generated_utc` updated; image lists and noise grids unchanged.

## [1.0.0] — 2026-12-07

Archived on Zenodo: https://doi.org/10.5281/zenodo.24939606

First public release.

### Licences
- Code: MIT (`LICENSE`). Result CSVs, tables and figures (`results/raw_csv/`, `results/tables.md`,
  `results/leaderboard.md`, `results/figures/`, `docs/readme/`) and the documentation pages (`README.md`,
  `docs/*.md`): CC BY 4.0 (`LICENSE-DATA`), except
  `docs/readme/miic_examples_*`, which is CC BY-NC 4.0 as a derivative of MIIC.

### Benchmark
- Fixed-seed splits on Carinthia-S: split A (few-shot segmentation, 1 / 4 / 10 / full shots; split files exist for seeds 0–4, the results use seeds 0–2),
  split B (leave-one-class-out open-world discovery), split C (Poisson noise × contrast degradation of the split-A
  test images); all in `data/splits/`.
- Loading-time preprocessing shared by every arm: 4-px right-border crop, mask threshold 128, reflect padding
  (`data/preprocess.py`, documented in `data/DATASET.md`).
- Segmentation metrics IoU, Dice, BF1@2px, ASSD per class and macro; `fpr_clean` on defect-free images (`eval.py`).

### Model arms
- Classical Sauvola baseline; ResNet-50 + UPerNet (full fine-tuning).
- ViT-B/16 ImageNet, DINOv2 ViT-B/14, DINOv3 ViT-B/16, CLIP ViT-B/16 with a frozen linear head; LoRA (rank 8, rank 16
  ablation) for ImageNet / DINOv2 / DINOv3; full fine-tuning + UPerNet for ImageNet and the in-domain MAE.
- In-domain MAE ViT-B/16 pre-trained on Carinthia, one model per split seed (training images only).
- SAM2.1 Hiera-L: zero-shot, encoder-only fine-tuning, LoRA, and prompt / trainable-part ablations.

### Evaluations
- Open-world discovery with frozen features (NMI, ARI, class-count error), with a row-mean-intensity shortcut baseline.
- MIIC anomaly detection with frozen patch features and kNN scoring (image / pixel AUROC), with a train/test
  duplicate audit and clean / clean-strict / original protocols; SAM2.1 Hiera-L neck features as a sixth backbone and
  a token-density control (every backbone at a 64 × 64 token grid, clean protocol).
- Noise robustness: Dice against measured SNR9 (CNR, primary) and SNR4 (supplementary figure), minimum credible SNR with an
  image-level bootstrap CI; NIST mds2-3838 v1.2.2 sets 1-6 as a reference scale (set 4 included from v1.2, whose
  mask file was corrected; the set 4 metrics table is unchanged in v1.2 and only approximately reproduced with the
  v1.2 mask, so set-4 SNR rows are flagged approximate and the figure ticks use sets 1, 2, 3, 5, 6).
- Diagnostics: Grad-CAM border-shortcut check, border occlusion, CLIP right-edge false alarms.

### Results and tooling
- One CSV row per run in `results/raw_csv/`. `results/make_tables.py` and `results/make_leaderboard.py` rebuild
  every table from these rows (95% CIs, CI-overlap marking).
- Documentation: a short home page (`README.md`) and eleven pages in `docs/` (models and terms, one page per
  question, benchmark design, installation, data and licences, limitations), each with links to home, previous and next page.
- Run drivers `scripts/run_*.sh` (resumable, stop file), weight fetch / verification scripts, unit tests.
