[Home](../README.md)

# Leaderboard

_Full tables, per-class columns and supplementary tables: [results/tables.md](tables.md)._

How to read these tables (± values, ★, ↓): [models and terms](../docs/02_models_and_terms.md#how-to-read-the-tables).

### Table 1. Outlining defects from few labelled images

Carinthia-S, split A, 14 setups, 3 repeats.

**Table 1a. IoU at each number of labelled images per class**

| setup | 1 image per class | 4 | 10 | all labels |
|---|---|---|---|---|
| Sauvola (classical, no training) | – | – | – | 0.415 ± 0.020 |
| ResNet-50 + UPerNet, full fine-tuning | – | – | – | ★ 0.867 ± 0.025 |
| SAM2, zero-shot | – | – | – | 0.471 ± 0.072 |
| SAM2, encoder fine-tuning | ★ 0.818 ± 0.032 | ★ 0.855 ± 0.033 | ★ 0.871 ± 0.018 | ★ 0.888 ± 0.025 |
| SAM2, LoRA | ★ 0.819 ± 0.064 | ★ 0.867 ± 0.032 | ★ 0.870 ± 0.034 | ★ 0.884 ± 0.028 |
| ViT (ImageNet), linear head | ★ 0.604 ± 0.182 | 0.694 ± 0.044 | 0.735 ± 0.024 | 0.757 ± 0.023 |
| ViT (ImageNet), LoRA | 0.669 ± 0.045 | 0.764 ± 0.038 | 0.784 ± 0.035 | ★ 0.852 ± 0.019 |
| ViT (ImageNet), full fine-tuning | ★ 0.746 ± 0.109 | 0.816 ± 0.014 | ★ 0.835 ± 0.033 | ★ 0.869 ± 0.023 |
| DINOv2, linear head | ★ 0.696 ± 0.138 | 0.755 ± 0.024 | 0.770 ± 0.023 | 0.782 ± 0.069 |
| DINOv2, LoRA | ★ 0.746 ± 0.157 | ★ 0.814 ± 0.050 | 0.823 ± 0.007 | ★ 0.872 ± 0.009 |
| DINOv3, linear head | ★ 0.692 ± 0.175 | 0.754 ± 0.038 | 0.760 ± 0.038 | 0.785 ± 0.046 |
| DINOv3, LoRA | ★ 0.775 ± 0.032 | 0.797 ± 0.018 | 0.802 ± 0.024 | 0.854 ± 0.003 |
| CLIP, linear head | ★ 0.595 ± 0.181 | 0.669 ± 0.042 | 0.686 ± 0.008 | 0.721 ± 0.021 |
| MAE (Carinthia), full fine-tuning | ★ 0.676 ± 0.094 | 0.751 ± 0.032 | 0.786 ± 0.053 | ★ 0.854 ± 0.010 |

**Table 1b. With all labels**

| setup | IoU | Dice | false alarms ↓ |
|---|---|---|---|
| Sauvola (classical, no training) | 0.415 ± 0.020 | 0.543 ± 0.020 | ★ 0.000 ± 0.000 |
| ResNet-50 + UPerNet, full fine-tuning | ★ 0.867 ± 0.025 | ★ 0.916 ± 0.020 | ★ 0.000 ± 0.000 |
| SAM2, zero-shot | 0.471 ± 0.072 | 0.552 ± 0.088 | 1.000 ± 0.000 |
| SAM2, encoder fine-tuning | ★ 0.888 ± 0.025 | ★ 0.930 ± 0.017 | ★ 0.000 ± 0.000 |
| SAM2, LoRA | ★ 0.884 ± 0.028 | ★ 0.927 ± 0.026 | ★ 0.000 ± 0.000 |
| ViT (ImageNet), linear head | 0.757 ± 0.023 | 0.844 ± 0.021 | ★ 0.000 ± 0.000 |
| ViT (ImageNet), LoRA | ★ 0.852 ± 0.019 | ★ 0.905 ± 0.012 | ★ 0.000 ± 0.000 |
| ViT (ImageNet), full fine-tuning | ★ 0.869 ± 0.023 | ★ 0.914 ± 0.018 | ★ 0.000 ± 0.000 |
| DINOv2, linear head | 0.782 ± 0.069 | 0.860 ± 0.052 | ★ 0.000 ± 0.000 |
| DINOv2, LoRA | ★ 0.872 ± 0.009 | ★ 0.920 ± 0.007 | ★ 0.000 ± 0.000 |
| DINOv3, linear head | 0.785 ± 0.046 | 0.855 ± 0.041 | ★ 0.015 ± 0.032 |
| DINOv3, LoRA | 0.854 ± 0.003 | ★ 0.908 ± 0.007 | ★ 0.000 ± 0.000 |
| CLIP, linear head | 0.721 ± 0.021 | 0.816 ± 0.014 | 0.119 ± 0.115 |
| MAE (Carinthia), full fine-tuning | ★ 0.854 ± 0.010 | ★ 0.906 ± 0.008 | ★ 0.000 ± 0.000 |

- IoU and Dice are averaged over defect classes 1, 3 and 4 on the test images of split A.
- "–" means the setup was not run at that amount of labels. Sauvola and SAM2 zero-shot use no training labels, so their single result is under all labels. ResNet-50 + UPerNet was trained with all labels only.
- With 1, 4 and 10 images the model is scored as it is at the end of training. With all labels it is scored at the training step that did best on the validation images (images kept apart from training and from the test, used only to pick that step).
- A false alarm is a defect-free (class 6) test image on which the model marks at least one pixel.
- CLIP's false alarms at 1, 4 and 10 images sit at the right edge of the image ([results/tables.md](tables.md)).

### Table 2. Noise robustness

Split C: the split-A test images with Poisson noise and reduced contrast added, the 12 trained setups with all labels, 3 repeats.

SNR9 is a contrast-to-noise ratio, (mean of the defect area − mean of the background) / standard deviation of the background: a larger value means a cleaner image. The **minimum credible SNR9** of a setup is the SNR9 at which its Dice falls to 90 % of its **own** clean Dice, so a lower value means the setup tolerates more noise. Always read it next to the clean Dice.

The columns "minimum credible SNR9" and "Dice on clean images" give the average ± the 95% interval over the 3 repeats, and ★ follows that interval, as in every other table. The column "for reference" carries no ★. It is the 95% interval from resampling the test images 1,000 times (bootstrap) with the trained models fixed, so it does not include the differences between training runs and is narrower.

| setup (all labels) | minimum credible SNR9 ↓ | for reference: 95% interval from resampling the test images | Dice on clean images |
|---|---|---|---|
| DINOv3, linear head | ★ 0.703 ± 0.062 | [0.681, 0.766] | 0.855 ± 0.041 |
| DINOv2, linear head | ★ 0.796 ± 0.066 | [0.748, 0.832] | 0.860 ± 0.052 |
| DINOv3, LoRA | ★ 0.823 ± 0.147 | [0.784, 0.868] | ★ 0.908 ± 0.007 |
| SAM2, LoRA | 0.876 ± 0.108 | [0.826, 0.907] | ★ 0.927 ± 0.026 |
| ViT (ImageNet), LoRA | 0.881 ± 0.056 | [0.848, 0.912] | ★ 0.905 ± 0.012 |
| DINOv2, LoRA | 0.893 ± 0.038 | [0.848, 0.919] | ★ 0.920 ± 0.007 |
| SAM2, encoder fine-tuning | 0.896 ± 0.038 | [0.856, 0.921] | ★ 0.930 ± 0.017 |
| ViT (ImageNet), linear head | 0.901 ± 0.026 | [0.881, 0.927] | 0.844 ± 0.021 |
| ViT (ImageNet), full fine-tuning | 0.922 ± 0.042 | [0.897, 0.945] | ★ 0.914 ± 0.018 |
| MAE (Carinthia), full fine-tuning | 0.922 ± 0.042 | [0.897, 0.947] | ★ 0.906 ± 0.008 |
| CLIP, linear head | 0.928 ± 0.031 | [0.900, 0.954] | 0.816 ± 0.014 |
| ResNet-50 + UPerNet, full fine-tuning | above the tested range in 1 of 3 repeats (already below 90 % at the mildest noise level); 0.933, 0.943 in the others | – | ★ 0.916 ± 0.020 |

3 setups are comparable at tolerating the most noise. Of these, DINOv3 with LoRA is also comparable to the best on clean images.

SNR4 is an extra measure, shown only in a separate figure ([results/figures/dice_vs_snr4.png](figures/dice_vs_snr4.png)), because it does not always go down when the contrast is reduced. Figure: [results/figures/dice_vs_snr.png](figures/dice_vs_snr.png).

### Table 3. Grouping without labels

Split B, k-means with the true number of classes, no training.

| model (no training) | NMI, all 4,590 images | NMI, balanced subset (≤ 100 per class) |
|---|---|---|
| ViT (ImageNet) | ★ 0.473 ± 0.001 | ★ 0.760 ± 0.033 |
| DINOv2 | 0.389 ± 0.001 | ★ 0.757 ± 0.029 |
| DINOv3 | 0.390 ± 0.000 | ★ 0.716 ± 0.021 |
| CLIP | 0.383 ± 0.001 | ★ 0.746 ± 0.067 |
| MAE (Carinthia) | 0.337 ± 0.000 | 0.543 ± 0.034 |
| row-mean brightness (no model) | 0.125 ± 0.000 | 0.391 ± 0.044 |

The intervals reflect the random start of k-means only. Row-mean brightness is the lower reference. SAM2 was not run in this experiment. 4,590 = the 4,591 Carinthia images minus one class-6 image with an inconsistent mask, excluded from every split ([data/annotation_anomalies.csv](../data/annotation_anomalies.csv)).

### Table 4. Spotting abnormal images on MIIC

1,272 normal and 116 abnormal test images. The reference set holds 2,000 normal training images and no test image (the "clean" protocol, [data/DATASET.md](../data/DATASET.md#miic)). Each test square is compared with its nearest reference square.

| model (no training) | image AUROC | pixel AUROC |
|---|---|---|
| SAM2 | ★ 0.966 ± 0.004 | ★ 1.000 ± 0.000 |
| DINOv2 | ★ 0.958 ± 0.008 | 0.999 ± 0.000 |
| MAE (Carinthia) | 0.940 ± 0.012 | 0.995 ± 0.000 |
| ViT (ImageNet) | 0.932 ± 0.020 | 0.996 ± 0.001 |
| DINOv3 | 0.926 ± 0.007 | 0.997 ± 0.001 |
| CLIP | 0.857 ± 0.007 | 0.996 ± 0.000 |

Pixel AUROC asks the same question for single pixels: how well the map separates abnormal pixels from normal ones, from 0.5 (guessing) to 1 (perfect). It is near its ceiling for every model.

With the training folder as distributed, which contains the test images, the same method gives: SAM2 0.886 ± 0.066, DINOv2 0.875 ± 0.088, MAE (Carinthia) 0.862 ± 0.080, ViT (ImageNet) 0.848 ± 0.050, DINOv3 0.844 ± 0.062, CLIP 0.778 ± 0.074. Every model has a lower average, and the repeats vary more. The intervals do not overlap for SAM2, ViT (ImageNet) and DINOv3; for DINOv2, MAE (Carinthia) and CLIP they overlap.

For context, Barusco et al. [1] (Table 3, same division into normal training and test images) report image AUROC 0.990 for CFA, 0.933 for PatchCore and 0.849 for PaDiM, printed there as percent. These are methods built for anomaly detection and trained on the normal images, and half of their test set also serves as validation. The best of them is higher than every value above.

#### Table 4b. The same 64×64 grid for every model

| model (no training) | its own grid | image AUROC, own grid | image AUROC, 64×64 grid |
|---|---|---|---|
| SAM2 | 64×64 | ★ 0.966 ± 0.004 | ★ 0.966 ± 0.004 |
| DINOv2 | 37×37 | ★ 0.958 ± 0.008 | ★ 0.959 ± 0.007 |
| MAE (Carinthia) | 32×32 | 0.940 ± 0.012 | 0.937 ± 0.001 |
| DINOv3 | 32×32 | 0.926 ± 0.007 | 0.913 ± 0.003 |
| ViT (ImageNet) | 32×32 | 0.932 ± 0.020 | 0.868 ± 0.003 |
| CLIP | 32×32 | 0.857 ± 0.007 | 0.806 ± 0.017 |

SAM2 enlarges each 512 × 512-pixel image to 1024 × 1024 pixels and describes it as a 64×64 grid of squares, one square per 16 × 16 pixels. In Table 4 the ViT-B models see a 32×32 grid (DINOv2 37×37). Here their input is enlarged to 1024 × 1024 pixels (DINOv2: 896 × 896), so every model has a 64×64 grid. The reference set and the scoring are unchanged.

### Published reference numbers

These come from different data, splits and protocols, so they cannot be compared directly with this benchmark. Values are quoted as printed in each paper: some use a 0–1 scale (IoU 0.884), others percent (IoU 89.6).

| source | ref | setting | reported |
|---|---|---|---|
| SAMSEM | [19] | IC metal-line SEM, SAM2 fine-tuned on 7 ICs | error rate as low as 0.72 % on images of the same ICs and as low as 5.53 % on 7 unseen ICs |
| SegSEM | [20] | SAM2, encoder-only fine-tune, 60 production SEM images | IoU 0.884, F1 0.941 |
| LithoSeg | [21] | lithography SEM, "Extreme" test split | IoU 89.6 |
| IC-DefectNCD | [22] | IC SEM anomaly detection, BEOL stage, 1 / 4 / all training images (k-shot) | image AUROC 92.7 / 95.3 / 97.6 |
| AOI-SSL | [23] | optical inspection of wire bonds; in-domain MAE (FasterViT-0 + UPerNet) vs ImageNet-supervised ResNet18 + U-Net++ | mIoU 60.3 vs 52.4 |
| Krishnamoorthy et al. | [24] | Carinthia, grouping without labels into 6 groups | NMI 0.203 (self-supervised); texture baselines 0.21–0.29 |
| Barusco et al. | [1] | MIIC anomaly detection | image AUROC CFA 99.0, PatchCore 93.3, PaDiM 84.9 |

Reference numbers follow the reference list on the [data and licences page](../docs/11_data_and_licences.md#references):

[1] M. Barusco, F. Borsatti, Y. Ben Khalifa, D. Dalle Pezze, and G. A. Susto, "Evaluating modern visual anomaly detection approaches in semiconductor manufacturing: A comparative study," arXiv:2505.07576, 2025.<br>
[19] C. Gehrmann *et al.*, "SAMSEM – A generic and scalable approach for IC metal line segmentation," *IACR Trans. Cryptogr. Hardw. Embed. Syst.*, vol. 2026, no. 3, pp. 122–146, 2026, doi: 10.46586/tches.v2026.i3.122-146.<br>
[20] D. Chen *et al.*, "SegSEM: Enabling and enhancing SAM2 for SEM contour extraction," arXiv:2602.20471, 2026.<br>
[21] X. He, B. Zhao, B. Li, S. Lyu, J. Shen, and Y. Lu, "LithoSeg: A coarse-to-fine framework for high-precision lithography segmentation," arXiv:2511.12005, 2025.<br>
[22] B. Zhao, X. Wang, S. Lyu, and Y. Lu, "Image-intrinsic priors for integrated circuit defect detection and novel class discovery via self-supervised learning," arXiv:2511.03120, 2025.<br>
[23] J. Figueira *et al.*, "AOI-SSL: Self-supervised framework for efficient segmentation of wire-bonded semiconductors in optical inspection," arXiv:2605.12430, 2026 (listed on arXiv as to appear in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops*, 2026).<br>
[24] U. Krishnamoorthy, C. K. Chan, C. Sonawane, A. Vedpathak, S. Singh, and D. Varsheny, "Self-supervised multi-resolution learning for label-agnostic morphology representation and clustering of semiconductor thin-film SEM defects," *Sci. Rep.*, vol. 16, no. 1, Art. no. 17881, 2026, doi: 10.1038/s41598-026-46947-3.
