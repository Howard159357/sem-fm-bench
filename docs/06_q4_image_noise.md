[Home](../README.md) · [← 5 · Q3 · False alarms](05_q3_false_alarms.md) · [7 · Q5 · Grouping without labels →](07_q5_grouping_without_labels.md)

# 6 · Question 4: How much image noise can the models take?

It depends on the setup. The ones that tolerate the most noise are mostly less accurate on clean images, with one
exception.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/noise_tradeoff_dark.png">
  <img alt="Scatter plot of clean Dice against minimum credible SNR9 for eleven setups trained with all labels. The DINOv3 and DINOv2 linear heads are furthest left (most noise-tolerant) but lower in clean Dice; the fine-tuned SAM2, DINOv2, DINOv3 and ViT (ImageNet) setups are highest in clean Dice but further right." src="readme/noise_tradeoff_light.png" width="100%">
</picture>
<sub>One point per setup trained with all labels. Minimum credible SNR9 (explained below): the noise level at which Dice falls to 90 % of its clean value; lower = tolerates more noise. Left = tolerates more noise, up = more accurate on clean images. Both bars are 95% confidence intervals over the 3 repeats, the same as in Table 2. ResNet-50 + UPerNet is not shown: in one of the three repeats its Dice is already below 90 % of its clean value at the mildest noise level tested.</sub>

## How I tested it

A faster SEM scan collects fewer electrons per pixel, so the image is noisier. The noise a model tolerates limits how
fast the tool can scan.

I degraded the test images in software, with Poisson noise (eight levels, set by λ, the number of electrons per pixel;
a smaller λ means more noise) and reduced contrast (five levels). Poisson noise is the grainy noise of a fast scan. Every setup trained with all labels was then evaluated without retraining.
The strip shows what five of the noise levels look like.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/noise_strip_dark.png">
  <img alt="One class-4 test image at five noise levels, from the original image to the strongest noise (λ = 7). Top row: the input with the expert outline. Middle row: SAM2 with encoder fine-tuning keeps the defect outline at every level. Bottom row: MAE (Carinthia) with full fine-tuning is correct down to λ = 60 and marks almost the whole image at λ = 15 and 7." src="readme/noise_strip_light.png" width="100%">
</picture>
<sub>One class-4 test image at five noise levels, at full contrast. Top row: the input with the expert outline. Middle row: SAM2 with encoder fine-tuning. Bottom row: MAE (Carinthia) with full fine-tuning. SNR9 and Dice in each tile are for this image. Images: Carinthia-S, Kofler &amp; Hasić, CC BY 4.0.</sub>

I measure the noise on the degraded image itself. The measure is SNR9. It says how clearly the defect stands out from
the noise, and larger means cleaner. The name comes from the NIST detection-limit study [12], where it is the ninth of
its signal-to-noise measures, so the results sit on the same scale as that study. Because it compares the difference
in brightness between defect and background with the noise, it is strictly a contrast-to-noise ratio.

The accuracy score here is [Dice](02_models_and_terms.md#terms), which measures the same overlap as IoU. In the curves below, noise
increases towards the left.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/noise_curve_dark.png">
  <img alt="Dice against measured SNR9 under increasing Poisson noise at full contrast. The DINOv2 and DINOv3 linear heads lose little relative to their clean Dice; the fine-tuned SAM2, DINOv2 and DINOv3 setups stay highest in absolute Dice; ResNet-50 + UPerNet drops sharply below SNR9 0.9." src="readme/noise_curve_light.png" width="100%">
</picture>
<sub>Full contrast. Each point is one noise level, from the original image on the right to the strongest noise on the left. The x-axis is the median SNR9 over the images with defects. Setups trained with all labels. Line: average of the 3 repeats. Band: 95% confidence interval; a wide band means the repeats disagree.</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="readme/anim_noise_dark.gif">
  <img alt="Animation: one class-4 test image under Poisson noise, from the original image to λ = 7. SAM2 with encoder fine-tuning keeps the defect outline, while MAE (Carinthia) with full fine-tuning marks the whole image at λ = 7; a side chart marks the current noise level on the test-set Dice curves of both setups." src="readme/anim_noise_light.gif" width="100%">
</picture>
<sub>The same class-4 test image under increasing noise. The two setups are the one with the highest Dice on clean images and the one with the lowest Dice at the strongest noise, ResNet-50 excluded. Images: Carinthia-S, Kofler &amp; Hasić, CC BY 4.0.</sub>

One number sums up each curve. The **minimum credible SNR9** is the noise level at which a setup's Dice has fallen to
90 % of its own clean Dice. A lower value means the setup tolerates more noise. The figure at the top of this page
plots it against the clean Dice.

## Numbers

<!-- TABLES:BEGIN -->
_Full tables, per-class columns and supplementary tables: [results/tables.md](../results/tables.md)._

How to read these tables (± values, ★, ↓): [models and terms](02_models_and_terms.md#how-to-read-the-tables).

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

SNR4 is an extra measure, shown only in a separate figure ([results/figures/dice_vs_snr4.png](../results/figures/dice_vs_snr4.png)), because it does not always go down when the contrast is reduced. Figure: [results/figures/dice_vs_snr.png](../results/figures/dice_vs_snr.png).

<!-- TABLES:END -->

## What to watch for

Three setups are comparable at tolerating the most noise: the DINOv3 and DINOv2 linear heads, and DINOv3 with LoRA.

On clean images the two linear heads are less accurate than the best setup. DINOv3 with LoRA is the exception. It
is in the best group on both counts.

The setup with the highest average Dice on clean images is not among the most noise-tolerant ones. Which model to choose depends on
how noisy your scans are.

ResNet-50 is comparable to the best on clean images. Under noise, in one of the three repeats it was already below
the 90 % mark at the mildest level I tested; in the other two its value was 0.933 and 0.943.

Stars and the word comparable follow the interval over the 3 repeats, as on every other page. The table also lists
an interval from resampling the test images. It is narrower, because it leaves out the differences between training
runs.

Two cautions. The noise is simulated, so these are not real fast-scan images. And a comparison on clean images
alone would hide all of this.

---

[Home](../README.md) · [← 5 · Q3 · False alarms](05_q3_false_alarms.md) · [7 · Q5 · Grouping without labels →](07_q5_grouping_without_labels.md)
