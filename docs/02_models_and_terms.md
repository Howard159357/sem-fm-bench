[Home](../README.md) · [3 · Q1 · Labelled images →](03_q1_labelled_images.md)

# 2 · The models and terms in plain words

A **foundation model** is a large image model that a company or a research group has already trained on millions of
pictures. It can be reused for a new job, such as finding wafer defects, with little or no extra training. I compared
five of them. A sixth model of the same kind was pre-trained in this benchmark on SEM images only, and two simpler
methods serve as a yardstick.

## Models at a glance

| model | made by | how it learned before it came here | in one sentence |
|---|---|---|---|
| **SAM2** (version 2.1, size Hiera-L) | Meta AI, 2024 (Ravi et al.) | from about 11 million images and about 50,000 videos in which the outlines of objects had been marked (many with a model's help) | a general-purpose "outline anything" model: it draws the outline of objects in a picture |
| **DINOv2** (size ViT-B/14) | Meta AI, 2023 (Oquab et al.) | from 142 million photos with no labels, by learning that different crops of the same photo show the same thing | a general image model that learned what pictures contain without being told |
| **DINOv3** (size ViT-B/16) | Meta AI, 2025 (Siméoni et al.) | the same way as DINOv2, from about 1.7 billion photos, then shrunk from a much larger model | the newer, larger-scale successor of DINOv2 |
| **CLIP** (size ViT-B/16) | OpenAI, 2021 (Radford et al.) | from 400 million photos with their captions from the internet, by learning which caption belongs to which photo | an image model that learned from pictures paired with text |
| **ViT (ImageNet)** (size ViT-B/16) | Google Research, 2020 (Dosovitskiy et al.) | from about 14 million photos sorted by hand into about 21,000 named categories (ImageNet-21k), then 1,000 (ImageNet-1k) | the classic "vision transformer", trained the traditional way with labelled photos |
| **MAE (Carinthia)** (size ViT-B/16) | trained in this benchmark; method by Meta AI, 2021 (He et al.) | from the SEM training images of this benchmark only, starting from nothing: three quarters of each image are hidden and the model learns to fill them in | the same kind of model as ViT, but it has only ever seen SEM images |
| **ResNet-50 + UPerNet** (baseline) | Microsoft Research, 2015 (He et al.); UPerNet by Xiao et al., 2018 | ResNet-50 from 1.3 million photos sorted by hand into 1,000 categories (ImageNet-1k); UPerNet adds the part that draws the defect outline | an older, smaller network of the kind used before foundation models; not a foundation model |
| **Sauvola** (baseline) | Sauvola and Pietikäinen, 2000 | does not learn: it marks pixels whose brightness differs clearly from their neighbourhood; a few settings are chosen on validation images | a classical image-processing rule with no training at all |

Every page, table and figure uses the short names in the first column. "ViT-B", "Hiera-L" and similar names give
the size of a model's design (B = base, L = large). The number after the slash, as in ViT-B/16 or ViT-B/14, is the side
of the small squares the model cuts an image into, in pixels (16 × 16 or 14 × 14). Full references are in
the [References](11_data_and_licences.md#references) list (numbers 2–6 and 13–16) and the exact weight files in
[Third-party model weights](11_data_and_licences.md#third-party-model-weights).

## Data at a glance

- **Carinthia**: 4,591 grey SEM images of defects on one wafer layer, sorted into six numbered classes.
- **Carinthia-S**: the same images, each with an expert's outline of the defect. This is the main dataset here.
- **MIIC**: SEM images of integrated-circuit layouts, normal and abnormal, used only for spotting abnormal images.
- **NIST detection-limit sets**: simulated SEM images with known noise, used only as a reference scale for noise.

More on each dataset is on the [benchmark design page](09_benchmark_design.md#data) and the
[data and licences page](11_data_and_licences.md).

## Ways of adapting a model

A model trained on photos has to be fitted to wafer defects. I tried five ways, from no training at all to training
everything. One model with one way of fitting it is called a **setup**. Tables write a setup as "SAM2, LoRA", and
sentences as "SAM2 with LoRA" or "the DINOv2 linear head". The code calls a setup an **arm**.

| way of fitting | what is trained | in plain words |
|---|---|---|
| **zero-shot** | nothing | the model is used exactly as it comes, like asking an expert from another field to look at a wafer on day one |
| **linear head** | one small output layer; the model itself stays fixed | the model keeps what it knows and only learns how to name what it sees, like teaching that expert this job's vocabulary |
| **LoRA** | small add-on parts placed inside the fixed model | a few small adjustable parts are clipped onto the model and only these are trained, so the original stays intact |
| **encoder fine-tuning** | the part of the model that reads the image (SAM2 only) | the "eyes" of the model are retrained on wafer images; the rest stays as it was |
| **full fine-tuning** | everything | the whole model is retrained on wafer images; this needs the most computing power |

The amount of training data is given as the number of **labelled images per defect class**: 1, 4 or 10 images per
class that an expert has outlined, or all of them. The code calls this **k-shot** and "full".

## How to read the tables

Every experiment was repeated 3 times. Each repeat divides the images differently into training, validation and test
images. The pages number them repeat 1 to 3; the code and the file names call them split seeds 0 to 2.

A cell such as 0.818 ± 0.032 gives the average of the 3 repeats and how far it could plausibly be off. The second
number is the margin. The 95% confidence interval runs from the average minus the margin to the average plus it
(computed with Student's t, the usual method when there are only a few repeats).

★ marks the best value in a column and every value whose interval overlaps it. Starred values are comparable: the
difference between them may be chance. A value without ★ is worse than the best. One column can carry several ★.

↓ in a column header means lower is better.

One table uses a different interval, and its note says so: the grouping scores on the
[question 5 page](07_q5_grouping_without_labels.md#numbers) reflect the random start of the grouping method only.
The table on the [question 4 page](06_q4_image_noise.md#numbers) lists a second interval for reference.

## Terms

| term | meaning |
|---|---|
| SEM | scanning electron microscope: a microscope that scans a surface with a beam of electrons instead of light; all images here are grey SEM images of wafer defects |
| foundation model, backbone | a large image model trained beforehand on other pictures (see [Models at a glance](#models-at-a-glance)); the backbone is the part that turns an image into numbers ("features") that describe it |
| adaptation | how a model is fitted to this job; the five ways are in [Ways of adapting a model](#ways-of-adapting-a-model) |
| setup, arm | one combination that is compared: one model with one way of fitting it, written "SAM2, LoRA" in tables and "SAM2 with LoRA" in sentences; the code says "arm" |
| pre-training | the training a model gets before this job, on other images; MAE (Carinthia) was pre-trained here on the SEM images, without labels |
| outline, mask, segmentation | the expert's outline of a defect is stored as a mask: an image in which the defect pixels are white and the rest black; drawing such an outline is called segmentation, and the question pages call it outlining |
| validation images | images kept apart from training and from the test, used only to pick the training step |
| frozen | the model's own weights are not changed: it is used with no training, or only a linear head on top of it is trained |
| k-shot, full | the code's words for the number of labelled training images per defect class: 1, 4 or 10; "full" uses every training image |
| repeat, split seed | one repeat of an experiment; each repeat divides the images differently into training, validation and test images; the pages number them 1–3, the code and file names use split seeds 0–2 |
| mean ± 95% CI, comparable | the average over the 3 repeats and how far it could plausibly be off (the 95% confidence interval); two results whose intervals overlap are called "comparable", because the difference may be chance |
| IoU, Dice | how well the model's outline of a defect matches the expert's, from 0 (no overlap) to 1 (perfect). IoU, short for intersection over union, is the area that both the model and the expert marked, divided by the area that either of them marked; it is computed for each test image and averaged over the test images of each defect class, then over the classes (see macro). Both measure the same thing, Dice gives a somewhat higher number than IoU for the same outline |
| BF1@2px, ASSD | how closely the edge of the predicted outline follows the expert's edge: BF1@2px is the share of edge points that lie within 2 pixels of the other edge (higher is better), ASSD the average distance between the two edges in pixels (lower is better) |
| macro | the average over defect classes 1, 3 and 4, so that the very large class 3 does not drown out the others |
| `fpr_clean`, false-alarm rate | the share of defect-free images on which the model marks a defect anyway (lower is better) |
| anomaly detection, AUROC | finding abnormal images after seeing only normal ones; image AUROC scores how well a model's score tells normal from abnormal images, from 0.5 (guessing) to 1 (perfect); pixel AUROC asks the same for single pixels |
| grouping without labels, NMI, ARI | sorting images into groups automatically, without labels (in the literature: clustering); NMI and ARI are two scores of how well the groups match the true defect classes, up to 1 (perfect) |
| patch, token grid | models of the ViT kind cut an image into a grid of small squares (patches) and describe each one; a finer grid sees smaller details |
| Poisson noise, λ | the grainy noise of a fast SEM scan, simulated here; λ is the number of electrons per pixel, so a **smaller** λ means a **noisier** image, λ = ∞ is the original image |
| SNR9 | how clearly the defect stands out from the noise in an image: (mean brightness of the defect − mean brightness of the background) / the noise of the background (its standard deviation); larger means cleaner. The name comes from the NIST detection-limit study, where it is the ninth of its signal-to-noise measures; because it uses the difference in brightness, it is strictly a contrast-to-noise ratio |
| split A / B / C | the fixed ways the data are divided: A for outlining defects from few labels, B for grouping defects without labels (all classes, and runs with one class left out), C for the noise test (split-A test images with added noise) |

---

[Home](../README.md) · [3 · Q1 · Labelled images →](03_q1_labelled_images.md)
