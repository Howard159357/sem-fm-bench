# Data notes

## Carinthia v2 (Zenodo 10715190, CC BY 4.0)  (`$SEMI_AI_DATASETS/carinthia`)

- files: 4593 - by extension: .jpg: 4591, .html: 1, .csv: 1
- images (non-mask): 4591; mask-like images: 0; metadata files: 2

### Metadata files
- `carinthia_dataset.html` - 2.6 MB

### Notes from carinthia_dataset.html + carinthia.csv
- Authors: Kofler, Strauss, Zernig (KAI GmbH); Lazaro Garcia, Boxleitner, Mayr, Dicillia-Kovatsch, Dohr (Infineon). Published 2024-02-27, CC BY 4.0. Funding AIMS5.0 (Chips JU 101112089).
- Content: SEM images of defects on ONE production layer of unstructured wafers; defects usually centred.
- Label file `data/carinthia.csv` is **semicolon-separated**: `image_path;file_name;label` (4,591 rows, no duplicate file names, all files present). Image id = file stem (32-hex hash).
- Classes are numeric 1-6 (no names given). Counts (extremely imbalanced; most images are class 3):

| label | n | share | note |
|---|---|---|---|
| 1 | 55 | 1.2% | |
| 2 | 8 | 0.2% | all 8 shown in the html figure |
| 3 | 4008 | 87.3% | majority class |
| 4 | 289 | 6.3% | |
| 5 | 4 | 0.1% | all 4 shown in the html figure |
| 6 | 227 | 4.9% | **no defect visible** (tool mis-alignment images of the area next to the defect) |

- Right-edge dark border, measured on all 4,591 images with `data/preprocess.black_right_columns` (threshold 16; the border is ~5 grey after JPEG, never exactly 0): classes 1-5 -> 3 px (one class-1 image: 2 px), class 6 -> 2 px. Class-correlated -> trivial shortcut. **Rule: every image and mask is cropped by 4 px on the right at load time (`data/preprocess.load_image/load_mask`, 480x480 -> 476x480); MIIC is not cropped.** The same rule holds for the Carinthia-S masks (checked below). Some images show a square framing artefact below the defect (electron-induced during alignment).
- Top/bottom dark rows in class 6 (measured on all 4,591 images, z = (row mean - mean of rows 20..-20) / std of rows 20..-20, class mean): class 6 (n=227) rows 0/1/2/3 = -6.22/-1.92/-1.87/-1.55, rows -4/-3/-2/-1 = +1.26/+1.23/+1.24/-2.46; 94% of class-6 images have row 0 below -3 and 78% have the last row below -1.5; **no image of classes 1-5 does** (their edge rows stay within -0.8..+0.9). Class-correlated, like the right-edge border -> a shortcut for anything that sees the whole image. Class 6 also has a top-dark/bottom-bright brightness gradient that a row crop does not remove. **Rule: segmentation is unchanged (edge rows are ~1% of the image); open-world clustering crops 3 rows at the top and bottom before feature extraction; the remaining gradient is a known limitation.** The 1-shot sampling-seed-1 false-alarm stripes (SAM2; also ImageNet ViT full fine-tuning) lie on these rows and are CAUSED by the border content: replacing the 8-px border band with a mirror of the adjacent interior removes them completely (fpr_clean 1.00 -> 0.00, scripts/border_occlusion_check.py).
- Metric conventions: class 6 excluded from IoU/Dice/BF1/ASSD and reported as image-level `fpr_clean`; main-table macro = classes 1, 3, 4; `macro_all` = classes 1-5 (supplementary columns in results/tables.md); per-class rows list every class with test n.
- Consequences for the benchmark: leave-one-class-out (split B, >=100 images) is possible only for classes 3, 4, 6 (3 rounds, not 6). k=10 shots are impossible for classes 2 (8 images -> ~6 train) and 5 (4 -> 3 train): `make_splits` records them under `short_classes`. Class 6 images have no defect, so their Carinthia-S masks are empty (226 of 227, see below) -> the empty-GT convention in eval.py matters.

## Carinthia-S (Zenodo 16895427, CC BY 4.0)  (`$SEMI_AI_DATASETS/carinthia-s`)

- files: 9184 - by extension: .jpg: 4591, .png: 4591, .html: 1, .csv: 1
- images (non-mask): 4591; mask-like images: 4591; metadata files: 2

### Metadata files
- `carinthia-s_dataset.html` - 2.1 MB

### Notes from carinthia-s_dataset.html + full scan of all 4,591 masks
- Authors: Kofler (KAI GmbH), Hasic (Univ. Sarajevo). Published 2025-08-20, CC BY 4.0. Same 4,591 images as Carinthia v2 (sampled 184/184 byte-identical), same labels and counts, plus one expert-validated binary mask per image.
- Label file `data/carinthia-s.csv` (semicolon-separated): `image_path;mask_path;filename;label`; `images/<id>.jpg` <-> `masks/<id>.png`, id = 32-hex filename. Index for this repo: `data/index_carinthia_s.csv` (image, cls, image_path, mask).
- Masks: PNG 480x480 uint8, 4,587 mode L + 2 RGB + 2 RGBA (all class 6, empty; `load_mask` takes the max over RGB channels). Foreground = 255, background = 0. 395 masks carry anti-aliased intermediate values (151,451 px = 0.014% of all pixels; `>0` vs `>=128` changes total foreground by 0.27%). **Rule: foreground = value >= 128** (`preprocess.MASK_THR`; brush covered more than half, i.e. a coverage-based ground truth; `>0` would dilate every edge and hurt BF1@2px).
- Foreground fraction per class (median / mean %): 1: 8.2/11.3, 2: 2.1/2.1, 3: 1.7/2.0, 4: 7.4/11.5, 5: 2.7/3.3, 6: 0.0/0.2. Mostly one connected component (sampled: 1 comp 149/184, 2-4 comps 23, >=5 comps 2).
- Class 6 (no visible defect): with the >=128 rule **226 of 227 masks are empty**. (Two RGBA masks have alpha 255 but all-zero RGB, so they count as empty.) **Annotation anomaly (audit log `data/annotation_anomalies.csv`)**: `8b782473c99742e394df74b430412232` (class 6) has 50 foreground px in 3 blobs at rows 269-276 / cols 203-218 (0.02% of the image; image intensity there ~99 = background level, nothing visible). This image is excluded from every split (train/val/test of A, B, C, k-shot); fpr_clean uses the remaining 226 class-6 images. Dataset used by the benchmark: **4,590 images**.
- Padding back to a multiple of 16 for ViT/SAM2 backbones (476 -> 480) uses reflect padding (`preprocess.pad_to_multiple`), never zeros; predictions are cropped back before metrics.
- Right-edge border: same as Carinthia v2 (3 px classes 1-5, 2 px class 6). The 4-px crop removes 18,361 foreground pixels = 0.067% of all foreground (391 masks touched; 9 tiny masks of ~200 px lose 11 px each - annotation touching the border column).


## NIST Detection Limits for SEM Image Segmentation (mds2-3838 v1.2.2)  (`$SEMI_AI_DATASETS/nist-detection-limits`)

Source: Bajcsy, Sathe, Vladar (2025), doi 10.18434/mds2-3838, NIST public-domain / licensing statement. `data/download.sh nist` fetches intensity_sets.zip, mask_sets.zip, metrics_sets.zip and README.txt (sha256-checked; AImodel_sets.zip is not fetched). Images are ARTIMAGEN simulations (Cizmar, Vladar, Postek 2009).

### Intensity sets

| set | images | size / format | noise levels | contrast levels |
|---|---|---|---|---|
| set1 | 567 | 512x512 uint8 (L) | 27 | 21 |
| set2 | 567 | 512x512 uint8 (L) | 27 | 21 |
| set3 | 567 | 512x512 uint8 (L) | 27 | 21 |
| set4 | 567 | 512x512 uint8 (L) | 27 | 21 |
| set5 | 567 | 512x512 uint8 (L) | 27 | 21 |
| set6 | 567 | 512x512 uint8 (L) | 27 | 21 |

All sets share one grid: noise in {7, 9, 11, 13, 16, 19, 23, 28, 34, 41, 49, 59, 71, 85, 102, 123, 147, 177, 212, 255, 306, 368, 441, 529, 635, 763, 915} (27 levels) x contrast in {1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 19, 23, 27, 33, 40, 48, 57, 69, 83, 100} % (21 levels) = 567 images per set. File name `setN_cex_noise_NNN_contrast_CCC.tiff`.

### Masks (`mask_sets/masks/`: one mask + one noise-free contrast-100 clean image per set)

| set | binary mask | mask>0 fraction | mask>0 polarity (clean image) | clean mask>0 / mask==0 mean | note |
|---|---|---|---|---|---|
| set1 | yes | 0.103 | bright | 252.2 / 89.0 |  |
| set2 | yes | 0.555 | dark | 87.0 / 240.2 |  |
| set3 | yes | 0.427 | dark | 87.0 / 239.1 |  |
| set4 | yes | 0.950 | dark | 83.4 / 252.0 | mask file corrected in v1.2 |
| set5 | yes | 0.239 | bright | 240.0 / 85.7 |  |
| set6 | yes | 0.689 | dark | 84.4 / 239.2 |  |

NIST's metrics CSV defines **Foreground as the brighter class of the noise-free reference image**: that is mask>0 in set1/set5 but mask==0 in set2/set3/set4/set6 (e.g. set2 noise 016 contrast 048: mean(mask>0) = 98.1 while CSV Foreground_mean = 154.36 = mean(mask==0)). The code therefore orients the foreground with `roughbench.snr.orient_foreground` before computing SNR4 / SNR9.

**Set 4 is included from v1.2 of the dataset, whose mask file was corrected** (analyses use set1 to set6). In v1.0.0, `mask_set4_cex_noise_000_contrast_100.tiff` had 73 grey levels and was identical to the clean intensity image; in v1.2.2 it is binary {0, 255} with 95.0 % foreground (checked by `data/inspect_nist.py`; `degrade/nist_reference.py` checks its SHA-256). The set 4 metrics table is unchanged in v1.2 (`metrics_sets.zip` has the same SHA-256 as in v1.0.0) and is only approximately reproduced with the v1.2 mask: over the 567 set-4 images, the median relative difference to NIST's table is 8.5 % for the foreground mean, 8.2 % for the background mean, 1.7 % / 2.2 % for the foreground / background variance, 9.4 % for SNR4 and 197 % for SNR9, and no value agrees within 1e-6 (sets 1, 2, 3, 5, 6 agree to machine precision). Set-4 rows of `results/raw_csv/nist_snr_reference.csv` are therefore flagged `approximate = 1`, and the reference ticks in the figures use sets 1, 2, 3, 5, 6 only. No ground truth is derived by thresholding.

### Direction of the noise axis (set1, contrast 100, measured inside/outside the mask; NIST's own SNR5 / PSNR columns alongside)

| noise | bg std | fg std | saturated pixels (0 or 255) | NIST SNR5 | NIST PSNR |
|---|---|---|---|---|---|
| 7 | 22.52 | 27.55 | 0.004 | 29.123 | 14.49 |
| 16 | 41.16 | 41.07 | 0.076 | 12.584 | 12.87 |
| 34 | 68.17 | 67.35 | 0.275 | 5.545 | 10.42 |
| 71 | 99.17 | 97.07 | 0.511 | 2.352 | 7.75 |
| 147 | 114.8 | 114.09 | 0.74 | 1.005 | 6.46 |
| 306 | 121.6 | 121.3 | 0.871 | 0.45 | 5.91 |
| 635 | 124.73 | 124.64 | 0.937 | 0.209 | 5.65 |
| 915 | 125.62 | 125.62 | 0.957 | 0.143 | 5.58 |

**Conclusion: a larger NIST noise value means MORE noise** (007 is almost clean, 915 is almost all saturated pixels). It is a noise-strength parameter, **not** the expected electrons per pixel λ of this benchmark's noise test (where larger = cleaner). The benchmark's lambda grid {7, ..., 915} must therefore not be mapped onto this grid (opposite direction), and its intermediate values (15/30/60/120/250/500) are not on NIST's discrete grid (16/28/59/123/255/529).

### metrics_sets contents

`Image_quality/data_quality_results_setN.csv`: per-image SNR1-SNR10, fg/bg mean and variance, Michelson/RMS contrast, SSIM, PSNR, edge density, MI/NMI/CE. `CsvCollection-UNet-SEM-sim-eval{31,51,71}`: per-image Dice of NIST's three U-Nets on set6 (external reference for our Dice-vs-SNR curve).

## MIIC

MIIC (D. Cheng, DR-NTU (Data), doi:10.21979/N9/WBLTFI; Huang et al., ICIP 2021; CC BY-NC 4.0, non-commercial research only) is used for anomaly detection only (`anomaly_miic.py`). MIIC images are 512x512 grey JPEGs and are not cropped.

### What the folders contain

- `Anomaly_train`: 25,276 images. The file names say where each image comes from: 23,888 `train_normal_*`, 1,272 `test_normal_*` and 116 `test_abnormal_*`.
- `Anomaly_test/{normal_img, abnormal_img, abnormal_mask}`: the 1,272 normal and 116 abnormal test images, with a mask for each abnormal image.

So the training folder, as distributed, also contains every test image.

### Protocols

The method compares a test image with a reference set of 2,000 images. Which images may enter that set is the protocol.

- **clean** (main results): the reference set is drawn from the `train_normal_*` images only, minus exact pixel copies of any test image. The audit finds no such copy. No test image, normal or abnormal, can be in the reference set.
- **clean_strict** (sensitivity check): additionally drops every training image whose 64x64 thumbnail correlates above 0.9 with some test image. `results/raw_csv/miic_duplicates.csv` lists these 6,339 look-alike pairs. They are tiles of the repetitive circuit layouts, not copies.
- **original**: the reference set is drawn from the `Anomaly_train` folder as distributed, test images included.

The numbers for all three protocols are in `results/tables.md` (section `anomaly_miic.csv`). Under `original` every model has a lower average and its repeats vary more than under `clean`; the intervals overlap for DINOv2, MAE (Carinthia) and CLIP.
