[Home](../README.md) · [← 10 · Install and reproduce](10_install_and_reproduce.md) · [12 · Limitations →](12_limitations.md)

# 11 · Data and licences

I do not redistribute any dataset with this repository. You download each one from its original source.

| data | source | licence | use here |
|---|---|---|---|
| Carinthia (v2) | [Zenodo 10715190](https://zenodo.org/records/10715190) | **CC BY 4.0** | 4,591 SEM images with 6 class labels: MAE pre-training, grouping without labels |
| Carinthia-S | [Zenodo 16895427](https://zenodo.org/records/16895427) | **CC BY 4.0** | same images + expert binary masks: main segmentation data |
| MIIC | [DR-NTU doi:10.21979/N9/WBLTFI](https://researchdata.ntu.edu.sg/dataset.xhtml?persistentId=doi:10.21979/N9/WBLTFI) | **CC BY-NC 4.0** (non-commercial research use only); cite Huang et al., *ICIP 2021* | external anomaly-detection check |
| NIST detection-limit sets | [data.nist.gov mds2-3838](https://doi.org/10.18434/mds2-3838) (intensity_sets.zip, mask_sets.zip, metrics_sets.zip, README.txt) | **public domain (US) / NIST worldwide licence** ([nist.gov/open/license](https://www.nist.gov/open/license)); all images simulated with ARTIMAGEN | reference scale on the SNR axis only (no training, no model is run on it) |

## Conditions of use

Each dataset's licence applies to you directly. The table sums up what each licence allows. The licence text itself is authoritative, and
this summary is not legal advice.

| data | commercial use | sharing or showing the images | what you must do | what this repository contains |
|---|---|---|---|---|
| Carinthia, Carinthia-S (CC BY 4.0) | allowed | allowed, also in modified form | name the authors and the dataset, link the licence, say if you changed the images | figures with a few example images, outlines and model predictions drawn on them; the credit is printed in the image (`docs/readme/`) or given on this page (for `results/figures/`) |
| MIIC (CC BY-NC 4.0) | **not allowed** | allowed for non-commercial purposes only, also in modified form | name the author and the dataset, link the licence, say if you changed the images; cite the dataset and Huang et al., ICIP 2021 | **one** figure, `docs/readme/miic_examples_*.png` (two test images with an outline and anomaly maps); every other MIIC result is a number or a chart |
| NIST detection-limit sets (public domain in the US, NIST licence elsewhere) | allowed | allowed | credit NIST with the official citation | no image; signal-to-noise values computed from its images, as a reference scale (`results/raw_csv/nist_snr_reference.csv`) |

What this means for this repository. What I made is MIT (code) or CC BY 4.0 (results, figures, documentation pages).
What others made keeps its authors' licence: the datasets, the one figure derived from MIIC, and the third-party
model weights.

| what | licence | files |
|---|---|---|
| code | **MIT** ([LICENSE](../LICENSE)) | everything that is not listed below |
| split files and image lists | **MIT** ([LICENSE](../LICENSE)), like the code | `data/splits/`, `data/index_carinthia_s.csv`, `data/annotation_anomalies.csv`: these list Carinthia-S file names and classes, so credit Carinthia-S as well |
| result CSVs and tables | **CC BY 4.0** ([LICENSE-DATA](../LICENSE-DATA)) | `results/raw_csv/`, `results/tables.md`, `results/leaderboard.md` |
| figures, animations, diagrams | **CC BY 4.0** ([LICENSE-DATA](../LICENSE-DATA)) | `results/figures/`, `docs/readme/` (except the next row) |
| documentation pages | **CC BY 4.0** ([LICENSE-DATA](../LICENSE-DATA)) | the text of `README.md` and `docs/*.md` |
| MIIC example figure | **CC BY-NC 4.0** (derived from MIIC; non-commercial use only) | `docs/readme/miic_examples_light.png`, `docs/readme/miic_examples_dark.png` |

- **Figures that show Carinthia / Carinthia-S images** (listed below) are CC BY 4.0 like the other figures; when you
  reuse them, credit Carinthia / Carinthia-S as well. The README figures in `docs/readme/` have this credit printed in
  the image; the figures in `results/figures/` do not, so add it when you reuse one of them.
- **The MIIC figure `miic_examples`** may not be used commercially. Remove it if you reuse the figures commercially.
- **The released MAE-Carinthia weights** were trained on Carinthia images (CC BY 4.0): credit the Carinthia dataset
  when you use them.
- **Third-party model weights** are not redistributed here and keep their own licences (below).

<details>
<summary><b>Full citations and attribution for each dataset</b> (click to open)</summary>

When you use Carinthia or Carinthia-S, attribute them under CC BY 4.0:
- Kofler, C., Strauß, S., Zernig, A., Lazaro Garcia, E., Boxleitner, M., Mayr, B., Dicillia-Kovatsch, I., Dohr, C. A.
  (2024). *Carinthia dataset*. Zenodo. https://doi.org/10.5281/zenodo.10715190 (CC BY 4.0)
- Kofler, C., Hasić, V. (2025). *Carinthia-S dataset*. Zenodo. https://doi.org/10.5281/zenodo.16895427 (CC BY 4.0)

MIIC (CC BY-NC 4.0) may be used for non-commercial research only. Cite the dataset and its paper:
- Cheng, D. (2021). *MIIC (Microscopic Images of Integrated Circuits) Dataset for Anomaly Detection and Image
  Inpainting*, V1. DR-NTU (Data). https://doi.org/10.21979/N9/WBLTFI
- Huang, L., Cheng, D., Yang, X., Lin, T., Shi, Y., Yang, K., Gwee, B. H., Wen, B. (2021). Joint Anomaly Detection and
  Inpainting for Microscopy Images Via Deep Self-Supervised Learning. *2021 IEEE International Conference on Image
  Processing (ICIP)*, 3497–3501. https://doi.org/10.1109/ICIP42928.2021.9506454

These figures contain dataset images:
- **Carinthia / Carinthia-S** (Kofler et al., Zenodo, doi:10.5281/zenodo.10715190 and doi:10.5281/zenodo.16895427),
  used under CC BY 4.0. They show SEM images and expert masks, and the model predictions drawn on them are mine.
  Files: `results/figures/qual_data`, `qual_compare_1shot`, `qual_compare_linear_10shot`, `qual_failure_border`,
  `qual_failure_clip` (`.png` and `.svg`) and `gradcam_shortcut.png`; `docs/readme/hero_*.png`, `failures_*.png`,
  `classes_*.png`, `pretrain_*.png`, `noise_strip_*.png`, `anim_shots_*.gif` and `anim_noise_*.gif`.
- **MIIC** (D. Cheng, DR-NTU (Data), doi:10.21979/N9/WBLTFI), used under CC BY-NC 4.0 for non-commercial purposes.
  `docs/readme/miic_examples_*.png` shows two test images with an expert outline and anomaly maps added here.

These are the only dataset-derived images in this repository. The datasets themselves are not copied here.

The NIST data require crediting NIST with the official citation:
Bajcsy, Peter; Sathe, Pushkar; Vladar, Andras (2025), *Detection Limits for SEM Image Segmentation*, Version 1.2.2,
National Institute of Standards and Technology, https://doi.org/10.18434/mds2-3838 (Accessed: the download date;
`data/download.sh` writes it to `$SEMI_AI_DATASETS/nist-detection-limits/_archive/.accessed`).

</details>

`bash data/download.sh` fetches Carinthia, Carinthia-S and NIST (checksums verified) and prints the manual steps for
MIIC. Dataset statistics and the loading-time preprocessing rules are in [data/DATASET.md](../data/DATASET.md). The fixed
splits are in [data/splits/](../data/splits/).

## Third-party model weights

I keep third-party weights outside the repository (`$SEMI_AI_WEIGHTS`, default `../../weights/`) and never
redistribute them. DINOv3 is released under the **DINOv3 License**, not Apache-2.0. You have to request access from
Meta / Hugging Face yourself.

<details>
<summary><b>Exact versions, checksums and verification scripts</b> (click to open)</summary>

- ImageNet ViT-B/16: timm `vit_base_patch16_224.augreg_in21k_ft_in1k` (`model.safetensors` 346,284,714 bytes, sha256 `c401d219…69800`).
- DINOv2 ViT-B/14: the official torch.hub implementation (`facebookresearch/dinov2` @ `7764ea0`, `dinov2_vitb14_pretrain.pth`
  346,378,731 bytes, sha256 `0b8b82f8…d8c73`). The timm copy has bit-identical weights but interpolates the position
  embedding differently at non-native resolution (490×476: max |diff| 2.3), so the official code is used (`scripts/verify_dinov2.py`).
- DINOv3 ViT-B/16: released under the **DINOv3 License** (not Apache-2.0). Request access from Meta / Hugging Face
  yourself and put the read token in the environment variable `HF_TOKEN`; the code reads it from the environment only.
  `scripts/verify_dinov3.py` checks the HF port against the official code (max |diff| 2.74e-5).
- SAM2 (Hiera-L), CLIP ViT-B/16, ResNet-50: official checkpoints (see `backbones/`).

</details>

## Released weights: MAE-Carinthia

I release one trained model with this benchmark: MAE (Carinthia), a ViT-B/16. I pre-trained it with mask ratio 0.75,
patch 16 and 1,000 epochs. There is one model per repeat (split seed in the code), each pre-trained only on the training images of
`data/splits/A_seed{s}.json`.
- Download: not available yet. The weights will be published as a separate Zenodo record (files
  `mae_vitb16_carinthia_s{0,1,2}.pth`, with their sha256), and the link will be added here.
- Licence: the weights are derived from Carinthia, which is **CC BY 4.0**; reuse requires attribution of the Carinthia
  dataset (Zenodo 10715190) in addition to citing this benchmark.
- Use: place the files under `$SEMI_AI_WEIGHTS/mae-carinthia/` and select `backbone=mae_carinthia`; the run's split
  seed picks the matching MAE.

## Citation

Please cite this benchmark via [CITATION.cff](../CITATION.cff) and, in addition, the datasets you use (Carinthia /
Carinthia-S: Kofler et al., Zenodo 2024 / 2025; MIIC: the DR-NTU dataset by Cheng, 2021, and its paper by Huang et al.,
ICIP 2021; NIST mds2-3838). The full references are [8]–[12] in the [reference list](#references) below, the data section above and [CITATION.cff](../CITATION.cff).

## References

<!-- REFERENCES:BEGIN -->
[1] M. Barusco, F. Borsatti, Y. Ben Khalifa, D. Dalle Pezze, and G. A. Susto, "Evaluating modern visual anomaly detection approaches in semiconductor manufacturing: A comparative study," arXiv:2505.07576, 2025.<br>
[2] N. Ravi *et al.*, "SAM 2: Segment anything in images and videos," arXiv:2408.00714, 2024.<br>
[3] M. Oquab *et al.*, "DINOv2: Learning robust visual features without supervision," arXiv:2304.07193, 2023.<br>
[4] O. Siméoni *et al.*, "DINOv3," arXiv:2508.10104, 2025.<br>
[5] A. Radford *et al.*, "Learning transferable visual models from natural language supervision," arXiv:2103.00020, 2021.<br>
[6] K. He, X. Chen, S. Xie, Y. Li, P. Dollár, and R. Girshick, "Masked autoencoders are scalable vision learners," arXiv:2111.06377, 2021.<br>
[7] R. Bensaid, V. Gripon, F. Leduc-Primeau, L. Mauch, G. B. Hacene, and F. Cardinaux, "A novel benchmark for few-shot semantic segmentation in the era of foundation models," arXiv:2401.11311, 2024.<br>
[8] C. Kofler *et al.*, "Carinthia dataset," Zenodo, 2024, doi: 10.5281/zenodo.10715190.<br>
[9] C. Kofler and V. Hasić, "Carinthia-S dataset," Zenodo, 2025, doi: 10.5281/zenodo.16895427.<br>
[10] D. Cheng, "MIIC (Microscopic Images of Integrated Circuits) dataset for anomaly detection and image inpainting," DR-NTU (Data), V1, 2021, doi: 10.21979/N9/WBLTFI.<br>
[11] L. Huang *et al.*, "Joint anomaly detection and inpainting for microscopy images via deep self-supervised learning," in *Proc. IEEE Int. Conf. Image Process. (ICIP)*, 2021, pp. 3497–3501, doi: 10.1109/ICIP42928.2021.9506454.<br>
[12] P. Bajcsy, P. Sathe, and A. Vladar, "Detection limits for SEM image segmentation," version 1.2.2, Nat. Inst. Standards Technol., 2025, doi: 10.18434/mds2-3838.<br>
[13] A. Dosovitskiy *et al.*, "An image is worth 16x16 words: Transformers for image recognition at scale," arXiv:2010.11929, 2020.<br>
[14] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," arXiv:1512.03385, 2015.<br>
[15] T. Xiao, Y. Liu, B. Zhou, Y. Jiang, and J. Sun, "Unified perceptual parsing for scene understanding," arXiv:1807.10221, 2018.<br>
[16] J. Sauvola and M. Pietikäinen, "Adaptive document image binarization," *Pattern Recognit.*, vol. 33, no. 2, pp. 225–236, 2000, doi: 10.1016/S0031-3203(99)00055-2.<br>
[17] E. J. Hu *et al.*, "LoRA: Low-rank adaptation of large language models," arXiv:2106.09685, 2021.<br>
[18] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, "Towards total recall in industrial anomaly detection," arXiv:2106.08265, 2021.<br>
[19] C. Gehrmann *et al.*, "SAMSEM – A generic and scalable approach for IC metal line segmentation," *IACR Trans. Cryptogr. Hardw. Embed. Syst.*, vol. 2026, no. 3, pp. 122–146, 2026, doi: 10.46586/tches.v2026.i3.122-146.<br>
[20] D. Chen *et al.*, "SegSEM: Enabling and enhancing SAM2 for SEM contour extraction," arXiv:2602.20471, 2026.<br>
[21] X. He, B. Zhao, B. Li, S. Lyu, J. Shen, and Y. Lu, "LithoSeg: A coarse-to-fine framework for high-precision lithography segmentation," arXiv:2511.12005, 2025.<br>
[22] B. Zhao, X. Wang, S. Lyu, and Y. Lu, "Image-intrinsic priors for integrated circuit defect detection and novel class discovery via self-supervised learning," arXiv:2511.03120, 2025.<br>
[23] J. Figueira *et al.*, "AOI-SSL: Self-supervised framework for efficient segmentation of wire-bonded semiconductors in optical inspection," arXiv:2605.12430, 2026 (listed on arXiv as to appear in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops*, 2026).<br>
[24] U. Krishnamoorthy, C. K. Chan, C. Sonawane, A. Vedpathak, S. Singh, and D. Varsheny, "Self-supervised multi-resolution learning for label-agnostic morphology representation and clustering of semiconductor thin-film SEM defects," *Sci. Rep.*, vol. 16, no. 1, Art. no. 17881, 2026, doi: 10.1038/s41598-026-46947-3.
<!-- REFERENCES:END -->

---

[Home](../README.md) · [← 10 · Install and reproduce](10_install_and_reproduce.md) · [12 · Limitations →](12_limitations.md)
