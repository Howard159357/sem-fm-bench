# SEM-FM-Bench

I tested five ready-made image models, called foundation models (the "FM" in the name), on public scanning
electron microscope (SEM) pictures of chip defects. I also tested one model I pre-trained myself on these SEM images.
I wanted to see how many labelled images they really need.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/readme/hero_dark.png">
  <img alt="Three Carinthia-S test images (defect classes 1, 3 and 4). Top row: SAM2 used as it comes misses parts of the defects. Bottom row: SAM2 after retraining its image encoder on one labelled image per class matches the expert outline." src="docs/readme/hero_light.png" width="100%">
</picture>
<sub>Orange: what the model marked. Green outline: what the expert marked. Top row: SAM2 as it comes. Bottom row: SAM2 after training on one labelled image per class. Images: Carinthia-S, Kofler &amp; Hasić, CC BY 4.0. How the images were chosen: <a href="docs/09_benchmark_design.md#how-the-example-images-were-chosen">benchmark design</a>.</sub>

## Why I built this

I work as an automation engineer on AI for automated optical inspection (AOI), and I train models regularly. The slow, tiring
part of that work is not the training. It is collecting images and labelling them. In my experience, one defect type
needs about 200 labelled images, so four types means about 800. The labelling alone takes two or three days at the
least, and up to a week. I wanted to know whether today's ready-made models can make that part lighter.

There was a second reason. Most papers on semiconductor inspection use private datasets, so nobody outside can check
the results or tell how a newer model would do. So I ran the newer models on public data, under one set of rules, and
wrote down what happened. I hope it is useful to people in the industry.

## What I expected

Before I started I could not guess the winner. I assumed the bigger the model, the smarter. That turned out to be half
right.

The right half: with very few labels, SAM2, the biggest model, had the highest average score, though with one
labelled image per class 9 other setups were comparable. The wrong half: with
enough labels an older, smaller network caught up, and at spotting abnormal images the smaller DINOv2 was level with
it.

## What I found

<!-- HEADLINE:BEGIN -->
1. What surprised me most was SAM2. Used as it comes, it raised a false alarm on every defect-free image, which makes it useless. Give it one labelled image per defect class and its [score (IoU)](docs/02_models_and_terms.md#terms) jumps from 0.47 to 0.82. One image makes that much difference. One image is not yet reliable, though. In one of my three repeats it raised a false alarm on almost every defect-free image. From four images per class on, that problem was gone. With every label it reaches 0.89. [Question 1](docs/03_q1_labelled_images.md), [question 3](docs/05_q3_false_alarms.md)
2. Pre-training on SEM images did not help. I gave one model a head start on the SEM images alone, without labels. It never scored higher than the same model design with a head start on everyday photos. Across four amounts of labels: about the same three times, lower once. [Question 2](docs/04_q2_in_domain_pretraining.md)
3. The setups that cope best with noise are mostly not the most accurate ones. Three setups tolerate the most noise. On clean images, the DINOv3 linear head and the DINOv2 linear head are less accurate than the best. DINOv3 with LoRA is the exception: it is in the best group on both counts. [Question 4](docs/06_q4_image_noise.md)
<!-- HEADLINE:END -->

## Which model for which situation

These are the setups to try. Every row follows from the result files. I call one setup better than another only
when their 95% confidence intervals do not overlap. Otherwise I call them comparable. The model names and the ways of
fitting them are explained on the [models and terms page](docs/02_models_and_terms.md).

<!-- CHOICE:BEGIN -->
| situation | setups to try | why | details |
|---|---|---|---|
| Only 1 labelled image per defect class | SAM2, LoRA | Highest average at 1 image per class, but 9 other setups are comparable, 8 of them from other models. Not yet reliable: in one of three repeats it raised a false alarm on almost every defect-free image. DINOv3 with LoRA and DINOv2 with LoRA are comparable in IoU and raised no false alarm in any repeat. [Question 3](docs/05_q3_false_alarms.md). | [question 1](docs/03_q1_labelled_images.md) |
| A few labelled images (4 per class) | SAM2, LoRA or encoder fine-tuning<br>DINOv2, LoRA | These are comparable at 4 images per class. The others are lower than the best. | [question 1](docs/03_q1_labelled_images.md) |
| Many labelled images (all of them) | SAM2, encoder fine-tuning or LoRA<br>DINOv2, LoRA<br>ViT (ImageNet), full fine-tuning or LoRA<br>ResNet-50 + UPerNet, full fine-tuning<br>MAE (Carinthia), full fine-tuning | These 7 are comparable with all labels, including one that is not a foundation model. | [question 1](docs/03_q1_labelled_images.md) |
| Noisy, fast scans | DINOv3, LoRA or linear head<br>DINOv2, linear head | Comparable at tolerating the most noise. Of these, only DINOv3 with LoRA is also comparable to the best on clean images. | [question 4](docs/06_q4_image_noise.md) |
| No defect labels, only normal images (spot abnormal ones) | SAM2<br>DINOv2 | Comparable at telling normal from abnormal images, with no training. | [question 6](docs/08_q6_other_dataset.md) |
| Sorting unlabelled images by defect type (known types, balanced set) | ViT (ImageNet)<br>DINOv2<br>CLIP<br>DINOv3 | Comparable at grouping images by defect type with no labels, when given the true number of types. | [question 5](docs/07_q5_grouping_without_labels.md) |
| Little GPU time | DINOv2, LoRA | Comparable to SAM2 at 4 images per class. At that amount, one training run took about 30% of the GPU time of a SAM2 run. | [question 1](docs/03_q1_labelled_images.md) |
<!-- CHOICE:END -->

## The six questions

Each question has its own page with a figure, the method and the numbers.

1. [How many labelled images does each model need?](docs/03_q1_labelled_images.md) One per class already lifts SAM2
   far above its untrained result.
2. [Does pre-training on the SEM images themselves help?](docs/04_q2_in_domain_pretraining.md) No.
3. [Do the models raise false alarms on defect-free images?](docs/05_q3_false_alarms.md) Untrained SAM2 does on every
   one. After training with all labels, only two setups still raise any.
4. [How much image noise can the models take?](docs/06_q4_image_noise.md) The setups that tolerate the most noise are
   mostly not the most accurate ones.
5. [Can the models group defects without any label?](docs/07_q5_grouping_without_labels.md) Yes for known
   types, on a balanced set of images and with the number of types given.
6. [Do the models work on another dataset and task?](docs/08_q6_other_dataset.md) Yes. SAM2 and DINOv2 are comparable
   at spotting abnormal images.

More: [how the benchmark is designed](docs/09_benchmark_design.md) ·
[installing and reproducing](docs/10_install_and_reproduce.md) · [data and licences](docs/11_data_and_licences.md) ·
[limitations](docs/12_limitations.md).

## If you are starting tomorrow

If a colleague were starting tomorrow, I would say: do not label hundreds of images first. Label at least four per class,
try SAM2, and add more only if it is not enough.

One caution. These are results on public datasets, not on production images. Before you rely on any of this for your
own tool, test it on your own images.

## Try it

Try it on your own images. If your results differ from mine, please open an issue and tell me.

The tables and charts can be rebuilt from the result files in about ten seconds, with no GPU and no dataset:

```bash
python results/make_tables.py && python results/make_leaderboard.py && python scripts/make_readme_figs.py charts
```

The full setup and the re-run of every experiment are on the [install page](docs/10_install_and_reproduce.md).

## Related projects

- SEM-FM-Bench (this repository): which ready-made image model to use on SEM defect images, and how many labelled
  images it needs.
- [RoughBench](https://github.com/Howard159357/roughbench): simulated SEM images of rough lines with known true
  edges, to check how well roughness is measured.
- SAM2-CD: how much a cleaner outline improves the measured line width.

## Licences and citation

What I made: the code is MIT ([LICENSE](LICENSE)), and the result files, figures and documentation pages are CC BY 4.0
([LICENSE-DATA](LICENSE-DATA)). What others made keeps its authors' licence. The datasets are not included here:
Carinthia and Carinthia-S (Kofler et al.) are CC BY 4.0, and MIIC is CC BY-NC 4.0, for non-commercial research only. One
figure is made from MIIC images and is CC BY-NC 4.0 like MIIC. If you use MIIC, cite the dataset (Cheng, 2021) and its
paper, Huang et al., ICIP 2021 ([doi:10.1109/ICIP42928.2021.9506454](https://doi.org/10.1109/ICIP42928.2021.9506454)).
Details are on the [data and licences page](docs/11_data_and_licences.md).

Please cite this work with [CITATION.cff](CITATION.cff), and cite the datasets you use. Version 1.0.0, author Howard Liu
(Independent Researcher, ORCID [0009-0000-5346-048X](https://orcid.org/0009-0000-5346-048X)). This version, which holds
the numbers on this page, is archived at [doi:10.5281/zenodo.24939606](https://doi.org/10.5281/zenodo.24939606); the DOI
for all versions is [10.5281/zenodo.24939605](https://doi.org/10.5281/zenodo.24939605). Changes: [CHANGELOG.md](CHANGELOG.md).

---

[Next: 2 · Models and terms →](docs/02_models_and_terms.md)
