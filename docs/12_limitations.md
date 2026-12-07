[Home](../README.md) · [← 11 · Data and licences](11_data_and_licences.md)

# 12 · Limitations

These are results on public datasets, not on production images. The points below say where they are narrow.

- The data cover one production layer of one manufacturer and are strongly imbalanced. 87 % of the images are one
  class. Classes 2 and 5 are too small for training with 1, 4 or 10 images, so the macro average uses classes 1, 3 and 4. The results
  are a common yardstick for comparing models, not a prediction of performance on other layers, tools or chip factories (fabs).
- There are three repeats. Confidence intervals over three repeats are wide, especially at one image per class, so many
  differences are reported as comparable.
- Model size is not matched. SAM2 uses a large design (Hiera-L); the other foundation models use the base size (ViT-B,
  see [models and terms](02_models_and_terms.md)). The comparison is between released models as they are commonly
  used, not between designs of equal size.
- The noise is simulated. Split C adds Poisson noise and reduces contrast in software. It is not a set of real
  fast-scan images.
- The image borders differ between classes. I crop the right-edge columns for every model, and the grouping test also
  crops the top and bottom rows. A brightness gradient in the defect-free class still remains
  ([data/DATASET.md](../data/DATASET.md)).
- Published numbers are context only. The [reference numbers](09_benchmark_design.md#published-reference-numbers) come from different data and protocols and are
  not a comparison with this benchmark.
- Three checks are narrower than their question sounds. The grouping test uses known defect types and the true number
  of classes ([question 5](07_q5_grouping_without_labels.md)). The MIIC test compares general-purpose models, not
  methods built for anomaly detection ([question 6](08_q6_other_dataset.md)). ResNet-50 + UPerNet was trained with all
  labels only, so the comparison at 1, 4 and 10 images is among foundation models
  ([question 1](03_q1_labelled_images.md)).

---

[Home](../README.md) · [← 11 · Data and licences](11_data_and_licences.md)
