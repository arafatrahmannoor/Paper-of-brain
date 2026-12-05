# Explainability results (grouped-CV models)

## Run 1 (2026-12-04, Kaggle T4, 52.5 min): pixel-level deletion/insertion
Script: `code/xai_gradcam_occlusion.py` at commit 3ce93e0. 500 faithfulness images (25 per class per fold,
at most one per duplicate group). Identity-view predictions agreed with the saved TTA predictions for 99.1–100% of images.

| Method | Deletion AUC (lower better) | Insertion AUC (higher better) | Saliency inside brain |
|---|---|---|---|
| Grad-CAM++ | 0.476 ± 0.311 | **0.882 ± 0.135** | **0.830** |
| Occlusion | 0.453 ± 0.335 | **0.878 ± 0.136** | **0.855** |
| Random | 0.359 ± 0.358 | 0.670 ± 0.253 | 0.570 (chance) |

Insertion vs random: Grad-CAM++ p = 1.4e-56, occlusion p = 2.3e-56 (paired Wilcoxon).

**Not usable as reported:**
- **Deletion favours the random map.** Pixel-level random deletion scatters isolated black pixels (salt-and-pepper
  noise). That damages the CNN texture and the graph's gradient and percentile features more than removing one
  coherent region, so the comparison is confounded.
- **Run 2 fixes it:** deletion/insertion on 14 × 14 px blocks, for every map, and reports tumour classes separately.

Sanity check (fold 1, 16 images): Spearman correlation between the trained and the randomised maps.

| Randomised (cumulative) | Grad-CAM++ | Occlusion | Prediction unchanged |
|---|---|---|---|
| classifier | 0.794 | −0.070 | 0.00 |
| + fusion (gate, transformer, recalibration) | 0.868 | −0.085 | 0.19 |
| + projection head and graph stream | 0.901 | 0.123 | 0.31 |
| + EfficientNet blocks 6–8 | 0.241 | −0.067 | 0.25 |
| + all of EfficientNet | 0.278 | −0.058 | 0.25 |

- **Occlusion passes at every stage.**
- **Grad-CAM++ changes only once the EfficientNet layers are randomised.** It mostly reflects where the backbone's
  features are strong, not the decision of the fusion layers and the classifier.
- **Run 1 counted the background.** The correlation covered the whole image, including black background shared by
  both maps. Run 2 measures it inside the brain and adds a class-sensitivity test (predicted vs runner-up class).

## Run 2 (2026-12-05, Kaggle T4, 49.1 min): block-wise deletion/insertion — USE THESE
Script: `code/xai_gradcam_occlusion.py` at commit 5ee446b. Same 500 images. Deletion/insertion on 16 × 16 blocks
of 14 px (the finest graph level), 16 steps; the same block scheme for every map.

### Faithfulness, tumour classes (n = 375)
| Method | Deletion AUC ↓ | Insertion AUC ↑ | Saliency inside brain |
|---|---|---|---|
| Grad-CAM++ | **0.317 ± 0.218** | **0.863 ± 0.130** | **0.895** |
| Occlusion | **0.335 ± 0.271** | **0.853 ± 0.141** | **0.869** |
| Random | 0.390 ± 0.181 | 0.566 ± 0.200 | 0.576 (chance) |

Paired Wilcoxon against the random map:

| Method | Deletion | Insertion |
|---|---|---|
| Grad-CAM++ | p = 1.3e-12 | p = 3.1e-60 |
| Occlusion | p = 5.2e-6 | p = 9.2e-55 |

Occlusion vs Grad-CAM++ is not significant (deletion p = 0.90, insertion p = 0.20).

### Faithfulness, all classes (n = 500)
| Method | Deletion AUC ↓ | Insertion AUC ↑ | Saliency inside brain |
|---|---|---|---|
| Grad-CAM++ | 0.452 ± 0.318 | 0.881 ± 0.135 | 0.830 |
| Occlusion | 0.452 ± 0.336 | 0.877 ± 0.136 | 0.855 |
| Random | 0.523 ± 0.292 | 0.658 ± 0.251 | 0.570 |

Against the random map:

| Method | Deletion | Insertion |
|---|---|---|
| Grad-CAM++ | p = 3.1e-19 | p = 3.3e-61 |
| Occlusion | p = 5.2e-14 | p = 3.6e-55 |

### Per class (deletion ↓ / insertion ↑)
| Class | Grad-CAM++ | Occlusion | Random |
|---|---|---|---|
| Glioma | 0.250 / 0.872 | 0.271 / 0.852 | 0.343 / 0.587 |
| Meningioma | 0.241 / 0.900 | 0.248 / 0.904 | 0.364 / 0.522 |
| Pituitary | 0.460 / 0.818 | 0.486 / 0.803 | 0.464 / 0.588 |
| No tumour | 0.856 / 0.936 | 0.805 / 0.946 | 0.922 / 0.935 |

- **Pituitary:** deletion does not beat random (small lesions near the skull base), but insertion does.
- **No tumour:** there is no lesion evidence to remove, as expected.

### Class sensitivity (n = 500)
Spearman correlation, inside the brain, between the map for the predicted class and the map for the runner-up class.
Lower means more class-specific.

| Method | Mean ± SD | Median |
|---|---|---|
| Grad-CAM++ | 0.844 ± 0.207 | 0.925 |
| Occlusion | −0.577 ± 0.490 | −0.800 |

### Sanity check (fold 1, 16 images): Spearman correlation inside the brain
| Randomised (cumulative) | Grad-CAM++ | Occlusion | Prediction unchanged |
|---|---|---|---|
| classifier | 0.784 | −0.070 | 0.00 |
| + fusion (gate, transformer, recalibration) | 0.879 | −0.126 | 0.19 |
| + projection head and graph stream | 0.907 | 0.184 | 0.31 |
| + EfficientNet blocks 6–8 | 0.152 | 0.127 | 0.25 |
| + all of EfficientNet | 0.139 | 0.140 | 0.25 |

### Conclusion for the paper
- **Occlusion is the main explanation method.** It is faithful, class-specific, passes the sanity check at every
  stage, and perturbs both streams.
- **Grad-CAM++ is a supporting map of where the image stream attends.** It is faithful for localisation, but it is
  class-agnostic (ρ = 0.84 between classes) and insensitive to randomisation of the fusion layers and classifier.

### Further findings from `xai_metrics_all_folds.csv` and the figures
- **The first `fig_xai_examples.png` repeats one slice.** Panels (e), (f) and (h) are copies of the same source
  slice: `P_836`, `P_836_HF_` and `P_836_BR_`, all in group 1947. `code/xai_make_figure.py` rebuilds the figure
  from the saved maps, with at most one error per duplicate group. Its correct cases are the images whose occlusion
  insertion AUC is closest to their class median.
- **Grad-CAM++ leaves the brain for "no tumour".** Only 0.64 of its saliency falls inside the brain for no-tumour
  images, against 0.89–0.90 for the tumour classes; occlusion stays at 0.81. 34 of the 46 maps with less than 50%
  saliency inside the brain are no-tumour images, and some point at the image corner (panel c).
- **The gate leans on the graph stream for pituitary.** These are the mean image-stream weights `w_image` across all
  12,064 out-of-fold predictions:

  | | Glioma | Meningioma | No tumour | Pituitary |
  |---|---|---|---|---|
  | All images | 0.79 | 0.89 | 0.85 | **0.43** |
  | Correct | 0.79 | 0.90 | 0.85 | 0.42 |
  | Misclassified | 0.86 | 0.70 | 0.76 | **0.87** |

  When the gate trusts the image stream for a pituitary image, it tends to be wrong. This is the first evidence that
  the graph stream contributes. It is correlational, so it needs the image-only ablation to confirm.
- **Errors are "right place, wrong class".** Most confident errors keep their saliency on the lesion: the median
  brain share of the errors is above 0.85 for both methods.
- **Cross-source duplicates.** Group 2301 holds the same no-tumour slice under five file names from three
  source families (`N_394`, `1526/1624/1849.jpg`, `Tr-no_0191`). All of them were predicted glioma at p = 0.98. This
  is a possible label error that should be checked by eye.
