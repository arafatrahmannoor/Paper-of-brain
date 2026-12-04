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
