# Manuscript review: pending changes to `paper/main.tex`

Status: **items 1–3, 5–9 and most minor items done** in the grouped-CV rewrite of `paper/main.tex` (2026-12-05).
Still open: item 4 (ablations, baselines), related work 2023–2025, software versions.
References checked and corrected on 2026-12-05 (`reviews/reference-check.md`); Word version in `paper/main.docx`.
Review date: 2026-12-02. Source reviewed: `paper/main.tex` (`new paper.docx` is 0 bytes).

## Grouped (leak-free) CV, all 5 folds
Reproduce with `python3 tools/aggregate_grouped_cv.py full`. All leakage checks pass.

| | Image-level CV (in paper now) | Grouped CV (leak-free) |
|---|---|---|
| Accuracy, mean ± SD | 99.15 ± 0.39% | **96.54 ± 1.71%** |
| Macro-F1, mean ± SD | 99.15 ± 0.40% | **96.36 ± 1.81%** |
| Pooled accuracy | 99.15% | **96.49%** (423 errors / 12,064) |
| 95% CI (group bootstrap) | 98.97–99.32% | **95.50–97.39%** |
| Fold range | 98.47–99.46% | 94.34–98.16% |

Per fold (grouped): 97.06 / 97.97 / 95.16 / 98.16 / 94.34%. ECE 0.018 ± 0.006, Brier 0.059 ± 0.028.
Pooled recall: glioma 0.966, meningioma 0.974, no tumour 0.950, pituitary 0.967.

## Critical
1. **Change the headline result from 99.15% to ~96.5% (grouped CV).** Keep the image-level number alongside it to show the leakage effect.
2. **Section VI-A is wrong.** It concludes that leakage did not inflate accuracy, but grouped CV shows a drop of about 2.7 points. The "other images" control group was itself leaked: file-name grouping gives 8,438 clusters, while pHash grouping gives only 3,873 groups. Rewrite RQ3, contribution 3, the abstract and the conclusion. This becomes the strongest finding.
3. **The confidence intervals understate the uncertainty.** The claim that cluster resampling widened the CI by at most 0.02 pp relied on file-name clusters only. Under the pHash groups, the 423 errors fall in 136 of 3,873 groups, and the top 5 groups hold 92 of them. The real interval is about ±1 pp.
4. **Ablations and baselines are still missing.**
   - The graph stream holds only 3.2% of the parameters.
   - The GNN path weights stay at about 1/3 in all 5 folds.
   - Mean `w_image` is 0.69–0.82.
   - The image-only ablation is the most important single run.

## Major
5. **Update statements that are now outdated:**
   - path weights and τ (0.743–0.768) for all 5 folds;
   - T4 GPU latency: 21 ms single pass, 2.63 s full pipeline;
   - the GPU-model placeholder: T4 for the grouped runs (confirm which GPU the v1 runs used).
6. **Describe both checkpoint-selection rules.** v1 selected on validation accuracy and v2 on validation loss. Update Table III and Section IV-C.
7. **Report the 108 near-duplicate label-conflict pairs in the Dataset section.** Four of them are the same image filed under two classes, so they are certain label errors.
8. **Rewrite the fold-variance discussion (Section VI-C)** around error clustering by group, for example `P_818`, where 19 of 20 copies were predicted as no tumour.
9. **Move the leakage analysis from Discussion to Results.**

## Minor
- Specificity is stated inconsistently: abstract "≥99.68%", Results "exceeded 99.6%", Conclusion "≥99.7%".
- `bdneuro2025v7` has the author placeholder `[Contributors]` and no year.
- `chaki2023dataport` relies on user comments and has no year. Use the label conflicts as evidence instead.
- Red placeholders remain: authors, journal, software versions, acknowledgments, and the note in the workflow caption.
- The abstract is about 280 words; IEEE usually allows 150–250.
- Related work needs more 2023–2025 papers.
- The TTA saturation view is a no-op on greyscale images. Drop or replace it.
- `new paper.docx` is empty. Delete or re-upload it.

## Suggested order
1. Rewrite the paper around the grouped results (no new training).
2. Run the image-only ablation, then the other ablations.
3. Retrain 2–3 baselines on the same grouped folds.
