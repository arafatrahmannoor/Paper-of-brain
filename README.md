# Brain tumour MRI classification: code for the paper

*Uncertainty-Gated Fusion of EfficientNet-B3 and a Multi-Scale Graph Pyramid for Brain Tumour MRI
Classification: Duplicate-Aware Validation and Explainability*

This repository holds every script used for the paper: model training, cross-validation, the explainability
analysis, the statistics behind every table and figure, and the manuscript itself.
The method is written out as step-by-step pseudocode in [`ALGORITHM.md`](ALGORITHM.md).

## Pipeline

```
 Dataset (Mendeley, 12,064 images)
        │
        ▼
 [1] code/brain_tumor_cv_v2.py   ── Kaggle GPU, once per fold (FOLD_TO_RUN = 0..4)
        │   groups duplicates (file-name stem + pHash), grouped 5-fold split,
        │   trains the model, saves checkpoint + per-image predictions
        ▼
 results/grouped_cv/*.csv, *.json
        │
        ├──► [2] tools/paper_grouped_numbers.py ── accuracy, calibration and leakage numbers, Figs. 5–6
        │
        ▼
 [3] code/xai_gradcam_occlusion.py ── Kaggle GPU, Grad-CAM++ and occlusion maps, faithfulness, sanity checks
        │
        ▼
 results/xai/*.csv, *.json
        │
        ├──► [4] tools/xai_stats_report.py ── gate and explainability tables (Tables VIII–XI), Fig. 7
        └──► [5] code/xai_make_figure.py   ── Fig. 8 (explanation examples)
```

## Notebooks with results

Open these first to see the code together with its output. The `.html` copies open in any web browser.

| Notebook | Shows |
|---|---|
| `notebooks/01_training_results` | duplicate groups and fold split, training curves of all five folds, test results per fold, confusion matrices, per-image predictions, learned fusion parameters, model size |
| `notebooks/02_paper_results` | pooled results with confidence intervals, per-class results, image-level vs grouped comparison, error clustering, Figs. 5–6 |
| `notebooks/03_explainability_results` | Grad-CAM++ and occlusion results, statistical tests, Figs. 7–9 |

They read the outputs saved by the Kaggle training runs in `results/` and were executed with
`python tools/build_notebooks.py`.

## Which file produced what

| Paper item | Script | Runs on |
|---|---|---|
| Model (Section IV), training, grouped CV, per-fold results (Table IV) | `code/brain_tumor_cv_v2.py` | Kaggle, GPU T4 |
| Parameter count and run time (Table VII) | `measure_complexity()` in `code/brain_tumor_cv_v2.py` | Kaggle, GPU T4 |
| Duplicate groups, label conflicts (Section III-A) | `build_groups()` in `code/brain_tumor_cv_v2.py` | Kaggle (CPU part) |
| Image-level comparison run (Section V-C, Table VI) | `code/brain_tumor_cv.py` (earlier version, kept unchanged) | Kaggle, GPU T4 |
| Pooled results, per-class results, split comparison, error clustering, file-name families (Tables II, V, VI), Figs. 5–6 | `tools/paper_grouped_numbers.py` | any computer |
| Explanation maps, faithfulness curves, randomisation test | `code/xai_gradcam_occlusion.py` | Kaggle, GPU T4 |
| Gate weights by class (Table VIII), explainability statistics (Tables IX–XI), Fig. 7 | `tools/xai_stats_report.py` | any computer |
| Fig. 8 | `code/xai_make_figure.py` | any computer |
| Figs. 1 and 4 (class samples, graph pyramid) | `tools/make_paper_figures.py` | Kaggle (needs the images) |
| Word version of the paper | `tools/make_docx.py` | any computer with pandoc |

Checking tools used during the study (not needed to reproduce the paper): `tools/audit_fold.py`,
`tools/cross_fold.py`, `tools/filename_families.py`, `tools/final_cv_summary.py`, `tools/aggregate_grouped_cv.py`,
`tools/inspect_checkpoints.py`, `tools/provenance_check.py`.

## How to run

**Training (Kaggle).** Create a notebook with GPU T4 and Internet on, add the dataset, paste
`code/brain_tumor_cv_v2.py` into one cell, and add `!pip install -q imagehash` as the first cell. In the
CONFIGURATION block set `FOLD_TO_RUN` (0–4); leave everything else as it is. One fold takes about 7 hours,
so each fold runs in its own session. Download `/kaggle/working/brain_tumor_results_v2/` after each fold.
Details: [`code/README.md`](code/README.md).

**Numbers and figures (any computer).**

```bash
pip install -r requirements.txt
python tools/paper_grouped_numbers.py      # writes results/grouped_cv/paper_numbers.md
python tools/xai_stats_report.py           # writes results/xai/xai_statistical_report.md
```

The prediction files of all five folds are already in `results/`, so these two commands reproduce every
number in the paper without retraining.

**Quick test on a CPU** (2 epochs on a small folder of images, checks that the code runs):

```bash
BT_SMOKE=1 BT_PRETRAINED=0 BT_DATA_PATH=/path/to/small_dataset BT_OUTPUT_DIR=/tmp/out python code/brain_tumor_cv_v2.py
```

## Settings used in the paper

| Setting | Value |
|---|---|
| Image size | 224 × 224 |
| Optimiser | AdamW, weight decay 0.01, learning rate 3 × 10⁻⁴ (6 × 10⁻⁵ for attention layers) |
| Schedule | OneCycle, 30 epochs, 10% warm-up, cosine |
| Batch size | 36 |
| Early stopping | patience 5 on validation loss |
| Loss | cross-entropy, label smoothing 0.03, auxiliary weight 0.15 |
| MC dropout | 20 samples, p = 0.2 |
| Test-time augmentation | 10 fixed views |
| Duplicate grouping | file-name stem + pHash, Hamming distance ≤ 5 |
| Cross-validation | StratifiedGroupKFold, 5 folds, random state 42 |

## Folders

| Folder | Content |
|---|---|
| `code/` | training and explainability scripts (run on Kaggle) |
| `tools/` | analysis scripts (run anywhere) |
| `results/` | per-image predictions, fold assignment, groups, explainability results |
| `paper/` | manuscript: LaTeX source (`main.tex`, `references.bib`, `figures/`), `main.pdf`, `main.docx`; see `paper/README.md` |
| `reviews/reference-check.md` | check of every reference in the paper |
| `notebooks/` | the notebooks above, as `.ipynb` and `.html` |
