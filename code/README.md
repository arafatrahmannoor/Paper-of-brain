# Code

| File | What it is |
|---|---|
| `brain_tumor_cv.py` | **v1**: the exact script that produced the five image-level folds (99.15 ± 0.39%). Kept unchanged for reproducibility. |
| `brain_tumor_cv_v2.py` | **v2**: same model and hyperparameters, plus duplicate-aware grouped CV, validation-loss checkpoint selection, TTA/augmentation fixes, ablation switch, gate logging and complexity measurement. The header of the file lists each change and the reason for it. |

## Running v2 on Kaggle
1. Add `imagehash` (first cell: `!pip install -q imagehash`).
2. In the CONFIGURATION block, set `FOLD_TO_RUN` (0–4) and `ABLATION`, then run. Everything else stays fixed.
3. Download `/kaggle/working/brain_tumor_results_v2/` after each run. Files are prefixed with `{CV_MODE}_{ABLATION}_fold_{k}_…`, so runs never overwrite each other. The analysis scripts in `tools/` need:
   - `*_predictions.csv`, which now includes the gate weights `w_graph`/`w_image`, the uncertainties and the group id;
   - `*_metrics.json`, which now includes the best epoch, the per-epoch history, τ, softmax(α/β) and complexity;
   - `groups.csv`;
   - `near_duplicate_label_conflicts.csv`;
   - `fold_assignment_grouped.csv`.

   The `.pth` model files are not needed for the analysis.
4. **After the first run, before anything else:** check the `✅ Groups: …` line, the `near_duplicate_label_conflicts.csv` file and the 5 lines `Fold k: … groups shared with training: 0`. If pHash produced one giant group, lower `PHASH_MAX_HAMMING` and rerun. This costs about 3 minutes of CPU, so check it before spending GPU hours.

## Runs

Only `full` (all five folds) was run; it gives every result in the paper. The other settings of the
`ABLATION` switch are implemented but were not run, and the paper states this as a limitation (Section VIII).

| Priority | `ABLATION` | Status | Purpose |
|---|---|---|---|
| 1 | `full` | **done, folds 1–5** | Main result (grouped CV) |
| 2 | `image_only` | not run | EfficientNet-B3 baseline; does the graph branch add anything? |
| 3 | `concat` | not run | Plain fusion vs the full fusion stack |
| 4 | `no_uncert` | not run | Does the MC-dropout gate help? (gate fixed at 0.5/0.5) |
| 5 | `no_trans` | not run | Is the 5.3 M-parameter, 2-token transformer needed? |
| 6 | `graph_only` | not run | Graph branch alone |
| 7 | `single_gcn` | not run | Three GNN operators vs GCN only (α/β learned ≈ ⅓) |
| 8 | `no_recal` | not run | Recalibration gates |

- **Compute:** Kaggle gives about 30 GPU-hours per week. One `full` fold took **6.81 h** on a T4, at about 17 min per epoch, which is dominated by the 232 ms/image CPU graph pyramid. Each fold therefore needs its own session. Every graph-using ablation costs about the same. `image_only` skips graph construction (`PlaceholderGraph`) and should be several times faster. Log every finished run in `results/grouped_cv/README.md`.
- **Statistics:** all runs share the same grouped folds (`fold_assignment_grouped.csv`), so the out-of-fold predictions can be compared pairwise with McNemar's test. This uses the `*_predictions.csv` files.

## Smoke test (any machine, CPU)
```bash
BT_SMOKE=1 BT_PRETRAINED=0 BT_DATA_PATH=/path/to/tiny_dataset BT_OUTPUT_DIR=/tmp/out BT_ABLATION=full python code/brain_tumor_cv_v2.py
```
`BT_SMOKE=1` shrinks the run (2 epochs, batch 8, 3 TTA views, 3 MC passes, 0 workers). `BT_COMPLEXITY=0` skips the latency measurement.

## Explainability: `xai_gradcam_occlusion.py`
Grad-CAM++ and occlusion explanations for the five grouped-CV models, with deletion/insertion faithfulness
scores, a brain-focus score and a cascading-randomisation sanity check. Inference only, one Kaggle session (GPU T4, Internet on).

Inputs: the dataset `grouped-cv-models` (5 × `grouped_full_model_fold_k.pth`, `fold_assignment_grouped.csv`,
optionally the 5 `grouped_full_fold_k_predictions.csv`) and `my-data221`.
Outputs: `/kaggle/working/xai_results/` and `/kaggle/working/xai_results.zip`.

Checked locally against `brain_tumor_cv_v2.py`: identical logits (max difference 9e-9 with gate dropout off), and
the vectorised graph features match `GraphPyramid` exactly. The 20 MC-dropout masks of the gate are frozen
(seed 42), so every explanation is deterministic.
