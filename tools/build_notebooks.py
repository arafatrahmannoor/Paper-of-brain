#!/usr/bin/env python3
"""Build and execute the result notebooks in notebooks/ (code together with its output).

Usage:  python3 tools/build_notebooks.py          (run from the repository root)
Needs:  pip install nbformat nbclient ipykernel nbconvert  (plus requirements.txt)

The notebooks read the files saved by the Kaggle runs (results/) and recompute every number of the paper.
Each notebook is executed and saved with its outputs, and an HTML copy is written next to it.
"""
import os

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
OUT = os.path.join(ROOT, 'notebooks')
md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell

SETUP = """import os, json, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
os.chdir('..') if os.path.basename(os.getcwd()) == 'notebooks' else None
pd.set_option('display.width', 160)
pd.set_option('display.max_columns', 30)
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']"""

# --------------------------------------------------------------------------------------------- notebook 1
nb1 = [
    md("""# 1. Training results: grouped cross-validation (final) and the original image-level run

**Code that produced these results:** `code/brain_tumor_cv_v2.py`, run on Kaggle (GPU Tesla T4), one session per
fold (`FOLD_TO_RUN = 0 … 4`). Each run saved its metrics (`*_metrics.json`), per-image predictions
(`*_predictions.csv`) and confusion matrix to `results/grouped_cv/`.

This notebook loads those saved outputs and shows them: the duplicate groups and the fold split, the training
curves, the test results per fold and the learned fusion parameters. Training itself took about 7 hours per fold
on a GPU, so it is not re-run here."""),
    code(SETUP),
    md("## 1.1 Duplicate groups and the grouped split\n"
       "`build_groups()` merged file-name copies and perceptual-hash near-duplicates into groups; "
       "`StratifiedGroupKFold` then kept every group inside one test fold."),
    code("""groups = pd.read_csv('results/grouped_cv/groups.csv')
folds = pd.read_csv('results/grouped_cv/fold_assignment_grouped.csv')
sizes = groups.groupby('group').size()
print(f'images: {len(groups):,}   groups: {groups.group.nunique():,}   '
      f'groups with more than one image: {(sizes > 1).sum():,}   largest group: {sizes.max()}')
m = groups.merge(folds[['sample_index', 'test_fold']], on='sample_index')
folds_per_group = m.groupby('group').test_fold.nunique()
print('groups that appear in more than one test fold:', int((folds_per_group > 1).sum()))
conf = pd.read_csv('results/grouped_cv/near_duplicate_label_conflicts.csv')
print('near-duplicate pairs with different labels:', len(conf))
display(pd.crosstab(m.test_fold, m.label.map(dict(enumerate(CLASSES))), margins=True))"""),
    md("## 1.2 Training curves\nLoss and accuracy per epoch on the training and validation sets. "
       "The checkpoint with the lowest validation loss (marked) was kept and evaluated on the test fold."),
    code("""metrics = {k: json.load(open(f'results/grouped_cv/grouped_full_fold_{k}_metrics.json')) for k in range(1, 6)}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for k, js in metrics.items():
    h = pd.DataFrame(js['history'])
    for ax, col in zip(axes, ['loss', 'acc']):
        line, = ax.plot(h.epoch, h['val_' + col], label=f'fold {k} validation')
        ax.plot(h.epoch, h['train_' + col], ls='--', color=line.get_color(), alpha=0.5)
        best = h[h.epoch == js['best_epoch']]
        ax.plot(best.epoch, best['val_' + col], 'o', color=line.get_color())
axes[0].set(title='Loss (dashed: training, solid: validation)', xlabel='epoch', ylabel='loss')
axes[1].set(title='Accuracy (dot: selected checkpoint)', xlabel='epoch', ylabel='accuracy', ylim=(0.5, 1.0))
axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()"""),
    code("""for k, js in metrics.items():
    h = pd.DataFrame(js['history'])
    print(f"fold {k}: best epoch {js['best_epoch']} of {js['epochs_run']} run, "
          f"{h.minutes.mean():.1f} min per epoch, {h.minutes.sum() / 60:.2f} h in total")"""),
    md("## 1.3 Test results per fold (Table IV of the paper)"),
    code("""rows = []
for k, js in metrics.items():
    rows.append({'fold': k, 'test images': js['num_test_samples'], 'train': js['n_train'], 'val': js['n_val'],
                 'accuracy %': 100 * js['accuracy'], 'precision %': 100 * js['macro_precision'],
                 'recall %': 100 * js['macro_recall'], 'F1 %': 100 * js['macro_f1'],
                 'ECE': js['ece'], 'Brier': js['brier'], 'best epoch': js['best_epoch']})
table = pd.DataFrame(rows).set_index('fold')
display(table.round(4))
summary = table[['accuracy %', 'precision %', 'recall %', 'F1 %', 'ECE', 'Brier']].agg(['mean', 'std'])
display(summary.round(4))"""),
    md("## 1.4 Confusion matrix of each fold"),
    code("""for k in range(1, 6):
    cm = pd.read_csv(f'results/grouped_cv/grouped_full_fold_{k}_confusion_matrix.csv', header=None)
    cm.index = ['true ' + c for c in CLASSES]
    cm.columns = ['predicted ' + c for c in CLASSES]
    print(f'fold {k}'); display(cm)"""),
    md("## 1.5 Per-image predictions\nEvery test image has its class probabilities, the gate weights and the "
       "uncertainty of each stream. First rows of fold 1:"),
    code("""pred = pd.concat([pd.read_csv(f'results/grouped_cv/grouped_full_fold_{k}_predictions.csv').assign(fold=k)
                  for k in range(1, 6)])
pred['image'] = pred.path.str.split('/').str[-1]
display(pred[['fold', 'image', 'true_class', 'pred_class', 'prob_glioma', 'prob_meningioma', 'prob_notumor',
              'prob_pituitary', 'w_graph', 'w_image', 'group']].head(10))
print(f'{len(pred):,} out-of-fold predictions, {int((pred.true_index != pred.pred_index).sum())} errors, '
      f'pooled accuracy {100 * (pred.true_index == pred.pred_index).mean():.2f}%')"""),
    md("## 1.6 Learned fusion parameters and model size (Table VII and Section VI-H)"),
    code("""rows = []
for k, js in metrics.items():
    rows.append({'fold': k, 'tau': js['tau'],
                 'softmax(alpha) GCN/GAT/TR': np.round(js['softmax_alpha'], 3),
                 'softmax(beta) GCN/GAT/TR': np.round(js['softmax_beta'], 3),
                 'mean w_image': pred[pred.fold == k].w_image.mean()})
display(pd.DataFrame(rows).set_index('fold'))
display(pd.Series(metrics[1]['complexity'], name='fold 1 model'))"""),
    md("""## 1.7 The original run: `code/brain_tumor_cv.py` (image-level split)
This is the first version of the code, with the same proposed model, run before the duplicate analysis. It split
the images at image level (`StratifiedKFold`), so copies of one slice could fall in both training and test sets.
Its held-out predictions are in `results/oof_predictions/`. The paper reports it as the comparison run."""),
    code("""from sklearn.metrics import f1_score
rows = []
for k in range(1, 6):
    v1 = pd.read_csv(f'results/oof_predictions/fold_{k}_predictions.csv')
    rows.append({'fold': k, 'test images': len(v1),
                 'accuracy %': 100 * (v1.true_index == v1.pred_index).mean(),
                 'macro F1 %': 100 * f1_score(v1.true_index, v1.pred_index, average='macro'),
                 'errors': int((v1.true_index != v1.pred_index).sum())})
v1_table = pd.DataFrame(rows).set_index('fold')
display(v1_table.round(2))
display(v1_table[['accuracy %', 'macro F1 %']].agg(['mean', 'std']).round(2))
print('Same model, grouped split (section 1.3): 96.54 +- 1.71 %. The gap comes from duplicated images; '
      'see notebook 2.')"""),
]

# --------------------------------------------------------------------------------------------- notebook 2
nb2 = [
    md("""# 2. Pooled results, leakage analysis and figures of the paper

**Code:** `tools/paper_grouped_numbers.py`. It reads the per-image predictions of the grouped run
(`results/grouped_cv/`) and of the earlier image-level run (`results/oof_predictions/`, produced by
`code/brain_tumor_cv.py`) and computes:

- pooled accuracy with group-bootstrap confidence intervals (10,000 resamples);
- per-class results (Table V);
- the image-level versus grouped comparison with McNemar tests (Table VI);
- error clustering by group, calibration, and Figs. 5–6."""),
    code(SETUP),
    code("""%run tools/paper_grouped_numbers.py"""),
    md("## Output of the script"),
    code("""display(Markdown(open('results/grouped_cv/paper_numbers.md').read()))"""),
    md("## Fig. 5: pooled confusion matrix"),
    code("""display(Image('results/grouped_cv/fig_confusion_grouped.png', width=520))"""),
    md("## Fig. 6: reliability diagram"),
    code("""display(Image('results/grouped_cv/fig_reliability_grouped.png', width=480))"""),
]

# --------------------------------------------------------------------------------------------- notebook 3
nb3 = [
    md("""# 3. Explainability results: Grad-CAM++ and occlusion

**Code that produced the explanations:** `code/xai_gradcam_occlusion.py`, run on Kaggle (GPU T4). For each of the five
grouped-CV models it computed Grad-CAM++ and occlusion maps of 100 held-out images, the deletion and insertion
curves, and the cascading-randomisation test. Results: `results/xai/`.

**Code for the statistics below:** `tools/xai_stats_report.py` (bootstrap confidence intervals, Wilcoxon tests
with Holm correction, rank-biserial effect sizes)."""),
    code(SETUP),
    code("""%run tools/xai_stats_report.py"""),
    md("## Per-image results saved by the Kaggle run"),
    code("""xm = pd.read_csv('results/xai/xai_metrics_all_folds.csv')
print(xm.shape)
display(xm.head())"""),
    md("## Statistical report (Tables VIII–XI of the paper)"),
    code("""display(Markdown(open('results/xai/xai_statistical_report.md').read()))"""),
    md("## Fig. 7: deletion and insertion curves"),
    code("""display(Image('results/xai/fig_xai_curves.png', width=900))"""),
    md("## Fig. 8: explanation examples (`code/xai_make_figure.py`)"),
    code("""display(Image('results/xai/fig_xai_examples_v2.png', width=1000))"""),
    md("## Fig. 9: cascading randomisation"),
    code("""display(Image('results/xai/fig_xai_sanity.png', width=1000))"""),
]

os.makedirs(OUT, exist_ok=True)
for name, cells in [('01_training_results', nb1), ('02_paper_results', nb2), ('03_explainability_results', nb3)]:
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    NotebookClient(nb, timeout=1200, kernel_name='python3', resources={'metadata': {'path': ROOT}}).execute()
    path = os.path.join(OUT, name + '.ipynb')
    nbformat.write(nb, path)
    html, _ = HTMLExporter().from_notebook_node(nb)
    open(os.path.join(OUT, name + '.html'), 'w', encoding='utf8').write(html)
    print('wrote', path)
