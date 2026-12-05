# IEEE version of the manuscript

| File | What it is |
|---|---|
| `main.tex` | Manuscript in IEEEtran journal format: grouped (duplicate-aware) CV as the main result, image-level CV as the comparison, explainability analysis |
| `references.bib` | References. IEEEtran.bst numbers them in order of first citation |
| `main.pdf` | Compiled PDF of `main.tex` (15 pages) |
| `main.docx` | Word version of the same text (A4, single column), with editable Word equations numbered (1)–(19) |
| `figures/` | All figures used by `main.tex` (list below) |

## Build
- **Overleaf (recommended):** upload the whole `paper/` folder (or a zip of it) as a new project and press Recompile. Compiler: pdfLaTeX.
- **Local:** `pdflatex main && bibtex main && pdflatex main && pdflatex main`

The source compiles with no errors, no undefined references and no overfull boxes (TeX Live 2023).

### Word version
`main.docx` is generated from `main.tex`, so both always hold the same text and numbers. Every equation is a
native Word equation (double-click to edit) with its number on the right; figures are 300-dpi PNG; tables use
three horizontal rules; references are numbered as in the PDF. Rebuild it after any change to `main.tex`:

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main && cd ..
python3 tools/make_docx.py /tmp/docx_build && cp /tmp/docx_build/main.docx paper/
```

Do not copy text from the PDF into Word: the equations break. Edit `main.tex` (or edit `main.docx` directly if
a co-author works only in Word, and then stop regenerating it).

## Where the numbers come from
| Numbers | Script | Output |
|---|---|---|
| Grouped CV, image-level comparison, leakage table, error clustering, Figs. 5–6 | `tools/paper_grouped_numbers.py` | `results/grouped_cv/paper_numbers.md` |
| Explainability tables and Fig. 7 | `tools/xai_stats_report.py` | `results/xai/xai_statistical_report.md` |
| Fig. 8 (explanation examples) | `code/xai_make_figure.py` | `results/xai/fig_xai_examples_v2.*` |
| Explanation maps, faithfulness curves, sanity check | `code/xai_gradcam_occlusion.py` (Kaggle) | `results/xai/` |

## Before submission
Red text in the PDF marks an item still to be filled in:
- author names, affiliations and corresponding author;
- journal name;
- PyTorch and PyTorch Geometric versions;
- acknowledgment / author contributions / AI-tool disclosure.

The references were checked on 2026-12-05; see `reviews/reference-check.md`.

## Figures

| Fig. | Content | File |
|---|---|---|
| 1 | Class samples | `fig1_classes.png` |
| 2 | Study workflow (authors' diagram) | `fig_workflow.png` |
| 3 | Architecture (vector TikZ, edit text directly) | `fig_architecture.tex` |
| 4 | Graph pyramid on one slice | `fig3_graph_pyramid.png` |
| 5 | Pooled confusion matrix, grouped CV | `fig_confusion_grouped.pdf` |
| 6 | Reliability diagram, grouped CV | `fig_reliability_grouped.pdf` |
| 7 | Deletion and insertion curves | `fig_xai_curves.pdf` |
| 8 | Grad-CAM++ and occlusion examples | `fig_xai_examples.pdf` |
| 9 | Cascading randomisation | `fig_xai_sanity.png` |

`fig_confusion.pdf`, `fig4_reliability.pdf` and `fig5_confident_errors.png` belong to the earlier image-level
version and are no longer used.
