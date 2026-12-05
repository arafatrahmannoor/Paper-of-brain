# ============================================================================
# REBUILD THE PAPER FIGURE FROM A FINISHED XAI RUN (no model, no GPU)
# ============================================================================
# Reads xai_metrics_all_folds.csv and fold_k/maps.npz from the output of the
# notebook that ran code/xai_gradcam_occlusion.py, and the MRI images from my-data221.
#
# Selection rules (stated in the caption, so the figure is not cherry-picked):
#   - Correct: for each class, the correctly classified image of the faithfulness set
#     whose occlusion insertion AUC is closest to the class median (a typical case).
#   - Errors: the most confident misclassifications, at most one per duplicate group.
#
# Kaggle: Add Input -> Your Work -> the XAI notebook (its output), plus my-data221.
# Accelerator: None (CPU) is enough. Run time: about 1 minute.
# ============================================================================
import os
import glob

import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INPUT_ROOT = os.environ.get("BT_INPUT_ROOT", "/kaggle/input")
OUT_DIR = os.environ.get("BT_FIG_OUT", "/kaggle/working")
N_ERRORS = 4
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
NICE = {"glioma": "glioma", "meningioma": "meningioma", "notumor": "no tumour", "pituitary": "pituitary"}
RESIZE = transforms.Resize((224, 224))


def find_one(pattern):
    hits = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", pattern), recursive=True))
    # prefer the run-2 output folder if several runs are attached
    hits = sorted(hits, key=lambda h: ("xai_results_v2" not in h, h))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {INPUT_ROOT}. Attach the XAI notebook output as input.")
    return hits[0]


def load_maps():
    csv = find_one("xai_metrics_all_folds.csv")
    root = os.path.dirname(csv)
    print("results:", root)
    maps = {}
    for f in sorted(glob.glob(os.path.join(root, "fold_*", "maps.npz"))):
        z = np.load(f, allow_pickle=True)
        for p, c, o in zip(z["paths"], z["gradcampp"], z["occlusion"]):
            maps[str(p)] = (c.astype(np.float32), o.astype(np.float32))
    print(f"maps loaded for {len(maps)} images")
    return pd.read_csv(csv), maps


def find_image(path):
    if os.path.exists(path):
        return path
    tail = path.replace("\\", "/").split("Epic and CSCR hospital Dataset/")[-1]
    hits = glob.glob(os.path.join(INPUT_ROOT, "**", "Epic and CSCR hospital Dataset", tail), recursive=True)
    if not hits:
        raise FileNotFoundError(path)
    return hits[0]


def load_rgb224(path):
    with Image.open(find_image(path)) as im:
        return np.asarray(RESIZE(im.convert("RGB")), dtype=np.uint8)


def norm01(m):
    m = np.clip(m, 0, None)
    return m / m.max() if m.max() > 0 else m


def overlay(ax, arr, sal, title=""):
    ax.imshow(arr)
    if sal is not None:
        ax.imshow(norm01(sal), cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def select(df):
    df = df.drop_duplicates("path").copy()
    picks = []
    faith = df[(df["in_faith_set"] == 1) & (df["true"] == df["pred"])]
    for c in CLASSES:
        sub = faith[faith["true"] == c]
        if sub.empty:
            print(f"no correctly classified {c} image in the faithfulness set; skipped")
            continue
        med = sub["ins_auc_occlusion"].median()
        picks.append(sub.iloc[int(np.argmin((sub["ins_auc_occlusion"] - med).abs().to_numpy()))])
    errs = df[df["true"] != df["pred"]].sort_values("conf", ascending=False)
    errs = errs.drop_duplicates("group")
    picks += [r for _, r in errs.head(N_ERRORS).iterrows()]
    return pd.DataFrame(picks)


def main():
    df, maps = load_maps()
    sel = select(df)
    print(sel[["fold", "file", "family", "group", "true", "pred", "conf"]].to_string(index=False))
    n = len(sel)
    fig, axes = plt.subplots(3, n, figsize=(1.9 * n, 6.1), squeeze=False)
    for j, (_, r) in enumerate(sel.iterrows()):
        arr = load_rgb224(r["path"])
        cam, occ = maps[r["path"]]
        head = f"({chr(97 + j)}) {NICE[r['true']]}"
        if r["true"] != r["pred"]:
            head += f"\n→ {NICE[r['pred']]}"
        head += f"\np = {r['conf']:.2f}"
        overlay(axes[0, j], arr, None, head)
        overlay(axes[1, j], arr, cam)
        overlay(axes[2, j], arr, occ)
    for r, name in enumerate(["MRI", "Grad-CAM++", "Occlusion"]):
        axes[r, 0].text(-0.08, 0.5, name, transform=axes[r, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=10)
    fig.tight_layout()
    n_ok = int((sel["true"] == sel["pred"]).sum())
    if 0 < n_ok < n:  # separator between correct cases and errors
        x = (axes[0, n_ok - 1].get_position().x1 + axes[0, n_ok].get_position().x0) / 2
        fig.add_artist(plt.Line2D([x, x], [0.02, 0.98], color="0.5", lw=1, ls="--"))
    base = os.path.join(OUT_DIR, "fig_xai_examples_v2")
    fig.savefig(base + ".png", dpi=300)
    fig.savefig(base + ".pdf")
    sel.drop(columns=[c for c in sel.columns if c.startswith(("del_", "ins_", "brain_share_r"))]).to_csv(
        base + "_selection.csv", index=False)
    print("saved", base + ".png / .pdf / _selection.csv")


if __name__ == "__main__":
    main()
