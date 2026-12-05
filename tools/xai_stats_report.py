# Statistical report for the Grad-CAM++ / occlusion explanations (grouped-CV models, run 2).
#
# Usage:  python3 tools/xai_stats_report.py [results/xai] [results/grouped_cv]
#
# Inputs:  results/xai/xai_metrics_all_folds.csv (per-image results of code/xai_gradcam_occlusion.py)
#          results/grouped_cv/grouped_full_fold_k_predictions.csv (gate weights, all 12,064 images)
#          results/xai/fold_k_maps.npz and fold_k_curves.json (activation area, confidence drop, curve figure)
# Outputs: results/xai/statistics/*.csv, results/xai/xai_statistical_report.md, results/xai/fig_xai_curves.{png,pdf}
#
# Statistics: means with 95% percentile-bootstrap CIs (10,000 resamples, seed 42); paired
# Wilcoxon signed-rank tests with Holm correction within each table; effect size = matched-pairs
# rank-biserial correlation r (+1: the first method is better in every pair). The 500 faithfulness
# images hold at most one image per duplicate group, so they are treated as independent.
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

XAI = sys.argv[1] if len(sys.argv) > 1 else "results/xai"
GCV = sys.argv[2] if len(sys.argv) > 2 else "results/grouped_cv"
OUT = os.path.join(XAI, "statistics")
os.makedirs(OUT, exist_ok=True)
B, SEED = 10_000, 42
METHODS = {"gradcampp": "Grad-CAM++", "occlusion": "Occlusion", "random": "Random"}
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
NICE = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumour", "pituitary": "Pituitary"}


def boot_ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(SEED)
    means = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def describe(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    lo, hi = boot_ci(x)
    return {"N": len(x), "Mean": x.mean(), "SD": x.std(ddof=1), "95% CI lower": lo, "95% CI upper": hi,
            "Median": np.median(x)}


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def paired(a, b, lower_is_better):
    """Effect size and p for 'a is better than b' (sign follows the better direction)."""
    d = np.asarray(b - a if lower_is_better else a - b, float)
    ok = np.isfinite(d)
    d = d[ok]
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return float(np.median(d)), float(rank_biserial(d)), float(p)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


d = pd.read_csv(os.path.join(XAI, "xai_metrics_all_folds.csv"))
f = d[d["in_faith_set"] == 1].copy()
tum = f[f["true"] != "notumor"]
tables, md = {}, []

# --- T1: faithfulness, overall ------------------------------------------------------------
rows = []
for subset, s in (("All classes", f), ("Tumour classes", tum)):
    for metric, label, lower in (("del_auc", "Deletion AUC", True), ("ins_auc", "Insertion AUC", False)):
        for m, name in METHODS.items():
            r = {"Subset": subset, "Metric": label, "Method": name, **describe(s[f"{metric}_{m}"])}
            if m != "random":
                med, eff, p = paired(s[f"{metric}_{m}"].to_numpy(), s[f"{metric}_random"].to_numpy(), lower)
                r.update({"Median gain vs random": med, "Effect size r": eff, "p vs random": p})
            rows.append(r)
t1 = pd.DataFrame(rows)
mask = t1["p vs random"].notna()
t1.loc[mask, "p vs random (Holm)"] = holm(t1.loc[mask, "p vs random"])
tables["T1_faithfulness_overall"] = t1

# --- T2: Grad-CAM++ vs occlusion ------------------------------------------------------------
rows = []
for subset, s in (("All classes", f), ("Tumour classes", tum)):
    for metric, label, lower in (("del_auc", "Deletion AUC", True), ("ins_auc", "Insertion AUC", False)):
        med, eff, p = paired(s[f"{metric}_occlusion"].to_numpy(), s[f"{metric}_gradcampp"].to_numpy(), lower)
        rows.append({"Subset": subset, "Metric": label, "N": len(s), "Median gain, occlusion over Grad-CAM++": med,
                     "Effect size r": eff, "p": p})
t2 = pd.DataFrame(rows)
t2["p (Holm)"] = holm(t2["p"])
tables["T2_occlusion_vs_gradcampp"] = t2

# --- T3: faithfulness per class -------------------------------------------------------------
rows = []
for c in CLASSES:
    s = f[f["true"] == c]
    for metric, label, lower in (("del_auc", "Deletion AUC", True), ("ins_auc", "Insertion AUC", False)):
        r = {"Class": NICE[c], "N": len(s), "Metric": label}
        for m, name in METHODS.items():
            r[name] = f"{s[f'{metric}_{m}'].mean():.3f} ± {s[f'{metric}_{m}'].std():.3f}"
        for m in ("gradcampp", "occlusion"):
            _, eff, p = paired(s[f"{metric}_{m}"].to_numpy(), s[f"{metric}_random"].to_numpy(), lower)
            r[f"r {METHODS[m]} vs random"] = eff
            r[f"p {METHODS[m]} vs random"] = p
        rows.append(r)
t3 = pd.DataFrame(rows)
pcols = [c for c in t3.columns if c.startswith("p ")]
allp = holm(t3[pcols].to_numpy().ravel()).reshape(len(t3), len(pcols))
for j, c in enumerate(pcols):
    t3[c + " (Holm)"] = allp[:, j]
tables["T3_faithfulness_classwise"] = t3

# --- T4: brain focus ------------------------------------------------------------------------
rows = []
for c in ["all", "tumour"] + CLASSES:  # faithfulness set: independent images
    s = f if c == "all" else tum if c == "tumour" else f[f["true"] == c]
    lab = {"all": "All classes", "tumour": "Tumour classes"}.get(c, NICE.get(c))
    r = {"Class": lab, "N": len(s), "Brain area (chance)": s["brain_area_share"].mean()}
    for m, name in METHODS.items():
        x = describe(s[f"brain_share_{m}"])
        r[f"{name} mean"] = x["Mean"]
        r[f"{name} 95% CI"] = f"{x['95% CI lower']:.3f}–{x['95% CI upper']:.3f}"
    for m in ("gradcampp", "occlusion"):
        _, eff, p = paired(s[f"brain_share_{m}"].to_numpy(), s["brain_share_random"].to_numpy(), False)
        r[f"r {METHODS[m]} vs random"], r[f"p {METHODS[m]} vs random"] = eff, p
    rows.append(r)
t4 = pd.DataFrame(rows)
pcols = [c for c in t4.columns if c.startswith("p ")]
allp = holm(t4[pcols].to_numpy().ravel()).reshape(len(t4), len(pcols))
for j, c in enumerate(pcols):
    t4[c + " (Holm)"] = allp[:, j]
tables["T4_brain_focus"] = t4

# --- T5: class sensitivity ------------------------------------------------------------------
rows = []
for c in [None] + CLASSES:
    s = f if c is None else f[f["true"] == c]
    r = {"Class": "All" if c is None else NICE[c], "N": len(s)}
    for m in ("gradcampp", "occlusion"):
        x = describe(s[f"spearman_pred_vs_runner_{m}"])
        r[f"{METHODS[m]} mean rho"] = x["Mean"]
        r[f"{METHODS[m]} 95% CI"] = f"{x['95% CI lower']:.3f} to {x['95% CI upper']:.3f}"
        r[f"{METHODS[m]} median"] = x["Median"]
    _, eff, p = paired(s["spearman_pred_vs_runner_occlusion"].to_numpy(),
                       s["spearman_pred_vs_runner_gradcampp"].to_numpy(), True)
    r["r occlusion more class-specific"], r["p"] = eff, p
    rows.append(r)
tables["T5_class_sensitivity"] = pd.DataFrame(rows)

# --- T6: per-fold consistency ---------------------------------------------------------------
rows = []
for fold, s in f.groupby("fold"):
    r = {"Fold": fold, "N": len(s)}
    for metric in ("del_auc", "ins_auc"):
        for m, name in METHODS.items():
            r[f"{metric} {name}"] = s[f"{metric}_{m}"].mean()
    rows.append(r)
t6 = pd.DataFrame(rows)
for m in ("Grad-CAM++", "Occlusion"):
    t6[f"{m} beats random (del, ins)"] = [
        f"{'yes' if a < c else 'no'}, {'yes' if b > e else 'no'}"
        for a, b, c, e in zip(t6[f"del_auc {m}"], t6[f"ins_auc {m}"], t6["del_auc Random"], t6["ins_auc Random"])]
tables["T6_per_fold"] = t6

# --- T7: gate weights, all out-of-fold predictions ------------------------------------------
pr = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(GCV, "grouped_full_fold_*_predictions.csv")))])
pr["correct"] = pr["true_index"] == pr["pred_index"]
rows = []
for c in CLASSES:
    s = pr[pr["true_class"] == c]
    x = describe(s["w_image"])
    rows.append({"Class": NICE[c], "N": len(s), "Mean w_image": x["Mean"], "SD": x["SD"],
                 "95% CI": f"{x['95% CI lower']:.3f}–{x['95% CI upper']:.3f}", "Median": x["Median"],
                 "Mean w_image, correct": s.loc[s["correct"], "w_image"].mean(),
                 "Mean w_image, misclassified": s.loc[~s["correct"], "w_image"].mean(),
                 "N misclassified": int((~s["correct"]).sum())})
tables["T7_gate_weights"] = pd.DataFrame(rows)

# --- T8 / T9: from fold_k_maps.npz and fold_k_curves.json ----------------------------------
# "image" in a curves file is the row index into the maps file of the same fold.
path_fold = dict(zip(d["path"], d["fold"]))
npz = sorted(glob.glob(os.path.join(XAI, "**", "*maps*.npz"), recursive=True))
curves = sorted(glob.glob(os.path.join(XAI, "**", "*curves*.json"), recursive=True))
fold_paths = {}
if npz:
    rows = []
    for fpath in npz:
        z = np.load(fpath, allow_pickle=True)
        paths = [str(p) for p in z["paths"]]
        folds = {path_fold.get(p) for p in paths}
        assert len(folds) == 1, f"{fpath} mixes folds {folds}"
        fold_paths[folds.pop()] = paths
        for p, cam, occ in zip(paths, z["gradcampp"], z["occlusion"]):
            rec = {"path": p}
            for name, m in (("gradcampp", cam), ("occlusion", occ)):
                m = np.clip(m.astype(np.float32), 0, None)
                m = m / m.max() if m.max() > 0 else m
                rec[f"{name}_area_pct"] = 100 * float((m >= 0.5).mean())
                rec[f"{name}_intensity"] = float(m.mean())
            rows.append(rec)
    mm = pd.DataFrame(rows).merge(f[["path", "true"]], on="path")  # faithfulness set only (independent images)
    t8 = []
    for c in [None] + CLASSES:
        s = mm if c is None else mm[mm["true"] == c]
        for col, label in (("area_pct", "Activation area (% of image >= 0.5 of max)"),
                           ("intensity", "Mean heatmap intensity (map scaled to max 1)")):
            for name in ("gradcampp", "occlusion"):
                r = {"Class": "All" if c is None else NICE[c], "Metric": label, "Method": METHODS[name],
                     **describe(s[f"{name}_{col}"])}
                if name == "occlusion":  # two-sided paired test of the method difference
                    med, eff, p = paired(s[f"occlusion_{col}"].to_numpy(), s[f"gradcampp_{col}"].to_numpy(), False)
                    r.update({"Median difference, occlusion - Grad-CAM++": med, "Effect size r": eff,
                              "p occlusion vs Grad-CAM++": p})
                t8.append(r)
    t8 = pd.DataFrame(t8)
    mask = t8["p occlusion vs Grad-CAM++"].notna()
    t8.loc[mask, "p occlusion vs Grad-CAM++ (Holm)"] = holm(t8.loc[mask, "p occlusion vs Grad-CAM++"])
    tables["T8_map_descriptives"] = t8

STEPS = ((1, "6.25%"), (2, "12.5%"), (4, "25%"))
cv = None
if curves and fold_paths:
    recs = []
    for cpath in curves:
        for c in json.load(open(cpath)):
            dl, il = np.asarray(c["deletion"], float), np.asarray(c["insertion"], float)
            r = {"path": fold_paths[c["fold"]][c["image"]], "method": c["method"], "del": dl, "ins": il}
            for k, lab in STEPS:
                r[f"drop {lab}"] = 100 * (dl[0] - dl[k]) / dl[0]
            recs.append(r)
    cv = pd.DataFrame(recs).merge(f[["path", "true"]], on="path")
    assert len(cv) == 3 * len(f), "curves do not cover the faithfulness set"
    t9 = []
    for subset in ["All classes", "Tumour classes"] + CLASSES:
        s = (cv if subset == "All classes" else cv[cv["true"] != "notumor"] if subset == "Tumour classes"
             else cv[cv["true"] == subset])
        for k, lab in STEPS:
            wide = s.pivot_table(index="path", columns="method", values=f"drop {lab}")
            for m, name in METHODS.items():
                r = {"Subset": NICE.get(subset, subset), "Blocks deleted": lab, "Method": name, **describe(wide[m])}
                if m != "random":
                    med, eff, p = paired(wide[m].to_numpy(), wide["random"].to_numpy(), False)
                    r.update({"Median gain vs random (points)": med, "Effect size r": eff, "p vs random": p})
                if m == "occlusion":
                    _, eff, p = paired(wide["occlusion"].to_numpy(), wide["gradcampp"].to_numpy(), False)
                    r.update({"r occlusion vs Grad-CAM++": eff, "p occlusion vs Grad-CAM++": p})
                t9.append(r)
    t9 = pd.DataFrame(t9)
    for col in ("p vs random", "p occlusion vs Grad-CAM++"):
        mask = t9[col].notna()
        t9.loc[mask, col + " (Holm)"] = holm(t9.loc[mask, col])
    tables["T9_confidence_drop"] = t9

    # figure: mean deletion and insertion curves, tumour classes, 95% bootstrap bands
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    STYLE = {"gradcampp": ("#257de0", "-"), "occlusion": ("#f47230", "-"), "random": ("#8a8a8a", "--")}
    s = cv[cv["true"] != "notumor"]
    x = np.linspace(0, 1, len(s["del"].iloc[0]))
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    for ax, key, title, ylab in ((axes[0], "del", "Deletion (lower is better)", "Probability of predicted class"),
                                 (axes[1], "ins", "Insertion (higher is better)", None)):
        for m, name in METHODS.items():
            Y = np.stack(s.loc[s["method"] == m, key].to_numpy())
            idx = rng.integers(0, len(Y), (2000, len(Y)))
            lo, hi = np.percentile(Y[idx].mean(1), [2.5, 97.5], axis=0)
            col, ls = STYLE[m]
            auc = np.trapezoid(Y.mean(0), x)
            ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(x, Y.mean(0), color=col, ls=ls, lw=2, label=f"{name} (AUC {auc:.3f})")
        ax.set_title(title, fontsize=9, color="#191919")
        ax.set_xlabel("Fraction of 14-px blocks deleted" if key == "del" else "Fraction of 14-px blocks inserted",
                      fontsize=8, color="#666666")
        if ylab:
            ax.set_ylabel(ylab, fontsize=8, color="#666666")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.tick_params(labelsize=7, colors="#666666")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        ax.legend(fontsize=7, frameon=False, loc="upper right" if key == "del" else "lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(XAI, f"fig_xai_curves.{ext}"), dpi=300)
    plt.close(fig)

# --- write ----------------------------------------------------------------------------------
for k, v in tables.items():
    v.to_csv(os.path.join(OUT, f"{k}.csv"), index=False)


def mdtable(df, nd=3):
    df = df.copy()
    for c in df.columns:
        if c.startswith("p") and df[c].dtype != object:
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else fmt_p(v))
        elif df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    return df.to_markdown(index=False)


md.append("# Statistical report: Grad-CAM++ and occlusion explanations\n")
md.append("Generated by `tools/xai_stats_report.py` from `xai_metrics_all_folds.csv` (run 2).")
md.append(f"Faithfulness set: {len(f)} held-out images ({len(tum)} tumour), at most one per duplicate group.")
md.append("Means with 95% bootstrap CIs (10,000 resamples). Paired Wilcoxon signed-rank tests, Holm-corrected within")
md.append("each table. Effect size r = matched-pairs rank-biserial correlation; positive = the first method is better.\n")
for k, v in tables.items():
    md.append(f"## {k.replace('_', ' ')}\n")
    md.append(mdtable(v))
    md.append("")
if cv is None:
    md.append("_T8 and T9 need the fold_k_maps.npz and fold_k_curves.json files in results/xai._")
open(os.path.join(XAI, "xai_statistical_report.md"), "w").write("\n".join(md))
print("\n".join(md))
