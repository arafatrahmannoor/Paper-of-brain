# Statistical report for the Grad-CAM++ / occlusion explanations (grouped-CV models, run 2).
#
# Usage:  python3 tools/xai_stats_report.py [results/xai] [results/grouped_cv]
#
# Inputs:  results/xai/xai_metrics_all_folds.csv (per-image results of code/xai_gradcam_occlusion.py)
#          results/grouped_cv/grouped_full_fold_k_predictions.csv (gate weights, all 12,064 images)
#          optional: results/xai/**/fold_k/maps.npz and curves.json (activation area, confidence drop)
# Outputs: results/xai/statistics/*.csv and results/xai/xai_statistical_report.md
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
for c in [None] + CLASSES:
    s = d if c is None else d[d["true"] == c]
    r = {"Class": "All" if c is None else NICE[c], "N": len(s), "Brain area (chance)": s["brain_area_share"].mean()}
    for m, name in METHODS.items():
        x = describe(s[f"brain_share_{m}"])
        r[f"{name} mean"] = x["Mean"]
        r[f"{name} 95% CI"] = f"{x['95% CI lower']:.3f}–{x['95% CI upper']:.3f}"
    for m in ("gradcampp", "occlusion"):
        _, eff, p = paired(s[f"brain_share_{m}"].to_numpy(), s["brain_share_random"].to_numpy(), False)
        r[f"r {METHODS[m]} vs random"], r[f"p {METHODS[m]} vs random"] = eff, p
    rows.append(r)
tables["T4_brain_focus"] = pd.DataFrame(rows)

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

# --- T8 / T9: optional, from maps.npz and curves.json ---------------------------------------
run2 = os.path.join(XAI, "run2")
npz = sorted(glob.glob(os.path.join(XAI, "**", "fold_*", "maps.npz"), recursive=True))
if npz:
    rows = []
    for fpath in npz:
        z = np.load(fpath, allow_pickle=True)
        for p, cam, occ in zip(z["paths"], z["gradcampp"], z["occlusion"]):
            rec = {"path": str(p)}
            for name, m in (("gradcampp", cam), ("occlusion", occ)):
                m = np.clip(m.astype(np.float32), 0, None)
                m = m / m.max() if m.max() > 0 else m
                rec[f"{name}_area_pct"] = 100 * float((m >= 0.5).mean())
                rec[f"{name}_intensity"] = float(m.mean())
            rows.append(rec)
    mm = pd.DataFrame(rows).merge(f[["path", "true"]], on="path")
    t8 = []
    for c in [None] + CLASSES:
        s = mm if c is None else mm[mm["true"] == c]
        for name in ("gradcampp", "occlusion"):
            for col, label in ((f"{name}_area_pct", "Activation area (% of image, >= 0.5 of max)"),
                               (f"{name}_intensity", "Mean heatmap intensity")):
                t8.append({"Class": "All" if c is None else NICE[c], "Method": METHODS[name], "Metric": label,
                           **describe(s[col])})
    tables["T8_map_descriptives"] = pd.DataFrame(t8)
curves = sorted(glob.glob(os.path.join(XAI, "**", "fold_*", "curves.json"), recursive=True))
if curves:
    recs = []
    for cpath in curves:
        for c in json.load(open(cpath)):
            dl = np.asarray(c["deletion"])
            recs.append({"fold": c["fold"], "image": c["image"], "method": c["method"],
                         "drop_12_5_pct": 100 * (dl[0] - dl[2]) / dl[0], "drop_25_pct": 100 * (dl[0] - dl[4]) / dl[0]})
    cv = pd.DataFrame(recs)
    t9 = []
    for col, label in (("drop_12_5_pct", "Confidence drop after deleting the top 12.5% of blocks (%)"),
                       ("drop_25_pct", "Confidence drop after deleting the top 25% of blocks (%)")):
        wide = cv.pivot_table(index=["fold", "image"], columns="method", values=col)
        for m, name in METHODS.items():
            r = {"Metric": label, "Method": name, **describe(wide[m])}
            if m != "random":
                med, eff, p = paired(wide[m].to_numpy(), wide["random"].to_numpy(), False)
                r.update({"Effect size r": eff, "p vs random": p})
            t9.append(r)
    tables["T9_confidence_drop"] = pd.DataFrame(t9)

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
if not npz or not curves:
    md.append("_Activation-area statistics (T8) and confidence-drop statistics (T9) need the uploaded `fold_k/maps.npz` and "
              "`fold_k/curves.json` files._")
open(os.path.join(XAI, "xai_statistical_report.md"), "w").write("\n".join(md))
print("\n".join(md))
