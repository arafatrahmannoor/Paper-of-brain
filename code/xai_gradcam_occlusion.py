# ============================================================================
# EXPLAINABILITY FOR THE GROUPED-CV MODELS: GRAD-CAM++ AND OCCLUSION
# ============================================================================
# What this script does, for every fold in FOLDS:
#   1. Loads grouped_full_model_fold_k.pth (the leak-free model of that fold).
#   2. Takes only that fold's TEST images, so every explanation is out-of-fold.
#   3. Grad-CAM++ on the last EfficientNet-B3 feature map (image stream; the
#      gradient flows back through recalibration, transformer, gate and classifier).
#   4. Occlusion with 28 x 28 px patches (= the 8 x 8 level of the graph pyramid),
#      stride 14. Occluding a patch changes the CNN input AND the graph node
#      descriptors, so occlusion explains the WHOLE dual-stream model.
#   5. Faithfulness: deletion and insertion AUC (Petsiuk et al., 2018) for
#      Grad-CAM++, occlusion and a random map, on a stratified sample with at most
#      one image per duplicate group. Pixels are removed in 14 x 14 px blocks (the
#      finest graph level) for every map, so the random baseline is not penalised by
#      salt-and-pepper noise. Reported for all classes and for tumour classes only.
#      Paired Wilcoxon tests against the random map.
#      Class sensitivity: correlation between the maps for the predicted and the
#      runner-up class (inside the brain).
#   6. Brain-focus: share of positive saliency that lies inside the brain mask.
#   7. Sanity check (Adebayo et al., 2018): cascading weight randomisation,
#      Spearman correlation between original and randomised maps, inside the brain
#      mask (and over the whole image, for comparison).
#   8. Figures: one panel per selected image, plus a paper figure across folds.
#
# MC dropout in the gate stays active in eval mode, so the trained model is random.
# Here the 20 MC-dropout masks are sampled once (seed 42) and frozen, so the
# explained function is deterministic; the gate still averages 20 samples.
# Explanations use the identity view (no TTA).
#
# Kaggle: GPU T4, Internet ON, inputs grouped-cv-models and my-data221.
# Run time: about 6-10 min per fold on a T4.
# ============================================================================

import os
import gc
import re
import sys
import glob
import json
import time
import copy
import random
import shutil
import subprocess
import warnings

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION
# ============================================================================
DATA_ROOT = os.environ.get(
    "BT_DATA_PATH",
    "/kaggle/input/datasets/arafatrahmann/my-data221/Epic and CSCR hospital Dataset",
)
MODEL_DIR = os.environ.get("BT_MODEL_DIR", "/kaggle/input/datasets/arafatrahmann/grouped-cv-models")
OUT_DIR = os.environ.get("BT_XAI_OUT", "/kaggle/working/xai_results_v2")

FOLDS = [1, 2, 3, 4, 5]          # e.g. [3] to run one fold only
N_CORRECT_PER_CLASS = 2          # correct examples per class per fold (figure panels)
N_ERRORS = 6                     # most confident errors per fold (figure panels)
N_FAITH_PER_CLASS = 25           # images per class per fold for deletion/insertion AUC
SANITY_FOLD = 1                  # fold used for the randomisation sanity check
N_SANITY = 16                    # images in the sanity check

OCC_PATCH = 28                   # occlusion window (px); 28 = 8 x 8 graph level
OCC_STRIDE = 14
N_STEPS = 16                     # deletion / insertion steps (16 blocks = 6.25% of the image each)
DI_BLOCK = 14                    # deletion / insertion block size (px) = finest graph level
BATCH = 64                       # forward batch size
SEED = 42
MC_PASSES = 20
MC_DROPOUT = 0.20
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DATASET_ANCHOR = "Epic and CSCR hospital Dataset/"

if os.environ.get("BT_SMOKE") == "1":   # tiny CPU test only
    FOLDS = [int(f) for f in os.environ.get("BT_FOLDS", "1").split(",")]
    N_CORRECT_PER_CLASS, N_ERRORS, N_FAITH_PER_CLASS, N_SANITY, BATCH = 1, 2, 2, 3, 16


# ============================================================================
# SETUP
# ============================================================================
def install_torch_geometric():
    try:
        import torch_geometric  # noqa: F401
        return
    except ImportError:
        pass
    print("Installing torch_geometric ...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch-geometric"])


install_torch_geometric()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision import transforms
from torch_geometric.data import Data
from torch_geometric.nn import (
    GCNConv, GATConv, TransformerConv,
    global_mean_pool, global_max_pool, global_add_pool,
)
from scipy import ndimage
from scipy.stats import spearmanr, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def set_seed(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))


def trapezoid(y, dx):
    y = np.asarray(y, dtype=np.float64)
    return float(dx * (y.sum() - 0.5 * (y[0] + y[-1])))


# ============================================================================
# MODEL: copied from code/brain_tumor_cv_v2.py ("full" model; state_dict keys match)
# ============================================================================
class GraphPyramid:
    SCALES = [4, 8, 16]

    def create_graph(self, pil_img):
        img = pil_img.convert("L").resize((224, 224))
        img = np.asarray(img, dtype=np.float32)
        features, edges = [], []
        node_offset = 0
        for scale_idx, grid_size in enumerate(self.SCALES):
            patch_h = 224 // grid_size
            patch_w = 224 // grid_size
            for i in range(grid_size):
                for j in range(grid_size):
                    patch = img[i * patch_h:(i + 1) * patch_h, j * patch_w:(j + 1) * patch_w]
                    features.append(self._extract_features(patch, i, j, grid_size))
            for i in range(grid_size):
                for j in range(grid_size):
                    curr = node_offset + i * grid_size + j
                    for di, dj in [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < grid_size and 0 <= nj < grid_size:
                            edges.append([curr, node_offset + ni * grid_size + nj])
            if scale_idx > 0:
                prev_grid = self.SCALES[scale_idx - 1]
                prev_offset = sum(s * s for s in self.SCALES[:scale_idx])
                ratio = grid_size // prev_grid
                for i in range(grid_size):
                    for j in range(grid_size):
                        curr = node_offset + i * grid_size + j
                        parent = prev_offset + (i // ratio) * prev_grid + (j // ratio)
                        edges.append([curr, parent])
                        edges.append([parent, curr])
            node_offset += grid_size * grid_size
        return Data(
            x=torch.tensor(features, dtype=torch.float32),
            edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous(),
        )

    @staticmethod
    def _extract_features(patch, row, col, grid_size):
        mean, std = patch.mean(), patch.std()
        pmin, pmax = patch.min(), patch.max()
        median, var = np.median(patch), patch.var()
        gx = np.gradient(patch, axis=0)
        gy = np.gradient(patch, axis=1)
        grad_mag = np.sqrt(gx**2 + gy**2)
        p25, p50, p75, p90 = [np.percentile(patch, p) for p in [25, 50, 75, 90]]
        total = patch.size
        bright = (patch > 128).sum() / total
        dark = (patch < 64).sum() / total
        above_mean = (patch > mean).sum() / total
        mid_range = ((patch > 64) & (patch < 192)).sum() / total
        very_bright = (patch > 192).sum() / total
        norm_row, norm_col = row / grid_size, col / grid_size
        dist_center = np.sqrt((norm_row - 0.5) ** 2 + (norm_col - 0.5) ** 2)
        return [
            mean / 255.0, std / 255.0, pmin / 255.0, pmax / 255.0, median / 255.0,
            var / (255.0**2), p25 / 255.0, p50 / 255.0, p75 / 255.0, p90 / 255.0,
            np.abs(gx).mean() / 255.0, np.abs(gy).mean() / 255.0, grad_mag.mean() / 255.0,
            bright, dark, above_mean, mid_range, very_bright,
            norm_row, norm_col, dist_center, (row + col) / (2.0 * grid_size),
            grid_size / 16.0, 1.0 / grid_size,
        ]


class MultiPathGNN(nn.Module):
    def __init__(self, in_channels=24, hidden_dim=128, out_channels=384):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(in_channels, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.GELU())
        self.gcn1 = GCNConv(hidden_dim, hidden_dim)
        self.gat1 = GATConv(hidden_dim, hidden_dim, heads=4, concat=False, dropout=0.1)
        self.trans1 = TransformerConv(hidden_dim, hidden_dim, heads=4, concat=False, dropout=0.1)
        self.bn_gcn1 = nn.BatchNorm1d(hidden_dim)
        self.bn_gat1 = nn.BatchNorm1d(hidden_dim)
        self.bn_trans1 = nn.BatchNorm1d(hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        self.gat2 = GATConv(hidden_dim, hidden_dim, heads=2, concat=False, dropout=0.1)
        self.trans2 = TransformerConv(hidden_dim, hidden_dim, heads=2, concat=False, dropout=0.1)
        self.bn_gcn2 = nn.BatchNorm1d(hidden_dim)
        self.bn_gat2 = nn.BatchNorm1d(hidden_dim)
        self.bn_trans2 = nn.BatchNorm1d(hidden_dim)
        self.bn_residual = nn.BatchNorm1d(hidden_dim)
        self.alpha = nn.Parameter(torch.zeros(3))
        self.beta = nn.Parameter(torch.zeros(3))
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, out_channels), nn.BatchNorm1d(out_channels), nn.GELU(), nn.Dropout(0.2),
        )

    def forward(self, x, edge_index, batch):
        x = self.input_proj(x)
        w1 = F.softmax(self.alpha, dim=0)
        w2 = F.softmax(self.beta, dim=0)
        h_gcn1 = F.gelu(self.bn_gcn1(self.gcn1(x, edge_index)))
        h_gat1 = F.gelu(self.bn_gat1(self.gat1(x, edge_index)))
        h_tr1 = F.gelu(self.bn_trans1(self.trans1(x, edge_index)))
        h1 = w1[0] * h_gcn1 + w1[1] * h_gat1 + w1[2] * h_tr1
        h1 = F.dropout(h1, p=0.2, training=self.training)
        h_gcn2 = F.gelu(self.bn_gcn2(self.gcn2(h1, edge_index)))
        h_gat2 = F.gelu(self.bn_gat2(self.gat2(h1, edge_index)))
        h_tr2 = F.gelu(self.bn_trans2(self.trans2(h1, edge_index)))
        h2 = w2[0] * h_gcn2 + w2[1] * h_gat2 + w2[2] * h_tr2
        h2 = F.dropout(self.bn_residual(h2 + h1), p=0.15, training=self.training)
        pooled = torch.cat(
            [global_mean_pool(h2, batch), global_max_pool(h2, batch), global_add_pool(h2, batch)], dim=1
        )
        return self.output_head(pooled)


class CNNBackbone(nn.Module):
    def __init__(self, out_channels=384):
        super().__init__()
        from torchvision.models import efficientnet_b3
        backbone = efficientnet_b3(weights=None)  # trained weights come from the checkpoint
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.projection = nn.Sequential(
            nn.Flatten(), nn.Linear(1536, 768), nn.BatchNorm1d(768), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(768, out_channels), nn.BatchNorm1d(out_channels), nn.GELU(),
        )

    def forward(self, x):
        return self.projection(self.features(x))


class DynamicRecalibration(nn.Module):
    def __init__(self, channels=384):
        super().__init__()
        self.cg_g = nn.Sequential(nn.Linear(channels, channels // 16), nn.GELU(), nn.Linear(channels // 16, channels), nn.Sigmoid())
        self.cg_i = nn.Sequential(nn.Linear(channels, channels // 16), nn.GELU(), nn.Linear(channels // 16, channels), nn.Sigmoid())
        self.sg = nn.Sequential(nn.Linear(channels, channels // 4), nn.LayerNorm(channels // 4), nn.GELU(), nn.Linear(channels // 4, channels), nn.Sigmoid())
        self.cmg = nn.Sequential(nn.Linear(channels * 2, channels), nn.LayerNorm(channels), nn.GELU(), nn.Linear(channels, channels), nn.Sigmoid())
        self.ln_g = nn.LayerNorm(channels)
        self.ln_i = nn.LayerNorm(channels)

    def forward(self, g_f, i_f):
        g_c = g_f * self.cg_g(g_f)
        i_c = i_f * self.cg_i(i_f)
        g_s = g_c * self.sg(g_c)
        i_s = i_c * self.sg(i_c)
        cross_weight = self.cmg(torch.cat([g_s, i_s], dim=1))
        return self.ln_g(g_s * cross_weight + g_f), self.ln_i(i_s * cross_weight + i_f)


class CrossModalTransformer(nn.Module):
    def __init__(self, dim=384, num_layers=3, num_heads=8, dropout=0.05):
        super().__init__()
        self.modality_embedding = nn.Parameter(torch.zeros(1, 2, dim))
        nn.init.normal_(self.modality_embedding, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attn": nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True),
                "ln1": nn.LayerNorm(dim),
                "ffn": nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim)),
                "ln2": nn.LayerNorm(dim),
            })
            for _ in range(num_layers)
        ])

    def forward(self, g, i):
        x = torch.stack([g, i], dim=1) + self.modality_embedding
        for layer in self.layers:
            attn_out, _ = layer["attn"](x, x, x, need_weights=False)
            x = layer["ln1"](x + attn_out)
            x = layer["ln2"](x + layer["ffn"](x))
        return x[:, 0, :], x[:, 1, :]


class FrozenMCGate(nn.Module):
    """UncertaintyGuidedGate with the 20 MC-dropout masks sampled once and frozen.
    Same parameters and formula as training; the same masks are used for every image."""

    def __init__(self, dim=384, num_classes=4, mc_passes=MC_PASSES, dropout_p=MC_DROPOUT):
        super().__init__()
        self.mc_passes = mc_passes
        self.dropout_p = dropout_p
        self.g_head = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, num_classes))
        self.i_head = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, num_classes))
        self.log_tau = nn.Parameter(torch.tensor(0.0))
        gen = torch.Generator().manual_seed(SEED)
        keep = (torch.rand(2, mc_passes, 1, dim, generator=gen) >= dropout_p).float() / (1.0 - dropout_p)
        self.register_buffer("mask_g", keep[0], persistent=False)
        self.register_buffer("mask_i", keep[1], persistent=False)

    def _mc_uncertainty(self, features, head, mask):
        mc_probs = F.softmax(head(features.unsqueeze(0) * mask).float(), dim=-1)  # [T, B, C]
        return mc_probs.mean(dim=0), mc_probs.var(dim=0, unbiased=False).mean(dim=1, keepdim=True)

    def forward(self, g_f, i_f):
        _, u_g = self._mc_uncertainty(g_f, self.g_head, self.mask_g)
        _, u_i = self._mc_uncertainty(i_f, self.i_head, self.mask_i)
        u = torch.cat([u_g, u_i], dim=1)
        u = u / (u.mean(dim=1, keepdim=True) + 1e-8)
        tau = F.softplus(self.log_tau) + 1e-6
        w = F.softmax(-u / tau, dim=1)
        return g_f * w[:, 0:1], i_f * w[:, 1:2], w


class BrainTumorClassifier(nn.Module):
    def __init__(self, num_classes=4, feature_dim=384):
        super().__init__()
        self.g_enc = MultiPathGNN(out_channels=feature_dim)
        self.i_enc = CNNBackbone(out_channels=feature_dim)
        self.recal = DynamicRecalibration(channels=feature_dim)
        self.trans = CrossModalTransformer(dim=feature_dim, num_layers=3, num_heads=8)
        self.uncert = FrozenMCGate(dim=feature_dim, num_classes=num_classes)
        self.clf = nn.Sequential(
            nn.Linear(feature_dim * 2, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(0.4),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, gx, gei, gb, image, return_gate=False):
        g = self.g_enc(gx, gei, gb)
        i = self.i_enc(image)
        g, i = self.recal(g, i)
        g, i = self.trans(g, i)
        g, i, w = self.uncert(g, i)
        logits = self.clf(torch.cat([g, i], dim=1))
        return (logits, w) if return_gate else logits


def load_model(fold):
    hits = sorted(glob.glob(f"/kaggle/input/**/grouped_full_model_fold_{fold}.pth", recursive=True))
    path = os.path.join(MODEL_DIR, f"grouped_full_model_fold_{fold}.pth")
    path = path if os.path.exists(path) else (hits[0] if hits else path)
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
    model = BrainTumorClassifier()
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("uncert.mask_")]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch. Missing: {missing[:5]} Unexpected: {unexpected[:5]}")
    print(f"  loaded {path}")
    return model.to(DEVICE).eval()


# ============================================================================
# FAST INPUT PIPELINE (same features as GraphPyramid, vectorised; checked at start)
# ============================================================================
EDGE_INDEX = GraphPyramid().create_graph(Image.new("RGB", (224, 224))).edge_index.numpy()
N_NODES = 336
assert EDGE_INDEX.shape == (2, 3004), EDGE_INDEX.shape
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
RESIZE = transforms.Resize((224, 224))


def fast_graph_features(gray):
    """gray: (224, 224) float32. Returns (336, 24) float32, same order as GraphPyramid."""
    out = []
    for s in GraphPyramid.SCALES:
        p = 224 // s
        blocks = gray.reshape(s, p, s, p).transpose(0, 2, 1, 3)       # (s, s, p, p)
        flat = blocks.reshape(s * s, p * p)
        mean = flat.mean(1)
        gx = np.gradient(blocks, axis=2).reshape(s * s, -1)
        gy = np.gradient(blocks, axis=3).reshape(s * s, -1)
        q = np.percentile(flat, [25, 50, 75, 90], axis=1)
        ii, jj = np.meshgrid(np.arange(s), np.arange(s), indexing="ij")
        r, c = ii.ravel() / s, jj.ravel() / s
        f = np.stack([
            mean / 255.0, flat.std(1) / 255.0, flat.min(1) / 255.0, flat.max(1) / 255.0,
            np.median(flat, axis=1) / 255.0, flat.var(1) / 255.0**2,
            q[0] / 255.0, q[1] / 255.0, q[2] / 255.0, q[3] / 255.0,
            np.abs(gx).mean(1) / 255.0, np.abs(gy).mean(1) / 255.0,
            np.sqrt(gx**2 + gy**2).mean(1) / 255.0,
            (flat > 128).mean(1), (flat < 64).mean(1), (flat > mean[:, None]).mean(1),
            ((flat > 64) & (flat < 192)).mean(1), (flat > 192).mean(1),
            r, c, np.sqrt((r - 0.5) ** 2 + (c - 0.5) ** 2), (ii.ravel() + jj.ravel()) / (2.0 * s),
            np.full(s * s, s / 16.0), np.full(s * s, 1.0 / s),
        ], axis=1)
        out.append(f)
    return np.concatenate(out).astype(np.float32)


def load_rgb224(path):
    with Image.open(path) as im:
        return np.asarray(RESIZE(im.convert("RGB")), dtype=np.uint8).copy()


def make_inputs(arrs):
    """arrs: (n, 224, 224, 3) uint8 -> model inputs on DEVICE."""
    n = len(arrs)
    img = torch.from_numpy(np.ascontiguousarray(arrs)).permute(0, 3, 1, 2).float().div_(255.0)
    img = (img - MEAN) / STD
    feats = [fast_graph_features(np.asarray(Image.fromarray(a).convert("L"), dtype=np.float32)) for a in arrs]
    x = torch.from_numpy(np.concatenate(feats))
    ei = torch.from_numpy(np.concatenate([EDGE_INDEX + k * N_NODES for k in range(n)], axis=1))
    b = torch.arange(n).repeat_interleave(N_NODES)
    return x.to(DEVICE), ei.to(DEVICE), b.to(DEVICE), img.to(DEVICE)


@torch.inference_mode()
def predict(model, arrs, return_gate=False):
    probs, gates = [], []
    for k in range(0, len(arrs), BATCH):
        logits, w = model(*make_inputs(arrs[k:k + BATCH]), return_gate=True)
        probs.append(F.softmax(logits.float(), 1).cpu().numpy())
        gates.append(w.float().cpu().numpy())
    probs = np.concatenate(probs)
    return (probs, np.concatenate(gates)) if return_gate else probs


def check_fast_graph(paths):
    gp = GraphPyramid()
    worst = 0.0
    for p in paths:
        a = load_rgb224(p)
        ref = gp.create_graph(Image.fromarray(a)).x.numpy()
        fast = fast_graph_features(np.asarray(Image.fromarray(a).convert("L"), dtype=np.float32))
        worst = max(worst, float(np.abs(ref - fast).max()))
    print(f"  graph feature check: max |fast - original| = {worst:.2e}")
    assert worst < 1e-4, "fast graph features do not match GraphPyramid"


# ============================================================================
# EXPLANATION METHODS
# ============================================================================
def gradcam_pp(model, arrs, targets):
    """Grad-CAM++ (Chattopadhay et al., 2018) on the last EfficientNet-B3 feature map."""
    layer = model.i_enc.features[0]
    store = {}
    handle = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    maps = []
    try:
        for k in range(0, len(arrs), 16):
            x, ei, b, img = make_inputs(arrs[k:k + 16])
            t = torch.as_tensor(targets[k:k + 16], device=DEVICE)
            with torch.enable_grad():
                logits = model(x, ei, b, img)
                act = store["act"]
                score = logits.gather(1, t[:, None]).sum()
                grad = torch.autograd.grad(score, act)[0]
            act, grad = act.detach(), grad.detach()
            g2, g3 = grad.pow(2), grad.pow(3)
            denom = 2 * g2 + act.sum(dim=(2, 3), keepdim=True) * g3
            alpha = g2 / torch.where(denom != 0, denom, torch.ones_like(denom))
            alpha = torch.where(grad != 0, alpha, torch.zeros_like(alpha))
            weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
            maps.append(cam[:, 0].cpu().numpy())
    finally:
        handle.remove()
    return np.concatenate(maps).astype(np.float32)


def occlusion_maps(model, arr, base_probs):
    """Occlusion for all four classes from the same 225 forward passes.
    Returns (4, 224, 224): mean drop in each class probability over every window covering a pixel."""
    pos = list(range(0, 224 - OCC_PATCH + 1, OCC_STRIDE))
    variants, boxes = [], []
    for y in pos:
        for x in pos:
            a = arr.copy()
            a[y:y + OCC_PATCH, x:x + OCC_PATCH] = 0
            variants.append(a)
            boxes.append((y, x))
    probs = predict(model, np.stack(variants))                     # (225, 4)
    acc = np.zeros((4, 224, 224), np.float64)
    cnt = np.zeros((224, 224), np.float64)
    for (y, x), p in zip(boxes, probs):
        acc[:, y:y + OCC_PATCH, x:x + OCC_PATCH] += (np.asarray(base_probs) - p)[:, None, None]
        cnt[y:y + OCC_PATCH, x:x + OCC_PATCH] += 1
    return (acc / np.maximum(cnt, 1)).astype(np.float32)


def deletion_insertion(model, arr, target, saliency, rng):
    """Block-wise deletion and insertion on the 16 x 16 grid of 14 x 14 px blocks
    (the finest graph level). Blocks are ranked by mean saliency; the random baseline
    removes contiguous blocks too, so all maps face the same kind of perturbation.
    Deletion: most salient blocks set to black first.
    Insertion: start from a blurred image and restore the most salient blocks first.
    Returns AUC of the target-class probability over 0..100% of the image."""
    g, b = 224 // DI_BLOCK, DI_BLOCK
    block_sal = saliency.reshape(g, b, g, b).mean(axis=(1, 3)).ravel()
    order = np.argsort(-(block_sal + 1e-9 * rng.random(block_sal.size)))
    blurred = np.asarray(Image.fromarray(arr).filter(ImageFilter.GaussianBlur(10)))
    dels, ins = [], []
    for k in range(N_STEPS + 1):
        sel = np.zeros(g * g, bool)
        sel[order[: int(round(k / N_STEPS * g * g))]] = True
        pm = np.repeat(np.repeat(sel.reshape(g, g), b, axis=0), b, axis=1)
        d = arr.copy(); d[pm] = 0
        i = blurred.copy(); i[pm] = arr[pm]
        dels.append(d); ins.append(i)
    p = predict(model, np.stack(dels + ins))[:, target]
    p_del, p_ins = p[:N_STEPS + 1], p[N_STEPS + 1:]
    return trapezoid(p_del, 1 / N_STEPS), trapezoid(p_ins, 1 / N_STEPS), p_del, p_ins


def masked_spearman(a, b, mask, k=4):
    """Spearman correlation of two maps on 4 x 4 px blocks inside the brain mask only."""
    m = block_mean(mask.astype(np.float32), k) > 0.5
    if m.sum() < 10:
        return float("nan")
    return float(spearmanr(block_mean(a, k)[m], block_mean(b, k)[m]).correlation)


def brain_mask(arr):
    g = np.asarray(Image.fromarray(arr).convert("L"))
    m = ndimage.binary_fill_holes(ndimage.binary_opening(g > 20, iterations=2))
    lab, n = ndimage.label(m)
    if n == 0:
        return np.ones_like(m, bool)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def inside_share(saliency, mask):
    pos = np.clip(saliency, 0, None)
    tot = pos.sum()
    return float(pos[mask].sum() / tot) if tot > 0 else float("nan")


# ============================================================================
# DATA SELECTION
# ============================================================================
def family(name):
    if re.match(r"^[GMPN]_\d+", name): return "G/M/P/N_###"
    if re.match(r"^Tr-\w\w_\d+", name): return "Tr-xx"
    if re.match(r"^Te-\w\w_\d+", name): return "Te-xx"
    if re.match(r"^(gg|m\d?|p) \(\d+\)", name): return "gg/m/p (n)"
    if re.match(r"^image ?\(\d+\)", name): return "image(n)"
    if re.match(r"^\d+\.(jpg|jpeg|png)$", name, re.I): return "#.jpg"
    if re.match(r"^(N\d+|\d+ no)", name): return "N#/# no"
    return "other"


def local_path(p):
    p = str(p).replace("\\", "/")
    return os.path.join(DATA_ROOT, p.split(DATASET_ANCHOR, 1)[1]) if DATASET_ANCHOR in p else p


def fold_table(fold, model):
    """Test images of this fold with the saved TTA predictions (or identity-view ones)."""
    hits = glob.glob(f"/kaggle/input/**/grouped_full_fold_{fold}_predictions.csv", recursive=True)
    if hits:
        df = pd.read_csv(hits[0])
        df["path"] = df["path"].map(local_path)
        df["conf"] = df[[f"prob_{c}" for c in CLASSES]].max(axis=1)
        print(f"  saved predictions: {hits[0]}")
        return df[["path", "true_index", "pred_index", "conf", "group"]].copy()
    fa = glob.glob("/kaggle/input/**/fold_assignment_grouped.csv", recursive=True)
    fa = fa[0] if fa else os.path.join(MODEL_DIR, "fold_assignment_grouped.csv")
    df = pd.read_csv(fa)
    df = df[df["test_fold"] == fold].copy()
    df["path"] = df["path"].map(local_path)
    print(f"  no saved predictions CSV found; predicting {len(df)} test images (identity view) ...")
    probs = []
    for k in range(0, len(df), 256):
        probs.append(predict(model, np.stack([load_rgb224(p) for p in df["path"].iloc[k:k + 256]])))
    probs = np.concatenate(probs)
    df["true_index"] = df["label"].astype(int)
    df["pred_index"] = probs.argmax(1)
    df["conf"] = probs.max(1)
    df["group"] = -1
    return df[["path", "true_index", "pred_index", "conf", "group"]].copy()


def select(df, fold):
    rng = np.random.default_rng(SEED + fold)
    df = df.reset_index(drop=True)
    df["correct"] = df["true_index"] == df["pred_index"]
    vis = []
    for c in range(4):
        pool = df.index[(df["true_index"] == c) & df["correct"]].to_numpy()
        vis += [("correct", i) for i in rng.choice(pool, min(N_CORRECT_PER_CLASS, len(pool)), replace=False)]
    errs = df[~df["correct"]].sort_values("conf", ascending=False)
    vis += [("error", i) for i in errs.index[:N_ERRORS]]
    faith = []
    for c in range(4):
        sub = df[df["true_index"] == c].sample(frac=1.0, random_state=SEED + fold)
        if (sub["group"] >= 0).any():
            sub = sub.drop_duplicates("group")          # at most one image per duplicate group
        faith += list(sub.index[:N_FAITH_PER_CLASS])
    return df, vis, faith


# ============================================================================
# FIGURES
# ============================================================================
def norm01(m):
    m = np.clip(m, 0, None)
    return m / m.max() if m.max() > 0 else m


def overlay(ax, arr, sal, title):
    ax.imshow(arr)
    if sal is not None:
        ax.imshow(norm01(sal), cmap="jet", alpha=0.45, vmin=0, vmax=1)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def panel(path_png, arr, info, cam, occ, cam_true):
    n = 4 if cam_true is not None else 3
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.3))
    overlay(axes[0], arr, None, f"{info['file']}\ntrue {info['true']} | pred {info['pred']} ({info['conf']:.3f})")
    overlay(axes[1], arr, cam, f"Grad-CAM++ ({info['pred']})")
    overlay(axes[2], arr, occ, f"Occlusion ({info['pred']})")
    if cam_true is not None:
        overlay(axes[3], arr, cam_true, f"Grad-CAM++ (true: {info['true']})")
    fig.tight_layout()
    fig.savefig(path_png, dpi=150)
    plt.close(fig)


def paper_figure(items, path_base):
    """Columns = examples; rows = MRI, Grad-CAM++, occlusion."""
    if not items:
        return
    n = len(items)
    fig, axes = plt.subplots(3, n, figsize=(1.9 * n, 6.0), squeeze=False)
    for j, it in enumerate(items):
        label = f"({chr(97 + j)}) {it['true']}" + ("" if it["true"] == it["pred"] else f"\n→ {it['pred']}") + f"\np = {it['conf']:.2f}"
        overlay(axes[0, j], it["arr"], None, label)
        overlay(axes[1, j], it["arr"], it["cam"], "")
        overlay(axes[2, j], it["arr"], it["occ"], "")
    for r, name in enumerate(["MRI", "Grad-CAM++", "Occlusion"]):
        axes[r, 0].text(-0.08, 0.5, name, transform=axes[r, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=10)
    fig.tight_layout()
    fig.savefig(path_base + ".png", dpi=300)
    fig.savefig(path_base + ".pdf")
    plt.close(fig)


# ============================================================================
# SANITY CHECK: CASCADING RANDOMISATION
# ============================================================================
def reinit_(module, seed):
    torch.manual_seed(seed)
    for m in module.modules():
        if isinstance(m, nn.MultiheadAttention):
            m._reset_parameters()
        elif hasattr(m, "reset_parameters") and m is not module or (m is module and hasattr(m, "reset_parameters")):
            try:
                m.reset_parameters()
            except Exception:
                pass
        for name in ("alpha", "beta", "modality_embedding"):
            p = getattr(m, name, None)
            if isinstance(p, nn.Parameter):
                with torch.no_grad():
                    p.normal_(0.0, 1.0 if name != "modality_embedding" else 0.02)


def sanity_stages(model):
    f = model.i_enc.features[0]
    return [
        ("classifier", [model.clf]),
        ("+ fusion (gate, transformer, recalibration)", [model.uncert, model.trans, model.recal]),
        ("+ projection head and graph stream", [model.i_enc.projection, model.g_enc]),
        ("+ EfficientNet blocks 6-8", [f[6], f[7], f[8]]),
        ("+ all of EfficientNet", [f]),
    ]


def block_mean(m, k=4):
    return m.reshape(224 // k, k, 224 // k, k).mean(axis=(1, 3)).ravel()


def run_sanity(model, arrs, targets, cams, occs, fold_dir):
    rows = []
    rand_model = copy.deepcopy(model)
    examples = [(arrs[0], cams[0], occs[0], "trained")]
    base_probs = predict(model, arrs)
    masks = [brain_mask(a) for a in arrs]
    for s, (name, mods) in enumerate(sanity_stages(rand_model)):
        for m in mods:
            reinit_(m, SEED + 100 + s)
        rand_model.eval()
        cam_r = gradcam_pp(rand_model, arrs, targets)
        p_r = predict(rand_model, arrs)
        occ_r = np.stack([occlusion_maps(rand_model, a, p_r[k])[t] for k, (a, t) in enumerate(zip(arrs, targets))])
        for k in range(len(arrs)):
            rows.append({
                "stage": s + 1, "randomised": name, "image": k,
                "spearman_gradcampp_brain": masked_spearman(cams[k], cam_r[k], masks[k]),
                "spearman_occlusion_brain": masked_spearman(occs[k], occ_r[k], masks[k]),
                "spearman_gradcampp_whole": float(spearmanr(block_mean(cams[k]), block_mean(cam_r[k])).correlation),
                "spearman_occlusion_whole": float(spearmanr(block_mean(occs[k]), block_mean(occ_r[k])).correlation),
                "pred_agrees_with_trained": int(p_r[k].argmax() == base_probs[k].argmax()),
            })
        examples.append((arrs[0], cam_r[0], occ_r[0], name))
        print(f"    sanity stage {s + 1}: {name}")
    sdf = pd.DataFrame(rows)
    sdf.to_csv(os.path.join(fold_dir, "sanity_randomisation.csv"), index=False)
    cols = ["spearman_gradcampp_brain", "spearman_occlusion_brain",
            "spearman_gradcampp_whole", "spearman_occlusion_whole", "pred_agrees_with_trained"]
    summ = sdf.groupby(["stage", "randomised"])[cols].agg(["mean", "std"])
    summ.to_csv(os.path.join(OUT_DIR, "sanity_summary.csv"))
    print(sdf.groupby(["stage", "randomised"])[cols].mean().round(3).to_string())

    fig, axes = plt.subplots(2, len(examples), figsize=(2.0 * len(examples), 4.3))
    for j, (a, c, o, name) in enumerate(examples):
        overlay(axes[0, j], a, c, name if len(name) < 28 else name[:26] + "…")
        overlay(axes[1, j], a, o, "")
    axes[0, 0].text(-0.08, 0.5, "Grad-CAM++", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
    axes[1, 0].text(-0.08, 0.5, "Occlusion", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig_xai_sanity.png"), dpi=300)
    fig.savefig(os.path.join(OUT_DIR, "fig_xai_sanity.pdf"))
    plt.close(fig)
    del rand_model
    return summ


# ============================================================================
# MAIN
# ============================================================================
def run_fold(fold):
    t0 = time.time()
    print(f"\n{'=' * 70}\nFOLD {fold}\n{'=' * 70}")
    fold_dir = os.path.join(OUT_DIR, f"fold_{fold}")
    os.makedirs(os.path.join(fold_dir, "panels"), exist_ok=True)
    model = load_model(fold)
    df, vis, faith = select(fold_table(fold, model), fold)
    check_fast_graph(df["path"].iloc[:3].tolist())

    vis_idx = [i for _, i in vis]
    todo = list(dict.fromkeys(vis_idx + faith))
    arrs = np.stack([load_rgb224(df.at[i, "path"]) for i in todo])
    probs, gates = predict(model, arrs, return_gate=True)
    targets = probs.argmax(1)
    trues = df.loc[todo, "true_index"].to_numpy()
    agree = float(np.mean(targets == df.loc[todo, "pred_index"].to_numpy()))
    print(f"  {len(todo)} images | identity-view prediction agrees with saved prediction for {agree:.1%}")

    cams = gradcam_pp(model, arrs, targets)
    runner = np.argsort(probs, axis=1)[:, -2]            # second most probable class
    cams_runner = gradcam_pp(model, arrs, runner)
    wrong = np.where(targets != trues)[0]
    cams_true = {}
    if len(wrong):
        for k, m in zip(wrong, gradcam_pp(model, arrs[wrong], trues[wrong])):
            cams_true[k] = m
    occ_all = [occlusion_maps(model, a, probs[k]) for k, a in enumerate(arrs)]
    occs = np.stack([o[t] for o, t in zip(occ_all, targets)])
    occs_runner = np.stack([o[r] for o, r in zip(occ_all, runner)])
    del occ_all
    print(f"  maps done ({time.time() - t0:.0f} s)")

    rng = np.random.default_rng(SEED + fold)
    rows, curves = [], []
    for k, i in enumerate(todo):
        name = os.path.basename(df.at[i, "path"])
        mask = brain_mask(arrs[k])
        rand_map = rng.random((224, 224)).astype(np.float32)
        row = {
            "fold": fold, "path": df.at[i, "path"], "file": name, "family": family(name),
            "group": int(df.at[i, "group"]), "true": CLASSES[trues[k]], "pred": CLASSES[targets[k]],
            "saved_pred": CLASSES[int(df.at[i, "pred_index"])], "conf": float(probs[k, targets[k]]),
            "w_image": float(gates[k, 1]), "in_faith_set": int(i in faith), "brain_area_share": float(mask.mean()),
            "runner_up": CLASSES[runner[k]],
            # class sensitivity: low = the map for the predicted class differs from the map for the runner-up class
            "spearman_pred_vs_runner_gradcampp": masked_spearman(cams[k], cams_runner[k], mask),
            "spearman_pred_vs_runner_occlusion": masked_spearman(occs[k], occs_runner[k], mask),
        }
        for mname, sal in (("gradcampp", cams[k]), ("occlusion", occs[k]), ("random", rand_map)):
            row[f"brain_share_{mname}"] = inside_share(sal, mask)
            if i in faith:
                d_auc, i_auc, pd_, pi_ = deletion_insertion(model, arrs[k], targets[k], sal, rng)
                row[f"del_auc_{mname}"], row[f"ins_auc_{mname}"] = d_auc, i_auc
                curves.append({"fold": fold, "image": k, "method": mname,
                               "deletion": pd_.tolist(), "insertion": pi_.tolist()})
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(fold_dir, "xai_metrics.csv"), index=False)
    with open(os.path.join(fold_dir, "curves.json"), "w") as f:
        json.dump(curves, f)
    np.savez_compressed(os.path.join(fold_dir, "maps.npz"), paths=np.array(res["path"]),
                        gradcampp=cams.astype(np.float16), occlusion=occs.astype(np.float16))
    print(f"  faithfulness done ({time.time() - t0:.0f} s)")

    paper_items = []
    for kind, i in vis:
        k = todo.index(i)
        info = res.iloc[k]
        tag = f"{kind}_{info['true']}_to_{info['pred']}_{re.sub(r'[^A-Za-z0-9_.-]', '_', info['file'])}"
        panel(os.path.join(fold_dir, "panels", tag + ".png"), arrs[k], info, cams[k], occs[k], cams_true.get(k))
        paper_items.append({"kind": kind, "fold": fold, "arr": arrs[k], "cam": cams[k], "occ": occs[k],
                            "true": info["true"], "pred": info["pred"], "conf": info["conf"],
                            "true_index": int(trues[k])})

    if fold == SANITY_FOLD:
        print("  sanity check (cascading randomisation) ...")
        sel = [todo.index(i) for i in faith[:: max(1, len(faith) // N_SANITY)]][:N_SANITY]
        run_sanity(model, arrs[sel], targets[sel], cams[sel], occs[sel], fold_dir)

    del model
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  fold {fold} finished in {(time.time() - t0) / 60:.1f} min")
    return res, paper_items


def faith_table(f, all_res):
    rows = []
    for m in ("gradcampp", "occlusion", "random"):
        rows.append({
            "method": m,
            "deletion_auc_mean": f[f"del_auc_{m}"].mean(), "deletion_auc_sd": f[f"del_auc_{m}"].std(),
            "insertion_auc_mean": f[f"ins_auc_{m}"].mean(), "insertion_auc_sd": f[f"ins_auc_{m}"].std(),
            "brain_share_mean": all_res[f"brain_share_{m}"].mean(),
        })
    return pd.DataFrame(rows)


def wilcoxon_lines(f):
    out = []
    for a, b in (("gradcampp", "random"), ("occlusion", "random"), ("occlusion", "gradcampp")):
        for metric in ("del_auc", "ins_auc"):
            x, y = f[f"{metric}_{a}"], f[f"{metric}_{b}"]
            try:
                p = wilcoxon(x, y).pvalue
            except ValueError:
                p = float("nan")
            out.append(f"  {metric:8s} {a:10s} vs {b:10s}: median diff {np.median(x - y):+.4f}, p = {p:.2e}")
    return out


def summarise(all_res):
    f = all_res[all_res["in_faith_set"] == 1]
    tumour = f[f["true"] != "notumor"]
    lines = [f"Faithfulness on {len(f)} test images ({f['fold'].nunique()} folds, at most one image per duplicate group)",
             f"Deletion/insertion on {224 // DI_BLOCK} x {224 // DI_BLOCK} blocks of {DI_BLOCK} px, {N_STEPS} steps", ""]
    tab = faith_table(f, all_res)
    tab.to_csv(os.path.join(OUT_DIR, "faithfulness_summary.csv"), index=False)
    lines.append("ALL CLASSES")
    lines.append(tab.round(4).to_string(index=False))
    lines.append("\nDeletion AUC: lower is better. Insertion AUC: higher is better.")
    lines.append(f"Brain area share (chance level for brain_share): {all_res['brain_area_share'].mean():.3f}")
    lines.append("\nPaired Wilcoxon signed-rank tests (all classes):")
    lines += wilcoxon_lines(f)
    lines.append(f"\nTUMOUR CLASSES ONLY (n = {len(tumour)}; for 'no tumour' there is no lesion evidence to delete)")
    ttab = faith_table(tumour, all_res[all_res["true"] != "notumor"])
    ttab.to_csv(os.path.join(OUT_DIR, "faithfulness_summary_tumour.csv"), index=False)
    lines.append(ttab.round(4).to_string(index=False))
    lines.append("\nPaired Wilcoxon signed-rank tests (tumour classes):")
    lines += wilcoxon_lines(tumour)
    lines.append("\nClass sensitivity: Spearman (inside brain) between the map for the predicted class and the map")
    lines.append("for the runner-up class. Lower = more class-specific.")
    for m in ("gradcampp", "occlusion"):
        s = f[f"spearman_pred_vs_runner_{m}"]
        lines.append(f"  {m:10s}: mean {s.mean():.3f} (SD {s.std():.3f}), median {s.median():.3f}")
    lines.append("\nPer fold (mean):")
    cols = [f"{m}_auc_{n}" for m in ("del", "ins") for n in ("gradcampp", "occlusion", "random")]
    lines.append(f.groupby("fold")[cols].mean().round(4).to_string())
    lines.append("\nPer class (mean, faithfulness set):")
    lines.append(f.groupby("true")[cols].mean().round(4).to_string())
    text = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "faithfulness_summary.txt"), "w") as fh:
        fh.write(text)
    print("\n" + text)


def main():
    t0 = time.time()
    all_res, items = [], []
    for fold in FOLDS:
        res, it = run_fold(fold)
        all_res.append(res)
        items += it
    all_res = pd.concat(all_res, ignore_index=True)
    all_res.to_csv(os.path.join(OUT_DIR, "xai_metrics_all_folds.csv"), index=False)
    summarise(all_res)

    # Paper figure: one correct example per class + the four most confident errors.
    correct = [next((it for it in items if it["kind"] == "correct" and it["true_index"] == c), None) for c in range(4)]
    errors = sorted([it for it in items if it["kind"] == "error"], key=lambda it: -it["conf"])[:4]
    paper_figure([it for it in correct if it] + errors, os.path.join(OUT_DIR, "fig_xai_examples"))

    shutil.make_archive(OUT_DIR, "zip", OUT_DIR) if OUT_DIR.startswith("/kaggle") else None
    print(f"\nAll done in {(time.time() - t0) / 60:.1f} min. Outputs in {OUT_DIR}")


if __name__ == "__main__":
    main()
