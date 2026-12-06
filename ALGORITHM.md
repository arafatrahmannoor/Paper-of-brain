# Algorithms

Pseudocode of the method in the paper, written to match the code line by line. Function names in brackets
point to `code/brain_tumor_cv_v2.py` (Algorithms 1–4) and `code/xai_gradcam_occlusion.py` (Algorithm 5).

---

## Algorithm 1. Duplicate-aware grouping  [`build_groups`]

**Input:** images x₁ … x_N with labels y₁ … y_N; Hamming threshold h = 5
**Output:** group id g_n for every image; list of near-duplicate pairs with different labels

```
1:  make a union–find set with one element per image
2:  for each image n:                                   ▷ offline-augmented copies
3:      if its file name has the form  X_###[_AUG_]  (X ∈ {G, M, P, N}):
4:          key ← (y_n, X, ###)
5:          if key was seen before at image m: union(n, m)  else remember key → n
6:  for each image n:                                   ▷ near-duplicates
7:      H_n ← 64-bit perceptual hash (pHash) of the greyscale image
8:  for every pair (a, b), a < b:
9:      if popcount(H_a XOR H_b) ≤ h:
10:         union(a, b)
11:         if y_a ≠ y_b: record (a, b) as a label conflict
12: g_n ← index of the root of n's set, renumbered 0 … G−1
13: return g, label conflicts
```

On the dataset this gives G = 3,873 groups and 108 label-conflict pairs.

---

## Algorithm 2. Grouped cross-validation and training  [`make_splits`, `make_val_split`, `main`, `train_epoch`]

**Input:** images, labels y, groups g; K = 5 folds; E = 30 epochs; patience P = 5
**Output:** five trained models; one out-of-fold prediction per image

```
1:  split the images into K test folds with StratifiedGroupKFold(K, shuffle, seed 42) on (y, g)
2:  for k = 1 … K:
3:      T_k ← test fold k;   R_k ← all other images
4:      split R_k into training set A_k and validation set V_k with
            StratifiedGroupKFold(12, shuffle, seed 42 + k), first split   ▷ ≈ 8% of the groups
5:      check that no group appears in both A_k and T_k
6:      initialise model f (Algorithm 3), EfficientNet-B3 from ImageNet weights
7:      optimiser ← AdamW(lr 3·10⁻⁴; 6·10⁻⁵ for attention layers; weight decay 0.01)
8:      schedule ← OneCycle(E epochs, 10% warm-up, cosine)
9:      best ← +∞;  wait ← 0
10:     for epoch e = 1 … E:
11:         augmentation: horizontal flip (p = 0.5); brightness and contrast jitter
                whose strength rises linearly over the first 15 epochs up to ±0.35
12:         for each mini-batch (x, y) of 36 images from A_k:
13:             build the graph pyramid of every image (Algorithm 3, step 1)
14:             (z, z_g, z_i) ← f(x)                       ▷ main and two auxiliary logits
15:             clip all logits to [−20, 20]
16:             L ← CE_ls(z, y) + 0.15 · ½ (CE_ls(z_g, y) + CE_ls(z_i, y))   ▷ label smoothing 0.03
17:             update f with mixed precision, gradient norm clipped at 1.0; step the schedule
18:         ℓ_val ← mean loss on V_k (gate dropout with a fixed random seed)
19:         if ℓ_val < best:  best ← ℓ_val;  keep a copy of f;  wait ← 0
20:         else:  wait ← wait + 1;  if wait ≥ P: stop training
21:     reload the kept copy of f
22:     for each image x in T_k:  p(x) ← Predict(f, x)   (Algorithm 4)
23: concatenate the predictions of the five test folds → 12,064 out-of-fold predictions
```

---

## Algorithm 3. Forward pass of the dual-stream model  [`GraphPyramid`, `BrainTumorClassifier.forward`]

**Input:** RGB slice x resized to 224 × 224
**Output:** class logits z ∈ ℝ⁴ (and auxiliary logits z_g, z_i during training)

```
    ▷ 1. Graph pyramid (CPU)
1:  for s ∈ {4, 8, 16}: cut the greyscale image into s × s patches; each patch is a node
2:  node features (24 per node): intensity statistics, gradients, intensity proportions, position and scale
3:  edges: 8 neighbours within a level; parent ↔ child between consecutive levels   ▷ 336 nodes, 3,004 edges
    ▷ 2. Graph stream
4:  h⁰ ← GELU(BN(Linear₂₄→₁₂₈(node features)))
5:  h¹ ← Dropout₀.₂( Σ_m softmax(a)_m · GELU(BN(op¹_m(h⁰, E))) ),   m ∈ {GCN, GAT, TransformerConv}
6:  h² ← Dropout₀.₁₅( BN( h¹ + Σ_m softmax(b)_m · GELU(BN(op²_m(h¹, E))) ) )
7:  g ← GELU(BN(Linear([mean-pool, max-pool, sum-pool](h²)))) with dropout 0.2      ▷ g ∈ ℝ³⁸⁴
    ▷ 3. Image stream
8:  i ← projection head(EfficientNet-B3(x)):  1,536 → 768 → 384                      ▷ i ∈ ℝ³⁸⁴
    ▷ 4. Dynamic recalibration
9:  g_c ← g ⊙ σ(M_g(g));     i_c ← i ⊙ σ(M_i(i))                ▷ modality gates
10: g_s ← g_c ⊙ σ(M_s(g_c)); i_s ← i_c ⊙ σ(M_s(i_c))            ▷ shared gate
11: m ← σ(M_c([g_s ‖ i_s]))                                      ▷ cross-modal gate
12: g_r ← LN(g_s ⊙ m + g);   i_r ← LN(i_s ⊙ m + i)
    ▷ 5. Two-token cross-modal transformer
13: X ← [g_r, i_r] + modality embeddings
14: repeat 3 times:  X ← LN(X + MHA₈(X));  X ← LN(X + FFN(X))
15: (z_g_vec, z_i_vec) ← the two output tokens
    ▷ 6. MC-dropout uncertainty gate
16: for m ∈ {g, i}:
17:     for t = 1 … 20:  p_m⁽ᵗ⁾ ← softmax(H_m(Dropout₀.₂(z_m_vec)))
18:     u_m ← mean over classes of the variance over t of p_m⁽ᵗ⁾
19: ũ_m ← u_m / (½(u_g + u_i) + 10⁻⁸)
20: [w_g, w_i] ← softmax(−[ũ_g, ũ_i] / τ),   τ = softplus(ρ) + 10⁻⁶ (learned)
    ▷ 7. Classifier
21: z ← MLP([w_g · z_g_vec ‖ w_i · z_i_vec]):  768 → 512 → 256 → 4
22: if training: also return z_g ← H_g(z_g_vec), z_i ← H_i(z_i_vec)
23: return z
```

---

## Algorithm 4. Prediction with test-time augmentation  [`evaluate_fold`, `get_tta_transforms`]

**Input:** trained model f, image x
**Output:** class probabilities p(x) and predicted class ŷ

```
1:  views ← {identity, horizontal flip, rotate +5°, rotate −5°, brightness ×0.9, brightness ×1.1,
             contrast ×0.9, contrast ×1.1, centre zoom ×1.05, horizontal flip + brightness ×1.1}
2:  for a = 1 … 10:
3:      x_a ← view_a(x)                       ▷ same resizing as training; feeds both streams
4:      q_a ← softmax(f(x_a))                 ▷ Algorithm 3, with its own graph pyramid
5:  p(x) ← (1/10) Σ_a q_a
6:  ŷ ← argmax_c p_c(x)
7:  return p(x), ŷ
```

---

## Algorithm 5. Occlusion explanation and faithfulness test  [`code/xai_gradcam_occlusion.py`]

**Input:** model f of the fold in which x was held out; image x; predicted class c
**Output:** occlusion map S; deletion and insertion curves

```
    ▷ Occlusion map (explains both streams)
1:  fix the 20 gate dropout masks (seed 42); use the unaugmented view only
2:  p₀ ← f_c(x)
3:  for each 28 × 28 window W, stride 14 (225 positions):
4:      x_W ← x with W set to black;  rebuild its graph pyramid
5:      d_W ← p₀ − f_c(x_W)
6:  S(pixel) ← mean of d_W over the windows that cover the pixel
    ▷ Faithfulness (same for Grad-CAM++ and a random map)
7:  divide the image into 16 × 16 blocks of 14 pixels; rank blocks by mean saliency
8:  for k = 0 … 16:                                    ▷ 16 blocks per step
9:      deletion:  set the top 16k blocks to black;               record p_k = f_c(·)
10:     insertion: copy the top 16k blocks onto a blurred image;  record p_k = f_c(·)
11: report the area under each curve and Δ_k = 100 (p₀ − p_k) / p₀ for k ∈ {1, 2, 4}
```
