# DeepSORT From Scratch — Academic Documentation

> Comprehensive explanation of every concept implemented in this repository, with references to the code and the academic literature. Read this if you want to understand *why* each piece of the pipeline is the way it is.

---

## Table of Contents

1. [The problem: Multi-Object Tracking and Re-Identification](#1-the-problem-multi-object-tracking-and-re-identification)
2. [The DeepSORT framework overview](#2-the-deepsort-framework-overview)
3. [Re-Identification: the OSNet architecture](#3-re-identification-the-osnet-architecture)
4. [The Bag-of-Tricks training recipe](#4-the-bag-of-tricks-training-recipe)
5. [Evaluation methodology](#5-evaluation-methodology)
6. [Fine-tuning strategy](#6-fine-tuning-strategy)
7. [The DeepSORT tracker algorithm](#7-the-deepsort-tracker-algorithm)
8. [The full inference pipeline](#8-the-full-inference-pipeline)
9. [Practical considerations and known pitfalls](#9-practical-considerations-and-known-pitfalls)

---

## 1. The problem: Multi-Object Tracking and Re-Identification

### 1.1 Multi-Object Tracking (MOT)

**Multi-Object Tracking** is the task of detecting multiple objects in a video and assigning each detection a stable identifier that persists across frames. Given a sequence of frames $\{I_t\}_{t=1}^T$, the tracker must output for each frame a set of tuples $\{(b_i, \text{id}_i)\}$ where $b_i \in \mathbb{R}^4$ is a bounding box and $\text{id}_i \in \mathbb{N}$ is an identifier that remains consistent for the same physical object throughout the sequence.

MOT is hard because of:
- **Occlusions**: objects disappear and reappear (e.g., a pedestrian walking behind a car).
- **Detector noise**: false positives, false negatives, jittery boxes.
- **Identity switches**: when two objects pass close to each other, the tracker can swap their IDs.
- **Re-entries**: an object that leaves the field of view may come back later.

A good tracker minimizes ID switches and recovers identities after short-term occlusions.

### 1.2 Person Re-Identification (Re-ID)

**Re-Identification** is the task of recognizing the same physical entity (typically a person) across non-overlapping camera views or across time. Formally, given a query image $q$ and a gallery of candidate images $\mathcal{G} = \{g_1, \ldots, g_N\}$, we want to rank the gallery so that images of the same identity as $q$ appear at the top.

Re-ID is solved by learning an embedding function $f_\theta: \mathcal{I} \to \mathbb{R}^d$ that maps images to feature vectors such that:
$$
d(f_\theta(I_a), f_\theta(I_p)) \ll d(f_\theta(I_a), f_\theta(I_n))
$$
for any anchor-positive-negative triplet, where $I_a, I_p$ share an identity and $I_n$ does not. Typically $d$ is the cosine or Euclidean distance.

### 1.3 Why combine MOT and Re-ID

Pure motion-based trackers (e.g., SORT) struggle with occlusions: when an object disappears for several frames, the motion model becomes unreliable. By computing an appearance embedding for each detection, the tracker can re-identify an object after a long occlusion even if it has moved unpredictably. **DeepSORT** is the canonical algorithm that combines Kalman-filtered motion prediction with deep appearance embeddings.

---

## 2. The DeepSORT framework overview

**DeepSORT** (Wojke et al., 2017) is an extension of **SORT** (Bewley et al., 2016) that integrates appearance information via a deep convolutional network. The full pipeline per frame:

```
   ┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌────────────┐
   │  Detector   │ -> │ Feature      │ -> │  Tracker    │ -> │   Output   │
   │  (YOLOv8)   │    │ extractor    │    │  (Kalman +  │    │  (boxes +  │
   │             │    │ (OSNet Re-ID)│    │   Hungarian)│    │   IDs)     │
   └─────────────┘    └──────────────┘    └─────────────┘    └────────────┘
```

1. **Detector**: produces bounding boxes for each frame. We use a YOLOv8 ONNX model (Ultralytics export).
2. **Feature extractor**: for each detected box, crop the patch and pass it through OSNet to obtain a 256-dimensional appearance embedding (L2-normalized).
3. **Tracker**: maintains a set of *tracks*, each carrying a Kalman state and a small gallery of recent features. For each new frame:
   - Predict every track's state via Kalman.
   - Associate detections to tracks by solving a bipartite matching problem that combines motion (Mahalanobis distance) and appearance (cosine distance).
   - Update matched tracks; mark unmatched tracks as missed; spawn new tracks from unmatched detections.

The two key innovations of DeepSORT over SORT are:

- **Appearance gallery per track**: each track stores up to $N$ recent feature vectors. Distance to a new detection is the *minimum* cosine distance to any vector in the gallery — robust to single bad feature extractions.
- **Cascade matching by age**: tracks that were recently seen are matched first. This avoids "stale" tracks stealing detections from fresh tracks that would match them better.

The relevant code is in [`src/deepsort/tracker/`](../src/deepsort/tracker/).

---

## 3. Re-Identification: the OSNet architecture

### 3.1 Why OSNet

People wearing similar clothes are distinguished by features at different scales: overall silhouette (large scale), clothing color blocks (medium scale), small accessories like a bag strap or a watch (fine scale). Standard CNNs use a fixed receptive field at each layer; they don't naturally exploit multi-scale features in parallel.

**OSNet** (Omni-Scale Network, Zhou et al., 2019) solves this by introducing the **OSBlock**: a residual block with *four parallel branches*, each with a different receptive field, fused by a unified channel-attention gate.

### 3.2 The OSBlock

For an input feature map $x \in \mathbb{R}^{C \times H \times W}$, an OSBlock computes:

$$
x' = x + \text{Conv}_{1 \times 1}\Big(\sum_{t=1}^{4} \text{AG}_t(y_t)\Big)
$$

where $y_t$ is the output of branch $t$ (with $t \in \{1,2,3,4\}$ stacked $3\times3$ depth-wise convolutions, giving receptive fields of increasing size), and $\text{AG}$ is a shared Aggregation Gate that re-weights channels based on the branch's content. The four branches operate at scales:

- $t=1$: one $3\times3$ → receptive field $3\times3$
- $t=2$: two $3\times3$ → receptive field $5\times5$
- $t=3$: three $3\times3$ → receptive field $7\times7$
- $t=4$: four $3\times3$ → receptive field $9\times9$

To keep the parameter count low, the $3\times3$ convolutions are *depth-wise* (a $1\times1$ pointwise projection followed by a depth-wise $3\times3$). The full `osnet_x1_0` has only ~2.2M parameters — much smaller than ResNet-18 (~11M) yet stronger on Re-ID benchmarks.

### 3.3 The Aggregation Gate

The AG is a squeeze-and-excitation-style channel attention:

$$
\text{AG}(y) = y \odot \sigma\big(W_2 \cdot \text{ReLU}(W_1 \cdot \text{GAP}(y))\big)
$$

where $\text{GAP}$ is global average pooling, $W_1, W_2$ are $1\times1$ convolutions implementing a bottleneck (channels reduced by a factor of 16 then restored), $\sigma$ is sigmoid, and $\odot$ is element-wise multiplication. The same AG module is applied to each branch with its own input, producing branch-specific weights.

### 3.4 Full architecture

```
Input (3, 256, 128)
    │
    │ 7×7 conv, stride 2 + BN + ReLU + MaxPool
    ▼
Stem (64, 64, 32)
    │
    │ 2× OSBlock + transition (down 2×)
    ▼
Stage 1 (256, 32, 16)
    │
    │ 2× OSBlock + transition (down 2×)
    ▼
Stage 2 (384, 16, 8)
    │
    │ 2× OSBlock  (no transition — last stage)
    ▼
Stage 3 (512, 16, 8)
    │
    │ 1×1 conv + GAP + FC → BNNeck → Classifier
    ▼
Embedding (256 or 512) + logits (num_classes)
```

The variants `osnet_x1_0`, `osnet_x0_75`, `osnet_x0_5`, `osnet_x0_25` differ only in channel widths; the depth (number of OSBlocks per stage) is the same. `osnet_ibn_x1_0` replaces some BatchNorms with Instance-Batch Normalization for cross-domain robustness.

Code: [`src/deepsort/reid/models/osnet.py`](../src/deepsort/reid/models/osnet.py).

---

## 4. The Bag-of-Tricks training recipe

The OSNet authors propose a strong baseline. Luo et al. (2019), in *"Bag of Tricks and A Strong Baseline for Deep Person Re-Identification"*, refined the training procedure with several modifications that together yield 5-10% mAP improvement. We implement the full recipe.

### 4.1 BNNeck — the most important trick

**Problem.** Training Re-ID with two losses (cross-entropy and triplet) at the same time is unstable. The cross-entropy pulls features toward a Gaussian-like distribution where each class lies along an axis. The triplet loss wants features on a hypersphere with large angular margins. These two geometries conflict: the gradients fight each other.

**Solution.** Insert a BatchNorm layer between the embedding and the classifier:

```
        [GAP] → [FC] → embedding  ───┐
                                     │
                                  [BNNeck]
                                     │
                                     ├──→ Classifier → CE loss
                                     │
                                     └──→ Triplet loss is computed
                                          on the embedding BEFORE BNNeck
```

The BatchNorm normalizes the distribution of features before they enter the classifier, while the triplet loss operates on the unnormalized features. Crucially:

- **Triplet sees the raw embedding** with full magnitude information.
- **CE sees the BN-normalized embedding** which is centered and scaled — ideal for softmax.
- **The bias of the BN is set to non-trainable (β = 0)**: a learnable bias would translate the embedding center, hurting cosine similarity at inference.

This decoupling lets the two losses cooperate. Without BNNeck, training is unstable and final mAP is 5-8% lower.

Code: see the `bnneck` layer in `OSNet.__init__` ([`models/osnet.py`](../src/deepsort/reid/models/osnet.py)).

### 4.2 Label-smoothed cross-entropy

**Problem.** Standard cross-entropy with one-hot targets makes the model overconfident, which hurts generalization.

**Solution.** Replace the one-hot target by a smoothed distribution (Szegedy et al., 2016):

$$
q'(k|x) = (1 - \epsilon) \cdot \delta_{k=y} + \frac{\epsilon}{K}
$$

so that the target class gets probability $1 - \epsilon + \epsilon/K$ and every other class gets $\epsilon/K$. With $\epsilon = 0.1$, the cross-entropy becomes:

$$
\mathcal{L}_{\text{CE-LS}} = -\sum_{k=1}^{K} q'(k|x) \log p(k|x)
$$

This prevents the logit margin from growing unboundedly and acts as a strong regularizer. In Re-ID where some identities are visually very similar, label smoothing is essential.

Code: `CrossEntropyLabelSmooth` in [`lossfn.py`](../src/deepsort/reid/lossfn.py).

### 4.3 Triplet loss with batch-hard mining

**Triplet loss.** For an anchor $a$, a positive $p$ (same identity), and a negative $n$ (different identity):

$$
\mathcal{L}_{\text{triplet}} = \max\big(0,\ d(a, p) - d(a, n) + m\big)
$$

where $m > 0$ is the margin (we use $m = 0.3$). The loss is zero when the negative is at least $m$ farther than the positive — the triplet is then *easy* and provides no gradient.

**The mining problem.** In a batch of $B$ samples, there are $O(B^3)$ possible triplets. Most of them are trivial: at any point in training, the typical random triplet already satisfies the margin. Training on random triplets stagnates because 99% of them produce zero loss.

**Batch-hard mining** (Hermans et al., 2017) is the cleanest solution. For each anchor in the batch:

$$
d_{ap} = \max_{p : y_p = y_a,\ p \neq a} d(a, p) \quad\text{(hardest positive)}
$$

$$
d_{an} = \min_{n : y_n \neq y_a} d(a, n) \quad\text{(hardest negative)}
$$

The per-anchor loss is then $\max(0, d_{ap} - d_{an} + m)$. We *force* the loss to focus on the most difficult positive and the most confusing negative.

**Implication for batching.** Batch-hard requires that each batch contain multiple samples per identity (otherwise there's no positive). This drives the design of the PK sampler (§4.5).

Code: `TripletLoss` in [`lossfn.py`](../src/deepsort/reid/lossfn.py).

### 4.4 Combined loss

The final loss is a weighted sum:

$$
\mathcal{L} = \lambda_{\text{CE}} \cdot \mathcal{L}_{\text{CE-LS}}(\text{logits}, y) + \lambda_{\text{triplet}} \cdot \mathcal{L}_{\text{triplet}}(\text{embedding}, y)
$$

with both weights typically equal to $1$. The two terms target different aspects of the feature space (class discriminability vs metric structure), and the BNNeck (§4.1) makes them compatible.

Code: `ReIDLoss` in [`lossfn.py`](../src/deepsort/reid/lossfn.py).

### 4.5 PK identity sampling

Each batch is built by sampling $P$ identities and taking $K$ images per identity:

$$
\text{batch\_size} = P \times K
$$

Typical choice: $P = 16, K = 4$, batch = 64. Each anchor has $K - 1 = 3$ positives and $(P - 1) \times K = 60$ negatives within its batch — plenty of material for batch-hard mining. Batch-hard with $K = 1$ is meaningless (no positive exists in the batch).

Code: `RandomIdentitySampler` in [`dataset.py`](../src/deepsort/reid/dataset.py).

### 4.6 Random Erasing — *the* Re-ID augmentation

**Random Erasing** (Zhong et al., 2017): with probability $p$, replace a random rectangular region of the image with random pixel values. The region's area is sampled in $[0.02, 0.4]$ of the image area, with aspect ratio in $[0.3, 3.33]$.

For Re-ID, this is by far the most impactful augmentation. It simulates occlusions and forces the network to learn redundant, distributed representations rather than relying on a single distinctive part. Adding it lifts mAP by 3-5% on most benchmarks.

Other augmentations we use: horizontal flip, padding + random crop (small translation), mild color jitter. We deliberately *avoid* rotations and vertical flips because the orientation of a person carries information (a person hanging upside down doesn't exist in test data).

Code: `build_train_transforms` in [`augmentations.py`](../src/deepsort/reid/augmentations.py).

### 4.7 Learning rate schedule: warmup + multi-step

Re-ID with combined CE + triplet has a strong tendency to explode in the first few epochs:

- At init, the embeddings are random, so batch-hard picks essentially random triplets.
- The triplet loss can be very large initially and produces huge gradients.
- These gradients destabilize the BN running statistics.

**Linear warmup** is the solution. For the first $W$ epochs (typically 10), the learning rate ramps linearly from $\alpha \cdot \text{lr}_0$ (with $\alpha = 0.01$) up to $\text{lr}_0$:

$$
\text{lr}(t) = \text{lr}_0 \cdot \left(\alpha + (1 - \alpha) \cdot \frac{t}{W}\right) \quad \text{for } t < W
$$

After warmup, we apply multi-step decay (factor 0.1 at epochs 40 and 70) or cosine annealing. The warmup gives the embedding space time to organize before the full LR is applied.

Code: `WarmupMultiStepLR` and `WarmupCosineLR` in [`schedulers.py`](../src/deepsort/reid/schedulers.py).

### 4.8 No weight decay on BatchNorm and biases

Applying $L_2$ regularization (weight decay) to BatchNorm's $\gamma$ (scale) and $\beta$ (shift) parameters interferes with the normalization itself: it pulls $\gamma \to 0$, which would scale activations toward zero — exactly the opposite of what BN is trying to achieve. Similarly, biases of linear/conv layers have no theoretical justification for $L_2$ penalization.

We build *two* parameter groups: one with weight decay (conv/linear weights), one without (BN params + all biases). This trick alone is worth ~0.5-1% mAP.

Code: `build_param_groups` in [`optimizers.py`](../src/deepsort/reid/optimizers.py).

---

## 5. Evaluation methodology

### 5.1 The Market-1501 protocol

The canonical Re-ID evaluation protocol (Zheng et al., 2015):

1. Split images into a **query** set $\mathcal{Q}$ and a **gallery** set $\mathcal{G}$. Query identities are a subset of gallery identities.
2. For each query $q \in \mathcal{Q}$, compute the distance from $f_\theta(q)$ to every gallery embedding, then rank gallery items in ascending distance order.
3. Apply junk-filtering if camera IDs are available: drop gallery items with the same identity AND same camera as $q$ (cross-camera evaluation).
4. Compute two metrics per query, then average across queries.

### 5.2 CMC — Cumulative Matching Characteristics

For a query $q$, define $\text{CMC}@k(q) = 1$ if the top-$k$ retrieved gallery items contain at least one correct match, else $0$. The reported CMC@k is the average over queries:

$$
\text{CMC}@k = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \mathbb{1}[\text{at least one correct match in top-}k]
$$

Rank-1 is the most intuitive: "what fraction of queries have their correct identity as the first retrieved item?" Rank-5, Rank-10 are more lenient.

### 5.3 mAP — mean Average Precision

For each query $q$ with $R_q$ total correct matches in the gallery, the Average Precision is:

$$
\text{AP}(q) = \frac{1}{R_q} \sum_{k=1}^{|\mathcal{G}|} P(k) \cdot \text{rel}(k)
$$

where $\text{rel}(k) = 1$ if the gallery item at rank $k$ is a correct match (else 0), and $P(k)$ is the precision at rank $k$:

$$
P(k) = \frac{\#\{\text{correct in top-}k\}}{k}
$$

The mAP is the average of AP over all queries:

$$
\text{mAP} = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \text{AP}(q)
$$

**Why mAP matters more than Rank-1.** A model can have very high Rank-1 (the closest match is right) yet poor mAP (the *other* correct matches are buried far below distractors). mAP captures the model's ability to *rank all correct matches near the top*, which is what matters in a retrieval system.

Code: `compute_cmc_map` and `compute_detailed_metrics` in [`metrics.py`](../src/deepsort/reid/metrics.py) and [`entrypoints/evaluate.py`](../src/deepsort/reid/entrypoints/evaluate.py).

### 5.4 Distance distributions as a diagnostic

Beyond CMC and mAP, we compute the distribution of pair distances:

- $D_+$: distances between same-identity pairs.
- $D_-$: distances between different-identity pairs.

The **gap** $\bar{D}_- - \bar{D}_+$ is a direct measure of how well the model has separated identities in feature space. A gap > 0.5 (for cosine distance) indicates excellent separation; < 0.2 suggests the model is not discriminating well even if mAP looks OK (e.g., because the dataset is small).

### 5.5 Cross-camera vs cross-dataset evaluation

- **Cross-camera** is the standard Market-1501 setting: query and gallery come from the same dataset, but the protocol filters out same-identity-same-camera matches (which would be trivial).
- **Cross-dataset** evaluates generalization: train on Market-1501, evaluate on DukeMTMC. The drop in mAP measures domain shift sensitivity.

Our `evaluate.py` supports both. For cross-dataset, simply point `query_root` and `gallery_root` to the other dataset's directories.

---

## 6. Fine-tuning strategy

### 6.1 Transfer learning theory

A trained Re-ID network can be decomposed into three conceptual parts:

1. **Backbone** (conv1..conv5 in OSNet): learns generic person features — silhouette, color blocks, texture. Highly transferable.
2. **Projection** (FC + BNNeck): maps backbone features to a discriminative embedding. Mildly task-specific.
3. **Classifier**: produces logits over training identities. *Strictly* task-specific — its output dimension equals the number of training classes.

**Transfer learning rule:** the deeper the layer, the more task-specific. When transferring to a new dataset:

- The classifier **must** be rebuilt (different number of identities).
- The projection *can* be kept or reset.
- The backbone *should* be kept.

Our `finetuning.py` automates this: it loads the source checkpoint, rebuilds OSNet with the new `num_classes`, copies all compatible weights from the source (skipping `classifier.*` always, optionally `fc.*` and `bnneck.*`), and saves the result as a single `.pth` ready for training.

### 6.2 Discriminative learning rates

When fine-tuning, applying the same learning rate to the backbone and the classifier is suboptimal:

- The **backbone** is already well-trained; a high LR would destroy its features.
- The **classifier** is freshly initialized; it needs a high LR to learn fast.

Solution: apply a **per-layer learning rate multiplier**. Our `optimizer` config accepts a dict of glob patterns → multipliers:

```yaml
optimizer:
  lr: 3.5e-4
  layer_lr_multipliers:
    conv1.*: 0.1            # backbone: 10% of base LR
    conv2.*: 0.1
    conv3.*: 0.1
    conv4.*: 0.1
    conv5.*: 0.1
    fc.*: 1.0               # projection: full LR
    bnneck.*: 1.0
    classifier.*: 1.0       # fresh head: full LR
```

For each parameter, the first matching pattern wins. The optimizer builds one parameter group per `(lr_mult, weight_decay)` combination, so the scheduler (`WarmupMultiStepLR`) applies its decay to each group independently while preserving the ratios.

Code: `build_param_groups` in [`optimizers.py`](../src/deepsort/reid/optimizers.py).

### 6.3 Layer freezing

The hardcore version of discriminative LR: set `requires_grad = False` on entire layers so they don't receive gradients at all. Used when the new dataset is very small and we want zero risk of overfitting the backbone.

Two ways to freeze:
- **`training.freeze_feature_layers: true`** in the YAML: convenience flag, freezes the entire OSNet feature extractor (`conv1..conv5`).
- **`optimizer.frozen_patterns: [conv1.*, conv2.*]`**: precise control via glob patterns.

Frozen parameters are skipped at param-group construction, so they never appear in the optimizer state — no memory cost.

---

## 7. The DeepSORT tracker algorithm

### 7.1 Pipeline overview

For each new frame:

1. **Predict**: every track is propagated forward with its Kalman filter.
2. **Detect**: the YOLO ONNX detector produces bounding boxes.
3. **Extract features**: each detection crop is passed through the OSNet ONNX extractor.
4. **Associate**:
   - **Cascade match** by age on confirmed tracks (appearance + Mahalanobis gating).
   - **IoU match** as fallback for tentative tracks and recently-missed confirmed tracks.
5. **Update**:
   - Matched tracks: Kalman update + add new feature to gallery.
   - Unmatched tracks: increment `time_since_update`; delete if > `max_age`.
   - Unmatched detections: spawn new tentative tracks.

Code: `Tracker.update` in [`tracker/tracker.py`](../src/deepsort/tracker/tracker.py).

### 7.2 The Kalman filter

The Kalman filter is the optimal linear estimator for a noisy linear dynamical system. For each track, we model the bounding box as an 8-dimensional state:

$$
\mathbf{x} = [c_x, c_y, a, h, \dot{c_x}, \dot{c_y}, \dot{a}, \dot{h}]^\top
$$

where $(c_x, c_y)$ is the box center, $a$ is the aspect ratio (width/height), $h$ is the height, and the dotted variables are velocities. We measure only the position:

$$
\mathbf{z} = [c_x, c_y, a, h]^\top = H \mathbf{x}
$$

with $H = [I_4 \mid 0_4]$.

**Motion model.** Constant velocity:

$$
\mathbf{x}_{t+1} = F \mathbf{x}_t + \mathbf{w}, \qquad F = \begin{pmatrix} I_4 & I_4 \\ 0 & I_4 \end{pmatrix}, \quad \mathbf{w} \sim \mathcal{N}(0, Q_t)
$$

The process noise covariance $Q_t$ is **size-aware**: its diagonal scales with $h$ (taller objects have larger expected motion). This makes the filter behave consistently across far and close objects.

**Predict step:**

$$
\hat{\mathbf{x}}_{t+1} = F \mathbf{x}_t, \qquad \hat{P}_{t+1} = F P_t F^\top + Q_t
$$

**Update step.** Given a measurement $\mathbf{z}_{t+1}$:

$$
S = H \hat{P}_{t+1} H^\top + R_{t+1} \qquad \text{(innovation covariance)}
$$

$$
K = \hat{P}_{t+1} H^\top S^{-1} \qquad \text{(Kalman gain)}
$$

$$
\mathbf{x}_{t+1} = \hat{\mathbf{x}}_{t+1} + K (\mathbf{z}_{t+1} - H \hat{\mathbf{x}}_{t+1})
$$

$$
P_{t+1} = (I - K H) \hat{P}_{t+1}
$$

Numerically, the Kalman gain is computed via Cholesky decomposition of $S$ (more stable than direct inversion).

Code: `KalmanFilter` in [`tracker/kalman_filter.py`](../src/deepsort/tracker/kalman_filter.py).

### 7.3 Mahalanobis gating

Before matching by appearance, we filter out *physically implausible* pairings. The squared Mahalanobis distance between a Kalman prediction (mean $\hat{\mathbf{z}}$, covariance $S$) and a candidate measurement $\mathbf{z}$ is:

$$
d_M^2(\hat{\mathbf{z}}, \mathbf{z}) = (\mathbf{z} - \hat{\mathbf{z}})^\top S^{-1} (\mathbf{z} - \hat{\mathbf{z}})
$$

This is the natural distance in the *measurement space* given the predicted uncertainty $S$. Under the assumption that motion noise is Gaussian, $d_M^2$ follows a chi-squared distribution with 4 degrees of freedom (since the measurement is 4D). The 95th percentile of $\chi^2_4$ is **9.4877** — we use it as our gating threshold.

If $d_M^2 >$ threshold, the (track, detection) pair is *gated out*: even with perfect appearance match, we refuse to associate them. This prevents identity teleportations (a track "jumping" to a far-away detection just because the appearance is similar).

Code: `KalmanFilter.gating_distance` + `gate_cost_matrix` in [`tracker/matching.py`](../src/deepsort/tracker/matching.py).

### 7.4 Appearance with a feature gallery

Each confirmed track maintains a *gallery* of recent feature vectors (up to `nn_budget`, typically 100). When matching a detection to a track, the cosine distance is the *minimum* over all features in the gallery:

$$
d_{\cos}(t, \mathbf{f}) = 1 - \max_{\mathbf{g} \in \mathcal{G}_t} \mathbf{g}^\top \mathbf{f}
$$

(both $\mathbf{g}$ and $\mathbf{f}$ are L2-normalized, so $\mathbf{g}^\top \mathbf{f}$ is the cosine similarity).

**Why the minimum.** A single detection's feature can be corrupted by motion blur, partial occlusion, or a noisy detector box. Using a gallery + minimum makes the matching robust: as long as *one* feature in the gallery agrees with the detection, the match succeeds.

Code: `NearestNeighborDistanceMetric` in [`tracker/matching.py`](../src/deepsort/tracker/matching.py).

### 7.5 Hungarian assignment

Given a cost matrix $C \in \mathbb{R}^{T \times D}$ (T tracks, D detections), we want a one-to-one assignment minimizing the total cost. The **Hungarian algorithm** (Kuhn, 1955) solves this in $O(n^3)$. We use `scipy.optimize.linear_sum_assignment`.

Two practical details:
1. Entries with $C_{ij} > \text{max\_distance}$ are set to $\text{max\_distance} + \epsilon$ before Hungarian, then post-filtered out. This ensures that bad matches are *rejected* rather than forced.
2. The cost matrix is built by adding the gated cosine cost (set to infinity for gated-out pairs) — see `gated_cosine` in `Tracker._match`.

Code: `min_cost_matching` in [`tracker/matching.py`](../src/deepsort/tracker/matching.py).

### 7.6 Cascade matching by age

Instead of solving one big bipartite matching, DeepSORT matches **level by level** on `time_since_update`:

- Level 1: tracks last seen 1 frame ago.
- Level 2: tracks last seen 2 frames ago.
- ...
- Level `max_age`: tracks last seen `max_age` frames ago.

At each level, we run min-cost matching on the candidate tracks at that age vs the remaining unmatched detections. This priorities *fresher* tracks — they have better Kalman predictions and more recent features in their gallery.

**Why it helps.** Suppose two confirmed tracks are physically close. Track A was last seen 1 frame ago (small uncertainty); Track B was last seen 8 frames ago (large uncertainty). A new detection arrives. Without cascade, Hungarian might assign it to B (if the appearance happens to match better in absolute terms). With cascade, A gets first dibs — and usually wins because its prediction is more reliable.

Code: `matching_cascade` in [`tracker/matching.py`](../src/deepsort/tracker/matching.py).

### 7.7 Track lifecycle

A track goes through three states:

- **Tentative**: just spawned from an unmatched detection. Not yet shown in output. Requires `n_init` consecutive matches to become *Confirmed*. If it's unmatched in any frame before reaching `n_init`, it's immediately deleted (probably a detector false positive).
- **Confirmed**: a stable track. Shown in output. Stays alive as long as it's matched within `max_age` frames.
- **Deleted**: either a Tentative that failed, or a Confirmed that exceeded `max_age` without a match. Removed from the tracker.

Typical settings: `n_init=3`, `max_age=30` (1 second of grace period at 30 FPS).

Code: `Track` state machine in [`tracker/track.py`](../src/deepsort/tracker/track.py).

---

## 8. The full inference pipeline

### 8.1 The detector — YOLOv8 ONNX

YOLOv8 is the de facto modern object detector. We use a pre-exported ONNX model (`yolov8n.onnx` for speed or `yolov8s.onnx` for accuracy). The detector is loaded via `onnxruntime` — no PyTorch dependency.

Three preprocessing steps:

1. **Letterbox resize** to $640 \times 640$ (maintain aspect ratio, pad with gray).
2. **BGR → RGB** + scale to $[0, 1]$.
3. **HWC → NCHW** + add batch dim.

The output is a tensor of shape $(1, 4 + n_c, 8400)$ where $n_c$ is the number of classes and 8400 is the number of anchor points across feature pyramids. Post-processing:

1. Transpose to $(8400, 4 + n_c)$.
2. Take the max class score per anchor → confidence + class ID.
3. Filter by confidence threshold and class filter (e.g., class 0 = person).
4. Convert center-form boxes to xyxy.
5. Reverse the letterbox to get original image coordinates.
6. Apply NMS via `cv2.dnn.NMSBoxes`.

Code: `YOLOv8Detector` in [`detection.py`](../src/deepsort/detection.py).

### 8.2 The Re-ID extractor — OSNet ONNX

Each detected box is cropped from the frame and passed through the OSNet ONNX model. Preprocessing matches the training pipeline:

1. **Resize** to $256 \times 128$ (height × width — Re-ID standard).
2. **BGR → RGB** + scale to $[0, 1]$.
3. **ImageNet normalize**: $(x - \mu) / \sigma$ with the standard ImageNet means/stds.
4. **HWC → NCHW**.

The model returns an L2-normalized embedding of dimension 256 (for `osnet_x0_5`) or 512 (for `osnet_x1_0`). The L2 normalization is baked into the ONNX graph at export time, so no extra step is needed at inference.

Code: `FeatureExtractor` in [`extractor.py`](../src/deepsort/extractor.py).

### 8.3 Putting it together

```python
# Pseudo-code
detector  = YOLOv8Detector(model_path="yolov8n.onnx")
extractor = FeatureExtractor(model_path="best.onnx")
tracker   = Tracker(metric, max_iou_distance, max_age, n_init)

for frame in video_source:
    # 1. Detect
    boxes, scores, class_ids = detector(frame)

    # 2. Extract features
    patches = extractor.crop_patches(frame, boxes)
    features = extractor(patches)

    # 3. Build Detection objects
    detections = [
        Detection(tlwh=xyxy_to_tlwh(box), confidence=s, feature=f, class_id=c)
        for box, s, f, c in zip(boxes, scores, features, class_ids)
    ]

    # 4. Track
    tracker.predict()
    tracker.update(detections)

    # 5. Draw
    for track in tracker.tracks:
        if track.is_confirmed() and track.time_since_update == 0:
            draw_box(frame, track.to_tlbr(), track.track_id)
```

Code: `main()` in [`entrypoints/infer.py`](../src/deepsort/entrypoints/infer.py).

---

## 9. Practical considerations and known pitfalls

### 9.1 Dataset organization

- Public Re-ID datasets (Market-1501, DukeMTMC, MSMT17) are distributed in a *flat* layout. Use `scripts/reorganize_reid_dataset.py` to convert to the expected `id_xxxx/` structure.
- For training validation, prefer the **separate `test_root`** mode when your dataset has an official train/test identity split. This respects the Re-ID protocol and prevents data leakage.
- Identities with fewer than `min_samples_per_id` images should be filtered. With `K = 4` and < 2 images per ID, batch-hard fails.

### 9.2 Training stability

If training diverges (loss → NaN, mAP → 0):

1. **Check the warmup**: skipping the warmup almost always causes triplet explosion.
2. **Check batch composition**: each batch must have *exactly* $P$ identities × $K$ samples. A misconfigured sampler breaks batch-hard mining silently.
3. **Check distance gap**: if `dist_gap_mean` from `MetricTracker` is negative, the model is anti-learning. Reduce `triplet_weight` or increase warmup.
4. **Check `active_triplets`**: if it's > 90% throughout training, the LR is too high or the model isn't learning.

### 9.3 Evaluation

- Use the **same `val_ratio` and `seed`** in `eval.yaml` as in `train.yaml` to get the same val split as during training.
- Always trust **mAP over Rank-1**. A model with Rank-1 = 0.85 and mAP = 0.50 has serious recall problems and won't generalize.
- The retrieval examples plot in the evaluation report is the single best diagnostic for understanding *why* the model fails (occlusion? clothing similarity? camera angle?).

### 9.4 Tracking parameters

- `nn_budget`: 100 is the standard. Increasing helps re-identification after long occlusions but slows down matching.
- `max_age`: 30 frames is good for 30 FPS video (1 second tolerance). Increase for slower video or sparser detections.
- `n_init`: 3 frames filters out detector false positives effectively. Increase if the detector is noisy.
- `max_cosine_distance`: 0.2 is a tight threshold (cosine distance ranges in [0, 2]). Loosen to 0.3-0.4 if you observe under-matching (many ID switches on the same object).
- `max_iou_distance`: 0.7 (= IoU > 0.3) for the fallback IoU matching. Tighter values are stricter.

### 9.5 ONNX export gotchas

- Always **verify numerically** (`export.verify: true`). A max abs diff > 1e-4 indicates the export is silently broken (often due to a BN not being in eval mode).
- The exported file embeds metadata (`model_name`, `input_size`, `feature_dim`). Check it at inference to detect file mix-ups:
  ```bash
  python -c "import onnx; m=onnx.load('best.onnx'); print({p.key: p.value for p in m.metadata_props})"
  ```
- Use `dynamic_batch: true` for inference (variable number of detections per frame) but `dynamic_batch: false` for production deployment with a fixed batch size (slightly faster).

---

## Further reading

The code is heavily commented — each module includes academic references and design notes. To go deeper:

- **DeepSORT paper**: Wojke et al., 2017 ([arXiv:1703.07402](https://arxiv.org/abs/1703.07402))
- **OSNet paper**: Zhou et al., 2019 ([arXiv:1905.00953](https://arxiv.org/abs/1905.00953))
- **Bag of Tricks**: Luo et al., 2019 ([arXiv:1903.07071](https://arxiv.org/abs/1903.07071))
- **In Defense of Triplet Loss**: Hermans et al., 2017 ([arXiv:1703.07737](https://arxiv.org/abs/1703.07737))

For the full list of references with arXiv links, see the main [README.md](../README.md).
