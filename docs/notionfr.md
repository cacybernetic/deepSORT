# DeepSORT From Scratch — Documentation académique

> Explication exhaustive de chaque concept implémenté dans ce dépôt, avec références au code et à la littérature scientifique. À lire si vous voulez comprendre *pourquoi* chaque pièce du pipeline est conçue comme elle l'est.

---

## Table des matières

1. [Le problème : suivi multi-objets et ré-identification](#1-le-problème--suivi-multi-objets-et-ré-identification)
2. [Vue d'ensemble du framework DeepSORT](#2-vue-densemble-du-framework-deepsort)
3. [Ré-identification : l'architecture OSNet](#3-ré-identification--larchitecture-osnet)
4. [La recette d'entraînement « Bag of Tricks »](#4-la-recette-dentraînement--bag-of-tricks-)
5. [Méthodologie d'évaluation](#5-méthodologie-dévaluation)
6. [Stratégie de fine-tuning](#6-stratégie-de-fine-tuning)
7. [L'algorithme du tracker DeepSORT](#7-lalgorithme-du-tracker-deepsort)
8. [Le pipeline d'inférence complet](#8-le-pipeline-dinférence-complet)
9. [Considérations pratiques et pièges classiques](#9-considérations-pratiques-et-pièges-classiques)

---

## 1. Le problème : suivi multi-objets et ré-identification

### 1.1 Suivi multi-objets (MOT)

Le **suivi multi-objets** consiste à détecter plusieurs objets dans une vidéo et à attribuer à chaque détection un identifiant stable qui persiste à travers les frames. Étant donné une séquence d'images $\{I_t\}_{t=1}^T$, le tracker doit produire pour chaque frame un ensemble de tuples $\{(b_i, \text{id}_i)\}$ où $b_i \in \mathbb{R}^4$ est une bounding box et $\text{id}_i \in \mathbb{N}$ un identifiant qui reste cohérent pour le même objet physique tout au long de la séquence.

Le MOT est difficile à cause de :

- **Occlusions** : les objets disparaissent puis réapparaissent (ex : un piéton passant derrière une voiture).
- **Bruit du détecteur** : faux positifs, faux négatifs, boîtes instables.
- **Switches d'identité** : quand deux objets se croisent, le tracker peut échanger leurs ID.
- **Réentrées** : un objet qui sort du champ peut y revenir plus tard.

Un bon tracker minimise les ID switches et récupère les identités après occlusion.

### 1.2 Ré-identification de personnes (Re-ID)

La **ré-identification** consiste à reconnaître la même entité physique (typiquement une personne) à travers des caméras non recouvrantes ou à travers le temps. Formellement, étant donné une image requête $q$ et une gallery de candidats $\mathcal{G} = \{g_1, \ldots, g_N\}$, on veut ordonner la gallery pour que les images de la même identité que $q$ apparaissent en tête.

La Re-ID se résout en apprenant une fonction d'embedding $f_\theta: \mathcal{I} \to \mathbb{R}^d$ qui projette les images vers des vecteurs de features tels que :
$$
d(f_\theta(I_a), f_\theta(I_p)) \ll d(f_\theta(I_a), f_\theta(I_n))
$$
pour tout triplet ancre-positif-négatif, où $I_a, I_p$ partagent une identité et $I_n$ non. Généralement $d$ est la distance cosinus ou euclidienne.

### 1.3 Pourquoi combiner MOT et Re-ID

Les trackers purement basés sur le mouvement (ex : SORT) gèrent mal les occlusions : quand un objet disparaît pendant plusieurs frames, le modèle de mouvement devient peu fiable. En calculant un embedding d'apparence pour chaque détection, le tracker peut ré-identifier un objet après une longue occlusion même s'il a bougé de façon imprévisible. **DeepSORT** est l'algorithme canonique qui combine prédiction de mouvement par filtre de Kalman et embeddings d'apparence profonds.

---

## 2. Vue d'ensemble du framework DeepSORT

**DeepSORT** (Wojke et al., 2017) étend **SORT** (Bewley et al., 2016) en intégrant l'information d'apparence via un réseau de neurones convolutif profond. Le pipeline complet par frame :

```
   ┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌────────────┐
   │  Détecteur  │ -> │ Extracteur   │ -> │   Tracker   │ -> │   Sortie   │
   │   (YOLOv8)  │    │ de features  │    │  (Kalman +  │    │  (boîtes + │
   │             │    │ (OSNet Re-ID)│    │  Hungarian) │    │    IDs)    │
   └─────────────┘    └──────────────┘    └─────────────┘    └────────────┘
```

1. **Détecteur** : produit les bounding boxes pour chaque frame. On utilise un modèle YOLOv8 ONNX (exporté via Ultralytics).
2. **Extracteur de features** : pour chaque boîte détectée, on recadre la vignette et on la passe dans OSNet pour obtenir un embedding d'apparence à 256 dimensions (L2-normalisé).
3. **Tracker** : maintient un ensemble de *tracks*, chacun portant un état de Kalman et une petite galerie de features récentes. Pour chaque frame :
   - Prédire l'état de chaque track via Kalman.
   - Associer les détections aux tracks en résolvant un problème de matching biparti qui combine mouvement (distance de Mahalanobis) et apparence (distance cosinus).
   - Mettre à jour les tracks appariés ; marquer les non-appariés comme manqués ; créer de nouveaux tracks à partir des détections non appariées.

Les deux innovations clés de DeepSORT par rapport à SORT :

- **Galerie d'apparence par track** : chaque track stocke jusqu'à $N$ vecteurs de features récents. La distance à une nouvelle détection est la cosinus *minimale* parmi tous les vecteurs de la galerie — robuste à une mauvaise extraction ponctuelle.
- **Matching en cascade par âge** : les tracks récemment vus sont appariés en premier. Évite que des tracks périmés volent des détections à des tracks frais qui les apparieraient mieux.

Code : [`src/deepsort/tracker/`](../src/deepsort/tracker/).

---

## 3. Ré-identification : l'architecture OSNet

### 3.1 Pourquoi OSNet

Des personnes portant des vêtements similaires se distinguent par des features à différentes échelles : silhouette globale (grande échelle), blocs de couleur des vêtements (échelle moyenne), petits accessoires comme une sangle de sac ou une montre (échelle fine). Les CNN standards utilisent un champ récepteur fixe à chaque couche ; ils n'exploitent pas naturellement les features multi-échelle en parallèle.

**OSNet** (Omni-Scale Network, Zhou et al., 2019) résout ça en introduisant l'**OSBlock** : un bloc résiduel avec *quatre branches parallèles*, chacune avec un champ récepteur différent, fusionnées par une porte d'attention canal unifiée.

### 3.2 L'OSBlock

Pour une feature map d'entrée $x \in \mathbb{R}^{C \times H \times W}$, un OSBlock calcule :

$$
x' = x + \text{Conv}_{1 \times 1}\Big(\sum_{t=1}^{4} \text{AG}_t(y_t)\Big)
$$

où $y_t$ est la sortie de la branche $t$ (avec $t \in \{1,2,3,4\}$ convolutions depth-wise $3\times3$ empilées, donnant des champs récepteurs croissants), et $\text{AG}$ est une Aggregation Gate partagée qui re-pondère les canaux selon le contenu de la branche. Les quatre branches opèrent aux échelles :

- $t=1$ : un $3\times3$ → champ récepteur $3\times3$
- $t=2$ : deux $3\times3$ → champ récepteur $5\times5$
- $t=3$ : trois $3\times3$ → champ récepteur $7\times7$
- $t=4$ : quatre $3\times3$ → champ récepteur $9\times9$

Pour limiter le nombre de paramètres, les convolutions $3\times3$ sont *depth-wise* (une projection pointwise $1\times1$ suivie d'un $3\times3$ depth-wise). Le `osnet_x1_0` complet n'a que ~2.2M paramètres — bien moins que ResNet-18 (~11M) tout en étant plus performant sur les benchmarks Re-ID.

### 3.3 L'Aggregation Gate

L'AG est une attention canal de type squeeze-and-excitation :

$$
\text{AG}(y) = y \odot \sigma\big(W_2 \cdot \text{ReLU}(W_1 \cdot \text{GAP}(y))\big)
$$

où $\text{GAP}$ est le global average pooling, $W_1, W_2$ sont des convolutions $1\times1$ implémentant un bottleneck (canaux réduits par un facteur 16 puis restaurés), $\sigma$ est la sigmoid, et $\odot$ la multiplication élément par élément. Le même module AG est appliqué à chaque branche avec sa propre entrée, produisant des pondérations spécifiques à chaque branche.

### 3.4 Architecture complète

```
Entrée (3, 256, 128)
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
    │ 2× OSBlock  (pas de transition — dernier stage)
    ▼
Stage 3 (512, 16, 8)
    │
    │ 1×1 conv + GAP + FC → BNNeck → Classifier
    ▼
Embedding (256 ou 512) + logits (num_classes)
```

Les variantes `osnet_x1_0`, `osnet_x0_75`, `osnet_x0_5`, `osnet_x0_25` ne diffèrent que par la largeur des canaux ; la profondeur (nombre d'OSBlocks par stage) est la même. `osnet_ibn_x1_0` remplace certaines BatchNorms par de l'Instance-Batch Normalization pour une meilleure robustesse cross-domaine.

Code : [`src/deepsort/reid/models/osnet.py`](../src/deepsort/reid/models/osnet.py).

---

## 4. La recette d'entraînement « Bag of Tricks »

Les auteurs d'OSNet proposent une baseline forte. Luo et al. (2019), dans *« Bag of Tricks and A Strong Baseline for Deep Person Re-Identification »*, raffinent la procédure d'entraînement avec plusieurs modifications qui apportent ensemble +5 à +10 % de mAP. On implémente la recette complète.

### 4.1 BNNeck — le trick le plus important

**Problème.** Entraîner la Re-ID avec deux pertes simultanément (cross-entropy et triplet) est instable. La cross-entropy tire les features vers une distribution gaussienne anisotrope où chaque classe est sur un axe. La triplet loss veut les features sur une hypersphère avec des marges angulaires larges. Ces deux géométries entrent en conflit : les gradients se tirent dessus.

**Solution.** Insérer une couche BatchNorm entre l'embedding et le classifier :

```
        [GAP] → [FC] → embedding  ───┐
                                     │
                                  [BNNeck]
                                     │
                                     ├──→ Classifier → CE loss
                                     │
                                     └──→ La triplet loss se calcule
                                          sur l'embedding AVANT le BNNeck
```

La BatchNorm normalise la distribution des features avant qu'ils n'entrent dans le classifier, tandis que la triplet loss opère sur les features non normalisés. Crucialement :

- **La triplet voit l'embedding brut** avec l'information de magnitude complète.
- **La CE voit l'embedding normalisé par BN** qui est centré et mis à l'échelle — idéal pour softmax.
- **Le biais du BN est mis non-entraînable (β = 0)** : un biais apprenable translaterait le centre de l'embedding, dégradant la cosine similarity à l'inférence.

Ce découplage permet aux deux pertes de coopérer. Sans BNNeck, l'entraînement est instable et le mAP final est 5-8 % plus bas.

Code : voir la couche `bnneck` dans `OSNet.__init__` ([`models/osnet.py`](../src/deepsort/reid/models/osnet.py)).

### 4.2 Cross-entropy avec label smoothing

**Problème.** La cross-entropy standard avec cibles one-hot pousse le modèle à une sur-confiance qui dégrade la généralisation.

**Solution.** Remplacer la cible one-hot par une distribution lissée (Szegedy et al., 2016) :

$$
q'(k|x) = (1 - \epsilon) \cdot \delta_{k=y} + \frac{\epsilon}{K}
$$

de sorte que la classe cible reçoit la probabilité $1 - \epsilon + \epsilon/K$ et toute autre classe reçoit $\epsilon/K$. Avec $\epsilon = 0.1$, la cross-entropy devient :

$$
\mathcal{L}_{\text{CE-LS}} = -\sum_{k=1}^{K} q'(k|x) \log p(k|x)
$$

Cela empêche la marge des logits de croître sans bornes et agit comme un régularisateur fort. En Re-ID où certaines identités sont visuellement très similaires, le label smoothing est essentiel.

Code : `CrossEntropyLabelSmooth` dans [`lossfn.py`](../src/deepsort/reid/lossfn.py).

### 4.3 Triplet loss avec batch-hard mining

**Triplet loss.** Pour une ancre $a$, un positif $p$ (même identité), et un négatif $n$ (identité différente) :

$$
\mathcal{L}_{\text{triplet}} = \max\big(0,\ d(a, p) - d(a, n) + m\big)
$$

où $m > 0$ est la marge (on utilise $m = 0.3$). La loss est nulle quand le négatif est au moins $m$ plus loin que le positif — le triplet est alors *facile* et ne fournit aucun gradient.

**Le problème du mining.** Dans un batch de $B$ échantillons, il y a $O(B^3)$ triplets possibles. La plupart sont triviaux : à tout moment de l'entraînement, le triplet aléatoire typique satisfait déjà la marge. S'entraîner sur des triplets aléatoires stagne car 99 % d'entre eux produisent une loss nulle.

**Batch-hard mining** (Hermans et al., 2017) est la solution la plus propre. Pour chaque ancre du batch :

$$
d_{ap} = \max_{p : y_p = y_a,\ p \neq a} d(a, p) \quad\text{(positif le plus dur)}
$$

$$
d_{an} = \min_{n : y_n \neq y_a} d(a, n) \quad\text{(négatif le plus dur)}
$$

La loss par ancre est alors $\max(0, d_{ap} - d_{an} + m)$. On *force* la loss à se concentrer sur le positif le plus difficile et le négatif le plus trompeur.

**Implication sur le batching.** Le batch-hard requiert que chaque batch contienne plusieurs échantillons par identité (sinon il n'y a pas de positif). C'est ce qui motive le design du PK sampler (§4.5).

Code : `TripletLoss` dans [`lossfn.py`](../src/deepsort/reid/lossfn.py).

### 4.4 Loss combinée

La loss finale est une somme pondérée :

$$
\mathcal{L} = \lambda_{\text{CE}} \cdot \mathcal{L}_{\text{CE-LS}}(\text{logits}, y) + \lambda_{\text{triplet}} \cdot \mathcal{L}_{\text{triplet}}(\text{embedding}, y)
$$

avec typiquement les deux poids égaux à $1$. Les deux termes ciblent des aspects différents de l'espace de features (discriminabilité de classe vs structure métrique), et le BNNeck (§4.1) les rend compatibles.

Code : `ReIDLoss` dans [`lossfn.py`](../src/deepsort/reid/lossfn.py).

### 4.5 PK identity sampling

Chaque batch est construit en échantillonnant $P$ identités et en prenant $K$ images par identité :

$$
\text{batch\_size} = P \times K
$$

Choix typique : $P = 16, K = 4$, batch = 64. Chaque ancre a $K - 1 = 3$ positifs et $(P - 1) \times K = 60$ négatifs dans son batch — largement de quoi faire du batch-hard mining. Batch-hard avec $K = 1$ n'a aucun sens (pas de positif dans le batch).

Code : `RandomIdentitySampler` dans [`dataset.py`](../src/deepsort/reid/dataset.py).

### 4.6 Random Erasing — *l'*augmentation Re-ID

**Random Erasing** (Zhong et al., 2017) : avec probabilité $p$, remplacer une région rectangulaire aléatoire de l'image par des valeurs de pixels aléatoires. L'aire de la région est tirée dans $[0.02, 0.4]$ de l'aire de l'image, avec un ratio d'aspect dans $[0.3, 3.33]$.

Pour la Re-ID, c'est de loin l'augmentation la plus impactante. Elle simule les occlusions et force le réseau à apprendre des représentations redondantes et distribuées plutôt que de s'appuyer sur une seule partie discriminative. L'ajouter apporte +3 à +5 % de mAP sur la plupart des benchmarks.

Autres augmentations utilisées : flip horizontal, padding + random crop (petite translation), color jitter modéré. On évite délibérément les rotations et les flips verticaux car l'orientation d'une personne porte de l'information (une personne à l'envers n'existe pas dans les données de test).

Code : `build_train_transforms` dans [`augmentations.py`](../src/deepsort/reid/augmentations.py).

### 4.7 Schedule de learning rate : warmup + multi-step

La Re-ID avec CE + triplet combinés a une forte tendance à exploser dans les premières époques :

- À l'init, les embeddings sont aléatoires, donc le batch-hard prend des triplets essentiellement aléatoires.
- La triplet loss peut être très grande initialement et produit d'énormes gradients.
- Ces gradients déstabilisent les statistiques courantes de la BN.

Le **warmup linéaire** est la solution. Pour les premières $W$ époques (typiquement 10), le learning rate monte linéairement de $\alpha \cdot \text{lr}_0$ (avec $\alpha = 0.01$) jusqu'à $\text{lr}_0$ :

$$
\text{lr}(t) = \text{lr}_0 \cdot \left(\alpha + (1 - \alpha) \cdot \frac{t}{W}\right) \quad \text{pour } t < W
$$

Après le warmup, on applique soit une décroissance multi-step (facteur 0.1 aux époques 40 et 70), soit une cosine annealing. Le warmup donne à l'espace d'embeddings le temps de s'organiser avant que le LR plein ne soit appliqué.

Code : `WarmupMultiStepLR` et `WarmupCosineLR` dans [`schedulers.py`](../src/deepsort/reid/schedulers.py).

### 4.8 Pas de weight decay sur BatchNorm et biais

Appliquer la régularisation $L_2$ (weight decay) aux paramètres $\gamma$ (scale) et $\beta$ (shift) des BatchNorms interfère avec la normalisation elle-même : ça pousse $\gamma \to 0$, ce qui mettrait les activations à l'échelle vers zéro — exactement l'inverse de ce que la BN essaie de faire. De même, les biais des couches linéaires/conv n'ont aucune justification théorique pour une pénalisation $L_2$.

On construit *deux* groupes de paramètres : un avec weight decay (poids conv/linéaires), un sans (paramètres BN + tous les biais). Ce trick à lui seul vaut +0.5 à +1 % de mAP.

Code : `build_param_groups` dans [`optimizers.py`](../src/deepsort/reid/optimizers.py).

---

## 5. Méthodologie d'évaluation

### 5.1 Le protocole Market-1501

Le protocole canonique d'évaluation Re-ID (Zheng et al., 2015) :

1. Diviser les images en un set **query** $\mathcal{Q}$ et un set **gallery** $\mathcal{G}$. Les identités query sont un sous-ensemble des identités gallery.
2. Pour chaque query $q \in \mathcal{Q}$, calculer la distance de $f_\theta(q)$ à chaque embedding de gallery, puis ordonner la gallery par distance croissante.
3. Appliquer le filtrage des « junk » si les IDs caméra sont disponibles : retirer les éléments de gallery avec même identité ET même caméra que $q$ (évaluation cross-caméra).
4. Calculer deux métriques par query, puis moyenner sur les queries.

### 5.2 CMC — Cumulative Matching Characteristics

Pour une query $q$, on définit $\text{CMC}@k(q) = 1$ si les $k$ premiers éléments retrouvés contiennent au moins un match correct, sinon $0$. Le CMC@k rapporté est la moyenne sur les queries :

$$
\text{CMC}@k = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \mathbb{1}[\text{au moins un match correct dans le top-}k]
$$

Rank-1 est le plus intuitif : « quelle fraction des queries a son identité correcte comme premier élément retrouvé ? » Rank-5, Rank-10 sont plus permissifs.

### 5.3 mAP — mean Average Precision

Pour chaque query $q$ avec $R_q$ matchs corrects au total dans la gallery, l'Average Precision est :

$$
\text{AP}(q) = \frac{1}{R_q} \sum_{k=1}^{|\mathcal{G}|} P(k) \cdot \text{rel}(k)
$$

où $\text{rel}(k) = 1$ si l'élément à la position $k$ est un match correct (0 sinon), et $P(k)$ est la précision au rang $k$ :

$$
P(k) = \frac{\#\{\text{corrects dans top-}k\}}{k}
$$

Le mAP est la moyenne des AP sur toutes les queries :

$$
\text{mAP} = \frac{1}{|\mathcal{Q}|} \sum_{q \in \mathcal{Q}} \text{AP}(q)
$$

**Pourquoi le mAP compte plus que le Rank-1.** Un modèle peut avoir un Rank-1 très haut (le match le plus proche est correct) tout en ayant un mAP médiocre (les *autres* matchs corrects sont enfouis loin sous les distracteurs). Le mAP capture la capacité du modèle à *classer tous les matchs corrects près du sommet*, ce qui est ce qui compte dans un système de retrieval.

Code : `compute_cmc_map` et `compute_detailed_metrics` dans [`metrics.py`](../src/deepsort/reid/metrics.py) et [`entrypoints/evaluate.py`](../src/deepsort/reid/entrypoints/evaluate.py).

### 5.4 Distributions de distances comme diagnostic

Au-delà du CMC et du mAP, on calcule la distribution des distances de paires :

- $D_+$ : distances entre paires de même identité.
- $D_-$ : distances entre paires d'identités différentes.

L'**écart** $\bar{D}_- - \bar{D}_+$ mesure directement à quel point le modèle a séparé les identités dans l'espace de features. Un écart > 0.5 (pour distance cosinus) indique une excellente séparation ; < 0.2 suggère que le modèle ne discrimine pas bien même si le mAP semble OK (par exemple parce que le dataset est petit).

### 5.5 Évaluation cross-caméra vs cross-dataset

- **Cross-caméra** est le setting Market-1501 standard : query et gallery viennent du même dataset, mais le protocole filtre les matchs same-identity-same-camera (qui seraient triviaux).
- **Cross-dataset** évalue la généralisation : entraînement sur Market-1501, évaluation sur DukeMTMC. La chute de mAP mesure la sensibilité au domain shift.

Notre `evaluate.py` supporte les deux. Pour le cross-dataset, il suffit de pointer `query_root` et `gallery_root` vers les répertoires de l'autre dataset.

---

## 6. Stratégie de fine-tuning

### 6.1 Théorie du transfer learning

Un réseau Re-ID entraîné peut être décomposé conceptuellement en trois parties :

1. **Backbone** (conv1..conv5 dans OSNet) : apprend des features génériques de personnes — silhouette, blocs de couleur, texture. Très transférable.
2. **Projection** (FC + BNNeck) : projette les features du backbone vers un embedding discriminatif. Modérément spécifique à la tâche.
3. **Classifier** : produit les logits sur les identités d'entraînement. *Strictement* spécifique — sa dimension de sortie égale le nombre de classes d'entraînement.

**Règle du transfer learning :** plus la couche est profonde, plus elle est spécifique à la tâche. Lors du transfert vers un nouveau dataset :

- Le classifier **doit** être reconstruit (nombre d'identités différent).
- La projection *peut* être conservée ou réinitialisée.
- Le backbone *doit* être conservé.

Notre `finetuning.py` automatise ça : il charge le checkpoint source, reconstruit OSNet avec le nouveau `num_classes`, copie tous les poids compatibles du source (en sautant `classifier.*` toujours, optionnellement `fc.*` et `bnneck.*`), et sauve le résultat dans un `.pth` prêt pour l'entraînement.

### 6.2 Learning rates discriminants

Lors du fine-tuning, appliquer le même LR au backbone et au classifier est sous-optimal :

- Le **backbone** est déjà bien entraîné ; un LR élevé détruirait ses features.
- Le **classifier** est fraîchement initialisé ; il a besoin d'un LR élevé pour apprendre rapidement.

Solution : appliquer un **multiplicateur de learning rate par couche**. Notre config `optimizer` accepte un dict de patterns glob → multiplicateurs :

```yaml
optimizer:
  lr: 3.5e-4
  layer_lr_multipliers:
    conv1.*: 0.1            # backbone : 10 % du LR de base
    conv2.*: 0.1
    conv3.*: 0.1
    conv4.*: 0.1
    conv5.*: 0.1
    fc.*: 1.0               # projection : LR plein
    bnneck.*: 1.0
    classifier.*: 1.0       # tête fraîche : LR plein
```

Pour chaque paramètre, le premier pattern qui matche gagne. L'optimizer construit un groupe par combinaison `(lr_mult, weight_decay)`, de sorte que le scheduler (`WarmupMultiStepLR`) applique sa décroissance à chaque groupe indépendamment tout en préservant les ratios.

Code : `build_param_groups` dans [`optimizers.py`](../src/deepsort/reid/optimizers.py).

### 6.3 Gel de couches

La version radicale du LR discriminant : mettre `requires_grad = False` sur des couches entières pour qu'elles ne reçoivent aucun gradient. Utilisé quand le nouveau dataset est très petit et qu'on veut zéro risque de sur-apprentissage du backbone.

Deux façons de geler :
- **`training.freeze_feature_layers: true`** dans le YAML : flag de commodité, gèle l'extracteur de features OSNet complet (`conv1..conv5`).
- **`optimizer.frozen_patterns: [conv1.*, conv2.*]`** : contrôle précis via patterns glob.

Les paramètres gelés sont exclus de la construction des groupes, donc ils n'apparaissent jamais dans l'état de l'optimizer — pas de coût mémoire.

---

## 7. L'algorithme du tracker DeepSORT

### 7.1 Vue d'ensemble du pipeline

Pour chaque nouvelle frame :

1. **Predict** : chaque track est propagé en avant avec son filtre de Kalman.
2. **Detect** : le détecteur YOLO ONNX produit les bounding boxes.
3. **Extract features** : chaque crop de détection passe dans l'extracteur OSNet ONNX.
4. **Associate** :
   - **Cascade match** par âge sur les tracks confirmés (apparence + gating Mahalanobis).
   - **IoU match** en fallback pour les tracks tentatifs et les tracks confirmés tout juste manqués.
5. **Update** :
   - Tracks appariés : update de Kalman + ajout de la nouvelle feature à la galerie.
   - Tracks non appariés : incrément de `time_since_update` ; suppression si > `max_age`.
   - Détections non appariées : création de nouveaux tracks tentatifs.

Code : `Tracker.update` dans [`tracker/tracker.py`](../src/deepsort/tracker/tracker.py).

### 7.2 Le filtre de Kalman

Le filtre de Kalman est l'estimateur linéaire optimal pour un système dynamique linéaire bruité. Pour chaque track, on modélise la bounding box comme un état à 8 dimensions :

$$
\mathbf{x} = [c_x, c_y, a, h, \dot{c_x}, \dot{c_y}, \dot{a}, \dot{h}]^\top
$$

où $(c_x, c_y)$ est le centre de la boîte, $a$ le ratio d'aspect (largeur/hauteur), $h$ la hauteur, et les variables avec un point sont les vitesses. On mesure uniquement la position :

$$
\mathbf{z} = [c_x, c_y, a, h]^\top = H \mathbf{x}
$$

avec $H = [I_4 \mid 0_4]$.

**Modèle de mouvement.** Vitesse constante :

$$
\mathbf{x}_{t+1} = F \mathbf{x}_t + \mathbf{w}, \qquad F = \begin{pmatrix} I_4 & I_4 \\ 0 & I_4 \end{pmatrix}, \quad \mathbf{w} \sim \mathcal{N}(0, Q_t)
$$

La covariance du bruit de processus $Q_t$ est **size-aware** : sa diagonale est mise à l'échelle avec $h$ (les objets plus grands ont un mouvement attendu plus grand). Le filtre se comporte ainsi de manière cohérente entre objets éloignés et proches.

**Étape de prédiction :**

$$
\hat{\mathbf{x}}_{t+1} = F \mathbf{x}_t, \qquad \hat{P}_{t+1} = F P_t F^\top + Q_t
$$

**Étape de mise à jour.** Étant donné une mesure $\mathbf{z}_{t+1}$ :

$$
S = H \hat{P}_{t+1} H^\top + R_{t+1} \qquad \text{(covariance d'innovation)}
$$

$$
K = \hat{P}_{t+1} H^\top S^{-1} \qquad \text{(gain de Kalman)}
$$

$$
\mathbf{x}_{t+1} = \hat{\mathbf{x}}_{t+1} + K (\mathbf{z}_{t+1} - H \hat{\mathbf{x}}_{t+1})
$$

$$
P_{t+1} = (I - K H) \hat{P}_{t+1}
$$

Numériquement, le gain de Kalman se calcule via décomposition de Cholesky de $S$ (plus stable que l'inversion directe).

Code : `KalmanFilter` dans [`tracker/kalman_filter.py`](../src/deepsort/tracker/kalman_filter.py).

### 7.3 Gating Mahalanobis

Avant le matching par apparence, on filtre les appariements *physiquement implausibles*. La distance de Mahalanobis carrée entre une prédiction de Kalman (moyenne $\hat{\mathbf{z}}$, covariance $S$) et une mesure candidate $\mathbf{z}$ est :

$$
d_M^2(\hat{\mathbf{z}}, \mathbf{z}) = (\mathbf{z} - \hat{\mathbf{z}})^\top S^{-1} (\mathbf{z} - \hat{\mathbf{z}})
$$

C'est la distance naturelle dans l'*espace des mesures* étant donné l'incertitude prédite $S$. Sous l'hypothèse que le bruit de mouvement est gaussien, $d_M^2$ suit une loi du chi-carré à 4 degrés de liberté (puisque la mesure est en 4D). Le 95e percentile de $\chi^2_4$ est **9.4877** — on l'utilise comme seuil de gating.

Si $d_M^2 >$ seuil, la paire (track, détection) est *gated out* : même avec un match d'apparence parfait, on refuse de les associer. Cela évite les téléportations d'identité (un track « sautant » vers une détection lointaine juste parce que l'apparence est similaire).

Code : `KalmanFilter.gating_distance` + `gate_cost_matrix` dans [`tracker/matching.py`](../src/deepsort/tracker/matching.py).

### 7.4 Apparence avec galerie de features

Chaque track confirmé maintient une *galerie* de vecteurs de features récents (jusqu'à `nn_budget`, typiquement 100). Lors du matching d'une détection à un track, la distance cosinus est le *minimum* sur tous les features de la galerie :

$$
d_{\cos}(t, \mathbf{f}) = 1 - \max_{\mathbf{g} \in \mathcal{G}_t} \mathbf{g}^\top \mathbf{f}
$$

(à la fois $\mathbf{g}$ et $\mathbf{f}$ sont L2-normalisés, donc $\mathbf{g}^\top \mathbf{f}$ est la cosine similarity).

**Pourquoi le minimum.** La feature d'une seule détection peut être corrompue par du motion blur, une occlusion partielle, ou une boîte bruitée du détecteur. Utiliser une galerie + minimum rend le matching robuste : tant qu'*un* feature de la galerie s'accorde avec la détection, le match réussit.

Code : `NearestNeighborDistanceMetric` dans [`tracker/matching.py`](../src/deepsort/tracker/matching.py).

### 7.5 Assignation hongroise

Étant donné une matrice de coût $C \in \mathbb{R}^{T \times D}$ (T tracks, D détections), on veut une assignation un-à-un minimisant le coût total. L'**algorithme hongrois** (Kuhn, 1955) résout ça en $O(n^3)$. On utilise `scipy.optimize.linear_sum_assignment`.

Deux détails pratiques :
1. Les entrées avec $C_{ij} > \text{max\_distance}$ sont mises à $\text{max\_distance} + \epsilon$ avant Hungarian, puis filtrées post-hoc. Cela garantit que les mauvais matchs sont *rejetés* plutôt que forcés.
2. La matrice de coût est construite en additionnant le coût cosinus gated (mis à l'infini pour les paires gated out) — voir `gated_cosine` dans `Tracker._match`.

Code : `min_cost_matching` dans [`tracker/matching.py`](../src/deepsort/tracker/matching.py).

### 7.6 Matching en cascade par âge

Au lieu de résoudre un seul gros matching biparti, DeepSORT apparie **niveau par niveau** sur `time_since_update` :

- Niveau 1 : tracks vus pour la dernière fois il y a 1 frame.
- Niveau 2 : tracks vus il y a 2 frames.
- ...
- Niveau `max_age` : tracks vus il y a `max_age` frames.

À chaque niveau, on lance le min-cost matching sur les tracks candidats à cet âge vs les détections non appariées restantes. Cela priorise les tracks *plus frais* — ils ont de meilleures prédictions Kalman et des features plus récents dans leur galerie.

**Pourquoi ça aide.** Supposons deux tracks confirmés physiquement proches. Le Track A a été vu il y a 1 frame (petite incertitude) ; le Track B il y a 8 frames (grande incertitude). Une nouvelle détection arrive. Sans la cascade, Hungarian pourrait l'assigner à B (si l'apparence se trouve mieux matcher en termes absolus). Avec la cascade, A a la priorité — et gagne généralement parce que sa prédiction est plus fiable.

Code : `matching_cascade` dans [`tracker/matching.py`](../src/deepsort/tracker/matching.py).

### 7.7 Cycle de vie d'un track

Un track passe par trois états :

- **Tentative** : tout juste créé à partir d'une détection non appariée. Pas encore montré en sortie. Nécessite `n_init` matches consécutifs pour devenir *Confirmed*. S'il est non apparié dans une frame avant d'atteindre `n_init`, il est immédiatement supprimé (probable faux positif du détecteur).
- **Confirmed** : un track stable. Montré en sortie. Reste vivant tant qu'il est apparié dans `max_age` frames.
- **Deleted** : soit un Tentative qui a échoué, soit un Confirmed qui a dépassé `max_age` sans match. Retiré du tracker.

Réglages typiques : `n_init=3`, `max_age=30` (1 seconde de tolérance à 30 FPS).

Code : machine à états `Track` dans [`tracker/track.py`](../src/deepsort/tracker/track.py).

---

## 8. Le pipeline d'inférence complet

### 8.1 Le détecteur — YOLOv8 ONNX

YOLOv8 est le détecteur d'objets moderne de référence. On utilise un modèle ONNX pré-exporté (`yolov8n.onnx` pour la vitesse ou `yolov8s.onnx` pour la précision). Le détecteur est chargé via `onnxruntime` — pas de dépendance PyTorch.

Trois étapes de pré-traitement :

1. **Letterbox resize** à $640 \times 640$ (préserve le ratio d'aspect, padding en gris).
2. **BGR → RGB** + échelle à $[0, 1]$.
3. **HWC → NCHW** + ajout de la dimension batch.

La sortie est un tenseur de forme $(1, 4 + n_c, 8400)$ où $n_c$ est le nombre de classes et 8400 le nombre de points d'ancrage à travers les pyramides de features. Post-traitement :

1. Transposer en $(8400, 4 + n_c)$.
2. Prendre le max score de classe par ancrage → confidence + class ID.
3. Filtrer par seuil de confidence et filtre de classe (ex : classe 0 = personne).
4. Convertir les boîtes center-form en xyxy.
5. Inverser le letterbox pour avoir les coordonnées dans l'image originale.
6. Appliquer NMS via `cv2.dnn.NMSBoxes`.

Code : `YOLOv8Detector` dans [`detection.py`](../src/deepsort/detection.py).

### 8.2 L'extracteur Re-ID — OSNet ONNX

Chaque boîte détectée est recadrée de la frame et passée dans le modèle OSNet ONNX. Le pré-traitement correspond au pipeline d'entraînement :

1. **Resize** à $256 \times 128$ (hauteur × largeur — standard Re-ID).
2. **BGR → RGB** + échelle à $[0, 1]$.
3. **Normalisation ImageNet** : $(x - \mu) / \sigma$ avec les moyennes/std standards.
4. **HWC → NCHW**.

Le modèle retourne un embedding L2-normalisé de dimension 256 (pour `osnet_x0_5`) ou 512 (pour `osnet_x1_0`). La L2 normalization est intégrée dans le graphe ONNX au moment de l'export, donc aucune étape supplémentaire n'est nécessaire à l'inférence.

Code : `FeatureExtractor` dans [`extractor.py`](../src/deepsort/extractor.py).

### 8.3 Assemblage du tout

```python
# Pseudo-code
detector  = YOLOv8Detector(model_path="yolov8n.onnx")
extractor = FeatureExtractor(model_path="best.onnx")
tracker   = Tracker(metric, max_iou_distance, max_age, n_init)

for frame in video_source:
    # 1. Détection
    boxes, scores, class_ids = detector(frame)

    # 2. Extraction des features
    patches = extractor.crop_patches(frame, boxes)
    features = extractor(patches)

    # 3. Construction des objets Detection
    detections = [
        Detection(tlwh=xyxy_to_tlwh(box), confidence=s, feature=f, class_id=c)
        for box, s, f, c in zip(boxes, scores, features, class_ids)
    ]

    # 4. Tracking
    tracker.predict()
    tracker.update(detections)

    # 5. Affichage
    for track in tracker.tracks:
        if track.is_confirmed() and track.time_since_update == 0:
            draw_box(frame, track.to_tlbr(), track.track_id)
```

Code : `main()` dans [`entrypoints/infer.py`](../src/deepsort/entrypoints/infer.py).

---

## 9. Considérations pratiques et pièges classiques

### 9.1 Organisation du dataset

- Les datasets Re-ID publics (Market-1501, DukeMTMC, MSMT17) sont distribués dans un layout *à plat*. Utilise `scripts/reorganize_reid_dataset.py` pour convertir vers la structure `id_xxxx/` attendue.
- Pour la validation pendant l'entraînement, préfère le mode **`test_root` séparé** quand ton dataset a un split officiel train/test des identités. Cela respecte le protocole Re-ID et empêche le data leakage.
- Les identités avec moins de `min_samples_per_id` images devraient être filtrées. Avec $K = 4$ et < 2 images par ID, le batch-hard échoue.

### 9.2 Stabilité d'entraînement

Si l'entraînement diverge (loss → NaN, mAP → 0) :

1. **Vérifier le warmup** : sauter le warmup cause presque toujours une explosion de la triplet.
2. **Vérifier la composition des batches** : chaque batch doit contenir *exactement* $P$ identités × $K$ samples. Un sampler mal configuré casse le batch-hard mining silencieusement.
3. **Vérifier l'écart de distance** : si `dist_gap_mean` du `MetricTracker` est négatif, le modèle anti-apprend. Réduire `triplet_weight` ou augmenter le warmup.
4. **Vérifier `active_triplets`** : si c'est > 90 % tout au long de l'entraînement, le LR est trop élevé ou le modèle n'apprend pas.

### 9.3 Évaluation

- Utiliser les **mêmes `val_ratio` et `seed`** dans `eval.yaml` que dans `train.yaml` pour obtenir le même split de val qu'à l'entraînement.
- Toujours faire confiance au **mAP plutôt qu'au Rank-1**. Un modèle avec Rank-1 = 0.85 et mAP = 0.50 a de sérieux problèmes de recall et ne généralisera pas.
- Le plot d'exemples de retrieval dans le rapport d'évaluation est le meilleur diagnostic pour comprendre *pourquoi* le modèle échoue (occlusion ? similarité de vêtements ? angle de caméra ?).

### 9.4 Paramètres de tracking

- `nn_budget` : 100 est standard. L'augmenter aide à la ré-identification après de longues occlusions mais ralentit le matching.
- `max_age` : 30 frames est bon pour de la vidéo à 30 FPS (1 seconde de tolérance). À augmenter pour des vidéos plus lentes ou des détections plus parcimonieuses.
- `n_init` : 3 frames filtre efficacement les faux positifs du détecteur. À augmenter si le détecteur est bruité.
- `max_cosine_distance` : 0.2 est un seuil serré (la distance cosinus va de [0, 2]). À relâcher à 0.3-0.4 si tu observes du sous-matching (beaucoup de switches d'ID sur le même objet).
- `max_iou_distance` : 0.7 (= IoU > 0.3) pour le matching IoU de fallback. Des valeurs plus serrées sont plus strictes.

### 9.5 Pièges de l'export ONNX

- Toujours **vérifier numériquement** (`export.verify: true`). Un max abs diff > 1e-4 indique que l'export est silencieusement cassé (souvent à cause d'une BN pas en mode eval).
- Le fichier exporté embarque des métadonnées (`model_name`, `input_size`, `feature_dim`). Vérifie-les à l'inférence pour détecter les mélanges de fichiers :
  ```bash
  python -c "import onnx; m=onnx.load('best.onnx'); print({p.key: p.value for p in m.metadata_props})"
  ```
- Utiliser `dynamic_batch: true` pour l'inférence (nombre variable de détections par frame) mais `dynamic_batch: false` pour le déploiement en production avec un batch size fixe (légèrement plus rapide).

---

## Pour aller plus loin

Le code est largement commenté — chaque module contient des références académiques et des notes de design. Pour approfondir :

- **Article DeepSORT** : Wojke et al., 2017 ([arXiv:1703.07402](https://arxiv.org/abs/1703.07402))
- **Article OSNet** : Zhou et al., 2019 ([arXiv:1905.00953](https://arxiv.org/abs/1905.00953))
- **Bag of Tricks** : Luo et al., 2019 ([arXiv:1903.07071](https://arxiv.org/abs/1903.07071))
- **In Defense of Triplet Loss** : Hermans et al., 2017 ([arXiv:1703.07737](https://arxiv.org/abs/1703.07737))

Pour la liste complète des références avec liens arXiv, voir le [README.md](../README.md) principal.
