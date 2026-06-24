# TP – Implémentation d'un Mini Réseau de Neurones avec NumPy

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/NumPy-1.24+-013243?style=flat-square&logo=numpy" />
  <img src="https://img.shields.io/badge/Matplotlib-3.7+-orange?style=flat-square" />
  <img src="https://img.shields.io/badge/SciPy-1.11+-8CAAE6?style=flat-square" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter" />
</p>

---

## Informations

| Champ | Détail |
|---|---|
| **Réalisé par** | RAFIK Bouchra |
| **Encadré par** | Mohammed QBADOU |
| **Université** | Université Hassan II de Casablanca |
| **Établissement** | ENSET Mohammedia |
| **Module** | Intelligence Artificielle |
| **Année** | 2026 |

---

## Objectif du projet

Ce TP a pour objectif d'implémenter **from scratch** (sans bibliothèque de deep learning) un mini réseau de neurones multicouche en utilisant uniquement **NumPy**. Il couvre l'ensemble du pipeline d'apprentissage supervisé :

- Implémentation manuelle de **7 fonctions d'activation** et de leurs dérivées.
- Maîtrise des **produits matriciels** et des shapes dans un réseau de type `2 → 3 → 1`.
- Codage complet du **forward pass** et de la **rétropropagation** (backpropagation).
- Entraînement sur le problème classique **XOR**, non linéairement séparable.
- Analyse comparative de l'influence des **hyperparamètres** (taux d'apprentissage, nombre de neurones cachés, choix de l'activation).
- Évaluation du modèle sur un **dataset bruité** avec des métriques complètes (accuracy, précision, rappel, F1, ROC, AUC).

Ce projet développe une compréhension profonde des fondements mathématiques et algorithmiques des réseaux de neurones artificiels.

---

## Technologies utilisées

| Technologie | Rôle |
|---|---|
| **Python 3.10+** | Langage principal |
| **NumPy** | Calculs matriciels, implémentation du réseau |
| **Matplotlib** | Visualisation des courbes, figures, tableaux |
| **SciPy** | Calcul de l'AUC via intégration numérique (`trapezoid`) |
| **Jupyter Notebook** | Cahiers d'expériences interactifs |

---

## Fonctionnalités réalisées

### Fonctions d'activation

- [x] **Sigmoid** — `f(x) = 1 / (1 + exp(-x))`
- [x] **Sigmoid stable** — variante numériquement stable (évite les overflows)
- [x] **Tanh** — `f(x) = tanh(x)`
- [x] **ReLU** — `f(x) = max(0, x)`
- [x] **Leaky ReLU** — `f(x) = x si x > 0 ; 0.1x sinon` (α = 0.1)
- [x] **Softplus** — `f(x) = ln(1 + exp(x))`
- [x] **ELU** — `f(x) = x si x > 0 ; (exp(x) - 1) sinon` (α = 1)
- [x] **Dérivées** implémentées pour chaque fonction (convention `"out"` ou `"z"`)
- [x] **Visualisation comparée** de toutes les fonctions d'activation

### Architecture et apprentissage

- [x] **Réseau multicouche** `2 → 3 → 1` (entrée, couche cachée, sortie)
- [x] **Initialisation des poids** par `numpy.random.default_rng`
- [x] **Forward Propagation** — `Z1 = X @ W1 + b1`, `A1 = act(Z1)`, `Z2 = A1 @ W2 + b2`, `ŷ = act(Z2)`
- [x] **Rétropropagation (Backprop)** — calcul de tous les gradients `dW1`, `db1`, `dW2`, `db2`
- [x] **Perte MSE** — `L = (1/N) × Σ(ŷ - y)²`
- [x] **Gradient descent** — mise à jour `W ← W - lr × dW`
- [x] **Entraînement sur XOR** — problème non linéairement séparable (4 points)
- [x] **Dataset XOR bruité** — bruit gaussien `N(0, σ²)` + retournement aléatoire des labels

### Études comparatives

- [x] **Étude du learning rate** — comparaison de 7 valeurs : `[0.001, 0.01, 0.1, 0.5, 0.8, 1.5, 3.0]`
- [x] **Étude du nombre de neurones cachés** — comparaison de 6 architectures : `hidden ∈ {1, 2, 3, 5, 10, 20}`
- [x] **Étude des fonctions d'activation** — comparaison de Sigmoid, Tanh, ReLU, Leaky ReLU

### Évaluation du modèle

- [x] **Matrice de confusion** — TP, TN, FP, FN
- [x] **Accuracy**, **Précision**, **Rappel**, **F1-score**
- [x] **Courbe ROC** — Receiver Operating Characteristic
- [x] **AUC** — Aire sous la courbe ROC (calculée avec `scipy.integrate.trapezoid`)

### Livrables

- [x] **Rapport PDF** (8 pages) — `rapport.pdf`
- [x] **Présentation PDF** (10 slides, format 16:9) — `presentation.pdf`

---

## Résultats et illustrations

### Fonctions d'activation

![Fonctions d'activation](figures/activation_compare.png)

> Comparaison des 5 principales fonctions d'activation sur l'intervalle `[-3, 3]`. On observe les différences de forme, de plage de sortie et de comportement en `x = 0` : ReLU crée une cassure nette, Tanh est symétrique autour de 0, Sigmoid sature vers 0 et 1, Leaky ReLU conserve un gradient négatif faible.

---

### Dataset XOR

![Dataset XOR](figures/xor_scatter.png)

> Les 4 points du problème XOR. Aucune droite ne peut séparer les deux classes (points verts : sortie 1 ; points rouges : sortie 0), ce qui illustre la nécessité d'une couche cachée avec une activation non linéaire.

---

### Convergence de l'entraînement

![Convergence XOR](figures/convergence_xor.png)

> Courbe de perte MSE en fonction des epochs (échelle logarithmique). Le réseau `2 → 3 → 1` avec Tanh (cachée) et Sigmoid_stable (sortie), entraîné avec `LR = 0.8` sur 5 000 epochs, converge vers une perte finale de l'ordre de `10⁻⁴`, atteignant **100 % d'accuracy** sur les 4 points XOR.

---

### Influence du taux d'apprentissage

![Convergence LR](figures/convergence_lr.png)

> Courbes de convergence pour 7 valeurs de LR. Un LR trop faible (`0.001`) entraîne une convergence très lente. Un LR trop élevé (`3.0`) provoque des oscillations ou une divergence. Le LR optimal est **0.8** pour cette architecture, offrant la convergence la plus rapide et la plus stable.

---

### Influence du nombre de neurones cachés

![Convergence Hidden](figures/convergence_hidden.png)

> Impact du nombre de neurones cachés sur la vitesse de convergence. Avec 1 seul neurone caché, le réseau ne peut pas apprendre XOR (capacité insuffisante). À partir de 3 neurones, la convergence est effective. Les architectures avec 5 et 10 neurones atteignent des pertes finales plus basses, au coût d'une complexité accrue.

---

### Matrice de confusion

![Matrice de confusion](figures/confusion_matrix.png)

> Matrice de confusion sur le jeu de test (20 % du dataset bruité, soit 80 exemples). Les valeurs TP, TN, FP et FN permettent de calculer l'ensemble des métriques de classification. La diagonale principale concentre la grande majorité des prédictions, signe d'un modèle performant.

---

### Courbe ROC

![Courbe ROC](figures/roc_curve.png)

> La courbe ROC illustre le compromis entre le taux de vrais positifs (TPR) et le taux de faux positifs (FPR) pour différents seuils de décision. Plus la courbe s'éloigne de la diagonale (classifieur aléatoire), meilleure est la discrimination du modèle. Un AUC de **0.9361** confirme une très bonne séparation des deux classes.

---

## Résultats obtenus

Évaluation sur le dataset XOR bruité (`n = 100`, bruit gaussien `σ = 0.05`, retournement de labels `4 %`, split `80/20`) :

| Métrique | Valeur |
|---|---|
| **Accuracy** | 93.75 % |
| **Précision** | 91.43 % |
| **Recall** | 94.12 % |
| **F1-score** | 92.75 % |
| **AUC** | 0.9361 |

### Interprétation

Malgré l'ajout de bruit gaussien sur les features et le retournement aléatoire de 4 % des labels, le réseau `2 → 3 → 1` atteint une **accuracy de 93.75 %** sur le jeu de test, ce qui démontre sa capacité à généraliser au-delà des données d'entraînement.

La **précision de 91.43 %** indique que lorsque le modèle prédit la classe positive, il a raison 9 fois sur 10. Le **rappel de 94.12 %** montre qu'il détecte correctement plus de 94 % des exemples réellement positifs. Le **F1-score de 92.75 %** confirme un bon équilibre entre précision et rappel, sans sur-ajustement visible sur l'une des métriques.

L'**AUC de 0.9361** (proche de 1.0) confirme que le modèle discrimine très bien les deux classes sur l'ensemble des seuils de décision possibles, validant la robustesse de l'approche même en présence de bruit.

---

## Structure du projet

```
TP_Implementation_Mini_Reseau_Neurones_avec_NumPy/
│
├── tp_reseau_neurones.ipynb      # Notebook principal (PDF exigences)
├── etudes_comparatives.ipynb     # Notebook études LR / neurones / activation
│
├── nn_utils.py                   # Utilitaires partagés (activations, train, éval.)
├── create_notebooks.py           # Script de création des notebooks (JSON brut)
│
├── rapport.py                    # Génère rapport.pdf (8 pages A4)
├── presentation.py               # Génère presentation.pdf (10 slides 16:9)
│
├── rapport.pdf                   # Rapport final généré
├── presentation.pdf              # Présentation finale générée
│
├── figures/                      # Toutes les figures sauvegardées
│   ├── activation_compare.png
│   ├── activation_compare_6.png
│   ├── subplots_2x2.png
│   ├── subplots_3x2.png
│   ├── xor_scatter.png
│   ├── convergence_xor.png
│   ├── convergence_lr.png
│   ├── convergence_hidden.png
│   ├── convergence_activations.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── tableau_lr.png
│   ├── tableau_hidden.png
│   ├── tableau_activations.png
│   └── synthese_comparatives.png
│
├── support.pdf                   # Sujet officiel du TP
└── README.md                     # Ce fichier
```

---

## Exécution du projet

### 1. Créer l'environnement virtuel

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Installer les dépendances

```bash
pip install numpy matplotlib scipy jupyter nbformat nbconvert
```

### 3. Lancer les notebooks

```bash
# Notebook principal (exigences du PDF)
jupyter notebook tp_reseau_neurones.ipynb

# Notebook études comparatives
jupyter notebook etudes_comparatives.ipynb
```

Ou exécuter directement depuis le terminal (sans interface graphique) :

```bash
jupyter nbconvert --to notebook --execute tp_reseau_neurones.ipynb --output tp_reseau_neurones.ipynb
jupyter nbconvert --to notebook --execute etudes_comparatives.ipynb --output etudes_comparatives.ipynb
```

### 4. Générer le rapport PDF

```bash
python rapport.py
# → crée rapport.pdf (8 pages A4)
```

### 5. Générer la présentation PDF

```bash
python presentation.py
# → crée presentation.pdf (10 slides, format 16:9)
```

> **Note :** Si `rapport.pdf` ou `presentation.pdf` est ouvert dans un lecteur PDF, fermez-le avant de relancer la génération (sinon `PermissionError`).

---

## Validation du projet

Les tests suivants ont été exécutés et validés avant livraison du projet.

### ✔ Exécution du notebook principal

```bash
jupyter nbconvert --to notebook --execute tp_reseau_neurones.ipynb --output test_tp.ipynb
```

**Résultat :**
- Exécution complète sans erreur (22 cellules).
- Génération correcte des figures dans `figures/`.

---

### ✔ Exécution du notebook des études comparatives

```bash
jupyter nbconvert --to notebook --execute etudes_comparatives.ipynb --output test_etudes.ipynb
```

**Résultat :**
- Exécution complète sans erreur.
- Génération des courbes comparatives (LR, neurones cachés, activations).

---

### ✔ Génération du rapport

```bash
python rapport.py
```

**Résultat :**
- `rapport.pdf` généré avec succès — **8 pages A4**, mise en page professionnelle.

---

### ✔ Génération de la présentation

```bash
python presentation.py
```

**Résultat :**
- `presentation.pdf` générée avec succès — **10 slides**, format 16:9, thème sombre.

---

### ✔ Vérification des figures

| Fichier | Présent |
|---|:---:|
| `figures/activation_compare.png` | ✅ |
| `figures/xor_scatter.png` | ✅ |
| `figures/convergence_xor.png` | ✅ |
| `figures/convergence_lr.png` | ✅ |
| `figures/convergence_hidden.png` | ✅ |
| `figures/confusion_matrix.png` | ✅ |
| `figures/roc_curve.png` | ✅ |

---

## Conclusion

Ce TP constitue une immersion complète dans les fondements mathématiques et algorithmiques des réseaux de neurones artificiels. En implémentant l'ensemble du pipeline — des fonctions d'activation jusqu'à l'évaluation finale — sans recours à des bibliothèques de haut niveau comme TensorFlow ou PyTorch, il a permis de développer une compréhension rigoureuse et concrète de chaque étape.

La résolution du problème **XOR**, non linéairement séparable, a démontré l'importance capitale de la couche cachée et de l'activation non linéaire. Les études comparatives ont mis en évidence l'impact déterminant des hyperparamètres : le **taux d'apprentissage** conditionne la vitesse et la stabilité de la convergence, le **nombre de neurones cachés** détermine la capacité de représentation du modèle, et le **choix de la fonction d'activation** influence fortement la dynamique d'apprentissage.

L'évaluation sur données bruitées (AUC = **0.9361**, accuracy = **93.75 %**) valide la robustesse du modèle et illustre l'importance de métriques complètes au-delà de la simple précision. Ce travail pose les bases nécessaires à l'exploration de réseaux plus profonds, de techniques de régularisation et d'optimiseurs avancés dans le cadre de projets futurs en Intelligence Artificielle.

---

<p align="center">
  <em>ENSET Mohammedia — Module Intelligence Artificielle — 2026</em><br/>
  <em>RAFIK Bouchra — Encadré par Mohammed QBADOU</em>
</p>
