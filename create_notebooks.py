"""Génère tp_reseau_neurones.ipynb et etudes_comparatives.ipynb."""
import json
import uuid
import os

os.makedirs("figures", exist_ok=True)


def cid():
    return str(uuid.uuid4())[:8]


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "id": cid(),
            "metadata": {}, "outputs": [], "source": src}


def md_cell(src):
    return {"cell_type": "markdown", "id": cid(), "metadata": {}, "source": src}


def notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.8.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


# ============================================================
#  NOTEBOOK 1 : tp_reseau_neurones.ipynb
# ============================================================
cells_tp = [

md_cell("# TP — Implémentation d'un Mini Réseau de Neurones avec NumPy\n\n"
        "**But :** Implémentation et visualisation de fonctions d'activation (ReLU, Sigmoid, Tanh, LeakyReLU)\n"
        "avec NumPy et matplotlib, puis implémentation d'un réseau 2→3→1 pour apprendre XOR."),

# ----- PARTIE A -----
md_cell("## Partie A : Mini Réseau de Neurones pour XOR\n\n### I — Mise en place\n\n#### I.1. Imports et création du dataset"),

code_cell(
"""import numpy as np
import matplotlib.pyplot as plt
import os

np.random.seed(42)
os.makedirs("figures", exist_ok=True)

x = np.linspace(-3, 3, 600)
print(f"x créé : {len(x)} points de {x[0]:.1f} à {x[-1]:.1f}")"""
),

md_cell("#### I.2. Dictionnaire des fonctions d'activation"),

code_cell(
"""def _sigmoid_stable(x):
    return np.where(x >= 0,
                    1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))

activations = {
    "Relu":           lambda x: np.maximum(0.0, x),
    "Sigmoid":        lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500))),
    "Sigmoid_stable": _sigmoid_stable,
    "Tanh":           np.tanh,
    "LeakyRelu":      lambda x: np.where(x > 0, x, 0.1 * x),
}

# --- dérivées ---  convention: ("out", fn) ou ("z", fn)
d_activations = {
    "Relu":           ("z",   lambda z:   (z > 0).astype(float)),
    "Sigmoid":        ("out", lambda out: out * (1.0 - out)),
    "Sigmoid_stable": ("out", lambda out: out * (1.0 - out)),
    "Tanh":           ("out", lambda out: 1.0 - out ** 2),
    "LeakyRelu":      ("z",   lambda z:   np.where(z > 0, 1.0, 0.1)),
}

print("Activations définies :", list(activations.keys()))"""
),

md_cell("#### I.4. Dictionnaires style des courbes"),

code_cell(
"""couleurs = {
    "Relu":           "tab:blue",
    "Sigmoid":        "tab:green",
    "Sigmoid_stable": "tab:purple",
    "Tanh":           "tab:red",
    "LeakyRelu":      "tab:orange",
}

markers = {
    "Relu":           "o",
    "Sigmoid":        "s",
    "Sigmoid_stable": "^",
    "Tanh":           "v",
    "LeakyRelu":      "D",
}"""
),

md_cell("### II. Tracé comparatif sur 1 seule figure"),

code_cell(
"""plt.figure(figsize=(10, 6))
for name, fn in activations.items():
    plt.plot(x, fn(x), label=name, color=couleurs[name],
             marker=markers[name], markersize=4, markevery=50)
plt.title("Fonctions d'activation")
plt.xlabel("X")
plt.ylabel("Y=f(x)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("figures/activation_compare.png", dpi=150)
plt.show()"""
),

md_cell("### III. subplots(2x2) — tracé de chaque fonction sur une sous-figure"),

code_cell(
"""fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
axes_flat = axes.ravel()

names_2x2 = ["Relu", "Sigmoid", "Sigmoid_stable", "Tanh"]
for i, name in enumerate(names_2x2):
    ax = axes_flat[i]
    ax.plot(x, activations[name](x), label=name, color=couleurs[name],
            marker=markers[name], markersize=4, markevery=50)
    ax.set_title(name)
    ax.set_xlabel("X")
    ax.set_ylabel(f"Y={name}(x)")
    ax.grid(True)
    ax.legend()

plt.tight_layout()
plt.savefig("figures/subplots_2x2.png", dpi=150)
plt.show()"""
),

md_cell("### IV. Extension 1 — Ajout de deux fonctions d'activation supplémentaires\n\n#### IV.1. Softplus et ELU"),

code_cell(
"""activations["Sofplus"] = lambda x: np.log(1.0 + np.exp(np.clip(x, -500, 500)))
activations["ELU"]     = lambda x: np.where(x > 0, x,
                                             1.0 * (np.exp(np.clip(x, -500, 500)) - 1.0))

d_activations["Sofplus"] = ("z", lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500))))
d_activations["ELU"]     = ("z", lambda z: np.where(z > 0, 1.0, np.exp(np.clip(z, -500, 500))))

couleurs["Sofplus"] = "tab:cyan"
couleurs["ELU"]     = "tab:pink"
markers["Sofplus"]  = "+"
markers["ELU"]      = "*"

print("Activations étendues :", list(activations.keys()))"""
),

md_cell("#### IV.2. Tracé comparatif des 6 courbes"),

code_cell(
"""plt.figure(figsize=(10, 6))
for name, fn in activations.items():
    plt.plot(x, fn(x), label=name, color=couleurs[name],
             marker=markers[name], markersize=4, markevery=50)
plt.title("Fonctions d'activation — 6 courbes")
plt.xlabel("X")
plt.ylabel("Y=f(x)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("figures/activation_compare_6.png", dpi=150)
plt.show()"""
),

md_cell("#### IV.3. Tracé de chaque courbe sur une sous-figure (`sub_tracer`)"),

code_cell(
"""def sub_tracer(rows, cols):
    # ELU exclus de ce subplot (comme dans le PDF)
    names_to_plot = [n for n in activations.keys() if n != "ELU"][:rows * cols]
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 3.5), sharex=True)
    axes_flat = axes.ravel()
    for i, name in enumerate(names_to_plot):
        ax = axes_flat[i]
        ax.plot(x, activations[name](x), label=name, color=couleurs[name],
                marker=markers[name], markersize=4, markevery=50)
        ax.set_title(name)
        ax.set_xlabel("X")
        ax.set_ylabel(f"Y={name}(x)")
        ax.grid(True)
        ax.legend()
    plt.tight_layout()
    plt.savefig("figures/subplots_3x2.png", dpi=150)
    plt.show()

sub_tracer(3, 2)"""
),

md_cell("### V. Extension 2 — Mini Réseau de Neurones (2→3→1) pour XOR\n\n#### V.2. Dataset XOR"),

code_cell(
"""X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y_xor = np.array([[0], [1], [1], [0]], dtype=float)
print(X_xor.shape)
print(y_xor.shape)"""
),

md_cell("#### V.3. Visualiser les points XOR"),

code_cell(
"""plt.figure(figsize=(5, 5))
sc = plt.scatter(X_xor[:, 0], X_xor[:, 1], c=y_xor.ravel(), cmap="viridis", s=200)
plt.colorbar(sc)
plt.title("Points de Xor")
plt.xlabel("Attribut x1")
plt.ylabel("Attribut x2")
plt.grid(True)
plt.tight_layout()
plt.savefig("figures/xor_scatter.png", dpi=150)
plt.show()"""
),

md_cell("#### V.4. Initialisation des paramètres (W1, b1, W2, b2)"),

code_cell(
"""np.random.seed(42)
W1 = np.random.randn(2, 3)
b1 = np.zeros((1, 3))
W2 = np.random.randn(3, 1)
b2 = np.zeros((1,))

print(f"W1.shape : {W1.shape}    b1.shape : {b1.shape}")
print(f"W2.shape : {W2.shape}    b2.shape : {b2.shape}")
print(f"W1 = {W1}")
print(f"b1 = {b1}")
print(f"W2 = {W2}")
print(f"b2 = {b2}")"""
),

md_cell("#### V.5. Choix des activations"),

code_cell(
"""act_hid   = activations["Tanh"]
act_out   = activations["Sigmoid_stable"]
d_act_hid = d_activations["Tanh"]
d_act_out = d_activations["Sigmoid_stable"]"""
),

md_cell("#### V.6. Propagation avant (Forward pass)"),

code_cell(
"""def forward(X, W1, b1, W2, b2, act_hid, act_out):
    Z1    = X @ W1 + b1
    A1    = act_hid(Z1)
    Z2    = A1 @ W2 + b2
    y_hat = act_out(Z2)
    cache = (X, Z1, A1, Z2, y_hat)
    return y_hat, cache

y_hat, cache = forward(X_xor, W1, b1, W2, b2, act_hid, act_out)
print("y_hat:\\n", y_hat)
print("y_hat shape:", y_hat.shape)  # (4, 1)"""
),

md_cell("#### V.7. Fonction de perte MSE"),

code_cell(
"""def mse(y_hat, y):
    return np.mean((y_hat - y) ** 2)

print("Loss:", mse(y_hat, y_xor))"""
),

md_cell("#### V.8. Backpropagation + V.9. Boucle d'entraînement (Gradient Descent)"),

code_cell(
"""def train(X, y, W1, b1, W2, b2, lr=0.8, epochs=2000,
          f_act_hid=None, f_act_out=None,
          df_act_hid=None, df_act_out=None):

    losses = []

    for epoch in range(epochs):
        # ---------- Forward ----------
        y_hat, (Xc, Z1, A1, Z2, yhc) = forward(X, W1, b1, W2, b2,
                                                  f_act_hid, f_act_out)
        # ---------- Loss ----------
        L = mse(y_hat, y)
        losses.append(L)
        N = y.shape[0]

        # dL/dy_hat
        dY = 2.0 * (y_hat - y) / N          # Vecteur (N,1)

        # y_hat = sigmoid(Z2)
        d_type_out, d_fn_out = df_act_out
        dZ2 = dY * (d_fn_out(y_hat) if d_type_out == "out" else d_fn_out(Z2))

        # dW2, db2  (Z2 = A1@W2 + b2)
        dW2 = A1.T @ dZ2                     # Vecteur (3,N)@(N,1) -> (3,1)
        db2 = np.sum(dZ2, axis=0)            # (1,)

        # Propagate to hidden
        dA1 = dZ2 @ W2.T                     # (N,1)@(1,3) -> (N,3)

        # A1 = tanh(Z1) => dérivée via sortie
        d_type_hid, d_fn_hid = df_act_hid
        dZ1 = dA1 * (d_fn_hid(A1) if d_type_hid == "out" else d_fn_hid(Z1))

        # dW1, db1  (Z1 = X@W1 + b1)
        dW1 = X.T @ dZ1                      # (2,N)@(N,3) -> (2,3)
        db1 = np.sum(dZ1, axis=0)            # (3,)

        # ---------- Update ----------
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        if epoch % 400 == 0:
            print(f"epoch={epoch:4d}  loss={L:.6f}")

    return W1, b1, W2, b2, losses

# --- Entraînement ---
np.random.seed(42)
W1 = np.random.randn(2, 3)
b1 = np.zeros((1, 3))
W2 = np.random.randn(3, 1)
b2 = np.zeros((1,))

W1t, b1t, W2t, b2t, losses = train(
    X_xor, y_xor, W1, b1, W2, b2,
    lr=0.8, epochs=4000,
    f_act_hid=act_hid, f_act_out=act_out,
    df_act_hid=d_act_hid, df_act_out=d_act_out
)

y_pred, _ = forward(X_xor, W1t, b1t, W2t, b2t, act_hid, act_out)
print("\\nProbas:\\n", y_pred)
print("Classes:\\n", (y_pred >= 0.5).astype(int))"""
),

md_cell("#### V.10. Courbe de convergence de la loss (MSE)"),

code_cell(
"""plt.figure(figsize=(8, 4))
plt.plot(losses, color="tab:blue")
plt.title("Convergence de la loss (MSE)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("figures/convergence_xor.png", dpi=150)
plt.show()
print(f"Loss finale : {losses[-1]:.6f}")"""
),

# ----- PARTIE B -----
md_cell("---\n## Partie B — Extension : Dataset bruité + Évaluation du modèle\n\n"
        "### I — Génération d'un dataset XOR bruité"),

code_cell(
"""def make_noisy_xor(n=10, noise=0.08, flip=0.05, seed=0):
    \"\"\"
    Génère un dataset XOR bruité.
    - Duplique chaque coin n fois
    - Ajoute un bruit gaussien N(0, noise) aux entrées
    - Inverse aléatoirement une fraction flip des labels
    \"\"\"
    rng    = np.random.default_rng(seed)
    coins  = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    labels = np.array([[0], [1], [1], [0]], dtype=float)

    # duplication des points
    x = np.repeat(coins,  n, axis=0)
    y = np.repeat(labels, n, axis=0)

    # ajout de bruit gaussien
    x += rng.normal(0, noise, x.shape)

    # inversion aléatoire de certains labels
    mask    = rng.random(len(y)) < flip
    y[mask] = 1 - y[mask]

    return x, y

X_noisy, y_noisy = make_noisy_xor(n=100, noise=0.05, flip=0.04)
print(X_noisy.shape)
print(np.hstack([X_noisy[:5], y_noisy[:5]]))"""
),

md_cell("### II — Séparation Train / Test"),

code_cell(
"""def split_dataset(X, y, test_ratio=0.2, seed=0):
    rng     = np.random.default_rng(seed)
    N       = len(X)
    indices = np.arange(N)
    rng.shuffle(indices)
    cut     = int((1 - test_ratio) * N)

    train_idx = indices[:cut]
    test_idx  = indices[cut:]

    X_train = X[train_idx]
    X_test  = X[test_idx]
    y_train = y[train_idx]
    y_test  = y[test_idx]

    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = split_dataset(X_noisy, y_noisy)
print("Train size :", X_train.shape)
print("Test size  :", X_test.shape)"""
),

md_cell("### III — Entraînement du modèle sur données bruitées"),

code_cell(
"""np.random.seed(42)
W1_n = np.random.randn(2, 3)
b1_n = np.zeros((1, 3))
W2_n = np.random.randn(3, 1)
b2_n = np.zeros((1,))

W1_n, b1_n, W2_n, b2_n, losses_n = train(
    X_train, y_train, W1_n, b1_n, W2_n, b2_n,
    lr=0.5, epochs=100000,
    f_act_hid=act_hid, f_act_out=act_out,
    df_act_hid=d_act_hid, df_act_out=d_act_out
)

print(f"\\nLoss finale (train) : {losses_n[-1]:.6f}")"""
),

md_cell("#### III.1. Prédictions et conversion en classes"),

code_cell(
"""y_score, _ = forward(X_test, W1_n, b1_n, W2_n, b2_n, act_hid, act_out)

threshold   = 0.5
y_pred_test = (y_score >= threshold).astype(int)
print("Classes (5 premiers):\\n", y_pred_test[:5, :])"""
),

md_cell("### IV. Matrice de confusion : TP, TN, FP, FN"),

code_cell(
"""def confusion_matrix(y_true, y_pred):
    y_true = y_true.ravel().astype(int)
    y_pred = y_pred.ravel().astype(int)
    TP = int(np.sum((y_true == 1) & (y_pred == 1)))
    TN = int(np.sum((y_true == 0) & (y_pred == 0)))
    FP = int(np.sum((y_true == 0) & (y_pred == 1)))
    FN = int(np.sum((y_true == 1) & (y_pred == 0)))
    return TP, TN, FP, FN

TP, TN, FP, FN = confusion_matrix(y_test, y_pred_test)
print("TP :", TP)
print("TN :", TN)
print("FP :", FP)
print("FN :", FN)

# Visualisation
cm     = np.array([[TP, FN], [FP, TN]])
cm_txt = np.array([[f"TP\\n{TP}", f"FN\\n{FN}"],
                    [f"FP\\n{FP}", f"TN\\n{TN}"]])

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues", alpha=0.5)
plt.title("Matrice de confusion")
plt.colorbar()
plt.xticks([0, 1], ["Prédit 1", "Prédit 0"])
plt.yticks([0, 1], ["Réel 1",  "Réel 0"])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm_txt[i, j], ha="center", va="center", fontsize=12, fontweight="bold")
plt.xlabel("Classe prédite")
plt.ylabel("Classe réelle")
plt.tight_layout()
plt.savefig("figures/confusion_matrix.png", dpi=150)
plt.show()"""
),

md_cell("### V — Métriques de classification"),

code_cell(
"""def classification_metrics(TP, TN, FP, FN):
    accuracy  = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1

accuracy, precision, recall, f1 = classification_metrics(TP, TN, FP, FN)
print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1        : {f1:.4f}")"""
),

md_cell("### VI. Courbe ROC et AUC"),

code_cell(
"""import scipy.integrate as integr

def roc_curve(y_true, y_score):
    thresholds = np.linspace(1.0, 0.0, 200)
    TPR_list, FPR_list = [], []
    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        TP_t, TN_t, FP_t, FN_t = confusion_matrix(y_true, y_pred)
        tpr = TP_t / (TP_t + FN_t) if (TP_t + FN_t) > 0 else 0.0
        fpr = FP_t / (FP_t + TN_t) if (FP_t + TN_t) > 0 else 0.0
        TPR_list.append(tpr)
        FPR_list.append(fpr)
    return np.array(FPR_list), np.array(TPR_list)

FPR, TPR = roc_curve(y_test, y_score)
auc = integr.trapezoid(TPR, FPR)
print(f"AUC = {auc:.4f}")

plt.figure(figsize=(6, 5))
plt.plot(FPR, TPR, color="tab:blue", lw=2, label=f"ROC (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="tab:orange", label="Random")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("figures/roc_curve.png", dpi=150)
plt.show()"""
),

]  # fin cells_tp

nb_tp = notebook(cells_tp)
with open("tp_reseau_neurones.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb_tp, f, indent=1, ensure_ascii=False)
print("OK tp_reseau_neurones.ipynb cree")


# ============================================================
#  NOTEBOOK 2 : etudes_comparatives.ipynb
# ============================================================
cells_ec = [

md_cell("# Études Comparatives\n\n"
        "Ce notebook étudie l'influence de trois hyperparamètres sur les performances du réseau XOR :\n"
        "1. Le taux d'apprentissage (LR)\n"
        "2. Le nombre de neurones cachés\n"
        "3. Le choix de la fonction d'activation"),

md_cell("## 0. Setup"),

code_cell(
"""import sys, os
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from nn_utils import (activations, d_activations, couleurs, markers_dict,
                       init_params, forward, mse, train,
                       confusion_matrix, classification_metrics,
                       roc_curve, make_noisy_xor, split_dataset)

os.makedirs("figures", exist_ok=True)

# Dataset XOR exact (4 exemples)
X_xor = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y_xor = np.array([[0],[1],[1],[0]], dtype=float)

# Activations fixes pour les études LR et architectures
act_hid   = activations["Tanh"]
act_out   = activations["Sigmoid_stable"]
d_act_hid = d_activations["Tanh"]
d_act_out = d_activations["Sigmoid_stable"]

print("Setup complet.")
print(f"XOR exact : {X_xor.shape}, {y_xor.shape}")"""
),

# --- Étude 1 : LR ---
md_cell("## 1. Influence du taux d'apprentissage (LR)\n\n"
        "Architecture fixe : **2→3→1** | Activation cachée : **Tanh** | "
        "Activation sortie : **Sigmoid_stable** | Epochs : **5 000**"),

code_cell(
"""lr_values  = [0.001, 0.01, 0.1, 0.5, 0.8, 1.5, 3.0]
epochs_lr  = 5000
results_lr = {}

for lr in lr_values:
    W1, b1, W2, b2 = init_params(2, 3, 1, seed=42)
    W1, b1, W2, b2, losses = train(
        X_xor, y_xor, W1, b1, W2, b2,
        lr=lr, epochs=epochs_lr,
        f_act_hid=act_hid, f_act_out=act_out,
        df_act_hid=d_act_hid, df_act_out=d_act_out,
        verbose=False
    )
    y_hat, _ = forward(X_xor, W1, b1, W2, b2, act_hid, act_out)
    acc       = float(np.mean((y_hat >= 0.5).astype(int) == y_xor.astype(int)))
    final_l   = losses[-1]
    conv_ep   = next((i for i, l in enumerate(losses) if l < 0.01), None)
    results_lr[lr] = {"losses": losses, "final_loss": final_l,
                       "accuracy": acc, "conv_epoch": conv_ep}
    print(f"LR={lr:.3f}  loss_finale={final_l:.6f}  accuracy={acc:.2f}  conv_epoch={conv_ep}")"""
),

code_cell(
"""# --- Courbes de convergence ---
plt.figure(figsize=(10, 5))
for lr, res in results_lr.items():
    plt.plot(res["losses"], label=f"LR={lr}")
plt.title("Convergence MSE — Influence du taux d'apprentissage")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.legend(fontsize=8)
plt.grid(True)
plt.yscale("log")
plt.tight_layout()
plt.savefig("figures/convergence_lr.png", dpi=150)
plt.show()"""
),

code_cell(
"""# --- Tableau ---
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.axis("off")
headers = ["LR", "Loss finale", "Accuracy XOR", "Epoch convergence (loss<0.01)"]
rows = []
for lr, res in results_lr.items():
    conv = str(res["conv_epoch"]) if res["conv_epoch"] is not None else "Non convergé"
    rows.append([f"{lr}", f"{res['final_loss']:.6f}", f"{res['accuracy']:.4f}", conv])

tbl = ax.table(cellText=rows, colLabels=headers, cellLoc="center", loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)
tbl.scale(1, 1.6)
ax.set_title("Tableau — Influence du taux d'apprentissage", fontsize=11, pad=20)
plt.tight_layout()
plt.savefig("figures/tableau_lr.png", dpi=150, bbox_inches="tight")
plt.show()"""
),

# --- Étude 2 : Architectures ---
md_cell("## 2. Influence du nombre de neurones cachés\n\n"
        "LR fixe : **0.5** | Activation cachée : **Tanh** | Epochs : **5 000**"),

code_cell(
"""hidden_sizes   = [1, 2, 3, 5, 10, 20]
epochs_hid     = 5000
results_hidden = {}

for h in hidden_sizes:
    W1, b1, W2, b2 = init_params(2, h, 1, seed=42)
    W1, b1, W2, b2, losses = train(
        X_xor, y_xor, W1, b1, W2, b2,
        lr=0.5, epochs=epochs_hid,
        f_act_hid=act_hid, f_act_out=act_out,
        df_act_hid=d_act_hid, df_act_out=d_act_out,
        verbose=False
    )
    y_hat, _ = forward(X_xor, W1, b1, W2, b2, act_hid, act_out)
    acc = float(np.mean((y_hat >= 0.5).astype(int) == y_xor.astype(int)))
    results_hidden[h] = {"losses": losses, "final_loss": losses[-1], "accuracy": acc}
    print(f"hidden={h:2d}  loss_finale={losses[-1]:.6f}  accuracy={acc:.2f}")"""
),

code_cell(
"""fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Courbes de convergence
ax = axes[0]
for h, res in results_hidden.items():
    ax.plot(res["losses"], label=f"hidden={h}")
ax.set_title("Convergence MSE par nombre de neurones cachés")
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss (MSE)")
ax.legend(fontsize=8)
ax.grid(True)
ax.set_yscale("log")

# Bar chart + accuracy
ax = axes[1]
hs          = list(results_hidden.keys())
final_ls    = [results_hidden[h]["final_loss"] for h in hs]
accs        = [results_hidden[h]["accuracy"]   for h in hs]
ax.bar([str(h) for h in hs], final_ls, color="tab:blue", alpha=0.7, label="MSE finale")
ax2 = ax.twinx()
ax2.plot([str(h) for h in hs], accs, "ro-", label="Accuracy", lw=2)
ax.set_title("MSE finale et Accuracy par architecture")
ax.set_xlabel("Nombre de neurones cachés")
ax.set_ylabel("MSE finale")
ax2.set_ylabel("Accuracy")
ax.legend(loc="upper left", fontsize=8)
ax2.legend(loc="upper right", fontsize=8)
ax.grid(True, axis="y")

plt.tight_layout()
plt.savefig("figures/convergence_hidden.png", dpi=150)
plt.show()"""
),

code_cell(
"""fig, ax = plt.subplots(figsize=(9, 3.5))
ax.axis("off")
headers = ["Architecture", "MSE finale", "Accuracy XOR"]
rows    = [[f"2→{h}→1", f"{res['final_loss']:.6f}", f"{res['accuracy']:.4f}"]
            for h, res in results_hidden.items()]
tbl = ax.table(cellText=rows, colLabels=headers, cellLoc="center", loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1, 1.6)
ax.set_title("Tableau — Influence du nombre de neurones cachés", fontsize=11, pad=20)
plt.tight_layout()
plt.savefig("figures/tableau_hidden.png", dpi=150, bbox_inches="tight")
plt.show()"""
),

# --- Étude 3 : Activations ---
md_cell("## 3. Influence de la fonction d'activation (couche cachée)\n\n"
        "Architecture fixe : **2→3→1** | Sortie : **Sigmoid_stable** | LR : **0.5** | Epochs : **5 000**"),

code_cell(
"""act_names   = ["Sigmoid", "Tanh", "Relu", "LeakyRelu"]
epochs_act  = 5000
results_act = {}

for name in act_names:
    W1, b1, W2, b2 = init_params(2, 3, 1, seed=42)
    W1, b1, W2, b2, losses = train(
        X_xor, y_xor, W1, b1, W2, b2,
        lr=0.5, epochs=epochs_act,
        f_act_hid=activations[name], f_act_out=act_out,
        df_act_hid=d_activations[name], df_act_out=d_act_out,
        verbose=False
    )
    y_hat, _  = forward(X_xor, W1, b1, W2, b2, activations[name], act_out)
    acc       = float(np.mean((y_hat >= 0.5).astype(int) == y_xor.astype(int)))
    final_l   = losses[-1]
    conv_ep   = next((i for i, l in enumerate(losses) if l < 0.01), None)
    results_act[name] = {"losses": losses, "final_loss": final_l,
                          "accuracy": acc, "conv_epoch": conv_ep}
    print(f"Act={name:12s}  loss_finale={final_l:.6f}  accuracy={acc:.2f}  conv_epoch={conv_ep}")"""
),

code_cell(
"""plt.figure(figsize=(10, 5))
for name, res in results_act.items():
    plt.plot(res["losses"], label=name, color=couleurs[name], lw=2)
plt.title("Convergence MSE — Influence de la fonction d'activation")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.legend(fontsize=9)
plt.grid(True)
plt.yscale("log")
plt.tight_layout()
plt.savefig("figures/convergence_activations.png", dpi=150)
plt.show()"""
),

code_cell(
"""fig, ax = plt.subplots(figsize=(13, 3))
ax.axis("off")
headers = ["Fonction d'activation", "MSE finale", "Accuracy XOR", "Epoch convergence (loss<0.01)"]
rows = []
for name, res in results_act.items():
    conv = str(res["conv_epoch"]) if res["conv_epoch"] is not None else "Non convergé"
    rows.append([name, f"{res['final_loss']:.6f}", f"{res['accuracy']:.4f}", conv])
tbl = ax.table(cellText=rows, colLabels=headers, cellLoc="center", loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1, 1.6)
ax.set_title("Tableau — Influence de la fonction d'activation", fontsize=11, pad=20)
plt.tight_layout()
plt.savefig("figures/tableau_activations.png", dpi=150, bbox_inches="tight")
plt.show()"""
),

md_cell("## 4. Synthèse visuelle des trois études"),

code_cell(
"""fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# LR
ax = axes[0]
lrs   = list(results_lr.keys())
fl_lr = [results_lr[lr]["final_loss"] for lr in lrs]
ax.bar([str(lr) for lr in lrs], fl_lr, color="tab:blue", alpha=0.8)
ax.set_title("MSE finale vs LR")
ax.set_xlabel("Taux d'apprentissage")
ax.set_ylabel("MSE finale")
ax.set_yscale("log")
ax.grid(True, axis="y")

# Architectures
ax = axes[1]
hs   = list(results_hidden.keys())
fl_h = [results_hidden[h]["final_loss"] for h in hs]
ax.bar([str(h) for h in hs], fl_h, color="tab:green", alpha=0.8)
ax.set_title("MSE finale vs Neurones cachés")
ax.set_xlabel("Nombre de neurones cachés")
ax.set_ylabel("MSE finale")
ax.set_yscale("log")
ax.grid(True, axis="y")

# Activations
ax = axes[2]
names = list(results_act.keys())
fl_a  = [results_act[n]["final_loss"] for n in names]
ax.bar(names, fl_a, color="tab:orange", alpha=0.8)
ax.set_title("MSE finale vs Activation")
ax.set_xlabel("Fonction d'activation")
ax.set_ylabel("MSE finale")
ax.set_yscale("log")
ax.grid(True, axis="y")

plt.suptitle("Synthèse des études comparatives", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("figures/synthese_comparatives.png", dpi=150)
plt.show()
print("\\nOK Toutes les etudes comparatives terminees.")"""
),

]  # fin cells_ec

nb_ec = notebook(cells_ec)
with open("etudes_comparatives.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb_ec, f, indent=1, ensure_ascii=False)
print("OK etudes_comparatives.ipynb cree")

print("\\nOK Les deux notebooks sont prets.")
