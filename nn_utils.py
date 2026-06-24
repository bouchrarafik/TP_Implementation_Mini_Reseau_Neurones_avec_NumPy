"""Utilitaires partagés pour le TP Mini Réseau de Neurones."""
import numpy as np
import os

os.makedirs("figures", exist_ok=True)


# ---------------------------------------------------------------------------
# Fonctions d'activation
# ---------------------------------------------------------------------------

def _sigmoid_stable(x):
    return np.where(x >= 0,
                    1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))


activations = {
    "Relu":           lambda x: np.maximum(0.0, x),
    "Sigmoid":        lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500))),
    "Sigmoid_stable": _sigmoid_stable,
    "Tanh":           np.tanh,
    "LeakyRelu":      lambda x: np.where(x > 0, x, 0.1 * x),
    "Sofplus":        lambda x: np.log(1.0 + np.exp(np.clip(x, -500, 500))),
    "ELU":            lambda x: np.where(x > 0, x,
                                         1.0 * (np.exp(np.clip(x, -500, 500)) - 1.0)),
}

# Convention : ("out", fn) → fn reçoit la sortie d'activation
#              ("z",   fn) → fn reçoit la pré-activation z
d_activations = {
    "Relu":           ("z",   lambda z:   (z > 0).astype(float)),
    "Sigmoid":        ("out", lambda out: out * (1.0 - out)),
    "Sigmoid_stable": ("out", lambda out: out * (1.0 - out)),
    "Tanh":           ("out", lambda out: 1.0 - out ** 2),
    "LeakyRelu":      ("z",   lambda z:   np.where(z > 0, 1.0, 0.1)),
    "Sofplus":        ("z",   lambda z:   1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))),
    "ELU":            ("z",   lambda z:   np.where(z > 0, 1.0,
                                                    np.exp(np.clip(z, -500, 500)))),
}

couleurs = {
    "Relu":           "tab:blue",
    "Sigmoid":        "tab:green",
    "Sigmoid_stable": "tab:purple",
    "Tanh":           "tab:red",
    "LeakyRelu":      "tab:orange",
    "Sofplus":        "tab:cyan",
    "ELU":            "tab:pink",
}

markers_dict = {
    "Relu":           "o",
    "Sigmoid":        "s",
    "Sigmoid_stable": "^",
    "Tanh":           "v",
    "LeakyRelu":      "D",
    "Sofplus":        "+",
    "ELU":            "*",
}


# ---------------------------------------------------------------------------
# Paramètres du réseau
# ---------------------------------------------------------------------------

def init_params(input_dim=2, hidden_dim=3, output_dim=1, seed=42):
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((input_dim, hidden_dim))
    b1 = np.zeros((1, hidden_dim))
    W2 = rng.standard_normal((hidden_dim, output_dim))
    b2 = np.zeros((1,))
    return W1, b1, W2, b2


# ---------------------------------------------------------------------------
# Forward pass
# ---------------------------------------------------------------------------

def forward(X, W1, b1, W2, b2, act_hid, act_out):
    Z1 = X @ W1 + b1
    A1 = act_hid(Z1)
    Z2 = A1 @ W2 + b2
    y_hat = act_out(Z2)
    cache = (X, Z1, A1, Z2, y_hat)
    return y_hat, cache


# ---------------------------------------------------------------------------
# Fonction de perte MSE
# ---------------------------------------------------------------------------

def mse(y_hat, y):
    return float(np.mean((y_hat - y) ** 2))


# ---------------------------------------------------------------------------
# Entraînement (gradient descent)
# ---------------------------------------------------------------------------

def train(X, y, W1, b1, W2, b2,
          lr=0.8, epochs=2000,
          f_act_hid=None, f_act_out=None,
          df_act_hid=None, df_act_out=None,
          verbose=True, print_every=400):

    if f_act_hid  is None: f_act_hid  = activations["Tanh"]
    if f_act_out  is None: f_act_out  = activations["Sigmoid_stable"]
    if df_act_hid is None: df_act_hid = d_activations["Tanh"]
    if df_act_out is None: df_act_out = d_activations["Sigmoid_stable"]

    losses = []

    for epoch in range(epochs):
        # --- Forward ---
        y_hat, (_, Z1, A1, Z2, _) = forward(X, W1, b1, W2, b2, f_act_hid, f_act_out)
        L = mse(y_hat, y)
        losses.append(L)
        N = y.shape[0]

        # --- Backprop ---
        dY = 2.0 * (y_hat - y) / N

        d_type_out, d_fn_out = df_act_out
        dZ2 = dY * (d_fn_out(y_hat) if d_type_out == "out" else d_fn_out(Z2))
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0)

        dA1 = dZ2 @ W2.T

        d_type_hid, d_fn_hid = df_act_hid
        dZ1 = dA1 * (d_fn_hid(A1) if d_type_hid == "out" else d_fn_hid(Z1))
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        # --- Mise à jour ---
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        if verbose and epoch % print_every == 0:
            print(f"epoch={epoch:5d}  loss={L:.6f}")

    return W1, b1, W2, b2, losses


# ---------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------

def confusion_matrix(y_true, y_pred):
    y_true = y_true.ravel().astype(int)
    y_pred = y_pred.ravel().astype(int)
    TP = int(np.sum((y_true == 1) & (y_pred == 1)))
    TN = int(np.sum((y_true == 0) & (y_pred == 0)))
    FP = int(np.sum((y_true == 0) & (y_pred == 1)))
    FN = int(np.sum((y_true == 1) & (y_pred == 0)))
    return TP, TN, FP, FN


def classification_metrics(TP, TN, FP, FN):
    accuracy  = (TP + TN) / (TP + TN + FP + FN)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return accuracy, precision, recall, f1


def roc_curve(y_true, y_score):
    thresholds = np.linspace(1.0, 0.0, 200)
    TPR_list, FPR_list = [], []
    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        TP, TN, FP, FN = confusion_matrix(y_true, y_pred)
        tpr = TP / (TP + FN) if (TP + FN) > 0 else 0.0
        fpr = FP / (FP + TN) if (FP + TN) > 0 else 0.0
        TPR_list.append(tpr)
        FPR_list.append(fpr)
    return np.array(FPR_list), np.array(TPR_list)


# ---------------------------------------------------------------------------
# Dataset bruité
# ---------------------------------------------------------------------------

def make_noisy_xor(n=10, noise=0.08, flip=0.05, seed=0):
    rng    = np.random.default_rng(seed)
    coins  = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    labels = np.array([[0], [1], [1], [0]], dtype=float)
    x = np.repeat(coins,  n, axis=0)
    y = np.repeat(labels, n, axis=0)
    x += rng.normal(0, noise, x.shape)
    mask    = rng.random(len(y)) < flip
    y[mask] = 1 - y[mask]
    return x, y


def split_dataset(X, y, test_ratio=0.2, seed=0):
    rng     = np.random.default_rng(seed)
    N       = len(X)
    indices = np.arange(N)
    rng.shuffle(indices)
    cut     = int((1 - test_ratio) * N)
    return (X[indices[:cut]], X[indices[cut:]],
            y[indices[:cut]], y[indices[cut:]])
