# -*- coding: utf-8 -*-
"""Genere rapport.pdf -- 8 pages A4 portrait, mise en page professionnelle."""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
import scipy.integrate as integr

sys.path.insert(0, ".")
from nn_utils import (activations, d_activations, couleurs, markers_dict,
                       init_params, forward, mse, train,
                       confusion_matrix, classification_metrics,
                       roc_curve, make_noisy_xor, split_dataset)

os.makedirs("figures", exist_ok=True)

PAGE = (8.27, 11.69)       # A4 portrait (inches)
C_DARK  = "#1a3a5c"        # bleu marine fonce (header, titres)
C_MED   = "#2e7bc4"        # bleu moyen (header tableau, section bars)
C_LIGHT = "#eef4fb"        # bleu tres clair (lignes impaires tableau)
C_ACC   = "#4fc3f7"        # bleu accent (ligne decorative)
TOTAL   = 8

# ============================================================================
# 0. Calcul des donnees
# ============================================================================
print("Calcul des donnees...")

x_line = np.linspace(-3, 3, 600)
X_xor  = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y_xor  = np.array([[0],[1],[1],[0]], dtype=float)

act_h  = activations["Tanh"];          d_h = d_activations["Tanh"]
act_o  = activations["Sigmoid_stable"]; d_o = d_activations["Sigmoid_stable"]

W1,b1,W2,b2 = init_params(2,3,1,42)
W1,b1,W2,b2,losses_xor = train(X_xor,y_xor,W1,b1,W2,b2,
    lr=0.8,epochs=5000,f_act_hid=act_h,f_act_out=act_o,
    df_act_hid=d_h,df_act_out=d_o,verbose=False)
y_pred_xor,_ = forward(X_xor,W1,b1,W2,b2,act_h,act_o)

lr_values = [0.001,0.01,0.1,0.5,0.8,1.5,3.0]
R_lr = {}
for lr in lr_values:
    w1,bb1,w2,bb2 = init_params(2,3,1,42)
    w1,bb1,w2,bb2,ls = train(X_xor,y_xor,w1,bb1,w2,bb2,
        lr=lr,epochs=5000,f_act_hid=act_h,f_act_out=act_o,
        df_act_hid=d_h,df_act_out=d_o,verbose=False)
    yh,_ = forward(X_xor,w1,bb1,w2,bb2,act_h,act_o)
    acc  = float(np.mean((yh>=0.5).astype(int)==y_xor.astype(int)))
    conv = next((i for i,l in enumerate(ls) if l<0.01), None)
    R_lr[lr] = dict(losses=ls, loss=ls[-1], acc=acc, conv=conv)
print("  OK Etude LR")

hidden_sizes = [1,2,3,5,10,20]
R_hid = {}
for h in hidden_sizes:
    w1,bb1,w2,bb2 = init_params(2,h,1,42)
    w1,bb1,w2,bb2,ls = train(X_xor,y_xor,w1,bb1,w2,bb2,
        lr=0.5,epochs=5000,f_act_hid=act_h,f_act_out=act_o,
        df_act_hid=d_h,df_act_out=d_o,verbose=False)
    yh,_ = forward(X_xor,w1,bb1,w2,bb2,act_h,act_o)
    acc  = float(np.mean((yh>=0.5).astype(int)==y_xor.astype(int)))
    R_hid[h] = dict(losses=ls, loss=ls[-1], acc=acc)
print("  OK Etude architectures")

act_names = ["Sigmoid","Tanh","Relu","LeakyRelu"]
R_act = {}
for nm in act_names:
    w1,bb1,w2,bb2 = init_params(2,3,1,42)
    w1,bb1,w2,bb2,ls = train(X_xor,y_xor,w1,bb1,w2,bb2,
        lr=0.5,epochs=5000,f_act_hid=activations[nm],f_act_out=act_o,
        df_act_hid=d_activations[nm],df_act_out=d_o,verbose=False)
    yh,_ = forward(X_xor,w1,bb1,w2,bb2,activations[nm],act_o)
    acc  = float(np.mean((yh>=0.5).astype(int)==y_xor.astype(int)))
    conv = next((i for i,l in enumerate(ls) if l<0.01), None)
    R_act[nm] = dict(losses=ls, loss=ls[-1], acc=acc, conv=conv)
print("  OK Etude activations")

X_n,y_n = make_noisy_xor(n=100,noise=0.05,flip=0.04)
Xtr,Xte,ytr,yte = split_dataset(X_n,y_n)
wn1,bn1,wn2,bn2 = init_params(2,3,1,42)
wn1,bn1,wn2,bn2,_ = train(Xtr,ytr,wn1,bn1,wn2,bn2,
    lr=0.5,epochs=50000,f_act_hid=act_h,f_act_out=act_o,
    df_act_hid=d_h,df_act_out=d_o,verbose=False)
y_sc,_     = forward(Xte,wn1,bn1,wn2,bn2,act_h,act_o)
y_pr       = (y_sc>=0.5).astype(int)
TP,TN,FP,FN = confusion_matrix(yte,y_pr)
acc_n,prec_n,rec_n,f1_n = classification_metrics(TP,TN,FP,FN)
FPR,TPR    = roc_curve(yte,y_sc)
auc        = float(integr.trapezoid(TPR,FPR))
print("  OK Evaluation dataset bruite")
print(f"  Accuracy={acc_n:.4f}  Precision={prec_n:.4f}  "
      f"Recall={rec_n:.4f}  F1={f1_n:.4f}  AUC={auc:.4f}")


# ============================================================================
# Helpers de mise en page
# ============================================================================

def new_fig():
    fig = plt.figure(figsize=PAGE)
    fig.patch.set_facecolor("white")
    return fig


def add_header(fig, title, n):
    """Bandeau colore en haut (y in [0.942, 1.000])."""
    ax = fig.add_axes([0, 0.942, 1, 0.058])
    ax.set_facecolor(C_DARK); ax.axis("off")
    ax.text(0.025, 0.5, title, ha="left", va="center",
            fontsize=11.5, fontweight="bold", color="white",
            transform=ax.transAxes)
    ax.text(0.978, 0.5, f"Page {n} / {TOTAL}", ha="right", va="center",
            fontsize=9, color=C_ACC, transform=ax.transAxes)
    # liseré accent sous le bandeau
    fig.add_axes([0, 0.938, 1, 0.004]).set_facecolor(C_ACC)
    fig.axes[-1].axis("off")


def add_footer(fig):
    """Pied de page avec texte centre."""
    fig.add_artist(mlines.Line2D([0.05,0.95],[0.038,0.038],
                   transform=fig.transFigure, color="#c0ccd8", lw=0.8))
    fig.text(0.5, 0.020,
             "TP - Implementation d'un Mini Reseau de Neurones avec NumPy"
             "  |  ENSET Mohammedia  |  2025",
             ha="center", va="center", fontsize=7.5, color="#777777")


def sec_bar(fig, text, left, bottom, width, height=0.021):
    """Barre de section coloree avec texte blanc."""
    ax = fig.add_axes([left, bottom, width, height])
    ax.set_facecolor(C_MED); ax.axis("off")
    ax.text(0.012, 0.5, text, ha="left", va="center",
            fontsize=9, fontweight="bold", color="white",
            transform=ax.transAxes)
    return bottom + height   # renvoie le y du bas de l'element suivant


def pro_table(fig, left, bottom, width, height,
              headers, rows, col_widths=None, fontsize=9):
    """
    Tableau professionnel avec bbox=[0,0,1,1].
    L'axe est positionne exactement dans [left, bottom, width, height].
    col_widths : fractions relatives (somme = 1).
    """
    ax = fig.add_axes([left, bottom, width, height])
    ax.axis("off")
    nc = len(headers)
    cw = col_widths if col_widths else [1.0/nc]*nc

    tbl = ax.table(cellText=rows, colLabels=headers,
                   cellLoc="center", loc="center",
                   bbox=[0, 0, 1, 1], colWidths=cw)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_linewidth(0.5)
        cell.set_edgecolor("#c4d4e8")
        cell.PAD = 0.10
        if r == 0:
            cell.set_facecolor(C_MED)
            cell.set_text_props(color="white", fontweight="bold")
        elif r % 2 == 1:
            cell.set_facecolor(C_LIGHT)
            cell.set_text_props(color="#1a1a2e")
        else:
            cell.set_facecolor("#ffffff")
            cell.set_text_props(color="#1a1a2e")
    return ax


def pro_ax(fig, left, bottom, width, height):
    """Axe graphique avec fond blanc et bordure subtile."""
    ax = fig.add_axes([left, bottom, width, height])
    ax.set_facecolor("#fafcff")
    for sp in ax.spines.values():
        sp.set_color("#c0ccd8"); sp.set_linewidth(0.7)
    ax.tick_params(labelsize=8.5, colors="#333333", length=3)
    ax.grid(True, color="#dde8f0", linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    return ax


# ============================================================================
# Generation du PDF
# ============================================================================
print("Generation du rapport PDF...")

with PdfPages("rapport.pdf") as pdf:

    # -------------------------------------------------------------------------
    # PAGE 1 : Page de couverture
    # -------------------------------------------------------------------------
    fig = new_fig()
    ax  = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    # Bandeau superieur (40 % de la page)
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, 0.60), 1, 0.40,
        boxstyle="square,pad=0", facecolor=C_DARK, zorder=0,
        transform=ax.transAxes))
    # Liseré accent
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, 0.596), 1, 0.006,
        boxstyle="square,pad=0", facecolor=C_ACC, zorder=1,
        transform=ax.transAxes))

    # Logo / icone symbolique
    ax.text(0.5, 0.90, "[  NN  ]", ha="center", va="center",
            fontsize=30, fontweight="bold", color=C_ACC,
            transform=ax.transAxes, fontstyle="italic")

    # Titre principal
    ax.text(0.5, 0.79,
            "TP - Implementation d'un Mini",
            ha="center", va="center", fontsize=22, fontweight="bold",
            color="white", transform=ax.transAxes)
    ax.text(0.5, 0.72,
            "Reseau de Neurones avec NumPy",
            ha="center", va="center", fontsize=22, fontweight="bold",
            color="white", transform=ax.transAxes)
    ax.text(0.5, 0.645,
            "Rapport de Travaux Pratiques",
            ha="center", va="center", fontsize=13,
            color="#90caf9", transform=ax.transAxes)

    # Bloc informations (fond blanc arrondi)
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.10, 0.43), 0.80, 0.155,
        boxstyle="round,pad=0.015",
        facecolor="white", edgecolor="#d0dce8", linewidth=1.2,
        zorder=2, transform=ax.transAxes))

    info = [
        ("Realise par",  "RAFIK Bouchra"),
        ("Encadre par",  "Mohammed QBADOU"),
        ("Universite",   "ENSET Mohammedia"),
        ("Module",       "Intelligence Artificielle"),
    ]
    y_i = 0.560
    for lbl, val in info:
        # point decoratif
        ax.add_patch(mpatches.Circle((0.13, y_i), 0.005,
                                     color=C_MED, zorder=3,
                                     transform=ax.transAxes))
        ax.text(0.145, y_i, lbl + " :", ha="left", va="center",
                fontsize=10.5, color="#555555",
                transform=ax.transAxes, fontfamily="monospace", zorder=3)
        ax.text(0.42,  y_i, val,       ha="left", va="center",
                fontsize=10.5, color=C_DARK, fontweight="bold",
                transform=ax.transAxes, zorder=3)
        y_i -= 0.038

    # Separateur
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.10, 0.415), 0.80, 0.002,
        boxstyle="square,pad=0", facecolor="#c0ccd8",
        transform=ax.transAxes))

    # Encadre objectifs
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.06, 0.095), 0.88, 0.310,
        boxstyle="round,pad=0.015",
        facecolor="#f4f8fd", edgecolor="#c0ccd8", linewidth=1.0,
        transform=ax.transAxes))

    ax.text(0.50, 0.392, "Objectifs pedagogiques",
            ha="center", va="center", fontsize=11, fontweight="bold",
            color=C_DARK, transform=ax.transAxes)
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.25, 0.380), 0.50, 0.0015,
        boxstyle="square,pad=0", facecolor=C_MED,
        transform=ax.transAxes))

    objectifs = [
        "Implementer 7 fonctions d'activation (ReLU, Sigmoid, Tanh, LeakyReLU,",
        "   Sigmoid_stable, Softplus, ELU) et leurs derivees avec NumPy",
        "Maitriser les produits matriciels et shapes dans un reseau 2->3->1",
        "Implémenter le forward pass et la retropropagation (backprop)",
        "Entrainer le reseau pour apprendre la fonction XOR non-lineaire",
        "Etudier l'influence du LR, du nb neurones et de l'activation cachee",
        "Evaluer sur donnees bruitees : accuracy, precision, recall, F1, ROC, AUC",
        "Bibliotheques : NumPy  |  Matplotlib  |  SciPy",
    ]
    y_o = 0.365
    for obj in objectifs:
        prefix = "  •  " if not obj.startswith(" ") else "      "
        ax.text(0.10, y_o, prefix + obj, ha="left", va="top",
                fontsize=9.5, color="#222222",
                transform=ax.transAxes, fontfamily="monospace")
        y_o -= 0.036


    # Pied de couverture
    ax.add_patch(mpatches.FancyBboxPatch(
        (0, 0), 1, 0.060,
        boxstyle="square,pad=0", facecolor=C_DARK,
        transform=ax.transAxes))
    ax.text(0.5, 0.030,
            "Python 3  —  2026  —  ENSET Mohammedia",
            ha="center", va="center", fontsize=9,
            color="#90caf9", transform=ax.transAxes)

    pdf.savefig(fig)
    plt.close(fig)
    print("  Page 1/8 generee")

    # -------------------------------------------------------------------------
    # PAGE 2 : Fonctions d'activation
    # -------------------------------------------------------------------------
    fig = new_fig()
    add_header(fig, "Fonctions d'activation", 2)
    add_footer(fig)

    # --- Section : Tableau des 7 activations ---
    sec_bar(fig, "Tableau des 7 fonctions d'activation et de leurs derivees",
            0.05, 0.892, 0.90)
    act_rows = [
        ["ReLU",             "f(x) = max(0, x)",                   "z  :  1 si z>0, sinon 0"],
        ["Sigmoid",          "f(x) = 1 / (1 + exp(-x))",           "out  :  s * (1 - s)"],
        ["Sigmoid_stable",   "Variante numeriquement stable",       "out  :  s * (1 - s)"],
        ["Tanh",             "f(x) = tanh(x)",                     "out  :  1 - a^2"],
        ["LeakyReLU (a=0.1)","f(x) = x si x>0 ; 0.1x sinon",      "z  :  1 si z>0, sinon 0.1"],
        ["Softplus",         "f(x) = ln(1 + exp(x))",              "z  :  sigmoid(z)"],
        ["ELU (alpha=1)",    "f(x) = x si x>0 ; exp(x)-1 sinon",  "z  :  1 si z>0, sinon exp(z)"],
    ]
    pro_table(fig, 0.05, 0.535, 0.90, 0.355,
              ["Fonction", "Formule", "Derivee (convention)"],
              act_rows,
              col_widths=[0.22, 0.42, 0.36],
              fontsize=9)

    # --- Section : Graphique ---
    sec_bar(fig, "Trace comparatif des fonctions d'activation  (x in [-3, 3])",
            0.05, 0.490, 0.90)
    ax_g = pro_ax(fig, 0.09, 0.068, 0.84, 0.418)
    for nm in ["Relu","Sigmoid","Sigmoid_stable","Tanh","LeakyRelu"]:
        ax_g.plot(x_line, activations[nm](x_line),
                  label=nm, color=couleurs[nm],
                  marker=markers_dict[nm], markersize=3.5,
                  markevery=70, lw=1.8)
    ax_g.axhline(0, color="#aaaaaa", lw=0.6, ls="--")
    ax_g.axvline(0, color="#aaaaaa", lw=0.6, ls="--")
    ax_g.set_xlabel("x", fontsize=9, color="#333333", labelpad=4)
    ax_g.set_ylabel("f(x)", fontsize=9, color="#333333", labelpad=4)
    ax_g.set_ylim(-1.4, 1.6)
    ax_g.legend(fontsize=8.5, framealpha=0.95, ncol=3,
                loc="upper left", edgecolor="#c0ccd8")

    pdf.savefig(fig)
    plt.close(fig)
    print("  Page 2/8 generee")

    # -------------------------------------------------------------------------
    # PAGE 3 : Architecture + Forward / Backprop
    # -------------------------------------------------------------------------
    fig = new_fig()
    add_header(fig, "Architecture du reseau 2->3->1  —  Equations Forward et Backprop", 3)
    add_footer(fig)

    # --- Diagramme reseau (colonne gauche, toute la hauteur utile) ---
    ax_net = fig.add_axes([0.02, 0.060, 0.38, 0.870])
    ax_net.set_xlim(0, 3.4); ax_net.set_ylim(-0.6, 4.0)
    ax_net.set_facecolor("#f8fafd"); ax_net.axis("off")

    # Titre de section
    ax_net.text(1.7, 3.75, "Architecture 2 -> 3 -> 1",
                ha="center", va="center", fontsize=10.5,
                fontweight="bold", color=C_DARK)
    ax_net.add_patch(plt.Rectangle((0.2, 3.65), 3.0, 0.025, color=C_MED))

    lx = [0.65, 1.70, 2.75]
    iy = [1.1, 2.5]; hy = [0.5, 1.7, 2.9]; oy = [1.7]
    r  = 0.22
    circle_colors = ["#AED6F1","#A9DFBF","#F9E79F"]
    border_colors  = ["#1565C0","#2E7D32","#F57F17"]

    for yn in iy:
        ax_net.add_patch(plt.Circle((lx[0],yn),r,
            color=circle_colors[0],ec=border_colors[0],lw=1.8,zorder=3))
        ax_net.text(lx[0],yn,"x",ha="center",va="center",
                    fontsize=10,fontweight="bold",color=border_colors[0])
    for yn in hy:
        ax_net.add_patch(plt.Circle((lx[1],yn),r,
            color=circle_colors[1],ec=border_colors[1],lw=1.8,zorder=3))
        ax_net.text(lx[1],yn,"h",ha="center",va="center",
                    fontsize=10,fontweight="bold",color=border_colors[1])
    ax_net.add_patch(plt.Circle((lx[2],oy[0]),r,
        color=circle_colors[2],ec=border_colors[2],lw=1.8,zorder=3))
    ax_net.text(lx[2],oy[0],"y^",ha="center",va="center",
                fontsize=9,fontweight="bold",color=border_colors[2])

    for y1 in iy:
        for y2 in hy:
            ax_net.annotate("",xy=(lx[1]-r,y2),xytext=(lx[0]+r,y1),
                arrowprops=dict(arrowstyle="-",color="#aaaaaa",lw=0.8),zorder=1)
    for y1 in hy:
        ax_net.annotate("",xy=(lx[2]-r,oy[0]),xytext=(lx[1]+r,y1),
            arrowprops=dict(arrowstyle="-",color="#aaaaaa",lw=0.8),zorder=1)

    for xi, lbl in zip(lx, ["Entree\n(dim=2)","Cachee\n(dim=3)","Sortie\n(dim=1)"]):
        ax_net.text(xi,-0.38,lbl,ha="center",fontsize=8.5,
                    color="#444444",linespacing=1.3)

    ax_net.text(lx[1], 3.32, "Activation : Tanh",
                ha="center", fontsize=8.5, color=border_colors[1], fontstyle="italic")
    ax_net.text(lx[2], 2.32, "Activation :\nSigmoid_stable",
                ha="center", fontsize=8.5, color=border_colors[2],
                fontstyle="italic", linespacing=1.3)

    # Legende
    for col, bcol, lbl, yo in zip(circle_colors, border_colors,
                                   ["Couche entree","Couche cachee","Couche sortie"],
                                   [-0.32, -0.45, -0.58]):
        ax_net.add_patch(plt.Rectangle((0.1, yo), 0.3, 0.10,
                         color=col, ec=bcol, lw=1.2))
        ax_net.text(0.50, yo+0.05, lbl, ha="left", va="center",
                    fontsize=8, color="#333333")

    # --- Forward pass (droite haut) ---
    ax_fwd = fig.add_axes([0.43, 0.545, 0.54, 0.385])
    ax_fwd.set_facecolor("#f0f7ff")
    for sp in ax_fwd.spines.values():
        sp.set_color("#aaccee"); sp.set_linewidth(0.8)
    ax_fwd.axis("off")
    ax_fwd.text(0.5, 0.96, "Propagation avant (Forward pass)",
                ha="center", va="top", fontsize=10, fontweight="bold",
                color=C_DARK, transform=ax_fwd.transAxes)
    fwd = [
        "",
        "  Couche cachee (lineaire) :",
        "    Z1  =  X  @  W1  +  b1",
        "    Dim :  (N,2)@(2,3)+(1,3)  =  (N,3)",
        "",
        "  Activation cachee :",
        "    A1  =  tanh(Z1)          dim : (N,3)",
        "",
        "  Couche sortie (lineaire) :",
        "    Z2  =  A1  @  W2  +  b2",
        "    Dim :  (N,3)@(3,1)+(1,)  =  (N,1)",
        "",
        "  Activation sortie :",
        "    y^  =  sigmoid_stable(Z2) dim : (N,1)",
    ]
    ax_fwd.text(0.04, 0.88, "\n".join(fwd),
                transform=ax_fwd.transAxes, fontsize=8.8, va="top",
                fontfamily="monospace", color="#1a1a2e", linespacing=1.45)

    # --- Backprop (droite bas) ---
    ax_bp = fig.add_axes([0.43, 0.060, 0.54, 0.470])
    ax_bp.set_facecolor("#fffdf0")
    for sp in ax_bp.spines.values():
        sp.set_color("#ddcc88"); sp.set_linewidth(0.8)
    ax_bp.axis("off")
    ax_bp.text(0.5, 0.97, "Retropropagation (Backprop)",
               ha="center", va="top", fontsize=10, fontweight="bold",
               color=C_DARK, transform=ax_bp.transAxes)
    bp = [
        "",
        "  Perte MSE :",
        "    L  =  (1/N) * sum( (y^ - y)^2 )",
        "",
        "  Gradient de la perte :",
        "    dY  =  2*(y^ - y) / N               dim : (N,1)",
        "",
        "  Couche sortie :",
        "    dZ2 =  dY * y^*(1-y^)  [Sigmoid]    dim : (N,1)",
        "    dW2 =  A1^T  @  dZ2                 dim : (3,1)",
        "    db2 =  sum(dZ2, axis=0)              dim : (1,)",
        "",
        "  Couche cachee :",
        "    dA1 =  dZ2  @  W2^T                 dim : (N,3)",
        "    dZ1 =  dA1 * (1 - A1^2)  [Tanh]     dim : (N,3)",
        "    dW1 =  X^T  @  dZ1                  dim : (2,3)",
        "    db1 =  sum(dZ1, axis=0)              dim : (1,3)",
        "",
        "  Mise a jour :",
        "    W  <-  W - lr * dW      b  <-  b - lr * db",
    ]
    ax_bp.text(0.04, 0.91, "\n".join(bp),
               transform=ax_bp.transAxes, fontsize=8.5, va="top",
               fontfamily="monospace", color="#1a1a2e", linespacing=1.42)

    pdf.savefig(fig)
    plt.close(fig)
    print("  Page 3/8 generee")

    # -------------------------------------------------------------------------
    # PAGE 4 : Resultats XOR exact
    # -------------------------------------------------------------------------
    fig = new_fig()
    add_header(fig, "Resultats — XOR exact  (N=4, architecture 2->3->1)", 4)
    add_footer(fig)

    # --- Tableau predictions + scatter (haut) ---
    sec_bar(fig, "Predictions apres 5000 epochs  (LR=0.8, Tanh+Sigmoid_stable)",
            0.05, 0.872, 0.90)
    pred_rows = []
    for xi,yi,ypi in zip(X_xor,y_xor,y_pred_xor):
        c = int(ypi[0]>=0.5)
        pred_rows.append([f"({int(xi[0])}, {int(xi[1])})",
                          str(int(yi[0])),
                          f"{ypi[0]:.5f}",
                          str(c),
                          "OK" if c==int(yi[0]) else "ERREUR"])
    pro_table(fig, 0.04, 0.610, 0.50, 0.258,
              ["Entree (x1,x2)", "y reel", "P(y=1)", "Classe", "Correct ?"],
              pred_rows, col_widths=[0.21,0.16,0.21,0.16,0.26], fontsize=9)

    ax_sc = pro_ax(fig, 0.60, 0.618, 0.36, 0.245)
    sc = ax_sc.scatter(X_xor[:,0], X_xor[:,1], c=y_xor.ravel(),
                       cmap="RdYlGn", s=380, edgecolors="#333333",
                       zorder=3, lw=1.5)
    plt.colorbar(sc, ax=ax_sc, fraction=0.045, pad=0.06)
    for xi,yi in zip(X_xor,y_xor):
        ax_sc.annotate(f"  y={int(yi[0])}",(xi[0],xi[1]),
                       fontsize=10, va="center", color="#1a1a2e")
    ax_sc.set_title("Points XOR", fontsize=9, fontweight="bold",
                    color=C_DARK, pad=6)
    ax_sc.set_xlabel("x1", fontsize=9, labelpad=4)
    ax_sc.set_ylabel("x2", fontsize=9, labelpad=4)
    ax_sc.set_xlim(-0.4, 1.6); ax_sc.set_ylim(-0.4, 1.6)

    # --- Courbe de convergence (bas) ---
    sec_bar(fig, "Convergence de la perte MSE (echelle logarithmique)",
            0.05, 0.570, 0.90)
    ax_cv = pro_ax(fig, 0.09, 0.068, 0.84, 0.497)
    ax_cv.plot(losses_xor, color=C_MED, lw=2.2)
    ax_cv.fill_between(range(len(losses_xor)), losses_xor, alpha=0.10, color=C_MED)
    ax_cv.set_yscale("log")
    ax_cv.set_xlabel("Epoch", fontsize=9, labelpad=4)
    ax_cv.set_ylabel("Loss MSE (log)", fontsize=9, labelpad=4)
    idx = len(losses_xor) - 1
    ax_cv.annotate(f"Loss finale : {losses_xor[-1]:.2e}",
                   xy=(idx, losses_xor[-1]),
                   xytext=(3600, losses_xor[300]),
                   fontsize=8.5, color="#C62828",
                   arrowprops=dict(arrowstyle="->",
                                   color="#C62828", lw=1.3))

    pdf.savefig(fig)
    plt.close(fig)
    print("  Page 4/8 generee")

    # -------------------------------------------------------------------------
    # PAGE 5 : Influence du taux d'apprentissage
    # -------------------------------------------------------------------------
    fig = new_fig()
    add_header(fig, "Etude 1  —  Influence du taux d'apprentissage (LR)", 5)
    add_footer(fig)

    sec_bar(fig, "Courbes de convergence MSE pour differentes valeurs de LR  (2->3->1, 5000 epochs)",
            0.05, 0.876, 0.90)
    ax_lr = pro_ax(fig, 0.09, 0.498, 0.85, 0.373)
    for lr, res in R_lr.items():
        ax_lr.plot(res["losses"], label=f"LR = {lr}", lw=1.8)
    ax_lr.set_yscale("log")
    ax_lr.set_xlabel("Epoch", fontsize=9, labelpad=4)
    ax_lr.set_ylabel("Loss MSE (log)", fontsize=9, labelpad=4)
    ax_lr.legend(fontsize=8.5, ncol=2, framealpha=0.95,
                 edgecolor="#c0ccd8", loc="upper right")

    sec_bar(fig, "Tableau recapitulatif — Influence du taux d'apprentissage",
            0.05, 0.454, 0.90)
    lr_rows = []
    for lr, res in R_lr.items():
        cv = str(res["conv"]) if res["conv"] is not None else "Non converge"
        lr_rows.append([str(lr), f"{res['loss']:.2e}",
                        f"{res['acc']:.0%}", cv])
    pro_table(fig, 0.05, 0.068, 0.90, 0.382,
              ["Taux LR", "MSE finale", "Accuracy XOR",
               "Epoch 1re convergence (loss < 0.01)"],
              lr_rows,
              col_widths=[0.14, 0.19, 0.18, 0.49],
              fontsize=9.5)

    pdf.savefig(fig)
    plt.close(fig)
    print("  Page 5/8 generee")

    # -------------------------------------------------------------------------
    # PAGE 6 : Influence du nombre de neurones caches
    # -------------------------------------------------------------------------
    fig = new_fig()
    add_header(fig, "Etude 2  —  Influence du nombre de neurones caches", 6)
    add_footer(fig)

    sec_bar(fig, "Courbes de convergence MSE par architecture  (LR=0.5, 5000 epochs)",
            0.05, 0.876, 0.90)
    ax_c2 = pro_ax(fig, 0.09, 0.560, 0.85, 0.312)
    for h, res in R_hid.items():
        ax_c2.plot(res["losses"], label=f"hidden = {h}", lw=1.8)
    ax_c2.set_yscale("log")
    ax_c2.set_xlabel("Epoch", fontsize=9, labelpad=4)
    ax_c2.set_ylabel("Loss MSE (log)", fontsize=9, labelpad=4)
    ax_c2.legend(fontsize=8.5, ncol=2, framealpha=0.95,
                 edgecolor="#c0ccd8", loc="upper right")

    # Graphique barres (bas gauche)
    sec_bar(fig, "MSE finale et Accuracy par architecture",
            0.05, 0.514, 0.43)
    ax_bar = pro_ax(fig, 0.07, 0.068, 0.39, 0.440)
    hs  = list(R_hid.keys())
    fls = [R_hid[h]["loss"] for h in hs]
    acs = [R_hid[h]["acc"]  for h in hs]
    bars = ax_bar.bar([str(h) for h in hs], fls,
                      color=C_MED, alpha=0.80, edgecolor="white", lw=0.8)
    ax_bar.set_yscale("log")
    ax_bar.set_xlabel("Neurones caches", fontsize=9, labelpad=4)
    ax_bar.set_ylabel("MSE finale (log)", fontsize=9, labelpad=4, color=C_MED)
    ax_bar.tick_params(axis="y", labelcolor=C_MED)
    ax2 = ax_bar.twinx()
    ax2.plot([str(h) for h in hs], acs,
             "D-", color="#C62828", lw=2.2, ms=7)
    ax2.set_ylabel("Accuracy", fontsize=9, labelpad=4, color="#C62828")
    ax2.tick_params(axis="y", labelcolor="#C62828")
    ax2.set_ylim(0, 1.2)
    patch1 = mpatches.Patch(color=C_MED,    label="MSE finale")
    line1  = mlines.Line2D([],[], color="#C62828", marker="D",
                            ms=7, lw=2, label="Accuracy")
    ax_bar.legend(handles=[patch1, line1], fontsize=8, loc="upper right",
                  framealpha=0.9, edgecolor="#c0ccd8")

    # Tableau (bas droite)
    sec_bar(fig, "Tableau recapitulatif",
            0.52, 0.514, 0.43)
    hid_rows = [
        [f"2->{h}->1", f"{R_hid[h]['loss']:.2e}", f"{R_hid[h]['acc']:.0%}"]
        for h in R_hid
    ]
    pro_table(fig, 0.52, 0.068, 0.43, 0.440,
              ["Architecture", "MSE finale", "Accuracy XOR"],
              hid_rows,
              col_widths=[0.40, 0.32, 0.28],
              fontsize=9.5)

    pdf.savefig(fig)
    plt.close(fig)
    print("  Page 6/8 generee")

    # -------------------------------------------------------------------------
    # PAGE 7 : Influence de la fonction d'activation
    # -------------------------------------------------------------------------
    fig = new_fig()
    add_header(fig,
               "Etude 3  —  Influence de la fonction d'activation (couche cachee)", 7)
    add_footer(fig)

    sec_bar(fig,
            "Convergence MSE par activation cachee  (2->3->1, sortie Sigmoid_stable, LR=0.5, 5000 ep.)",
            0.05, 0.876, 0.90)
    ax_ac = pro_ax(fig, 0.09, 0.498, 0.85, 0.373)
    for nm, res in R_act.items():
        ax_ac.plot(res["losses"], label=nm,
                   color=couleurs[nm], lw=2.4)
    ax_ac.set_yscale("log")
    ax_ac.set_xlabel("Epoch", fontsize=9, labelpad=4)
    ax_ac.set_ylabel("Loss MSE (log)", fontsize=9, labelpad=4)
    ax_ac.legend(fontsize=9.5, framealpha=0.95,
                 edgecolor="#c0ccd8", loc="upper right")

    sec_bar(fig, "Tableau recapitulatif — Influence de la fonction d'activation",
            0.05, 0.454, 0.90)
    act_rows2 = []
    for nm, res in R_act.items():
        cv = str(res["conv"]) if res["conv"] is not None else "Non converge"
        act_rows2.append([nm, f"{res['loss']:.2e}", f"{res['acc']:.0%}", cv])
    pro_table(fig, 0.05, 0.068, 0.90, 0.382,
              ["Activation cachee", "MSE finale", "Accuracy XOR",
               "Epoch 1re convergence (loss < 0.01)"],
              act_rows2,
              col_widths=[0.22, 0.19, 0.18, 0.41],
              fontsize=9.5)

    pdf.savefig(fig)
    plt.close(fig)
    print("  Page 7/8 generee")

    # -------------------------------------------------------------------------
    # PAGE 8 : Dataset bruite — Evaluation
    # -------------------------------------------------------------------------
    fig = new_fig()
    add_header(fig, "Dataset bruite  —  Evaluation du modele  (n=100, noise=0.05, flip=4%)", 8)
    add_footer(fig)

    # Matrice de confusion (haut gauche)
    sec_bar(fig, "Matrice de confusion  (jeu de test, 20%)",
            0.04, 0.876, 0.44)
    ax_cm = pro_ax(fig, 0.06, 0.635, 0.40, 0.238)
    cm_mat = np.array([[TP, FN],[FP, TN]])
    im = ax_cm.imshow(cm_mat, cmap="Blues", alpha=0.70)
    ax_cm.set_xticks([0,1])
    ax_cm.set_xticklabels(["Predit POSITIF","Predit NEGATIF"], fontsize=8.5)
    ax_cm.set_yticks([0,1])
    ax_cm.set_yticklabels(["Reel POSITIF","Reel NEGATIF"], fontsize=8.5)
    labels = [[f"TP = {TP}",f"FN = {FN}"],[f"FP = {FP}",f"TN = {TN}"]]
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, labels[i][j],
                       ha="center", va="center",
                       fontsize=12, fontweight="bold",
                       color="#1a1a2e" if cm_mat[i,j] < cm_mat.max()*0.7 else "white")
    plt.colorbar(im, ax=ax_cm, fraction=0.044, pad=0.04)

    # Tableau metriques (haut droite)
    sec_bar(fig, "Metriques de classification",
            0.52, 0.876, 0.44)
    met_rows = [
        ["Accuracy",  f"{acc_n:.4f}", f"{acc_n:.1%}", "(TP+TN)/Total"],
        ["Precision", f"{prec_n:.4f}",f"{prec_n:.1%}","TP/(TP+FP)"],
        ["Recall",    f"{rec_n:.4f}", f"{rec_n:.1%}", "TP/(TP+FN)"],
        ["F1 Score",  f"{f1_n:.4f}",  "—",            "2*P*R/(P+R)"],
        ["AUC",       f"{auc:.4f}",   "—",            "Aire sous ROC"],
    ]
    pro_table(fig, 0.52, 0.635, 0.44, 0.238,
              ["Metrique", "Valeur", "%", "Formule"],
              met_rows,
              col_widths=[0.24, 0.19, 0.16, 0.41],
              fontsize=9.5)

    # Courbe ROC (milieu)
    sec_bar(fig, "Courbe ROC  —  Receiver Operating Characteristic",
            0.05, 0.594, 0.90)
    ax_roc = pro_ax(fig, 0.09, 0.340, 0.84, 0.250)
    ax_roc.plot(FPR, TPR, color=C_MED, lw=2.5,
                label=f"Courbe ROC  (AUC = {auc:.3f})")
    ax_roc.fill_between(FPR, TPR, alpha=0.12, color=C_MED)
    ax_roc.plot([0,1],[0,1], ls="--", color="#aaaaaa", lw=1.5,
                label="Classifieur aleatoire (AUC = 0.5)")
    ax_roc.set_xlabel("Taux de faux positifs  (FPR)", fontsize=9, labelpad=4)
    ax_roc.set_ylabel("Taux de vrais positifs  (TPR)", fontsize=9, labelpad=4)
    ax_roc.set_xlim(-0.02, 1.02); ax_roc.set_ylim(-0.02, 1.05)
    ax_roc.legend(fontsize=9, framealpha=0.95,
                  edgecolor="#c0ccd8", loc="lower right")

    # Conclusions (bas)
    sec_bar(fig, "Conclusions et synthese des resultats",
            0.05, 0.297, 0.90)
    ax_cl = fig.add_axes([0.05, 0.058, 0.90, 0.236])
    ax_cl.set_facecolor("#f4fbf4")
    for sp in ax_cl.spines.values():
        sp.set_color("#81C784"); sp.set_linewidth(0.9)
    ax_cl.axis("off")
    concl = [
        f"  Architecture : 2->3->1  |  Cachee : Tanh  |  Sortie : Sigmoid_stable",
        f"  Meilleur LR  : 0.8  →  convergence rapide et stable sur XOR exact",
        f"  Architecture minimale : 2->3->1 atteint 100% d'accuracy apres 5000 epochs",
        f"  Classement activations : Tanh  >  LeakyReLU  >  Sigmoid  >  ReLU",
        f"  ",
        f"  Evaluation sur dataset bruite (80/20 train/test) :",
        f"      Accuracy  = {acc_n:.1%}     Precision = {prec_n:.1%}",
        f"      Recall    = {rec_n:.1%}     F1 Score  = {f1_n:.3f}",
        f"      AUC       = {auc:.3f}  →  tres bonne discrimination des deux classes",
    ]
    ax_cl.text(0.015, 0.96, "\n".join(concl),
               transform=ax_cl.transAxes, fontsize=9.5, va="top",
               fontfamily="monospace", color="#1a2e1a", linespacing=1.55)

    pdf.savefig(fig)
    plt.close(fig)
    print("  Page 8/8 generee")

print("OK rapport.pdf genere (8 pages)")
