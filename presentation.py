# -*- coding: utf-8 -*-
"""Genere presentation.pdf -- 10 slides (format 16:9)."""
import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
import scipy.integrate as integr

sys.path.insert(0, ".")
from nn_utils import (activations, d_activations, couleurs, markers_dict,
                       init_params, forward, mse, train,
                       confusion_matrix, classification_metrics,
                       roc_curve, make_noisy_xor, split_dataset)

os.makedirs("figures", exist_ok=True)

SLIDE = (13.33, 7.5)
BG    = "#1e2d40"
FG    = "#ffffff"
ACC   = "#4fc3f7"
ACC2  = "#81c784"
ACC3  = "#ffb74d"

# Calcul des donnees
print("Calcul des donnees pour la presentation...")

x = np.linspace(-3, 3, 600)
X_xor = np.array([[0,0],[0,1],[1,0],[1,1]], dtype=float)
y_xor = np.array([[0],[1],[1],[0]], dtype=float)

act_hid   = activations["Tanh"]
act_out   = activations["Sigmoid_stable"]
d_act_hid = d_activations["Tanh"]
d_act_out = d_activations["Sigmoid_stable"]

W1,b1,W2,b2 = init_params(2,3,1,seed=42)
W1,b1,W2,b2,losses_xor = train(X_xor,y_xor,W1,b1,W2,b2,
    lr=0.8,epochs=5000,f_act_hid=act_hid,f_act_out=act_out,
    df_act_hid=d_act_hid,df_act_out=d_act_out,verbose=False)
y_pred_xor,_ = forward(X_xor,W1,b1,W2,b2,act_hid,act_out)

lr_values = [0.001,0.01,0.1,0.5,0.8,1.5,3.0]
results_lr = {}
for lr in lr_values:
    Ww1,bb1,Ww2,bb2 = init_params(2,3,1,seed=42)
    Ww1,bb1,Ww2,bb2,ls = train(X_xor,y_xor,Ww1,bb1,Ww2,bb2,
        lr=lr,epochs=5000,f_act_hid=act_hid,f_act_out=act_out,
        df_act_hid=d_act_hid,df_act_out=d_act_out,verbose=False)
    yh,_ = forward(X_xor,Ww1,bb1,Ww2,bb2,act_hid,act_out)
    acc = float(np.mean((yh>=0.5).astype(int)==y_xor.astype(int)))
    results_lr[lr] = {"losses":ls,"final_loss":ls[-1],"accuracy":acc}

hidden_sizes = [1,2,3,5,10,20]
results_hidden = {}
for h in hidden_sizes:
    Ww1,bb1,Ww2,bb2 = init_params(2,h,1,seed=42)
    Ww1,bb1,Ww2,bb2,ls = train(X_xor,y_xor,Ww1,bb1,Ww2,bb2,
        lr=0.5,epochs=5000,f_act_hid=act_hid,f_act_out=act_out,
        df_act_hid=d_act_hid,df_act_out=d_act_out,verbose=False)
    yh,_ = forward(X_xor,Ww1,bb1,Ww2,bb2,act_hid,act_out)
    acc = float(np.mean((yh>=0.5).astype(int)==y_xor.astype(int)))
    results_hidden[h] = {"losses":ls,"final_loss":ls[-1],"accuracy":acc}

act_names = ["Sigmoid","Tanh","Relu","LeakyRelu"]
results_act = {}
for name in act_names:
    Ww1,bb1,Ww2,bb2 = init_params(2,3,1,seed=42)
    Ww1,bb1,Ww2,bb2,ls = train(X_xor,y_xor,Ww1,bb1,Ww2,bb2,
        lr=0.5,epochs=5000,f_act_hid=activations[name],f_act_out=act_out,
        df_act_hid=d_activations[name],df_act_out=d_act_out,verbose=False)
    yh,_ = forward(X_xor,Ww1,bb1,Ww2,bb2,activations[name],act_out)
    acc = float(np.mean((yh>=0.5).astype(int)==y_xor.astype(int)))
    results_act[name] = {"losses":ls,"final_loss":ls[-1],"accuracy":acc}

X_noisy,y_noisy = make_noisy_xor(n=100,noise=0.05,flip=0.04)
X_train,X_test,y_train,y_test = split_dataset(X_noisy,y_noisy)
Wn1,bn1,Wn2,bn2 = init_params(2,3,1,seed=42)
Wn1,bn1,Wn2,bn2,_ = train(X_train,y_train,Wn1,bn1,Wn2,bn2,
    lr=0.5,epochs=50000,f_act_hid=act_hid,f_act_out=act_out,
    df_act_hid=d_act_hid,df_act_out=d_act_out,verbose=False)
y_score,_ = forward(X_test,Wn1,bn1,Wn2,bn2,act_hid,act_out)
y_pred_test = (y_score>=0.5).astype(int)
TP,TN,FP,FN = confusion_matrix(y_test,y_pred_test)
accuracy,precision,recall,f1 = classification_metrics(TP,TN,FP,FN)
FPR,TPR = roc_curve(y_test,y_score)
auc = float(integr.trapezoid(TPR,FPR))
print(f"  AUC={auc:.4f}  Accuracy={accuracy:.4f}")


# Helpers
def new_slide(title, slide_num, total=10):
    fig = plt.figure(figsize=SLIDE)
    fig.patch.set_facecolor(BG)
    ax_hdr = fig.add_axes([0, 0.88, 1, 0.12])
    ax_hdr.set_facecolor("#0d1b2a"); ax_hdr.axis("off")
    ax_hdr.text(0.03, 0.5, title, transform=ax_hdr.transAxes,
                fontsize=17, fontweight="bold", color=ACC, va="center")
    ax_hdr.text(0.97, 0.5, f"{slide_num}/{total}", transform=ax_hdr.transAxes,
                fontsize=9, color="#aaa", va="center", ha="right")
    ax_ftr = fig.add_axes([0, 0, 1, 0.04])
    ax_ftr.set_facecolor("#0d1b2a"); ax_ftr.axis("off")
    ax_ftr.text(0.5, 0.5, "TP - Mini Reseau de Neurones avec NumPy",
                ha="center", va="center", fontsize=7, color="#888",
                transform=ax_ftr.transAxes)
    return fig


def dark_ax(ax):
    ax.set_facecolor("#14273d")
    for spine in ax.spines.values(): spine.set_color("#2d4a6a")
    ax.tick_params(colors="#aaa")
    ax.xaxis.label.set_color("#aaa"); ax.yaxis.label.set_color("#aaa")
    ax.title.set_color(ACC); ax.grid(True, color="#1e3a5a", lw=0.6)


def dark_table(tbl):
    for (r, c), cell in tbl.get_celld().items():
        cell.set_facecolor("#0d1b2a" if r > 0 else "#1e3a5a")
        cell.set_text_props(color=FG)


print("Generation de la presentation PDF...")

with PdfPages("presentation.pdf") as pdf:

    # SLIDE 1 : Titre
    fig = new_slide("", 1)
    ax = fig.add_axes([0.05, 0.1, 0.9, 0.78])
    ax.set_facecolor(BG); ax.axis("off")
    ax.text(0.5, 0.72,
            "TP - Implementation d'un\nMini Reseau de Neurones avec NumPy",
            ha="center", va="center", fontsize=24, fontweight="bold",
            color=ACC, transform=ax.transAxes, linespacing=1.4)
    ax.text(0.5, 0.47,
            "Etude complete : fonctions d'activation, reseau XOR,\n"
            "analyses comparatives LR / architectures / activations",
            ha="center", va="center", fontsize=12, color="#ccc",
            transform=ax.transAxes, linespacing=1.4)

    info_items = [
        ("Realise par",    "RAFIK Bouchra"),
        ("Encadre par",    "Mohammed QBADOU"),
        ("Universite",     "ENSET Mohammedia"),
        ("Module",         "Intelligence Artificielle"),
    ]
    x_label = 0.27
    x_value = 0.53
    y_start = 0.28
    for label, value in info_items:
        ax.text(x_label, y_start, label + " :", ha="left", va="center",
                fontsize=10, color="#90caf9", transform=ax.transAxes,
                fontfamily="monospace")
        ax.text(x_value, y_start, value, ha="left", va="center",
                fontsize=10, color=FG, transform=ax.transAxes, fontweight="bold")
        y_start -= 0.055

    ax.text(0.5, 0.05, "NumPy  Matplotlib  SciPy  -  2025",
            ha="center", va="center", fontsize=9, color="#666",
            transform=ax.transAxes)
    pdf.savefig(fig, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("  Slide 1/10")

    # SLIDE 2 : Objectifs
    fig = new_slide("Objectifs pedagogiques", 2)
    ax = fig.add_axes([0.04, 0.07, 0.92, 0.78])
    ax.set_facecolor(BG); ax.axis("off")
    objectifs = [
        "Implementer 7 fonctions d'activation (ReLU, Sigmoid, Tanh, LeakyReLU, Softplus, ELU...)",
        "Maitriser les shapes et produits matriciels NumPy dans un reseau 2->3->1",
        "Implementer le forward pass et la retropropagation depuis zero",
        "Entrainer le reseau pour resoudre le probleme XOR (non lineairement separable)",
        "Etudier l'influence du LR, du nombre de neurones caches et de l'activation",
        "Evaluer sur donnees bruitees : accuracy, precision, recall, F1, ROC, AUC",
        "Produire un rapport de 8 pages et une presentation de 10 slides",
    ]
    y = 0.90
    for obj in objectifs:
        ax.text(0.04, y, "* " + obj, transform=ax.transAxes,
                fontsize=11, color="#e0f7fa", va="top")
        y -= 0.115
    pdf.savefig(fig, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("  Slide 2/10")

    # SLIDE 3 : Fonctions d'activation
    fig = new_slide("Fonctions d'activation", 3)
    ax_l = fig.add_axes([0.04, 0.07, 0.36, 0.78])
    ax_l.set_facecolor("#14273d"); ax_l.axis("off")
    formulas = [
        ("Relu        : max(0, x)",           "#4fc3f7"),
        ("Sigmoid     : 1/(1+e^-x)",          "#81c784"),
        ("Sigmoid_st  : stable numerique",    "#b39ddb"),
        ("Tanh        : tanh(x)",             "#ef9a9a"),
        ("LeakyReLU   : x ou 0.1x",           "#ffb74d"),
        ("Softplus    : ln(1 + e^x)",          "#4dd0e1"),
        ("ELU (a=1)   : x ou e^x - 1",        "#f48fb1"),
    ]
    for i, (txt, c) in enumerate(formulas):
        ax_l.text(0.04, 0.88 - i*0.115, txt, transform=ax_l.transAxes,
                  fontsize=10, color=c, va="top", fontfamily="monospace")

    ax_g = fig.add_axes([0.43, 0.08, 0.55, 0.77])
    act5 = {k: activations[k] for k in ["Relu","Sigmoid","Tanh","LeakyRelu","Sofplus"]}
    for name, fn in act5.items():
        ax_g.plot(x, fn(x), label=name, color=couleurs[name],
                  marker=markers_dict[name], markersize=2.5, markevery=60)
    dark_ax(ax_g)
    ax_g.set_xlabel("x"); ax_g.set_ylabel("f(x)")
    ax_g.legend(fontsize=8, facecolor="#0d1b2a", labelcolor=FG)
    pdf.savefig(fig, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("  Slide 3/10")

    # SLIDE 4 : Architecture XOR
    fig = new_slide("Architecture du reseau XOR - 2->3->1", 4)

    ax_net = fig.add_axes([0.02, 0.07, 0.40, 0.80])
    ax_net.set_facecolor(BG); ax_net.axis("off")
    ax_net.set_xlim(0, 3); ax_net.set_ylim(-0.3, 3.3)

    lx = [0.55, 1.5, 2.45]
    iy = [1.0, 2.0]; hy = [0.55, 1.5, 2.45]; oy = [1.5]
    r  = 0.18
    nc = ["#4fc3f7", "#81c784", "#ffb74d"]
    for y2 in iy:
        ax_net.add_patch(plt.Circle((lx[0],y2),r,color=nc[0],ec="white",zorder=3))
        ax_net.text(lx[0],y2,"x",ha="center",va="center",fontsize=11,fontweight="bold",color=BG)
    for y2 in hy:
        ax_net.add_patch(plt.Circle((lx[1],y2),r,color=nc[1],ec="white",zorder=3))
        ax_net.text(lx[1],y2,"h",ha="center",va="center",fontsize=11,fontweight="bold",color=BG)
    ax_net.add_patch(plt.Circle((lx[2],oy[0]),r,color=nc[2],ec="white",zorder=3))
    ax_net.text(lx[2],oy[0],"y^",ha="center",va="center",fontsize=11,fontweight="bold",color=BG)
    for y1 in iy:
        for y2 in hy:
            ax_net.annotate("",xy=(lx[1]-r,y2),xytext=(lx[0]+r,y1),
                            arrowprops=dict(arrowstyle="-",color="#aaa",lw=0.7),zorder=1)
    for y1 in hy:
        ax_net.annotate("",xy=(lx[2]-r,oy[0]),xytext=(lx[1]+r,y1),
                        arrowprops=dict(arrowstyle="-",color="#aaa",lw=0.7),zorder=1)
    for xi, label in zip(lx, ["Entree (2)","Cachee (3)","Sortie (1)"]):
        ax_net.text(xi,-0.15,label,ha="center",fontsize=9,color="#ccc")

    ax_form = fig.add_axes([0.44, 0.07, 0.54, 0.80])
    ax_form.set_facecolor(BG); ax_form.axis("off")
    lines_f = [
        ("Forward pass :",        ACC,  0.92, 12, True),
        ("  Z1 = X.W1 + b1",     "#e0f7fa", 0.82, 9.5, False),
        ("  A1 = tanh(Z1)",       "#e0f7fa", 0.74, 9.5, False),
        ("  Z2 = A1.W2 + b2",    "#e0f7fa", 0.66, 9.5, False),
        ("  y^ = sigmoid(Z2)",    "#e0f7fa", 0.58, 9.5, False),
        ("Backpropagation :",     ACC,  0.48, 12, True),
        ("  dY  = 2(y^-y)/N",    "#fff9c4", 0.39, 9.5, False),
        ("  dZ2 = dY * y^(1-y^)","#fff9c4", 0.32, 9.5, False),
        ("  dW2 = A1^T.dZ2",     "#fff9c4", 0.25, 9.5, False),
        ("  dZ1 = dZ2.W2^T * (1-A1^2)","#fff9c4", 0.18, 9.5, False),
        ("  dW1 = X^T.dZ1",      "#fff9c4", 0.11, 9.5, False),
    ]
    for txt, col, ypos, sz, bold in lines_f:
        ax_form.text(0.03, ypos, txt, transform=ax_form.transAxes,
                     fontsize=sz, color=col, va="top",
                     fontfamily="monospace", fontweight="bold" if bold else "normal")
    pdf.savefig(fig, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("  Slide 4/10")

    # SLIDE 5 : Resultats XOR exact
    fig = new_slide("Resultats - XOR exact (LR=0.8, epochs=5000)", 5)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.04, right=0.97,
                            top=0.85, bottom=0.09, wspace=0.35)

    ax_pred = fig.add_subplot(gs[0])
    ax_pred.set_facecolor("#14273d"); ax_pred.axis("off")
    ax_pred.set_title("Predictions finales", color=ACC, fontsize=10)
    rows_pred = []
    for xi, yi, ypi in zip(X_xor, y_xor, y_pred_xor):
        cls = int(ypi[0] >= 0.5)
        ok  = "OK" if cls == int(yi[0]) else "ERREUR"
        rows_pred.append([f"({int(xi[0])},{int(xi[1])})",
                           str(int(yi[0])), f"{ypi[0]:.4f}", str(cls), ok])
    tbl = ax_pred.table(cellText=rows_pred,
                         colLabels=["Entree","y reel","P(y=1)","Classe","Correct?"],
                         cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.6)
    dark_table(tbl)

    ax_conv = fig.add_subplot(gs[1])
    ax_conv.plot(losses_xor, color=ACC, lw=2)
    ax_conv.set_title("Convergence MSE", color=ACC, fontsize=10)
    ax_conv.set_xlabel("Epoch"); ax_conv.set_ylabel("Loss (MSE)")
    ax_conv.set_yscale("log")
    dark_ax(ax_conv)
    ax_conv.annotate(f"Loss finale\n{losses_xor[-1]:.2e}",
                     xy=(4999, losses_xor[-1]), xytext=(3500, losses_xor[500]),
                     color=ACC3, fontsize=8,
                     arrowprops=dict(arrowstyle="->", color=ACC3))
    pdf.savefig(fig, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("  Slide 5/10")

    # SLIDE 6 : Influence du LR
    fig = new_slide("Influence du taux d'apprentissage (LR)", 6)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.05, right=0.97,
                            top=0.85, bottom=0.10, wspace=0.35)

    ax_l = fig.add_subplot(gs[0])
    for lr, res in results_lr.items():
        ax_l.plot(res["losses"], label=f"LR={lr}", lw=1.5)
    ax_l.set_title("Convergence MSE par LR", color=ACC, fontsize=10)
    ax_l.set_xlabel("Epoch"); ax_l.set_ylabel("Loss (MSE)")
    ax_l.set_yscale("log")
    ax_l.legend(fontsize=7, facecolor="#0d1b2a", labelcolor=FG, ncol=2)
    dark_ax(ax_l)

    ax_r = fig.add_subplot(gs[1])
    ax_r.set_facecolor("#14273d"); ax_r.axis("off")
    ax_r.set_title("Tableau recapitulatif", color=ACC, fontsize=10)
    lr_rows = [[f"{lr}", f"{res['final_loss']:.4f}", f"{res['accuracy']:.2f}"]
               for lr, res in results_lr.items()]
    tbl = ax_r.table(cellText=lr_rows, colLabels=["LR","MSE finale","Accuracy"],
                      cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.5)
    dark_table(tbl)
    pdf.savefig(fig, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("  Slide 6/10")

    # SLIDE 7 : Influence du nombre de neurones
    fig = new_slide("Influence du nombre de neurones caches", 7)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.05, right=0.97,
                            top=0.85, bottom=0.10, wspace=0.35)

    ax_hl = fig.add_subplot(gs[0])
    for h, res in results_hidden.items():
        ax_hl.plot(res["losses"], label=f"hidden={h}", lw=1.5)
    ax_hl.set_title("Convergence MSE par nb neurones", color=ACC, fontsize=10)
    ax_hl.set_xlabel("Epoch"); ax_hl.set_ylabel("Loss (MSE)")
    ax_hl.set_yscale("log")
    ax_hl.legend(fontsize=8, facecolor="#0d1b2a", labelcolor=FG)
    dark_ax(ax_hl)

    ax_hr = fig.add_subplot(gs[1])
    ax_hr.set_facecolor("#14273d"); ax_hr.axis("off")
    ax_hr.set_title("Tableau recapitulatif", color=ACC, fontsize=10)
    hid_rows = [[f"2->{h}->1", f"{res['final_loss']:.4f}", f"{res['accuracy']:.2f}"]
                 for h, res in results_hidden.items()]
    tbl = ax_hr.table(cellText=hid_rows, colLabels=["Architecture","MSE finale","Accuracy"],
                       cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.5)
    dark_table(tbl)
    pdf.savefig(fig, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("  Slide 7/10")

    # SLIDE 8 : Influence de l'activation
    fig = new_slide("Influence de la fonction d'activation (couche cachee)", 8)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.05, right=0.97,
                            top=0.85, bottom=0.10, wspace=0.35)

    ax_al = fig.add_subplot(gs[0])
    for name, res in results_act.items():
        ax_al.plot(res["losses"], label=name, color=couleurs[name], lw=2)
    ax_al.set_title("Convergence MSE par activation", color=ACC, fontsize=10)
    ax_al.set_xlabel("Epoch"); ax_al.set_ylabel("Loss (MSE)")
    ax_al.set_yscale("log")
    ax_al.legend(fontsize=9, facecolor="#0d1b2a", labelcolor=FG)
    dark_ax(ax_al)

    ax_ar = fig.add_subplot(gs[1])
    ax_ar.set_facecolor("#14273d"); ax_ar.axis("off")
    ax_ar.set_title("Tableau recapitulatif", color=ACC, fontsize=10)
    act_rows = [[name, f"{res['final_loss']:.4f}", f"{res['accuracy']:.2f}"]
                 for name, res in results_act.items()]
    tbl = ax_ar.table(cellText=act_rows, colLabels=["Activation","MSE finale","Accuracy"],
                       cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.6)
    dark_table(tbl)
    pdf.savefig(fig, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("  Slide 8/10")

    # SLIDE 9 : Evaluation donnees bruitees
    fig = new_slide("Evaluation - Dataset XOR bruite (n=100, noise=0.05, flip=4%)", 9)
    gs = gridspec.GridSpec(1, 2, figure=fig, left=0.05, right=0.97,
                            top=0.85, bottom=0.10, wspace=0.35)

    ax_cm = fig.add_subplot(gs[0])
    cm_mat = np.array([[TP, FN], [FP, TN]])
    cm_lbl = np.array([[f"TP\n{TP}", f"FN\n{FN}"], [f"FP\n{FP}", f"TN\n{TN}"]])
    im = ax_cm.imshow(cm_mat, cmap="Blues", alpha=0.7)
    ax_cm.set_xticks([0,1]); ax_cm.set_xticklabels(["Predit 1","Predit 0"], color=FG)
    ax_cm.set_yticks([0,1]); ax_cm.set_yticklabels(["Reel 1","Reel 0"], color=FG)
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, cm_lbl[i,j], ha="center", va="center",
                       fontsize=13, fontweight="bold", color=BG)
    ax_cm.set_title("Matrice de confusion", color=ACC, fontsize=10)
    ax_cm.set_facecolor("#14273d")
    plt.colorbar(im, ax=ax_cm)

    ax_roc = fig.add_subplot(gs[1])
    ax_roc.plot(FPR, TPR, color=ACC, lw=2.5, label=f"ROC (AUC={auc:.3f})")
    ax_roc.plot([0,1],[0,1], "--", color=ACC3, lw=1.5, label="Aleatoire")
    ax_roc.set_title("Courbe ROC", color=ACC, fontsize=10)
    ax_roc.set_xlabel("FPR"); ax_roc.set_ylabel("TPR")
    ax_roc.legend(fontsize=9, facecolor="#0d1b2a", labelcolor=FG)
    dark_ax(ax_roc)
    pdf.savefig(fig, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("  Slide 9/10")

    # SLIDE 10 : Conclusions
    fig = new_slide("Conclusions", 10)
    ax = fig.add_axes([0.04, 0.06, 0.92, 0.80])
    ax.set_facecolor(BG); ax.axis("off")

    conclusions = [
        ("Fonctions d'activation :", ACC, 0.87, 12, True),
        (f"  7 fonctions implementees avec derivees - Sigmoid_stable numeriquement robuste", FG, 0.79, 10, False),
        ("Reseau XOR 2->3->1 :", ACC, 0.69, 12, True),
        (f"  Loss finale = {losses_xor[-1]:.2e} - 100% accuracy apres 5000 epochs (LR=0.8)", FG, 0.61, 10, False),
        ("Meilleur LR :", ACC2, 0.51, 12, True),
        (f"  LR=0.8 -> convergence la plus rapide et stable sur XOR exact", FG, 0.43, 10, False),
        ("Meilleure architecture :", ACC2, 0.34, 12, True),
        (f"  2->5->1 et 2->10->1 -> MSE tres basse, mais 2->3->1 suffit pour XOR", FG, 0.26, 10, False),
        ("Meilleure activation :", ACC2, 0.17, 12, True),
        (f"  Tanh > LeakyReLU > Sigmoid > ReLU en vitesse de convergence", FG, 0.09, 10, False),
    ]
    for txt, col, ypos, sz, bold in conclusions:
        ax.text(0.03, ypos, txt, transform=ax.transAxes,
                fontsize=sz, color=col, va="top",
                fontfamily="monospace", fontweight="bold" if bold else "normal")

    fig.text(0.5, 0.05,
             f"Dataset bruite : Accuracy={accuracy:.1%}  Precision={precision:.1%}  "
             f"Recall={recall:.1%}  F1={f1:.3f}  AUC={auc:.3f}",
             ha="center", fontsize=10, color=ACC3, fontweight="bold")

    pdf.savefig(fig, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print("  Slide 10/10")

print("OK presentation.pdf generee (10 slides)")
