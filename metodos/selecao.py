import os
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def kruskal_wallis(x, labels):
    # labels ordenadas pelo valor da feature: a posição de cada amostra é a sua ordem
    labels = labels[np.argsort(x)]
    N = len(x)
    Hi = 0
    R = np.mean([1, N + 1])
    for c in np.unique(labels):
        Ri = np.mean(np.where(labels == c))
        ni = np.sum(labels == c)
        Hi += ni * (Ri - R) ** 2
    return 12 / (N * (N + 1)) * Hi


def ranking_kruskal_wallis(X, y, nomes):
    """Devolve [(feature, H)] ordenado por H decrescente."""
    return sorted(((f, kruskal_wallis(X[:, k], y)) for k, f in enumerate(nomes)), key=lambda t: -t[1])


def curva_roc(x, y_bin):
    """FPR e TPR para todos os limiares da feature x (classe positiva = 1, positivo se x >= limiar).
    Ordena x por ordem decrescente e conta positivos/negativos acumulados em cada limiar."""
    ordem = np.argsort(-x, kind="mergesort")
    xs, ys = x[ordem], y_bin[ordem]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    fim = np.r_[np.where(np.diff(xs) != 0)[0], len(xs) - 1]   # último índice de cada valor
    tpr = np.r_[0, tp[fim]] / np.sum(y_bin == 1)
    fpr = np.r_[0, fp[fim]] / np.sum(y_bin == 0)
    return fpr, tpr


def auc(fpr, tpr):
    """Área debaixo da curva pela regra dos trapézios."""
    return np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2)


def ranking_roc_auc(X, y, nomes, classes, pasta_fig=None, top=10):
    """AUC de cada feature para cada classe contra as restantes.
    AUC < 0.5 quer dizer que a feature discrimina no sentido inverso, por isso
    a ordenação usa a média de max(AUC, 1 - AUC).
    Devolve [(feature, [AUC por classe], média de max(AUC, 1-AUC))] por ordem decrescente."""
    res = []
    curvas = {}
    for k, f in enumerate(nomes):
        aucs = []
        for c in range(len(classes)):
            fpr, tpr = curva_roc(X[:, k], (y == c).astype(int))
            aucs.append(auc(fpr, tpr))
            curvas[(f, c)] = (fpr, tpr)
        res.append((f, aucs, np.mean([max(a, 1 - a) for a in aucs])))
    res.sort(key=lambda t: -t[2])

    if pasta_fig:
        os.makedirs(pasta_fig, exist_ok=True)
        fig = make_subplots(rows=1, cols=len(classes), subplot_titles=[f"{c} vs resto" for c in classes])
        for f, _, _ in res[:top]:
            for c in range(len(classes)):
                fpr, tpr = curvas[(f, c)]
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f, legendgroup=f,
                                         showlegend=(c == 0)), row=1, col=c + 1)
        fig.update_xaxes(title_text="FPR"); fig.update_yaxes(title_text="TPR")
        fig.update_layout(width=1800, height=600)
        fig.write_image(os.path.join(pasta_fig, "roc_features.png"))
    return res


def correlacao(X, nomes, pasta_fig=None):
    """Matriz de correlação (np.corrcoef) e pares ordenados por |r|."""
    R = np.corrcoef(X.T)
    pares = [(nomes[i], nomes[j], R[i, j]) for i in range(len(nomes)) for j in range(i + 1, len(nomes))]
    pares.sort(key=lambda p: -abs(p[2]))
    if pasta_fig:
        os.makedirs(pasta_fig, exist_ok=True)
        fig = px.imshow(R, x=nomes, y=nomes, zmin=-1, zmax=1, color_continuous_scale="RdBu_r")
        fig.update_layout(width=1300, height=1200)
        fig.write_image(os.path.join(pasta_fig, "correlacao_features.png"))
    return R, pares


def selecionar_features(rank_kw, R, nomes, n_top=12, limiar_corr=None):
    """Fica com as n_top features do ranking KW. Se limiar_corr for dado, em cada par
    com |r| >= limiar_corr retira a que tem menor H."""
    escolhidas = [f for f, _ in rank_kw[:n_top]]
    if limiar_corr is None:
        return escolhidas, []
    removidas = []
    for f in list(escolhidas):            # da maior para a menor H
        if f not in escolhidas:
            continue
        i = nomes.index(f)
        for g in list(escolhidas):
            j = nomes.index(g)
            if g != f and abs(R[i, j]) >= limiar_corr and escolhidas.index(g) > escolhidas.index(f):
                escolhidas.remove(g)
                removidas.append((g, f, R[i, j]))
    return escolhidas, removidas
