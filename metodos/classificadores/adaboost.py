import os
import numpy as np
import plotly.express as px
from ..dados import runs_treino_validacao, normalizar


def treinar_stump(X, y, w, n_classes):
    """Weak learner: árvore de profundidade 1 (x_f <= limiar) com pesos nas amostras.
    Cada lado prevê a classe com maior peso; escolhe-se a divisão com menor erro pesado."""
    melhor = (np.inf, None)
    W = np.eye(n_classes)[y] * w[:, None]               # peso de cada amostra na sua classe
    total = W.sum(axis=0)
    for f in range(X.shape[1]):
        ordem = np.argsort(X[:, f], kind="mergesort")
        xs = X[ordem, f]
        esq = np.cumsum(W[ordem], axis=0)[:-1]            # peso de cada classe à esquerda
        dir_ = total - esq
        erro = (esq.sum(axis=1) - esq.max(axis=1)) + (dir_.sum(axis=1) - dir_.max(axis=1))
        erro[xs[1:] == xs[:-1]] = np.inf                  # só cortes entre valores diferentes
        k = int(np.argmin(erro))
        if erro[k] < melhor[0]:
            melhor = (erro[k], (f, (xs[k] + xs[k + 1]) / 2, int(np.argmax(esq[k])), int(np.argmax(dir_[k]))))
    return melhor[1]


def prever_stump(stump, X):
    f, limiar, c_esq, c_dir = stump
    return np.where(X[:, f] <= limiar, c_esq, c_dir)


def treinar_adaboost(Xtr, ytr, n_learners=50):
    """AdaBoost multiclasse (SAMME). Pesos iniciais 1/N; em cada iteração:
    erro pesado e_m, alpha_m = ln((1 - e_m) / e_m) + ln(K - 1),
    w_i <- w_i exp(alpha_m) nas amostras mal classificadas, normalizar."""
    classes = np.unique(ytr)
    y = np.searchsorted(classes, ytr)
    K = len(classes)
    w = np.full(len(y), 1 / len(y))
    learners = []
    for m in range(n_learners):
        stump = treinar_stump(Xtr, y, w, K)
        erradas = prever_stump(stump, Xtr) != y
        e = np.sum(w[erradas]) / np.sum(w)
        if e >= 1 - 1 / K:                                # pior do que ao acaso: parar
            break
        e = max(e, 1e-10)
        alpha = np.log((1 - e) / e) + np.log(K - 1)
        learners.append((alpha, stump))
        w = w * np.exp(alpha * erradas)
        w = w / w.sum()
    return {"classes": classes, "learners": learners}


def prever_adaboost(modelo, X, n_learners=None):
    """Classe com maior soma dos alpha dos weak learners que votam nela.
    As somas normalizadas são o score para a ROC-AUC."""
    K = len(modelo["classes"])
    votos = np.zeros((len(X), K))
    for alpha, stump in modelo["learners"][:n_learners]:
        votos[np.arange(len(X)), prever_stump(stump, X)] += alpha
    scores = votos / max(votos.sum(axis=1).max(), 1e-12)
    return modelo["classes"][np.argmax(votos, axis=1)], scores


def procurar_n_learners(X, y, idx_dev, ns, n_runs=30):
    """Erro (%) para cada número de weak learners em cada run. Treina uma vez com max(ns)
    e avalia os primeiros n learners (o AdaBoost com n learners é o prefixo do com mais)."""
    erros = np.zeros((n_runs, len(ns)))
    for run, idx_tr, idx_val in runs_treino_validacao(idx_dev, y, n_runs):
        Xtr, Xval = normalizar(X[idx_tr], X[idx_val])
        modelo = treinar_adaboost(Xtr, y[idx_tr], max(ns))
        for j, n in enumerate(ns):
            y_pred, _ = prever_adaboost(modelo, Xval, n)
            erros[run, j] = 100 - np.mean(y_pred == y[idx_val]) * 100
    return erros


def grafico_n_learners(ns, erros, pasta_fig, nome="adaboost_erro_learners.png"):
    os.makedirs(pasta_fig, exist_ok=True)
    fig = px.scatter(x=[str(n) for n in ns], y=erros.mean(axis=0), error_y=erros.std(axis=0),
                     labels={"x": "number of weak learners", "y": "Average Error ± Std (%)"})
    fig.write_image(os.path.join(pasta_fig, nome))
