import numpy as np
from itertools import combinations


def treinar_fisher_binario(X1, X2):
    """Fisher LDA para 2 classes (W6): w = Sw^-1 (m1 - m2), b = -0.5 (w'm1 + w'm2)."""
    m1 = np.array([np.mean(X1, axis=0)]).T
    m2 = np.array([np.mean(X2, axis=0)]).T
    S1 = (X1.T - m1) @ (X1.T - m1).T
    S2 = (X2.T - m2) @ (X2.T - m2).T
    Sw = S1 + S2
    w = np.linalg.inv(Sw) @ (m1 - m2)
    b = -0.5 * (w.T @ m1 + w.T @ m2)
    return w.ravel(), b.item()


def treinar_fisher(Xtr, ytr):
    """3 classes: um Fisher LDA para cada par de classes (one-against-one)."""
    classes = np.unique(ytr)
    pares = []
    for i, j in combinations(range(len(classes)), 2):
        w, b = treinar_fisher_binario(Xtr[ytr == classes[i]], Xtr[ytr == classes[j]])
        pares.append((i, j, w, b))
    return {"classes": classes, "pares": pares}


def prever_fisher(modelo, X):
    """Cada par vota: d(x) = w'x + b > 0 -> classe i, senão classe j.
    Ganha a classe com mais votos; empates resolvidos pela soma dos d(x).
    Score para a ROC-AUC: soma, a favor de cada classe, da distância com sinal ao
    hiperplano de cada par, d(x) / ||w||, para os pares ficarem na mesma escala."""
    n_classes = len(modelo["classes"])
    votos = np.zeros((len(X), n_classes))
    scores = np.zeros((len(X), n_classes))
    for i, j, w, b in modelo["pares"]:
        d = (X @ w + b) / np.linalg.norm(w)
        votos[:, i] += d > 0
        votos[:, j] += d <= 0
        scores[:, i] += d
        scores[:, j] -= d
    y_pred = np.argmax(votos + 1e-6 * scores / (np.abs(scores).max() + 1e-12), axis=1)
    return modelo["classes"][y_pred], scores
