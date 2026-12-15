import os
from itertools import combinations
import numpy as np
import plotly.express as px


def clipAlphasJ(aj, H, L):
    if aj > H:
        aj = H
    if L > aj:
        aj = L
    return aj


def selectJrandom(i, m):
    j = i
    while (j == i):
        j = int(np.random.uniform(0, m))
    return j


def kernel(A, B, tipo="linear", gamma=1.0):
    """Linear: K = A·B'.  RBF: K = exp(-gamma ||a - b||^2)."""
    if tipo == "linear":
        return A @ B.T
    quad = np.sum(A ** 2, axis=1)[:, None] + np.sum(B ** 2, axis=1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(quad, 0))


def simplifiedSMO(dataX, classY, C=1e10, tipo="linear", gamma=1.0, tol=1e-3, max_passes=100, max_iter=200):
    X = np.asarray(dataX, dtype=float)
    Y = np.asarray(classY, dtype=float)
    m, n = np.shape(X)
    K = kernel(X, X, tipo, gamma)
    # Initialize b: threshold for solution
    b = 0
    # Initialize alphas: lagrange multipliers for solution
    alphas = np.zeros(m)
    passes = 0
    it = 0
    while (passes < max_passes) and (it < max_iter):
        it += 1
        num_changed_alphas = 0
        for i in range(m):
            # Calculate Ei = f(xi) - yi
            fXi = float((alphas * Y) @ K[:, i]) + b
            Ei = fXi - float(Y[i])
            if ((Y[i] * Ei < -tol) and (alphas[i] < C)) or ((Y[i] * Ei > tol) and (alphas[i] > 0)):
                # select j # i randomly
                j = selectJrandom(i, m)
                # Calculate Ej = f(xj) - yj
                fXj = float((alphas * Y) @ K[:, j]) + b
                Ej = fXj - float(Y[j])
                # save old alphas's
                alphaIold = alphas[i].copy()
                alphaJold = alphas[j].copy()
                # compute L and H
                if (Y[i] != Y[j]):
                    L = max(0, alphas[j] - alphas[i])
                    H = min(C, C + alphas[j] - alphas[i])
                else:
                    L = max(0, alphas[j] + alphas[i] - C)
                    H = min(C, alphas[j] + alphas[i])
                # if L = H the continue to next i
                if L == H:
                    continue
                # compute eta
                eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
                # if eta >= 0 then continue to next i
                if eta >= 0:
                    continue
                # compute new value for alphas j
                alphas[j] -= Y[j] * (Ei - Ej) / eta
                # clip new value for alphas j
                alphas[j] = clipAlphasJ(alphas[j], H, L)
                # if |alphasj - alphasold| < 0.00001 then continue to next i
                if (abs(alphas[j] - alphaJold) < 0.00001):
                    continue
                # determine value for alphas i
                alphas[i] += Y[j] * Y[i] * (alphaJold - alphas[j])
                # compute b1 and b2
                b1 = b - Ei - Y[i] * (alphas[i] - alphaIold) * K[i, i] - Y[j] * (alphas[j] - alphaJold) * K[i, j]
                b2 = b - Ej - Y[i] * (alphas[i] - alphaIold) * K[i, j] - Y[j] * (alphas[j] - alphaJold) * K[j, j]
                # compute b
                if (0 < alphas[i]) and (C > alphas[i]):
                    b = b1
                elif (0 < alphas[j]) and (C > alphas[j]):
                    b = b2
                else:
                    b = (b1 + b2) / 2.0
                num_changed_alphas += 1
        if (num_changed_alphas == 0):
            passes += 1
        else:
            passes = 0
    return alphas, b


# ---------------------------------------------------------------------------
# SVM binário e multiclasse (OAO, PL10)
# ---------------------------------------------------------------------------

def treinar_svm_binario(X, Y, C, tipo="linear", gamma=1.0):
    """Y em {+1, -1}. Guarda só os vetores de suporte (alpha > 0)."""
    alphas, b = simplifiedSMO(X, Y, C, tipo, gamma)
    sv = alphas > 0
    modelo = {"alphas": alphas[sv], "Y": Y[sv], "X": X[sv], "b": b, "tipo": tipo, "gamma": gamma}
    if tipo == "linear":
        # w = soma de alpha_i * y_i * x_i (W9 p.4)
        modelo["w"] = (alphas[sv] * Y[sv]) @ X[sv]
    return modelo


def decisao_svm_binario(modelo, X):
    """f(x) = w·x + b (linear) ou f(x) = soma alpha_i y_i K(x_i, x) + b (RBF)."""
    if modelo["tipo"] == "linear":
        return X @ modelo["w"] + modelo["b"]
    K = kernel(X, modelo["X"], modelo["tipo"], modelo["gamma"])
    return K @ (modelo["alphas"] * modelo["Y"]) + modelo["b"]


def treinar_svm(Xtr, ytr, C=1.0, tipo="linear", gamma=1.0, n_amostras=1000, seed=0):
    """Um SVM por par de classes (one-against-one). Cada SVM é treinado com uma
    subamostra aleatória de n_amostras do par, porque o SMO em Python é lento."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)          # o selectJrandom do GivenCode usa np.random
    classes = np.unique(ytr)
    pares = []
    for i, j in combinations(range(len(classes)), 2):
        idx = np.where((ytr == classes[i]) | (ytr == classes[j]))[0]
        if n_amostras and len(idx) > n_amostras:
            idx = rng.choice(idx, n_amostras, replace=False)
        Y = np.where(ytr[idx] == classes[i], 1.0, -1.0)
        pares.append((i, j, treinar_svm_binario(Xtr[idx], Y, C, tipo, gamma)))
    return {"classes": classes, "pares": pares}


def prever_svm(modelo, X):
    """Cada par vota: f(x) > 0 -> classe i, senão classe j (W9 p.8). Empates resolvidos pela
    soma dos f(x); essa soma a favor de cada classe é o score para a ROC-AUC."""
    n_classes = len(modelo["classes"])
    votos = np.zeros((len(X), n_classes))
    scores = np.zeros((len(X), n_classes))
    for i, j, m in modelo["pares"]:
        f = decisao_svm_binario(m, X)
        votos[:, i] += f > 0
        votos[:, j] += f <= 0
        scores[:, i] += f
        scores[:, j] -= f
    y_pred = np.argmax(votos + 1e-6 * scores / (np.abs(scores).max() + 1e-12), axis=1)
    return modelo["classes"][y_pred], scores


# ---------------------------------------------------------------------------
# Procura de C e gamma (PL10): erro médio na validação em várias runs
# ---------------------------------------------------------------------------

def procurar_svm(X, y, idx_dev, Cs, gammas, tipo, n_runs=10, n_amostras=1000):
    """Erro (%) de cada combinação (gamma, C) em cada run: matriz runs x gammas x Cs."""
    from ..dados import runs_treino_validacao, normalizar
    erros = np.zeros((n_runs, len(gammas), len(Cs)))
    for run, idx_tr, idx_val in runs_treino_validacao(idx_dev, y, n_runs):
        Xtr, Xval = normalizar(X[idx_tr], X[idx_val])
        for a, g in enumerate(gammas):
            for c, C in enumerate(Cs):
                modelo = treinar_svm(Xtr, y[idx_tr], C, tipo, g, n_amostras, seed=run)
                y_pred, _ = prever_svm(modelo, Xval)
                erros[run, a, c] = 100 - np.mean(y_pred == y[idx_val]) * 100
    return erros


def grafico_mapa_erro(erros, Cs, gammas, pasta_fig, nome):
    """Mapa do erro médio para cada C e gamma (PL10)."""
    os.makedirs(pasta_fig, exist_ok=True)
    fig = px.imshow(erros.mean(axis=0), x=[f"2^{int(np.log2(c))}" for c in Cs],
                    y=[f"2^{int(np.log2(g))}" for g in gammas], text_auto=".1f",
                    labels={"x": "C", "y": "gamma", "color": "Average Error (%)"}, aspect="auto")
    fig.write_image(os.path.join(pasta_fig, nome))


def grafico_erro_C(erros, Cs, pasta_fig, nome):
    """Erro médio ± desvio para cada C (SVM linear)."""
    os.makedirs(pasta_fig, exist_ok=True)
    e = erros[:, 0, :]
    fig = px.scatter(x=[f"2^{int(np.log2(c))}" for c in Cs], y=e.mean(axis=0), error_y=e.std(axis=0),
                     labels={"x": "C", "y": "Average Error ± Std (%)"})
    fig.write_image(os.path.join(pasta_fig, nome))
