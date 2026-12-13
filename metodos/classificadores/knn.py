import os
import numpy as np
import plotly.express as px
from scipy.spatial.distance import cdist
from ..dados import runs_treino_validacao, normalizar


def treinar_knn(Xtr, ytr, k=1, metrica="euclidean"):
    """O modelo guarda as amostras e labels de treino, o número de vizinhos e a métrica (W8)."""
    return {"X": Xtr, "y": ytr, "k": k, "metrica": metrica, "classes": np.unique(ytr)}


def vizinhos(modelo, X, k, bloco=1000):
    """Índices dos k vizinhos mais próximos de cada amostra de X, do mais perto para o mais longe."""
    idx = []
    for i in range(0, len(X), bloco):
        D = cdist(X[i:i + bloco], modelo["X"], metric=modelo["metrica"])
        viz = np.argpartition(D, k - 1, axis=1)[:, :k]
        ordem = np.argsort(np.take_along_axis(D, viz, axis=1), axis=1)
        idx.append(np.take_along_axis(viz, ordem, axis=1))
    return np.vstack(idx)


def votar(labels_viz, classes):
    """Contagem de votos de cada classe entre os vizinhos; ganha a label mais comum."""
    votos = np.column_stack([np.sum(labels_viz == c, axis=1) for c in classes])
    return classes[np.argmax(votos, axis=1)], votos / labels_viz.shape[1]


def prever_knn(modelo, X):
    """Devolve as classes previstas e, como scores, a fração de vizinhos de cada classe."""
    viz = vizinhos(modelo, X, modelo["k"])
    return votar(modelo["y"][viz], modelo["classes"])


def procurar_k(X, y, idx_dev, ks, n_runs=30, metrica="euclidean"):
    """Esquema de W8 p.8-11: em cada run nova partição treino/validação e normalização;
    erro (%) de cada k guardado numa matriz runs x k."""
    erros = np.zeros((n_runs, len(ks)))
    kmax = max(ks)
    for run, idx_tr, idx_val in runs_treino_validacao(idx_dev, y, n_runs):
        Xtr, Xval = normalizar(X[idx_tr], X[idx_val])
        modelo = treinar_knn(Xtr, y[idx_tr], kmax, metrica)
        viz = vizinhos(modelo, Xval, kmax)              # distâncias calculadas uma vez por run
        for j, k in enumerate(ks):
            y_pred, _ = votar(y[idx_tr][viz[:, :k]], modelo["classes"])
            erros[run, j] = 100 - np.mean(y_pred == y[idx_val]) * 100
    return erros


def grafico_k(ks, erros, pasta_fig, nome="knn_erro_k.png"):
    """Erro médio ± desvio-padrão para cada k (W8 p.11)."""
    os.makedirs(pasta_fig, exist_ok=True)
    fig = px.scatter(x=ks, y=erros.mean(axis=0), error_y=erros.std(axis=0),
                     labels={"x": "k", "y": "Average Error ± Std (%)"})
    fig.write_image(os.path.join(pasta_fig, nome))
