import os
import numpy as np
import plotly.express as px


def pca(Xn):
    """PCA à mão sobre dados normalizados (amostras nas linhas).
    Devolve valores próprios e vetores próprios (colunas) por ordem decrescente."""
    C = np.cov(Xn.T)
    eigVal, W = np.linalg.eig(C)
    eigVal, W = np.real(eigVal), np.real(W)
    ordem = np.argsort(eigVal)[::-1]
    return eigVal[ordem], W[:, ordem]


def variancia_explicada(eigVal, M):
    """R% = soma dos M maiores valores próprios / soma de todos x 100."""
    return np.sum(eigVal[:M]) / np.sum(eigVal) * 100


def criterio_kaiser(eigVal):
    """Número de componentes com valor próprio > 1."""
    return int(np.sum(eigVal > 1))


def grafico_scree(eigVal, pasta_fig, nome="scree_pca.png"):
    os.makedirs(pasta_fig, exist_ok=True)
    fig = px.line(x=np.arange(1, len(eigVal) + 1), y=eigVal, markers=True,
                  labels={"x": "Componente", "y": "Valor próprio"})
    fig.add_hline(y=1, line_dash="dash", annotation_text="Kaiser (λ = 1)")
    fig.write_image(os.path.join(pasta_fig, nome))


def projetar_pca(Xn, W, M):
    return Xn @ W[:, :M]


def lda(Xn, y):
    """LDA à mão. Com 2 classes dá w = Sw^-1 (m1 - m2), como nas fichas.
    Com K classes devolve as K-1 direções de Sw^-1 Sb."""
    classes = np.unique(y)
    m = np.mean(Xn, axis=0, keepdims=True).T
    d = Xn.shape[1]
    Sw = np.zeros((d, d))
    Sb = np.zeros((d, d))
    for c in classes:
        Xc = Xn[y == c].T                                  # features nas linhas
        mc = np.array([np.mean(Xc, axis=1)]).T
        Sw += (Xc - mc) @ (Xc - mc).T
        Sb += Xc.shape[1] * (mc - m) @ (mc - m).T
    eigVal, W = np.linalg.eig(np.linalg.inv(Sw) @ Sb)
    eigVal, W = np.real(eigVal), np.real(W)
    ordem = np.argsort(eigVal)[::-1][:len(classes) - 1]
    return eigVal[ordem], W[:, ordem]


def grafico_projecao(Z, y, classes, pasta_fig, nome, titulo):
    os.makedirs(pasta_fig, exist_ok=True)
    rotulos = np.array(classes)[y]
    if Z.shape[1] == 1:
        fig = px.scatter(x=Z[:, 0], y=np.zeros(len(Z)), color=rotulos, opacity=0.4, title=titulo)
    else:
        fig = px.scatter(x=Z[:, 0], y=Z[:, 1], color=rotulos, opacity=0.4, title=titulo,
                         labels={"x": "Componente 1", "y": "Componente 2"})
    fig.write_image(os.path.join(pasta_fig, nome))
