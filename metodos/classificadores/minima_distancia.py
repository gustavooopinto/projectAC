import numpy as np


def treinar_mdc(Xtr, ytr, tipo="euclidean"):
    """Médias de cada classe e, para Mahalanobis, a inversa da covariância comum."""
    classes = np.unique(ytr)
    medias = np.array([np.mean(Xtr[ytr == c], axis=0) for c in classes])
    modelo = {"classes": classes, "medias": medias, "tipo": tipo}
    if tipo == "mahalanobis":
        # covariância comum: média das covariâncias das classes pesada pelo nº de amostras
        d = Xtr.shape[1]
        C = np.zeros((d, d))
        for c in classes:
            Xc = Xtr[ytr == c]
            C += (len(Xc) - 1) * np.cov(Xc.T)
        C /= (len(Xtr) - len(classes))
        modelo["Cinv"] = np.linalg.inv(C)
    return modelo


def discriminantes_mdc(modelo, X):
    """g_k(x) para todas as amostras (linhas) e classes (colunas).
    Euclidean:   g_k(x) = m_k' x - 0.5 m_k' m_k
    Mahalanobis: g_k(x) = m_k' C^-1 x - 0.5 m_k' C^-1 m_k"""
    M = modelo["medias"]
    if modelo["tipo"] == "mahalanobis":
        A = M @ modelo["Cinv"]
    else:
        A = M
    return X @ A.T - 0.5 * np.sum(A * M, axis=1)


def prever_mdc(modelo, X):
    """Classe com maior discriminante."""
    g = discriminantes_mdc(modelo, X)
    return modelo["classes"][np.argmax(g, axis=1)], g
