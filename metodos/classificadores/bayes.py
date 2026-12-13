import numpy as np


def treinar_bayes(Xtr, ytr):
    """Para cada classe: média, matriz de covariância completa e prior P(w_k) = n_k / N."""
    classes = np.unique(ytr)
    medias, covs, priors = [], [], []
    for c in classes:
        Xc = Xtr[ytr == c]
        medias.append(np.mean(Xc, axis=0))
        covs.append(np.atleast_2d(np.cov(Xc.T, bias=True)))   # máxima verosimilhança; 2D mesmo com 1 feature
        priors.append(len(Xc) / len(Xtr))
    return {"classes": classes, "medias": medias, "covs": covs, "priors": priors}


def pdf_gaussiana(X, media, cov):
    """p(x) = exp(-0.5 (x-mu)' C^-1 (x-mu)) / ((2 pi)^(d/2) |C|^(1/2)) para cada linha de X."""
    d = cov.shape[0]
    Cinv = np.linalg.inv(cov)
    detC = np.linalg.det(cov)
    D = X - media
    expoente = -0.5 * np.sum((D @ Cinv) * D, axis=1)
    return np.exp(expoente) / ((2 * np.pi) ** (d / 2) * np.sqrt(detC))


def prever_bayes(modelo, X):
    """P(w_k|x) proporcional a p(x|w_k) P(w_k); escolhe a classe com maior probabilidade a posteriori.
    Devolve as probabilidades a posteriori normalizadas como scores."""
    post = np.column_stack([pdf_gaussiana(X, m, C) * p
                            for m, C, p in zip(modelo["medias"], modelo["covs"], modelo["priors"])])
    soma = post.sum(axis=1, keepdims=True)
    soma[soma == 0] = 1.0
    post = post / soma
    return modelo["classes"][np.argmax(post, axis=1)], post
