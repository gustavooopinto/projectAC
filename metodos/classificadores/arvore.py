import os
import numpy as np
import plotly.express as px
from ..dados import runs_treino_validacao, normalizar


def entropia(contagens):
    """H(D) = - soma p_c log2(p_c)."""
    n = np.sum(contagens, axis=-1, keepdims=True)
    p = np.divide(contagens, n, out=np.zeros_like(contagens, dtype=float), where=n > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        termos = np.where(p > 0, -p * np.log2(p), 0.0)
    return np.sum(termos, axis=-1)


def melhor_divisao(X, y, n_classes, min_folha):
    """Para cada feature e cada limiar (ponto médio entre valores consecutivos), calcula
    iGain = H(D) - |D_esq|/|D| H(D_esq) - |D_dir|/|D| H(D_dir) e devolve a melhor divisão."""
    n = len(y)
    H_D = entropia(np.bincount(y, minlength=n_classes).astype(float))
    melhor = (0.0, None, None)                      # (ganho, feature, limiar)
    Y = np.eye(n_classes)[y]
    for f in range(X.shape[1]):
        ordem = np.argsort(X[:, f], kind="mergesort")
        xs = X[ordem, f]
        esq = np.cumsum(Y[ordem], axis=0)[:-1]          # contagens à esquerda de cada corte
        dir_ = esq[-1] + Y[ordem][-1] - esq             # contagens à direita
        n_esq = np.arange(1, n)
        validos = (xs[1:] != xs[:-1]) & (n_esq >= min_folha) & (n - n_esq >= min_folha)
        if not np.any(validos):
            continue
        ganho = H_D - (n_esq / n) * entropia(esq) - ((n - n_esq) / n) * entropia(dir_)
        ganho[~validos] = -np.inf
        k = int(np.argmax(ganho))
        if ganho[k] > melhor[0]:
            melhor = (float(ganho[k]), f, (xs[k] + xs[k + 1]) / 2)
    return melhor


def construir_arvore(X, y, n_classes, prof_max, min_folha, prof=0):
    """Constrói a árvore recursivamente; cada folha guarda a proporção de cada classe."""
    contagens = np.bincount(y, minlength=n_classes)
    no = {"distribuicao": contagens / contagens.sum(), "n": len(y)}
    if contagens.max() == len(y) or (prof_max is not None and prof >= prof_max) or len(y) < 2 * min_folha:
        return no
    ganho, f, limiar = melhor_divisao(X, y, n_classes, min_folha)
    if f is None or ganho <= 0:
        return no
    esq = X[:, f] <= limiar
    no.update({"feature": f, "limiar": limiar, "ganho": ganho,
               "esq": construir_arvore(X[esq], y[esq], n_classes, prof_max, min_folha, prof + 1),
               "dir": construir_arvore(X[~esq], y[~esq], n_classes, prof_max, min_folha, prof + 1)})
    return no


def treinar_arvore(Xtr, ytr, prof_max=5, min_folha=5):
    classes = np.unique(ytr)
    raiz = construir_arvore(Xtr, np.searchsorted(classes, ytr), len(classes), prof_max, min_folha)
    return {"raiz": raiz, "classes": classes}


def _distribuicao(no, X, idx, out):
    if "feature" not in no:
        out[idx] = no["distribuicao"]
        return
    esq = X[idx, no["feature"]] <= no["limiar"]
    _distribuicao(no["esq"], X, idx[esq], out)
    _distribuicao(no["dir"], X, idx[~esq], out)


def prever_arvore(modelo, X):
    """Cada amostra desce a árvore até uma folha; a classe é a maioritária da folha.
    A proporção de cada classe na folha é o score para a ROC-AUC."""
    probs = np.zeros((len(X), len(modelo["classes"])))
    _distribuicao(modelo["raiz"], X, np.arange(len(X)), probs)
    return modelo["classes"][np.argmax(probs, axis=1)], probs


def texto_arvore(modelo, nomes, classes_nomes, prof_max=3):
    """Representação em texto dos primeiros níveis da árvore."""
    linhas = []

    def rec(no, prof, prefixo):
        dist = " ".join(f"{c}={p:.2f}" for c, p in zip(classes_nomes, no["distribuicao"]))
        if "feature" not in no or prof >= prof_max:
            linhas.append(f"{prefixo}-> {classes_nomes[int(np.argmax(no['distribuicao']))]} (n={no['n']}, {dist})")
            return
        linhas.append(f"{prefixo}{nomes[no['feature']]} <= {no['limiar']:.3f}  (iGain={no['ganho']:.3f}, n={no['n']})")
        rec(no["esq"], prof + 1, prefixo + "|   ")
        linhas.append(f"{prefixo}{nomes[no['feature']]} >  {no['limiar']:.3f}")
        rec(no["dir"], prof + 1, prefixo + "|   ")

    rec(modelo["raiz"], 0, "")
    return "\n".join(linhas)


def procurar_profundidade(X, y, idx_dev, profundidades, n_runs=30, min_folha=5):
    """Erro (%) de cada profundidade máxima em cada run (matriz runs x profundidades)."""
    erros = np.zeros((n_runs, len(profundidades)))
    for run, idx_tr, idx_val in runs_treino_validacao(idx_dev, y, n_runs):
        Xtr, Xval = normalizar(X[idx_tr], X[idx_val])
        for j, p in enumerate(profundidades):
            y_pred, _ = prever_arvore(treinar_arvore(Xtr, y[idx_tr], p, min_folha), Xval)
            erros[run, j] = 100 - np.mean(y_pred == y[idx_val]) * 100
    return erros


def grafico_profundidade(profundidades, erros, pasta_fig, nome="arvore_erro_profundidade.png"):
    os.makedirs(pasta_fig, exist_ok=True)
    fig = px.scatter(x=[str(p) for p in profundidades], y=erros.mean(axis=0), error_y=erros.std(axis=0),
                     labels={"x": "max depth", "y": "Average Error ± Std (%)"})
    fig.write_image(os.path.join(pasta_fig, nome))
