import os
import numpy as np
import pandas as pd
import plotly.express as px
from .dados import runs_treino_validacao, normalizar
from .metricas import avaliar
from .reducao import pca, criterio_kaiser, lda

METRICAS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc"]


def reduzir(Xtr, ytr, Xval, reducao):
    """Ajusta a redução só no treino e aplica ao treino e à validação.
    reducao: None, "pca_kaiser" ou "lda"."""
    if reducao is None:
        return Xtr, Xval
    if reducao == "pca_kaiser":
        eigVal, W = pca(Xtr)
        M = max(criterio_kaiser(eigVal), 1)
        return Xtr @ W[:, :M], Xval @ W[:, :M]
    if reducao == "lda":
        _, W = lda(Xtr, ytr)
        return Xtr @ W, Xval @ W
    raise ValueError(reducao)


def correr_experiencia(treinar, prever, X, y, idx_dev, n_classes, reducao=None, n_runs=30):
    """30 runs treino/validação: normaliza com o treino, reduz (ajustado no treino), treina e avalia.
    Devolve {métrica: array por run}. Se o treino falhar (ex.: matriz singular), devolve NaN."""
    res = {m: [] for m in METRICAS}
    for run, idx_tr, idx_val in runs_treino_validacao(idx_dev, y, n_runs):
        Xtr, Xval = normalizar(X[idx_tr], X[idx_val])
        try:
            Xtr, Xval = reduzir(Xtr, y[idx_tr], Xval, reducao)
            modelo = treinar(Xtr, y[idx_tr])
            y_pred, scores = prever(modelo, Xval)
            m, _ = avaliar(y[idx_val], y_pred, n_classes, scores)
        except np.linalg.LinAlgError:
            m = {}
        for k in METRICAS:
            res[k].append(m.get(k, np.nan))
    return {k: np.array(v, dtype=float) for k, v in res.items()}


def correr_grelha(classificadores, conjuntos, reducoes, X, y, idx_dev, n_classes, n_runs=30):
    """Corre todas as combinações classificador x conjunto de features x redução.
    classificadores: {nome: (treinar, prever)}
    conjuntos: {nome: lista de nomes de colunas de X (DataFrame)}
    reducoes: lista com None, "pca_kaiser", "lda"
    Devolve um DataFrame com média, desvio, mediana e IQR de cada métrica."""
    linhas = []
    for nome_clf, (treinar, prever) in classificadores.items():
        for nome_conj, colunas in conjuntos.items():
            for red in reducoes:
                res = correr_experiencia(treinar, prever, X[colunas].values, y, idx_dev,
                                         n_classes, red, n_runs)
                linha = {"classificador": nome_clf, "features": nome_conj, "n_features": len(colunas),
                         "reducao": red or "none"}
                for k, v in res.items():
                    q1, med, q3 = np.percentile(v, [25, 50, 75]) if not np.isnan(v).any() else (np.nan,) * 3
                    linha[f"{k}_media"] = np.mean(v)
                    linha[f"{k}_desvio"] = np.std(v)
                    linha[f"{k}_mediana"] = med
                    linha[f"{k}_iqr"] = q3 - q1
                linhas.append(linha)
                print(f"  {nome_clf:32s} {nome_conj:22s} {linha['reducao']:11s} "
                      f"F1 score {linha['f1_media']:.3f} ± {linha['f1_desvio']:.3f} | "
                      f"ROC-AUC {linha['roc_auc_media']:.3f}")
    return pd.DataFrame(linhas)


def grafico_grelha(df, metrica, pasta_fig, nome):
    """Média ± desvio da métrica para cada combinação."""
    os.makedirs(pasta_fig, exist_ok=True)
    d = df.dropna(subset=[f"{metrica}_media"])
    fig = px.scatter(d, x="features", y=f"{metrica}_media", error_y=f"{metrica}_desvio",
                     color="reducao", facet_col="classificador", facet_col_wrap=2,
                     labels={f"{metrica}_media": {"f1": "F1 score", "roc_auc": "ROC-AUC"}.get(metrica, metrica), "features": "conjunto de features"})
    fig.update_layout(width=1600, height=700)
    fig.write_image(os.path.join(pasta_fig, nome))
