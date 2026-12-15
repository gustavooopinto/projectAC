import os
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from ..dados import runs_treino_validacao, normalizar


def treinar_random_forest(Xtr, ytr, n_arvores=100, seed=0):
    """Random Forest do scikit-learn: n_arvores árvores com entropia (como a Decision Tree),
    cada uma treinada numa amostra bootstrap e com sqrt(n_features) features por divisão."""
    modelo = RandomForestClassifier(n_estimators=n_arvores, criterion="entropy",
                                    random_state=seed, n_jobs=-1)
    return modelo.fit(Xtr, ytr)


def prever_random_forest(modelo, X):
    """Classe prevista e probabilidades (média das proporções das folhas) para a ROC-AUC."""
    return modelo.predict(X), modelo.predict_proba(X)


def procurar_n_arvores(X, y, idx_dev, ns, n_runs=30):
    """Erro (%) para cada número de árvores em cada run (matriz runs x ns)."""
    erros = np.zeros((n_runs, len(ns)))
    for run, idx_tr, idx_val in runs_treino_validacao(idx_dev, y, n_runs):
        Xtr, Xval = normalizar(X[idx_tr], X[idx_val])
        for j, n in enumerate(ns):
            y_pred, _ = prever_random_forest(treinar_random_forest(Xtr, y[idx_tr], n), Xval)
            erros[run, j] = 100 - np.mean(y_pred == y[idx_val]) * 100
    return erros


def grafico_n_arvores(ns, erros, pasta_fig, nome="random_forest_erro_arvores.png"):
    os.makedirs(pasta_fig, exist_ok=True)
    fig = px.scatter(x=[str(n) for n in ns], y=erros.mean(axis=0), error_y=erros.std(axis=0),
                     labels={"x": "number of trees", "y": "Average Error ± Std (%)"})
    fig.write_image(os.path.join(pasta_fig, nome))
