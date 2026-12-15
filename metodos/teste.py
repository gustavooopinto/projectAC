import os
import numpy as np
import pandas as pd
import plotly.express as px
from .dados import normalizar
from .metricas import avaliar, metricas_por_classe
from .experiencias import reduzir, METRICAS


def melhores_configuracoes(df_res):
    """Para cada classificador, a combinação (features, redução) com maior F1 score médio na validação."""
    idx = df_res.groupby("classificador", sort=False)["f1_media"].idxmax()
    return df_res.loc[idx].reset_index(drop=True)


def avaliar_teste(treinar, prever, X, y, idx_dev, idx_teste, n_classes, reducao=None):
    """Treina no conjunto de desenvolvimento inteiro (treino + validação) e avalia uma vez no teste.
    A normalização e a redução são ajustadas só no desenvolvimento."""
    Xdev, Xte = normalizar(X[idx_dev], X[idx_teste])
    Xdev, Xte = reduzir(Xdev, y[idx_dev], Xte, None if reducao == "none" else reducao)
    modelo = treinar(Xdev, y[idx_dev])
    y_pred, scores = prever(modelo, Xte)
    m, M = avaliar(y[idx_teste], y_pred, n_classes, scores)
    return m, M, y_pred


def avaliar_teste_todos(classificadores, melhores, conjuntos, X, y, idx_dev, idx_teste, n_classes):
    """Avalia no teste a melhor configuração de cada classificador.
    Devolve a tabela (validação: média ± desvio; teste: valor) e as previsões de cada classificador."""
    linhas, previsoes, matrizes = [], {}, {}
    for _, cfg in melhores.iterrows():
        nome = cfg["classificador"]
        treinar, prever = classificadores[nome]
        cols = conjuntos[cfg["features"]]
        m, M, y_pred = avaliar_teste(treinar, prever, X[cols].values, y, idx_dev, idx_teste,
                                     n_classes, cfg["reducao"])
        linha = {"classificador": nome, "features": cfg["features"], "reducao": cfg["reducao"]}
        for k in METRICAS:
            linha[f"{k}_validacao"] = cfg[f"{k}_media"]
            linha[f"{k}_validacao_desvio"] = cfg[f"{k}_desvio"]
            linha[f"{k}_teste"] = m[k]
        linhas.append(linha)
        previsoes[nome], matrizes[nome] = y_pred, M
    return pd.DataFrame(linhas), previsoes, matrizes


def imprimir_por_classe(M, classes):
    print(f"  {'':10s} {'Sensitivity':>12s} {'Specificity':>12s} {'Precision':>10s} {'F1 score':>9s}")
    for c, r in zip(classes, metricas_por_classe(M)):
        print(f"  {c:10s} {r['sensitivity']:12.3f} {r['specificity']:12.3f} {r['precision']:10.3f} {r['f1']:9.3f}")


def grafico_matriz_confusao(M, classes, pasta_fig, nome, titulo=""):
    os.makedirs(pasta_fig, exist_ok=True)
    fig = px.imshow(M, x=classes, y=classes, text_auto=True, color_continuous_scale="Blues",
                    labels={"x": "Predicted class", "y": "True class", "color": "samples"}, title=titulo)
    fig.write_image(os.path.join(pasta_fig, nome))


def grafico_teste(df_teste, metrica, pasta_fig, nome):
    """Validação (média ± desvio) e teste de cada classificador para uma métrica."""
    os.makedirs(pasta_fig, exist_ok=True)
    rot = {"f1": "F1 score", "roc_auc": "ROC-AUC", "accuracy": "Accuracy"}.get(metrica, metrica)
    d = pd.concat([
        pd.DataFrame({"classificador": df_teste["classificador"], "conjunto": "validation",
                      rot: df_teste[f"{metrica}_validacao"], "desvio": df_teste[f"{metrica}_validacao_desvio"]}),
        pd.DataFrame({"classificador": df_teste["classificador"], "conjunto": "test",
                      rot: df_teste[f"{metrica}_teste"], "desvio": 0.0}),
    ])
    fig = px.scatter(d, x="classificador", y=rot, error_y="desvio", color="conjunto",
                     labels={"classificador": "", "conjunto": ""})
    fig.update_layout(width=1100, height=500)
    fig.write_image(os.path.join(pasta_fig, nome))
