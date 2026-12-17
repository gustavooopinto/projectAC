import os
import numpy as np
import pandas as pd
import plotly.express as px


def erros_vs_em_falta(df_teste, y_pred, y_teste, colunas):
    """Taxa de erro nas amostras com e sem valor em falta em cada coluna."""
    linhas = []
    for c in colunas + ["qualquer"]:
        falta = df_teste[colunas].isna().any(axis=1).values if c == "qualquer" else df_teste[c].isna().values
        for nome, sel in [("em falta", falta), ("presente", ~falta)]:
            linhas.append({"coluna": c, "valor": nome, "n": int(sel.sum()),
                           "erro_%": 100 * np.mean(y_pred[sel] != y_teste[sel])})
    return pd.DataFrame(linhas)


def erros_comuns(previsoes, y_teste):
    """Número de classificadores que erram cada amostra do teste."""
    return np.sum([p != y_teste for p in previsoes.values()], axis=0)


def comparar_erradas(X_teste, y_pred, y_teste, features, classes):
    """Média das features (não normalizadas) nas amostras certas e erradas de cada classe verdadeira."""
    linhas = []
    for k, c in enumerate(classes):
        for nome, sel in [("certas", (y_teste == k) & (y_pred == k)), ("erradas", (y_teste == k) & (y_pred != k))]:
            linha = {"classe": c, "previsao": nome, "n": int(sel.sum())}
            linha.update({f: X_teste.loc[sel, f].mean() for f in features})
            linhas.append(linha)
    return pd.DataFrame(linhas)


def grafico_erros_scatter(X_teste, y_teste, y_pred, classes, fx, fy, pasta_fig, nome):
    """fx x fy no teste, com cor pela classe verdadeira e símbolo certo/errado."""
    os.makedirs(pasta_fig, exist_ok=True)
    d = pd.DataFrame({fx: X_teste[fx].values, fy: X_teste[fy].values,
                      "true class": np.array(classes)[y_teste],
                      "prediction": np.where(y_pred == y_teste, "correct", "wrong")})
    fig = px.scatter(d, x=fx, y=fy, color="true class", symbol="prediction", opacity=0.6,
                     category_orders={"true class": classes, "prediction": ["correct", "wrong"]},
                     color_discrete_sequence=["green", "orange", "red"], symbol_sequence=["circle", "x"])
    fig.update_layout(width=900, height=650)
    fig.write_image(os.path.join(pasta_fig, nome))
