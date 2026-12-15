import os
import numpy as np
import pandas as pd
import plotly.express as px
from .metricas import avaliar


def risco_latente(df):
    """Log-odds sem ruído da fórmula que gera o target em dataset/generate_dataset.py.
    O target real é esta quantidade + ruído N(0, 1.5), cortada nos percentis 60 e 85."""
    fh = (df["family_history_diabetes"] == "Yes").astype(float)
    age, bmi = df["age"], df["bmi"]
    hba1c, fbs = df["hba1c_level"], df["fasting_blood_sugar"]
    return (-12 + 0.03 * age + 0.05 * bmi + 0.5 * fh + 0.8 * hba1c + 0.005 * fbs
            + 0.001 * age * bmi + 0.005 * hba1c * fbs).values


def limiares_latentes(r, y):
    """Limiares no risco latente com as mesmas proporções das classes em y (60/25/15)."""
    props = np.cumsum(np.bincount(y) / len(y))[:-1]
    return np.quantile(r, props)


def prever_latente(r, limiares):
    return np.searchsorted(limiares, r)


def teto_desempenho(r, y, idx_dev, idx_teste, n_classes):
    """'Oráculo' que conhece a fórmula sem ruído: limiares no desenvolvimento, avaliação no teste.
    Dá uma estimativa do melhor desempenho possível com estes dados (o resto é ruído)."""
    lim = limiares_latentes(r[idx_dev], y[idx_dev])
    m, M = avaliar(y[idx_teste], prever_latente(r[idx_teste], lim), n_classes)
    return m, M, lim


def erros_vs_distancia(r_teste, y_pred, y_teste, limiares, n_bins=5):
    """Taxa de erro em função da distância do risco latente ao limiar mais próximo."""
    dist = np.min(np.abs(r_teste[:, None] - limiares[None, :]), axis=1)
    bins = np.quantile(dist, np.linspace(0, 1, n_bins + 1))
    grupo = np.clip(np.searchsorted(bins, dist, side="right") - 1, 0, n_bins - 1)
    linhas = []
    for g in range(n_bins):
        sel = grupo == g
        linhas.append({"distancia": f"[{bins[g]:.2f}, {bins[g + 1]:.2f}]", "n": int(sel.sum()),
                       "erro_%": 100 * np.mean(y_pred[sel] != y_teste[sel])})
    return pd.DataFrame(linhas), dist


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


def grafico_latente(r_teste, y_teste, y_pred, limiares, classes, pasta_fig, nome):
    """Histograma do risco latente no teste, por classe verdadeira, com as amostras erradas marcadas."""
    os.makedirs(pasta_fig, exist_ok=True)
    d = pd.DataFrame({"latent risk (noise-free log-odds)": r_teste,
                      "true class": np.array(classes)[y_teste],
                      "prediction": np.where(y_pred == y_teste, "correct", "wrong")})
    fig = px.histogram(d, x="latent risk (noise-free log-odds)", color="true class", facet_row="prediction",
                       nbins=80, barmode="overlay", opacity=0.6, category_orders={"true class": classes},
                       color_discrete_sequence=["green", "orange", "red"])
    for lim in limiares:
        fig.add_vline(x=lim, line_dash="dash", line_color="black")
    fig.update_layout(width=1000, height=600)
    fig.write_image(os.path.join(pasta_fig, nome))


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
