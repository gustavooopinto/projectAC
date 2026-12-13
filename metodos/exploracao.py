import os
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

TARGET = "diabetes_risk"
CLASSES = ["Low", "Moderate", "High"]
CORES = {"Low": "green", "Moderate": "orange", "High": "red"}


def analise_exploratoria(df, pasta_fig):
    os.makedirs(pasta_fig, exist_ok=True)
    # patient_id é só um identificador, não é feature
    X = df.drop(columns=["patient_id", TARGET])
    y = df[TARGET]
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]

    print("Dimensão:", df.shape, "->", X.shape[1], "features")
    print("Numéricas:", num)
    print("Categóricas:", cat)
    print("\nValores em falta:\n", X.isna().sum()[X.isna().sum() > 0])
    print("\nDistribuição das classes:\n", y.value_counts())

    # índices de cada classe
    idx = {c: np.where(y == c)[0] for c in CLASSES}

    # ---------- Violin plot de cada feature, cada classe separada ----------
    fig = make_subplots(rows=2, cols=5, subplot_titles=num)
    for k, f in enumerate(num):
        for c in CLASSES:
            fig.add_trace(go.Violin(y=X[f].values[idx[c]], name=c, legendgroup=c, line_color=CORES[c],
                                    points=False, box_visible=True, scalegroup=f + c, showlegend=(k == 0)), row=k // 5 + 1, col=k % 5 + 1)
    fig.update_layout(width=1800, height=800)
    fig.write_image(os.path.join(pasta_fig, "violin_numericas.png"))

    # ---------- Scatter plots 2D e 3D ----------
    fig = px.scatter(df, x="fasting_blood_sugar", y="hba1c_level", color=TARGET,
                     category_orders={TARGET: CLASSES}, color_discrete_map=CORES, opacity=0.4)
    fig.write_image(os.path.join(pasta_fig, "scatter_fbs_hba1c.png"))

    fig = px.scatter_3d(df, x="fasting_blood_sugar", y="hba1c_level", z="bmi", color=TARGET,
                        category_orders={TARGET: CLASSES}, color_discrete_map=CORES, opacity=0.4)
    fig.update_traces(marker_size=2)
    fig.write_image(os.path.join(pasta_fig, "scatter3d_fbs_hba1c_bmi.png"))

    # ---------- Matriz de correlação ----------
    R = np.corrcoef(np.array([X[f].values for f in num]))
    fig = px.imshow(R, x=num, y=num, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f")
    fig.update_layout(width=900, height=850)
    fig.write_image(os.path.join(pasta_fig, "correlacao.png"))

    pares = [(num[i], num[j], R[i, j]) for i in range(len(num)) for j in range(i + 1, len(num))]
    pares.sort(key=lambda p: -abs(p[2]))
    print("\nPares mais correlacionados:")
    for a, b, r in pares[:6]:
        print(f"  {a} / {b}: {r:.2f}")
