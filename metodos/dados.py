import numpy as np
import pandas as pd

TARGET = "diabetes_risk"
CLASSES = ["Low", "Moderate", "High"]

NUMERICAS = ["age", "bmi", "hours_sleep_per_night", "stress_level", "fasting_blood_sugar",
             "hba1c_level", "blood_pressure_systolic", "blood_pressure_diastolic",
             "waist_circumference_cm"]
BINARIAS = {"family_history_diabetes": "Yes"}
NOMINAIS = ["gender", "city", "physical_activity_level", "diet_type",
            "smoking_status", "alcohol_consumption", "income_bracket"]


def carregar_csv(caminho):
    return pd.read_csv(caminho)


def preprocessar(df):
    """Devolve X (DataFrame numérico) e y (0=Low, 1=Moderate, 2=High)."""
    X = df[NUMERICAS].astype(float).copy()
    for c, pos in BINARIAS.items():
        X[c] = (df[c] == pos).astype(float)
    # valores em falta como categoria própria
    nom = df[NOMINAIS].fillna("Desconhecido")
    X = pd.concat([X, pd.get_dummies(nom, prefix_sep="=").astype(float)], axis=1)
    y = df[TARGET].map({c: i for i, c in enumerate(CLASSES)}).values
    return X, y


def dividir(idx, frac, seed):
    """Baralha os índices e põe os primeiros frac no 1.º conjunto e o resto no 2.º."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(idx))
    n = int(round(frac * len(idx)))
    return idx[perm[:n]], idx[perm[n:]]


def separar_teste(y, frac_dev=0.7, seed=1):
    """Devolve (índices de desenvolvimento, índices de teste)."""
    return dividir(np.arange(len(y)), frac_dev, seed)


def runs_treino_validacao(idx_dev, y, n_runs=30, frac_treino=0.7):
    """Gera n_runs partições treino/validação dos índices de desenvolvimento."""
    for run in range(n_runs):
        idx_tr, idx_val = dividir(idx_dev, frac_treino, 100 + run)
        yield run, idx_tr, idx_val


def normalizar(Xtr, *outros):
    """Média e desvio do treino aplicados a todos os conjuntos."""
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    return [(Xtr - mu) / sd] + [(X - mu) / sd for X in outros]
