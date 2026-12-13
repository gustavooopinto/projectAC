import numpy as np
from .selecao import curva_roc, auc


def matriz_confusao(y_true, y_pred, n_classes):
    """Linhas = classe verdadeira, colunas = classe prevista."""
    M = np.zeros((n_classes, n_classes), dtype=int)
    for p in range(n_classes):
        previstos_p = np.where(y_pred == p)[0]       # amostras previstas como p
        for t in range(n_classes):
            M[t, p] = np.sum(y_true[previstos_p] == t)
    return M


def metricas_por_classe(M):
    """Sensitivity, Specificity, Precision e F1 score de cada classe (cada uma contra as restantes)."""
    total = M.sum()
    res = []
    for k in range(M.shape[0]):
        TP = M[k, k]
        FN = M[k, :].sum() - TP
        FP = M[:, k].sum() - TP
        TN = total - TP - FN - FP
        sens = TP / (TP + FN) if TP + FN > 0 else 0.0
        espec = TN / (TN + FP) if TN + FP > 0 else 0.0
        prec = TP / (TP + FP) if TP + FP > 0 else 0.0
        f1 = 2 * prec * sens / (prec + sens) if prec + sens > 0 else 0.0
        res.append({"sensitivity": sens, "specificity": espec, "precision": prec, "f1": f1})
    return res


def roc_auc_macro(y_true, scores):
    """Média, entre classes, da AUC de cada classe contra as restantes, usando scores[:, k]."""
    aucs = [auc(*curva_roc(scores[:, k], (y_true == k).astype(int))) for k in range(scores.shape[1])]
    return float(np.mean(aucs))


def avaliar(y_true, y_pred, n_classes, scores=None):
    """Accuracy e médias macro das métricas (+ ROC-AUC macro se houver scores)."""
    M = matriz_confusao(y_true, y_pred, n_classes)
    pc = metricas_por_classe(M)
    m = {"accuracy": np.trace(M) / M.sum()}
    for nome in ["sensitivity", "specificity", "precision", "f1"]:
        m[nome] = float(np.mean([c[nome] for c in pc]))
    if scores is not None:
        m["roc_auc"] = roc_auc_macro(y_true, scores)
    return m, M
