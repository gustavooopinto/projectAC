import os
import numpy as np
from metodos import (carregar_csv, preprocessar, separar_teste, normalizar, CLASSES,
                     analise_exploratoria,
                     ranking_kruskal_wallis, ranking_roc_auc, correlacao, selecionar_features,
                     pca, variancia_explicada, criterio_kaiser, grafico_scree, projetar_pca,
                     lda, grafico_projecao,
                     secao, correr_grelha, grafico_grelha,
                     treinar_mdc, prever_mdc,
                     treinar_fisher, prever_fisher,
                     treinar_bayes, prever_bayes,
                     treinar_knn, prever_knn, procurar_k, grafico_k)

PATH = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(PATH, "figuras")
LOGS = os.path.join(PATH, "logs")
RES = os.path.join(PATH, "resultados")

if __name__ == "__main__":
    df = carregar_csv(os.path.join(PATH, "dataset", "diabetes_risk.csv"))

    # 1. Análise exploratória
    with secao("exploracao", LOGS):
        analise_exploratoria(df, os.path.join(FIG, "exploracao"))

    # 2. Partição: desenvolvimento (treino+validação) / teste
    with secao("particao", LOGS):
        X, y = preprocessar(df)
        idx_dev, idx_teste = separar_teste(y)
        print(f"Desenvolvimento: {len(idx_dev)} | Teste: {len(idx_teste)}")

    # 3. Seleção de features
    with secao("selecao", LOGS):
        nomes = list(X.columns)

        rank_kw = ranking_kruskal_wallis(X.values, y, nomes)
        print("Ranking Kruskal-Wallis:")
        for pos, (f, h) in enumerate(rank_kw, 1):
            print(f"{pos:2d}. {f}-->{h:.2f}")

        rank_roc = ranking_roc_auc(X.values, y, nomes, CLASSES, os.path.join(FIG, "selecao"))
        print("\nRanking ROC-AUC (cada classe contra as restantes):")
        print(f"    {'feature':40s} " + " ".join(f"{c:>9s}" for c in CLASSES) + "  média max(AUC,1-AUC)")
        for pos, (f, aucs, media) in enumerate(rank_roc, 1):
            print(f"{pos:2d}. {f:40s} " + " ".join(f"{a:9.3f}" for a in aucs) + f" {media:9.3f}")

        R, pares = correlacao(X.values, nomes, os.path.join(FIG, "selecao"))
        print("\nPares de features mais correlacionados:")
        for a, b, r in pares[:10]:
            print(f"  {a} / {b}: {r:.2f}")

        escolhidas, removidas = selecionar_features(rank_kw, R, nomes)
        print("\nFeatures removidas por redundância:")
        for g, f, r in removidas:
            print(f"  {g} (r = {r:.2f} com {f})")
        print(f"\nFeatures escolhidas ({len(escolhidas)}):", escolhidas)

    # 4. Redução de dimensão
    with secao("reducao", LOGS):
        Xs = X[escolhidas].values
        Xn = normalizar(Xs)[0]

        eigVal, W = pca(Xn)
        print("PCA - valores próprios:", ", ".join(f"{v:.3f}" for v in eigVal))
        for M in range(1, len(eigVal) + 1):
            print(f"  {M} componentes: {variancia_explicada(eigVal, M):.1f}% da variância")
        M_kaiser = criterio_kaiser(eigVal)
        print(f"Kaiser: {M_kaiser} componentes ({variancia_explicada(eigVal, M_kaiser):.1f}%)")
        grafico_scree(eigVal, os.path.join(FIG, "reducao"))
        grafico_projecao(projetar_pca(Xn, W, 2), y, CLASSES, os.path.join(FIG, "reducao"),
                         "pca_2d.png", "Projeção nas 2 primeiras componentes principais")

        eigLDA, W_lda = lda(Xn, y)
        print("\nLDA - valores próprios de Sw^-1 Sb:", ", ".join(f"{v:.4f}" for v in eigLDA))
        grafico_projecao(Xn @ W_lda, y, CLASSES, os.path.join(FIG, "reducao"),
                         "lda_2d.png", "Projeção LDA (K-1 = 2 direções)")

    # 5. Classificadores: evolução do desempenho (30 runs treino/validação no desenvolvimento)
    conjuntos = {"todas": nomes}
    for n_top in [3, 5, 8, 12, 20]:
        for limiar in [None, 0.9]:            # None = sem remover features correlacionadas
            sel, _ = selecionar_features(rank_kw, R, nomes, n_top=n_top, limiar_corr=limiar)
            conjuntos[f"kw{n_top}" + ("_corr0.9" if limiar else "")] = sel
    reducoes = [None, "pca_kaiser", "lda"]

    # 5a. kNN: escolha de k (k ímpares até 30, 30 runs, menor erro médio na validação)
    with secao("knn", LOGS):
        ks = list(range(1, 30, 2))
        erros = procurar_k(X[escolhidas].values, y, idx_dev, ks)
        for k, m, dp in zip(ks, erros.mean(axis=0), erros.std(axis=0)):
            print(f"k={k:2d}: Error {m:.2f} ± {dp:.2f} %")
        k_best = ks[int(np.argmin(erros.mean(axis=0)))]
        print(f"Melhor k (menor erro médio): {k_best}")
        grafico_k(ks, erros, os.path.join(FIG, "classificadores"))

    classificadores = {
        "Minimum Distance (Euclidean)": (lambda Xtr, ytr: treinar_mdc(Xtr, ytr, "euclidean"), prever_mdc),
        "Minimum Distance (Mahalanobis)": (lambda Xtr, ytr: treinar_mdc(Xtr, ytr, "mahalanobis"), prever_mdc),
        "Fisher LDA": (treinar_fisher, prever_fisher),
        "Bayes": (treinar_bayes, prever_bayes),
        f"kNN (k={k_best})": (lambda Xtr, ytr: treinar_knn(Xtr, ytr, k_best), prever_knn),
    }

    with secao("classificadores", LOGS):
        for nome, cols in conjuntos.items():
            print(f"{nome}: {len(cols)} features")
        print()
        df_res = correr_grelha(classificadores, conjuntos, reducoes, X, y, idx_dev, len(CLASSES))
        os.makedirs(RES, exist_ok=True)
        df_res.to_csv(os.path.join(RES, "evolucao.csv"), index=False)
        grafico_grelha(df_res, "f1", os.path.join(FIG, "classificadores"), "evolucao_f1.png")
        grafico_grelha(df_res, "roc_auc", os.path.join(FIG, "classificadores"), "evolucao_roc_auc.png")
        melhor = df_res.loc[df_res["f1_media"].idxmax()]
        print(f"\nMelhor (F1 score médio): {melhor['classificador']} | {melhor['features']} | "
              f"{melhor['reducao']} -> F1 score {melhor['f1_media']:.3f} ± {melhor['f1_desvio']:.3f}")
