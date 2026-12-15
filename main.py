import os
import numpy as np
import pandas as pd
from metodos import (carregar_csv, preprocessar, separar_teste, normalizar, CLASSES,
                     analise_exploratoria,
                     ranking_kruskal_wallis, ranking_roc_auc, correlacao, selecionar_features,
                     pca, variancia_explicada, criterio_kaiser, grafico_scree, projetar_pca,
                     lda, grafico_projecao,
                     secao, correr_grelha, grafico_grelha,
                     treinar_mdc, prever_mdc,
                     treinar_fisher, prever_fisher,
                     treinar_bayes, prever_bayes,
                     treinar_knn, prever_knn, procurar_k, grafico_k,
                     treinar_svm, prever_svm, procurar_svm, grafico_mapa_erro, grafico_erro_C,
                     treinar_arvore, prever_arvore, texto_arvore, procurar_profundidade, grafico_profundidade,
                     treinar_adaboost, prever_adaboost, procurar_n_learners, grafico_n_learners,
                     treinar_random_forest, prever_random_forest, procurar_n_arvores, grafico_n_arvores,
                     melhores_configuracoes, avaliar_teste_todos, imprimir_por_classe, grafico_matriz_confusao,
                     grafico_teste,
                     risco_latente, teto_desempenho, erros_vs_distancia, erros_vs_em_falta, erros_comuns,
                     comparar_erradas, grafico_latente, grafico_erros_scatter)

PATH = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(PATH, "figuras")
LOGS = os.path.join(PATH, "logs")
RES = os.path.join(PATH, "resultados")

# A procura do SVM demora ~25 min: fica gravada em resultados/svm_procura.npz e só
# volta a correr se este ficheiro for apagado ou REFAZER_SVM = True
REFAZER_SVM = False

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

    # 5b. Decision Tree: escolha da profundidade máxima (30 runs, menor erro médio na validação)
    with secao("arvore", LOGS):
        profs = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, None]
        erros = procurar_profundidade(X[escolhidas].values, y, idx_dev, profs)
        for p_, m, dp in zip(profs, erros.mean(axis=0), erros.std(axis=0)):
            print(f"max depth={str(p_):>4s}: Error {m:.2f} ± {dp:.2f} %")
        prof_best = profs[int(np.argmin(erros.mean(axis=0)))]
        print(f"Melhor profundidade (menor erro médio): {prof_best}")
        grafico_profundidade(profs, erros, os.path.join(FIG, "classificadores"))
        Xd = normalizar(X[escolhidas].values[idx_dev])[0]
        print("\nÁrvore treinada no conjunto de desenvolvimento (primeiros 3 níveis, features normalizadas):")
        print(texto_arvore(treinar_arvore(Xd, y[idx_dev], prof_best), escolhidas, CLASSES, 3))

    classificadores = {
        "Minimum Distance (Euclidean)": (lambda Xtr, ytr: treinar_mdc(Xtr, ytr, "euclidean"), prever_mdc),
        "Minimum Distance (Mahalanobis)": (lambda Xtr, ytr: treinar_mdc(Xtr, ytr, "mahalanobis"), prever_mdc),
        "Fisher LDA": (treinar_fisher, prever_fisher),
        "Bayes": (treinar_bayes, prever_bayes),
        f"kNN (k={k_best})": (lambda Xtr, ytr: treinar_knn(Xtr, ytr, k_best), prever_knn),
        f"Decision Tree (depth={prof_best})": (lambda Xtr, ytr: treinar_arvore(Xtr, ytr, prof_best), prever_arvore),
    }

    with secao("classificadores", LOGS):
        for nome, cols in conjuntos.items():
            print(f"{nome}: {len(cols)} features")
        print()
        df_res = correr_grelha(classificadores, conjuntos, reducoes, X, y, idx_dev, len(CLASSES))

    # 5c. SVM (à mão, a partir do GivenCode): procura de C e gamma como na PL10, 10 runs
    with secao("svm", LOGS):
        Xsvm = X[escolhidas].values
        Cs_lin = [2.0 ** e for e in [-20, -12, -4, 4, 12, 20]]
        Cs_rbf = [2.0 ** e for e in [-10, -3, 4, 11, 18, 25]]
        gammas = [2.0 ** e for e in [-25, -20, -15, -10, -5, 0]]
        cache = os.path.join(RES, "svm_procura.npz")
        os.makedirs(RES, exist_ok=True)
        if REFAZER_SVM or not os.path.exists(cache):
            erros_lin = procurar_svm(Xsvm, y, idx_dev, Cs_lin, [1.0], "linear")
            erros_rbf = procurar_svm(Xsvm, y, idx_dev, Cs_rbf, gammas, "rbf")
            np.savez(cache, erros_lin=erros_lin, erros_rbf=erros_rbf)
        else:
            print(f"(procura lida de {cache})")
            d = np.load(cache)
            erros_lin, erros_rbf = d["erros_lin"], d["erros_rbf"]

        print("SVM linear - Error (%) por C:")
        for C, m, dp in zip(Cs_lin, erros_lin[:, 0, :].mean(axis=0), erros_lin[:, 0, :].std(axis=0)):
            print(f"  C=2^{int(np.log2(C)):3d}: {m:.2f} ± {dp:.2f}")
        C_lin = Cs_lin[int(np.argmin(erros_lin[:, 0, :].mean(axis=0)))]

        print("\nSVM RBF - Error médio (%) (linhas: gamma, colunas: C):")
        media = erros_rbf.mean(axis=0)
        print("            " + " ".join(f"C=2^{int(np.log2(C)):<4d}" for C in Cs_rbf))
        for g, linha in zip(gammas, media):
            print(f"  g=2^{int(np.log2(g)):<4d} " + " ".join(f"{v:9.2f}" for v in linha))
        a, c = np.unravel_index(np.argmin(media), media.shape)
        g_rbf, C_rbf = gammas[a], Cs_rbf[c]
        print(f"\nMelhor linear: C=2^{int(np.log2(C_lin))} | Melhor RBF: C=2^{int(np.log2(C_rbf))}, gamma=2^{int(np.log2(g_rbf))}")
        grafico_erro_C(erros_lin, Cs_lin, os.path.join(FIG, "classificadores"), "svm_linear_erro_C.png")
        grafico_mapa_erro(erros_rbf, Cs_rbf, gammas, os.path.join(FIG, "classificadores"), "svm_rbf_mapa_erro.png")

        svms = {
            f"SVM linear (C=2^{int(np.log2(C_lin))})":
                (lambda Xtr, ytr: treinar_svm(Xtr, ytr, C_lin, "linear"), prever_svm),
            f"SVM RBF (C=2^{int(np.log2(C_rbf))}, g=2^{int(np.log2(g_rbf))})":
                (lambda Xtr, ytr: treinar_svm(Xtr, ytr, C_rbf, "rbf", g_rbf), prever_svm),
        }
        conj_svm = {k: conjuntos[k] for k in ["kw3", "kw8", "kw12"]}
        print()
        df_svm = correr_grelha(svms, conj_svm, [None, "lda"], X, y, idx_dev, len(CLASSES), n_runs=10)

    # 5d. AdaBoost: escolha do número de weak learners (30 runs, menor erro médio na validação)
    with secao("adaboost", LOGS):
        ns = [1, 5, 10, 25, 50, 100, 200]
        erros = procurar_n_learners(X[escolhidas].values, y, idx_dev, ns)
        for n, m, dp in zip(ns, erros.mean(axis=0), erros.std(axis=0)):
            print(f"weak learners={n:3d}: Error {m:.2f} ± {dp:.2f} %")
        n_best = ns[int(np.argmin(erros.mean(axis=0)))]
        print(f"Melhor número de weak learners (menor erro médio): {n_best}")
        grafico_n_learners(ns, erros, os.path.join(FIG, "classificadores"))
        ada = {f"AdaBoost ({n_best} stumps)": (lambda Xtr, ytr: treinar_adaboost(Xtr, ytr, n_best), prever_adaboost)}
        conj_ada = {k: conjuntos[k] for k in ["kw3", "kw8", "kw12"]}
        print()
        df_ada = correr_grelha(ada, conj_ada, [None, "lda"], X, y, idx_dev, len(CLASSES))

    # 5e. Random Forest (scikit-learn): escolha do número de árvores (30 runs, menor erro médio na validação)
    with secao("random_forest", LOGS):
        ns = [1, 5, 10, 25, 50, 100, 200, 500]
        erros = procurar_n_arvores(X[escolhidas].values, y, idx_dev, ns)
        for n, m, dp in zip(ns, erros.mean(axis=0), erros.std(axis=0)):
            print(f"trees={n:3d}: Error {m:.2f} ± {dp:.2f} %")
        n_rf = ns[int(np.argmin(erros.mean(axis=0)))]
        print(f"Melhor número de árvores (menor erro médio): {n_rf}")
        grafico_n_arvores(ns, erros, os.path.join(FIG, "classificadores"))
        rf = {f"Random Forest ({n_rf} trees)": (lambda Xtr, ytr: treinar_random_forest(Xtr, ytr, n_rf),
                                                prever_random_forest)}
        conj_rf = {k: conjuntos[k] for k in ["kw3", "kw8", "kw12"]}
        print()
        df_rf = correr_grelha(rf, conj_rf, [None, "lda"], X, y, idx_dev, len(CLASSES))

    # 5f. Tabela e gráficos com todos os classificadores
    with secao("resumo", LOGS):
        df_res = pd.concat([df_res, df_svm, df_ada, df_rf], ignore_index=True)
        df_res.to_csv(os.path.join(RES, "evolucao.csv"), index=False)
        grafico_grelha(df_res, "f1", os.path.join(FIG, "classificadores"), "evolucao_f1.png")
        grafico_grelha(df_res, "roc_auc", os.path.join(FIG, "classificadores"), "evolucao_roc_auc.png")
        melhor = df_res.loc[df_res["f1_media"].idxmax()]
        print(f"Melhor (F1 score médio): {melhor['classificador']} | {melhor['features']} | "
              f"{melhor['reducao']} -> F1 score {melhor['f1_media']:.3f} ± {melhor['f1_desvio']:.3f}")

    # 6. Avaliação final: melhor configuração de cada classificador (escolhida na validação),
    #    treinada no desenvolvimento inteiro e avaliada uma única vez no teste
    todos = {**classificadores, **svms, **ada, **rf}
    with secao("teste", LOGS):
        melhores = melhores_configuracoes(df_res)
        df_teste, previsoes, matrizes = avaliar_teste_todos(todos, melhores, conjuntos, X, y, idx_dev, idx_teste,
                                                            len(CLASSES))
        df_teste.to_csv(os.path.join(RES, "teste.csv"), index=False)
        print(f"Teste: {len(idx_teste)} amostras\n")
        print(f"  {'classificador':32s} {'features':8s} {'reducao':11s} {'F1 score (val)':>16s} {'F1 score (teste)':>17s}"
              f" {'Accuracy (teste)':>17s} {'ROC-AUC (teste)':>16s}")
        for _, r in df_teste.iterrows():
            print(f"  {r['classificador']:32s} {r['features']:8s} {r['reducao']:11s} "
                  f"{r['f1_validacao']:.3f} ± {r['f1_validacao_desvio']:.3f}    {r['f1_teste']:17.3f}"
                  f" {r['accuracy_teste']:17.3f} {r['roc_auc_teste']:16.3f}")
        final = melhores.loc[melhores["f1_media"].idxmax(), "classificador"]
        r = df_teste.set_index("classificador").loc[final]
        print(f"\nModelo final (escolhido na validação): {final} | {r['features']} | {r['reducao']}")
        for k, nome in [("accuracy", "Accuracy"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
                        ("precision", "Precision"), ("f1", "F1 score"), ("roc_auc", "ROC-AUC")]:
            print(f"  {nome:12s} {r[k + '_teste']:.3f}")
        print("\nMatriz de confusão no teste (linhas: classe verdadeira, colunas: prevista):")
        print(pd.DataFrame(matrizes[final], index=CLASSES, columns=CLASSES).to_string())
        print("\nMétricas por classe no teste:")
        imprimir_por_classe(matrizes[final], CLASSES)
        grafico_matriz_confusao(matrizes[final], CLASSES, os.path.join(FIG, "teste"), "matriz_confusao.png",
                                f"{final} - test set")
        grafico_teste(df_teste, "f1", os.path.join(FIG, "teste"), "validacao_vs_teste_f1.png")
        grafico_teste(df_teste, "roc_auc", os.path.join(FIG, "teste"), "validacao_vs_teste_roc_auc.png")

    # 7. Análise de erros do modelo final no teste
    with secao("analise_erros", LOGS):
        y_teste, y_pred = y[idx_teste], previsoes[final]
        df_te = df.iloc[idx_teste].reset_index(drop=True)
        print(f"Erradas: {np.sum(y_pred != y_teste)} de {len(y_teste)}")
        M = matrizes[final]
        print(f"Entre classes vizinhas (Low<->Moderate, Moderate<->High): {M[0, 1] + M[1, 0] + M[1, 2] + M[2, 1]}"
              f" | Low<->High: {M[0, 2] + M[2, 0]}")

        print("\nMédia das features mais importantes nas amostras certas e erradas de cada classe:")
        feats = ["fasting_blood_sugar", "hba1c_level", "age", "bmi"]
        print(comparar_erradas(df_te, y_pred, y_teste, feats, CLASSES).round(2).to_string(index=False))
        grafico_erros_scatter(df_te, y_teste, y_pred, CLASSES, "fasting_blood_sugar", "hba1c_level",
                              os.path.join(FIG, "analise_erros"), "erros_fbs_hba1c.png")

        print("\nErro (%) nas amostras com e sem valores em falta:")
        print(erros_vs_em_falta(df_te, y_pred, y_teste,
                                ["smoking_status", "alcohol_consumption", "income_bracket"]).round(2).to_string(index=False))

        ec = erros_comuns(previsoes, y_teste)
        print(f"\nNúmero de classificadores (de {len(previsoes)}) que erram cada amostra do teste:")
        for n, c in enumerate(np.bincount(ec, minlength=len(previsoes) + 1)):
            print(f"  {n:2d}: {c:5d} amostras")

        # Causa dos erros: o target vem de uma fórmula + ruído (dataset/generate_dataset.py)
        r_lat = risco_latente(df)
        m_or, M_or, lim = teto_desempenho(r_lat, y, idx_dev, idx_teste, len(CLASSES))
        print("\nOráculo que conhece a fórmula do target sem ruído (limiares no desenvolvimento, avaliado no teste):")
        print(f"  Accuracy {m_or['accuracy']:.3f} | F1 score {m_or['f1']:.3f} | "
              f"Sensitivity {m_or['sensitivity']:.3f} | Precision {m_or['precision']:.3f}")
        print(pd.DataFrame(M_or, index=CLASSES, columns=CLASSES).to_string())
        y_or = np.searchsorted(lim, r_lat[idx_teste])
        errados = y_pred != y_teste
        print(f"Erros do modelo final que o oráculo também erra: {100 * np.mean(y_or[errados] != y_teste[errados]):.1f}%")
        tab, dist = erros_vs_distancia(r_lat[idx_teste], y_pred, y_teste, lim)
        print("\nErro (%) do modelo final pela distância do risco latente ao limiar de classe mais próximo:")
        print(tab.round(2).to_string(index=False))
        print(f"Distância média ao limiar: amostras que todos erram {dist[ec == len(previsoes)].mean():.2f} | "
              f"amostras que todos acertam {dist[ec == 0].mean():.2f}")
        grafico_latente(r_lat[idx_teste], y_teste, y_pred, lim, CLASSES, os.path.join(FIG, "analise_erros"),
                        "risco_latente.png")
